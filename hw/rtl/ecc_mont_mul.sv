// Generic variable-shift CIOS Montgomery multiplier (single LIMB_W x LIMB_W MAC).
//
// Computes: res_o = a_i * b_i * 2^(-((num_limbs_i - 1) * LIMB_W + last_bits_i)) mod p_i
//
// Supports ANY odd prime p_i < 2^MAX_BITS and ANY limb width LIMB_W in {16, 32, 64}:
//   - Certicom ECCp-131 bit-exact (R = 2^140):
//       LIMB_W=16 -> num_limbs=9, last_bits=12 (174 cycles)
//       LIMB_W=32 -> num_limbs=5, last_bits=12 ( 58 cycles)
//       LIMB_W=64 -> num_limbs=3, last_bits=12 ( 24 cycles)
//   - secp256k1 / P-256 (R = 2^256):
//       LIMB_W=16 -> num_limbs=16, last_bits=16 (531 cycles)
//       LIMB_W=32 -> num_limbs=8,  last_bits=32 (139 cycles)
//       LIMB_W=64 -> num_limbs=4,  last_bits=64 ( 39 cycles)
//
// Latency: L * (2 * L + 1) + 3 cycles from start_i edge to done_o high.
// Synchronous abort_i returns cleanly to ST_IDLE on the next cycle with busy_o=0, done_o=0.
// Out-of-range num_limbs_i / last_bits_i are clamped safely to [2, MAX_LIMBS] / [1, LIMB_W].
module ecc_mont_mul #(
    parameter int MAX_BITS = 256,
    parameter int LIMB_W   = 32
) (
    input  logic                                 clk_i,
    input  logic                                 rst_ni,
    input  logic                                 start_i,
    input  logic                                 abort_i,
    input  logic [MAX_BITS-1:0]                  a_i,
    input  logic [MAX_BITS-1:0]                  b_i,
    input  logic [MAX_BITS-1:0]                  p_i,
    input  logic [LIMB_W-1:0]                    mu_i,        // -p_i^(-1) mod 2^LIMB_W
    input  logic [$clog2(MAX_BITS/LIMB_W+1)-1:0] num_limbs_i, // L in [2, MAX_BITS/LIMB_W]
    input  logic [$clog2(LIMB_W+1)-1:0]          last_bits_i, // K in [1, LIMB_W]
    output logic                                 busy_o,
    output logic                                 done_o,
    output logic [MAX_BITS-1:0]                  res_o
);
    localparam int MAX_LIMBS = MAX_BITS / LIMB_W;
    localparam int L_W       = $clog2(MAX_LIMBS + 1);
    localparam int IDX_W     = $clog2(MAX_LIMBS + 2);
    localparam int SHIFT_W   = $clog2(LIMB_W + 1);
    localparam int T_BITS    = (MAX_LIMBS + 2) * LIMB_W;

    typedef enum logic [2:0] {
        ST_IDLE        = 3'd0,
        ST_MUL_AB      = 3'd1,
        ST_COMP_M      = 3'd2,
        ST_MUL_MP      = 3'd3,
        ST_FINAL_SHIFT = 3'd4,
        ST_FINAL_SUB   = 3'd5
    } state_e;

    state_e state_q;

    // Latched operands & clamped runtime configuration
    logic [MAX_BITS-1:0] a_q, b_q, p_q;
    logic [LIMB_W-1:0]   mu_q;
    logic [L_W-1:0]      num_limbs_q;
    logic [SHIFT_W-1:0]  last_bits_q;

    // Flat packed accumulator T (MAX_LIMBS + 2 limbs, zero Yosys memory warnings)
    logic [T_BITS-1:0]   t_q;
    logic [LIMB_W-1:0]   carry_q;
    logic [LIMB_W-1:0]   m_q;

    // Outer loop index i in [0, L-1], inner loop index j in [0, L-1]
    logic [IDX_W-1:0]    i_q, j_q;

    // Safe input clamping for num_limbs_i and last_bits_i
    logic [L_W-1:0]     eff_num_limbs;
    logic [SHIFT_W-1:0] eff_last_bits;

    always_comb begin
        if (num_limbs_i < L_W'(2)) begin
            eff_num_limbs = L_W'(2);
        end else if (num_limbs_i > L_W'(MAX_LIMBS)) begin
            eff_num_limbs = L_W'(MAX_LIMBS);
        end else begin
            eff_num_limbs = num_limbs_i;
        end

        if (last_bits_i == '0) begin
            eff_last_bits = SHIFT_W'(1);
        end else if (last_bits_i > SHIFT_W'(LIMB_W)) begin
            eff_last_bits = SHIFT_W'(LIMB_W);
        end else begin
            eff_last_bits = last_bits_i;
        end
    end

    // Selected operand & accumulator limbs
    logic [LIMB_W-1:0] a_limb_sel, b_limb_sel, p_limb_sel;
    logic [LIMB_W-1:0] t_j_sel, t_l_sel, t_lp1_sel;
    logic [IDX_W-1:0]  l_idx, lp1_idx, lm1_idx;

    always_comb begin
        l_idx          = '0;
        l_idx[L_W-1:0] = num_limbs_q;
    end
    assign lp1_idx = l_idx + IDX_W'(1);
    assign lm1_idx = l_idx - IDX_W'(1);

    always_comb begin
        a_limb_sel = '0;
        b_limb_sel = '0;
        p_limb_sel = '0;
        for (int k = 0; k < MAX_LIMBS; k++) begin
            if ({{(32 - IDX_W){1'b0}}, i_q} == k) begin
                a_limb_sel = a_q[k*LIMB_W +: LIMB_W];
            end
            if ({{(32 - IDX_W){1'b0}}, j_q} == k) begin
                b_limb_sel = b_q[k*LIMB_W +: LIMB_W];
                p_limb_sel = p_q[k*LIMB_W +: LIMB_W];
            end
        end
    end

    always_comb begin
        t_j_sel   = '0;
        t_l_sel   = '0;
        t_lp1_sel = '0;
        for (int k = 0; k < MAX_LIMBS + 2; k++) begin
            if ({{(32 - IDX_W){1'b0}}, j_q} == k)
                t_j_sel = t_q[k*LIMB_W +: LIMB_W];
            if ({{(32 - IDX_W){1'b0}}, l_idx} == k)
                t_l_sel = t_q[k*LIMB_W +: LIMB_W];
            if ({{(32 - IDX_W){1'b0}}, lp1_idx} == k)
                t_lp1_sel = t_q[k*LIMB_W +: LIMB_W];
        end
    end

    // Single shared LIMB_W x LIMB_W hardware MAC
    logic [LIMB_W-1:0]   mac_op_a, mac_op_b, mac_add_t, mac_add_c;
    logic [2*LIMB_W-1:0] mac_prod;
    logic [2*LIMB_W-1:0] mac_sum;
    logic [LIMB_W-1:0]   mac_lo, mac_hi;

    always_comb begin
        unique case (state_q)
            ST_MUL_AB: begin
                mac_op_a  = a_limb_sel;
                mac_op_b  = b_limb_sel;
                mac_add_t = t_j_sel;
                mac_add_c = carry_q;
            end
            ST_COMP_M: begin
                mac_op_a  = t_q[0 +: LIMB_W];
                mac_op_b  = mu_q;
                mac_add_t = '0;
                mac_add_c = '0;
            end
            ST_MUL_MP: begin
                mac_op_a  = m_q;
                mac_op_b  = p_limb_sel;
                mac_add_t = t_j_sel;
                mac_add_c = carry_q;
            end
            default: begin
                mac_op_a  = '0;
                mac_op_b  = '0;
                mac_add_t = '0;
                mac_add_c = '0;
            end
        endcase
        // Max value: (2^W - 1)^2 + 2*(2^W - 1) = 2^(2W) - 1 -> exact fit in 2*LIMB_W bits.
        mac_prod = mac_op_a * mac_op_b;
        mac_sum  = mac_prod + {{LIMB_W{1'b0}}, mac_add_t} + {{LIMB_W{1'b0}}, mac_add_c};
        mac_lo   = mac_sum[LIMB_W-1:0];
        mac_hi   = mac_sum[2*LIMB_W-1:LIMB_W];
    end

    // Top-limb carry propagation when finishing inner loop (j == L-1)
    logic [2*LIMB_W-1:0] top_sum;
    always_comb begin
        top_sum = {t_lp1_sel, t_l_sel} + {{LIMB_W{1'b0}}, mac_hi};
    end

    // Bitmask for final-iteration K-bit m reduction: (1 << K) - 1, safe for K in [1, LIMB_W]
    logic [LIMB_W-1:0] k_mask;
    always_comb begin
        if (last_bits_q >= SHIFT_W'(LIMB_W)) begin
            k_mask = {LIMB_W{1'b1}};
        end else begin
            k_mask = ({{(LIMB_W-1){1'b0}}, 1'b1} << last_bits_q) - {{(LIMB_W-1){1'b0}}, 1'b1};
        end
    end

    // Final K-bit right shift and conditional subtraction
    logic [T_BITS-1:0] t_shifted;
    logic [MAX_BITS:0] final_val;
    logic [MAX_BITS:0] final_sub_p;

    always_comb begin
        t_shifted   = t_q >> last_bits_q;
        final_val   = t_q[MAX_BITS:0];
        final_sub_p = final_val - {1'b0, p_q};
    end

    logic last_outer, last_inner;
    assign last_outer = (i_q == lm1_idx);
    assign last_inner = (j_q == lm1_idx);

    assign busy_o = (state_q != ST_IDLE);

    // Combinational next-value for t_q updates (avoids dynamic indexed writes on unpacked memory)
    logic [T_BITS-1:0] t_next;
    logic [IDX_W-1:0]  jm1_idx;
    assign jm1_idx = j_q - IDX_W'(1);

    always_comb begin
        t_next = t_q;
        unique case (state_q)
            ST_MUL_AB: begin
                for (int k = 0; k < MAX_LIMBS + 2; k++) begin
                    if ({{(32 - IDX_W){1'b0}}, j_q} == k)
                        t_next[k*LIMB_W +: LIMB_W] = mac_lo;
                    if (last_inner && ({{(32 - IDX_W){1'b0}}, l_idx} == k))
                        t_next[k*LIMB_W +: LIMB_W] = top_sum[LIMB_W-1:0];
                    if (last_inner && ({{(32 - IDX_W){1'b0}}, lp1_idx} == k))
                        t_next[k*LIMB_W +: LIMB_W] = top_sum[2*LIMB_W-1:LIMB_W];
                end
            end
            ST_MUL_MP: begin
                if (!last_outer) begin
                    for (int k = 0; k < MAX_LIMBS + 2; k++) begin
                        if ((j_q != '0) && ({{(32 - IDX_W){1'b0}}, jm1_idx} == k))
                            t_next[k*LIMB_W +: LIMB_W] = mac_lo;
                        if (last_inner && ({{(32 - IDX_W){1'b0}}, lm1_idx} == k))
                            t_next[k*LIMB_W +: LIMB_W] = top_sum[LIMB_W-1:0];
                        if (last_inner && ({{(32 - IDX_W){1'b0}}, l_idx} == k))
                            t_next[k*LIMB_W +: LIMB_W] = top_sum[2*LIMB_W-1:LIMB_W];
                        if (last_inner && ({{(32 - IDX_W){1'b0}}, lp1_idx} == k))
                            t_next[k*LIMB_W +: LIMB_W] = '0;
                    end
                end else begin
                    for (int k = 0; k < MAX_LIMBS + 2; k++) begin
                        if ({{(32 - IDX_W){1'b0}}, j_q} == k)
                            t_next[k*LIMB_W +: LIMB_W] = mac_lo;
                        if (last_inner && ({{(32 - IDX_W){1'b0}}, l_idx} == k))
                            t_next[k*LIMB_W +: LIMB_W] = top_sum[LIMB_W-1:0];
                        if (last_inner && ({{(32 - IDX_W){1'b0}}, lp1_idx} == k))
                            t_next[k*LIMB_W +: LIMB_W] = top_sum[2*LIMB_W-1:LIMB_W];
                    end
                end
            end
            ST_FINAL_SHIFT: begin
                t_next = t_shifted;
            end
            default: t_next = t_q;
        endcase
    end

    always_ff @(posedge clk_i or negedge rst_ni) begin
        if (!rst_ni) begin
            state_q     <= ST_IDLE;
            a_q         <= '0;
            b_q         <= '0;
            p_q         <= '0;
            mu_q        <= '0;
            num_limbs_q <= L_W'(2);
            last_bits_q <= SHIFT_W'(LIMB_W);
            t_q         <= '0;
            carry_q     <= '0;
            m_q         <= '0;
            i_q         <= '0;
            j_q         <= '0;
            done_o      <= 1'b0;
            res_o       <= '0;
        end else begin
            done_o <= 1'b0;

            if (abort_i) begin
                state_q <= ST_IDLE;
            end else begin
                unique case (state_q)
                    ST_IDLE: begin
                        if (start_i) begin
                            a_q         <= a_i;
                            b_q         <= b_i;
                            p_q         <= p_i;
                            mu_q        <= mu_i;
                            num_limbs_q <= eff_num_limbs;
                            last_bits_q <= eff_last_bits;
                            t_q         <= '0;
                            carry_q     <= '0;
                            m_q         <= '0;
                            i_q         <= '0;
                            j_q         <= '0;
                            state_q     <= ST_MUL_AB;
                        end
                    end

                    ST_MUL_AB: begin
                        t_q <= t_next;
                        if (last_inner) begin
                            carry_q <= '0;
                            j_q     <= '0;
                            state_q <= ST_COMP_M;
                        end else begin
                            carry_q <= mac_hi;
                            j_q     <= j_q + IDX_W'(1);
                        end
                    end

                    ST_COMP_M: begin
                        m_q     <= last_outer ? (mac_lo & k_mask) : mac_lo;
                        carry_q <= '0;
                        j_q     <= '0;
                        state_q <= ST_MUL_MP;
                    end

                    ST_MUL_MP: begin
                        t_q <= t_next;
                        if (!last_outer) begin
                            if (last_inner) begin
                                carry_q <= '0;
                                j_q     <= '0;
                                i_q     <= i_q + IDX_W'(1);
                                state_q <= ST_MUL_AB;
                            end else begin
                                carry_q <= mac_hi;
                                j_q     <= j_q + IDX_W'(1);
                            end
                        end else begin
                            if (last_inner) begin
                                carry_q <= '0;
                                j_q     <= '0;
                                state_q <= ST_FINAL_SHIFT;
                            end else begin
                                carry_q <= mac_hi;
                                j_q     <= j_q + IDX_W'(1);
                            end
                        end
                    end

                    ST_FINAL_SHIFT: begin
                        t_q     <= t_next;
                        state_q <= ST_FINAL_SUB;
                    end

                    ST_FINAL_SUB: begin
                        // Guaranteed 0 <= final_val < 2*p_q, so one conditional subtraction is exact.
                        res_o   <= final_sub_p[MAX_BITS] ? final_val[MAX_BITS-1:0] : final_sub_p[MAX_BITS-1:0];
                        done_o  <= 1'b1;
                        state_q <= ST_IDLE;
                    end

                    default: state_q <= ST_IDLE;
                endcase
            end
        end
    end
endmodule
