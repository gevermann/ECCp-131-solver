// Generic programmable prime-field ECC Pollard's rho walk engine.
//
// Implements bit-exact affine Pollard's rho over y^2 = x^3 + a*x + b (mod p)
// in variable-R Montgomery domain, matching native/eccp131_cpu_replay.c bit-for-bit
// on Certicom ECCp-131 (R = 2^140) while supporting arbitrary odd primes up to
// MAX_BITS (e.g. secp256k1 / NIST P-256 at R = 2^256, or 64-bit Tiny Tapeout curves).
//
// Features:
//   - Single shared ecc_mod_addsub, ecc_mont_mul, and zero-multiplier ecc_mod_inv
//   - 1-cycle synchronous walk-table SRAM read interface (easily shared across cores)
//   - Optional even-y_m negation map (halves search space by sqrt(2))
//   - Stateless 2-cycle escape (exact match to production ECCp-131 solver)
//   - Canonical-vertex point-doubling escape with post-escape DP check (exact C11 parity)
//   - 64-bit step counter & max_steps limit (overflow-safe for dp_w up to 63)
//   - Synchronous full-hierarchy abort_i (immediately halts core, u_mul, and u_inv)
module ecc_rho_core #(
    parameter int MAX_BITS   = 256,
    parameter int LIMB_W     = 32,
    parameter int TABLE_BITS = 8
) (
    input  logic                                    clk_i,
    input  logic                                    rst_ni,

    // Control
    input  logic                                    start_i,
    input  logic                                    abort_i,

    // Curve & walk CSRs (stable while busy_o == 1)
    input  logic [MAX_BITS-1:0]                     p_i,
    input  logic [MAX_BITS-1:0]                     a_m_i,
    input  logic [MAX_BITS-1:0]                     r2_i,
    input  logic [LIMB_W-1:0]                       mu_i,
    input  logic [$clog2(MAX_BITS/LIMB_W+1)-1:0]    num_limbs_i,
    input  logic [$clog2(LIMB_W+1)-1:0]             last_bits_i,
    input  logic [5:0]                              dp_w_i,
    input  logic                                    use_neg_map_i,
    input  logic [15:0]                             snap_mask_i,
    input  logic [7:0]                              snap_window_i,
    input  logic [63:0]                             max_steps_i,

    // Starting point in Montgomery domain
    input  logic [MAX_BITS-1:0]                     init_x_i,
    input  logic [MAX_BITS-1:0]                     init_y_i,

    // Synchronous 1-cycle walk-table SRAM read port
    output logic [TABLE_BITS-1:0]                   tbl_addr_o,
    input  logic [MAX_BITS-1:0]                     tbl_rx_i,
    input  logic [MAX_BITS-1:0]                     tbl_ry_i,

    // Status & result outputs
    output logic                                    busy_o,
    output logic                                    done_o,
    output logic [1:0]                              status_o,
    output logic [MAX_BITS-1:0]                     cur_x_o,
    output logic [MAX_BITS-1:0]                     cur_y_o,
    output logic [TABLE_BITS-1:0]                   cur_j_o,
    output logic [63:0]                             steps_o,
    output logic [15:0]                             escapes_o
);
    localparam logic [1:0] STATUS_IDLE      = 2'd0;
    localparam logic [1:0] STATUS_DP        = 2'd1;
    localparam logic [1:0] STATUS_MAX_STEPS = 2'd2;
    localparam logic [1:0] STATUS_DEGEN     = 2'd3;

    localparam logic [1:0] AS_ADD = 2'b00;
    localparam logic [1:0] AS_SUB = 2'b01;
    localparam logic [1:0] AS_NEG = 2'b10;

    localparam int BR_W = 64 + TABLE_BITS;

    typedef enum logic [4:0] {
        ST_IDLE          = 5'd0,
        ST_TBL_READ      = 5'd1,
        ST_ADD_INV_START = 5'd2,
        ST_ADD_INV_WAIT  = 5'd3,
        ST_ADD_LAM_WAIT  = 5'd4,
        ST_ADD_LAM2_WAIT = 5'd5,
        ST_ADD_X3_A      = 5'd6,
        ST_ADD_X3_B      = 5'd7,
        ST_ADD_DX3       = 5'd8,
        ST_ADD_TY_WAIT   = 5'd9,
        ST_ADD_Y3        = 5'd10,
        ST_ADD_COMMIT    = 5'd11,
        // Canonical-vertex doubling escape sequence
        ST_DBL_INV_START = 5'd12,
        ST_DBL_INV_WAIT  = 5'd13,
        ST_DBL_X2_WAIT   = 5'd14,
        ST_DBL_2X2       = 5'd15,
        ST_DBL_3X2       = 5'd16,
        ST_DBL_NUM       = 5'd17,
        ST_DBL_LAM_WAIT  = 5'd18,
        ST_DBL_LAM2_WAIT = 5'd19,
        ST_DBL_X3_A      = 5'd20,
        ST_DBL_X3_B      = 5'd21,
        ST_DBL_DX        = 5'd22,
        ST_DBL_TY_WAIT   = 5'd23,
        ST_DBL_Y3        = 5'd24,
        ST_DBL_COMMIT    = 5'd25
    } state_e;

    state_e state_q;

    // Walk state registers
    logic [MAX_BITS-1:0]   x_q, y_q;
    logic [TABLE_BITS-1:0] j_q;
    logic [MAX_BITS-1:0]   rx_q, ry_q;
    logic [MAX_BITS-1:0]   lam_q, tmp_q, inv_q;
    logic [63:0]           step_q;
    logic [63:0]           snap_q;
    logic [15:0]           escapes_q;

    // Canonical cycle-escape registers
    logic                  esc_mode_q;
    logic [7:0]            esc_rem_q;
    logic [MAX_BITS-1:0]   best_x_q, best_y_q;

    // Shared combinational modular add/sub/neg/cmp
    logic [MAX_BITS-1:0] as_a, as_b, as_res;
    logic [1:0]          as_op;
    logic                as_eq;
    /* verilator lint_off UNUSEDSIGNAL */
    logic                as_lt;
    /* verilator lint_on UNUSEDSIGNAL */

    ecc_mod_addsub #(
        .MAX_BITS(MAX_BITS)
    ) u_addsub (
        .a_i  (as_a),
        .b_i  (as_b),
        .p_i  (p_i),
        .op_i (as_op),
        .res_o(as_res),
        .eq_o (as_eq),
        .lt_o (as_lt)
    );

    // Shared variable-shift CIOS Montgomery multiplier
    logic                mul_start, mul_busy, mul_done;
    logic [MAX_BITS-1:0] mul_a, mul_b, mul_res;

    ecc_mont_mul #(
        .MAX_BITS(MAX_BITS),
        .LIMB_W  (LIMB_W)
    ) u_mul (
        .clk_i      (clk_i),
        .rst_ni     (rst_ni),
        .start_i    (mul_start),
        .abort_i    (abort_i),
        .a_i        (mul_a),
        .b_i        (mul_b),
        .p_i        (p_i),
        .mu_i       (mu_i),
        .num_limbs_i(num_limbs_i),
        .last_bits_i(last_bits_i),
        .busy_o     (mul_busy),
        .done_o     (mul_done),
        .res_o      (mul_res)
    );

    // Shared zero-multiplier Kaliski binary modular inverter
    logic                inv_start, inv_busy, inv_done, inv_zero_err;
    logic [MAX_BITS-1:0] inv_a, inv_res;

    ecc_mod_inv #(
        .MAX_BITS(MAX_BITS)
    ) u_inv (
        .clk_i     (clk_i),
        .rst_ni    (rst_ni),
        .start_i   (inv_start),
        .abort_i   (abort_i),
        .a_i       (inv_a),
        .p_i       (p_i),
        .r2_i      (r2_i),
        .busy_o    (inv_busy),
        .done_o    (inv_done),
        .zero_err_o(inv_zero_err),
        .res_o     (inv_res)
    );

    // Width-safe low-bit extraction helpers (works for any MAX_BITS >= 64, incl. 64b Tiny Tapeout!)
    logic [BR_W-1:0] init_x_br, rx_x_br;
    logic [63:0]     next_x_lo64, rx_x_lo64;

    generate
        if (MAX_BITS >= BR_W) begin : gen_br_wide
            assign init_x_br = init_x_i[BR_W-1:0];
            assign rx_x_br   = rx_q[BR_W-1:0];
        end else begin : gen_br_narrow
            assign init_x_br = {{(BR_W - MAX_BITS){1'b0}}, init_x_i};
            assign rx_x_br   = {{(BR_W - MAX_BITS){1'b0}}, rx_q};
        end
    endgenerate

    function automatic logic [TABLE_BITS-1:0] calc_branch_j(
        input logic [BR_W-1:0] x_lo,
        input logic [5:0]      dp_w
    );
        /* verilator lint_off UNUSEDSIGNAL */
        logic [BR_W-1:0] shifted;
        /* verilator lint_on UNUSEDSIGNAL */
        shifted = x_lo >> dp_w;
        calc_branch_j = shifted[TABLE_BITS-1:0];
    endfunction

    function automatic logic [63:0] calc_snap_tag(
        input logic [63-TABLE_BITS:0] x_lo,
        input logic [TABLE_BITS-1:0]  j_val
    );
        calc_snap_tag = {x_lo, j_val};
    endfunction

    // Combinational datapath muxes
    logic [5:0]            dp_w_eff;
    logic [63:0]           dp_mask;
    logic                  commit_negated;
    logic [MAX_BITS-1:0]   commit_y3_canon;
    logic [TABLE_BITS-1:0] commit_j_new;
    logic                  commit_two_cycle;
    logic                  commit_x3_lt_x;
    logic                  commit_x3_lt_best;
    logic                  commit_x_lt_best;
    logic                  commit_next_lt_best;
    logic [MAX_BITS-1:0]   commit_next_x, commit_next_y;
    logic [TABLE_BITS-1:0] commit_next_j;
    logic [63:0]           commit_step_next;
    logic [15:0]           commit_m;
    logic [63:0]           commit_stag;
    logic                  commit_is_dp;
    logic [MAX_BITS-1:0]   dbl_final_y;
    logic [TABLE_BITS-1:0] dbl_final_j;
    logic                  dbl_is_dp;
    logic [TABLE_BITS-1:0] init_j_val;

    always_comb begin
        // Enforce w >= 1 (matching native/eccp131_cpu_replay.c w in [1..63])
        dp_w_eff    = (dp_w_i == 6'd0) ? 6'd1 : dp_w_i;
        dp_mask     = (64'd1 << dp_w_eff) - 64'd1;
        init_j_val  = calc_branch_j(init_x_br, dp_w_eff);
        rx_x_lo64   = rx_q[63:0];

        // Default datapath inputs
        as_a      = '0;
        as_b      = '0;
        as_op     = AS_ADD;
        mul_start = 1'b0;
        mul_a     = '0;
        mul_b     = '0;
        inv_start = 1'b0;
        inv_a     = '0;

        unique case (state_q)
            ST_ADD_INV_START: begin
                as_a      = tbl_rx_i;
                as_b      = x_q;
                as_op     = AS_SUB;
                inv_a     = as_res;
                inv_start = !as_eq && !abort_i;
            end
            ST_ADD_INV_WAIT: begin
                as_a      = ry_q;
                as_b      = y_q;
                as_op     = AS_SUB;
                mul_a     = as_res;
                mul_b     = inv_res;
                mul_start = inv_done && !inv_zero_err && !abort_i;
            end
            ST_ADD_LAM_WAIT: begin
                mul_a     = mul_res;
                mul_b     = mul_res;
                mul_start = mul_done && !abort_i;
            end
            ST_ADD_X3_A: begin
                as_a  = tmp_q;
                as_b  = x_q;
                as_op = AS_SUB;
            end
            ST_ADD_X3_B: begin
                as_a  = tmp_q;
                as_b  = rx_q;
                as_op = AS_SUB;
            end
            ST_ADD_DX3: begin
                as_a      = x_q;
                as_b      = rx_q;
                as_op     = AS_SUB;
                mul_a     = lam_q;
                mul_b     = as_res;
                mul_start = !abort_i;
            end
            ST_ADD_Y3: begin
                as_a  = tmp_q;
                as_b  = y_q;
                as_op = AS_SUB;
            end
            ST_ADD_COMMIT: begin
                as_a  = ry_q;
                as_b  = '0;
                as_op = AS_NEG;
            end

            // Doubling escape datapath
            ST_DBL_INV_START: begin
                as_a      = best_y_q;
                as_b      = best_y_q;
                as_op     = AS_ADD;
                inv_a     = as_res;
                inv_start = (as_res != '0) && !abort_i;
            end
            ST_DBL_INV_WAIT: begin
                mul_a     = best_x_q;
                mul_b     = best_x_q;
                mul_start = inv_done && !inv_zero_err && !abort_i;
            end
            ST_DBL_2X2: begin
                as_a  = tmp_q;
                as_b  = tmp_q;
                as_op = AS_ADD;
            end
            ST_DBL_3X2: begin
                as_a  = lam_q;
                as_b  = tmp_q;
                as_op = AS_ADD;
            end
            ST_DBL_NUM: begin
                as_a      = tmp_q;
                as_b      = a_m_i;
                as_op     = AS_ADD;
                mul_a     = as_res;
                mul_b     = inv_q;
                mul_start = !abort_i;
            end
            ST_DBL_LAM_WAIT: begin
                mul_a     = mul_res;
                mul_b     = mul_res;
                mul_start = mul_done && !abort_i;
            end
            ST_DBL_X3_A: begin
                as_a  = tmp_q;
                as_b  = best_x_q;
                as_op = AS_SUB;
            end
            ST_DBL_X3_B: begin
                as_a  = tmp_q;
                as_b  = best_x_q;
                as_op = AS_SUB;
            end
            ST_DBL_DX: begin
                as_a      = best_x_q;
                as_b      = rx_q;
                as_op     = AS_SUB;
                mul_a     = lam_q;
                mul_b     = as_res;
                mul_start = !abort_i;
            end
            ST_DBL_Y3: begin
                as_a  = tmp_q;
                as_b  = best_y_q;
                as_op = AS_SUB;
            end
            ST_DBL_COMMIT: begin
                as_a  = ry_q;
                as_b  = '0;
                as_op = AS_NEG;
            end
            default: begin
                as_a  = '0;
                as_b  = '0;
                as_op = AS_ADD;
            end
        endcase

        // Commit-stage combinational evaluation (parallel comparisons, zero serial comparator chain)
        commit_negated    = use_neg_map_i && ry_q[0];
        commit_y3_canon   = commit_negated ? as_res : ry_q;
        commit_j_new      = calc_branch_j(rx_x_br, dp_w_eff);
        commit_two_cycle  = commit_negated && (commit_j_new == j_q);
        commit_x3_lt_x    = (rx_q < x_q);
        commit_x3_lt_best = (rx_q < best_x_q);
        commit_x_lt_best  = (x_q < best_x_q);

        if (commit_two_cycle) begin
            commit_next_x       = commit_x3_lt_x ? rx_q : x_q;
            commit_next_y       = commit_x3_lt_x ? commit_y3_canon : y_q;
            commit_next_j       = j_q + {{(TABLE_BITS-1){1'b0}}, 1'b1};
            commit_next_lt_best = commit_x3_lt_x ? commit_x3_lt_best : commit_x_lt_best;
        end else begin
            commit_next_x       = rx_q;
            commit_next_y       = commit_y3_canon;
            commit_next_j       = commit_j_new;
            commit_next_lt_best = commit_x3_lt_best;
        end

        next_x_lo64      = commit_next_x[63:0];
        commit_step_next = step_q + 64'd1;
        commit_m         = commit_step_next[15:0] & snap_mask_i;
        commit_stag      = calc_snap_tag(next_x_lo64[63-TABLE_BITS:0], commit_next_j);
        commit_is_dp     = ((next_x_lo64 & dp_mask) == 64'd0);

        // Doubling-commit combinational evaluation (including post-escape DP check!)
        dbl_final_y = (use_neg_map_i && ry_q[0]) ? as_res : ry_q;
        dbl_final_j = calc_branch_j(rx_x_br, dp_w_eff);
        dbl_is_dp   = ((rx_x_lo64 & dp_mask) == 64'd0);
    end

    assign tbl_addr_o = j_q;
    assign busy_o     = (state_q != ST_IDLE) || mul_busy || inv_busy;
    assign cur_x_o    = x_q;
    assign cur_y_o    = y_q;
    assign cur_j_o    = j_q;
    assign steps_o    = step_q;
    assign escapes_o  = escapes_q;

    always_ff @(posedge clk_i or negedge rst_ni) begin
        if (!rst_ni) begin
            state_q    <= ST_IDLE;
            x_q        <= '0;
            y_q        <= '0;
            j_q        <= '0;
            rx_q       <= '0;
            ry_q       <= '0;
            lam_q      <= '0;
            tmp_q      <= '0;
            inv_q      <= '0;
            step_q     <= 64'd0;
            snap_q     <= 64'd0;
            escapes_q  <= 16'd0;
            esc_mode_q <= 1'b0;
            esc_rem_q  <= 8'd0;
            best_x_q   <= '0;
            best_y_q   <= '0;
            done_o     <= 1'b0;
            status_o   <= STATUS_IDLE;
        end else begin
            done_o <= 1'b0;

            if (abort_i) begin
                if (state_q != ST_IDLE) begin
                    status_o <= STATUS_IDLE;
                    done_o   <= 1'b1;
                end
                state_q    <= ST_IDLE;
                esc_mode_q <= 1'b0;
            end else begin
                unique case (state_q)
                    ST_IDLE: begin
                        if (start_i && !mul_busy && !inv_busy) begin
                            x_q        <= init_x_i;
                            y_q        <= init_y_i;
                            j_q        <= init_j_val;
                            snap_q     <= calc_snap_tag(init_x_i[63-TABLE_BITS:0], init_j_val);
                            step_q     <= 64'd0;
                            escapes_q  <= 16'd0;
                            esc_mode_q <= 1'b0;
                            esc_rem_q  <= 8'd0;
                            status_o   <= STATUS_IDLE;
                            state_q    <= ST_TBL_READ;
                        end
                    end

                    ST_TBL_READ: begin
                        // Present tbl_addr_o = j_q for 1 cycle; synchronous SRAM outputs
                        // tbl_rx_i / tbl_ry_i on the next cycle.
                        state_q <= ST_ADD_INV_START;
                    end

                    ST_ADD_INV_START: begin
                        rx_q <= tbl_rx_i;
                        ry_q <= tbl_ry_i;
                        if (as_eq) begin
                            // Degenerate point addition (rx_m == x_m)
                            status_o   <= STATUS_DEGEN;
                            done_o     <= 1'b1;
                            esc_mode_q <= 1'b0;
                            state_q    <= ST_IDLE;
                        end else begin
                            state_q <= ST_ADD_INV_WAIT;
                        end
                    end

                    ST_ADD_INV_WAIT: begin
                        if (inv_done) begin
                            if (inv_zero_err) begin
                                status_o   <= STATUS_DEGEN;
                                done_o     <= 1'b1;
                                esc_mode_q <= 1'b0;
                                state_q    <= ST_IDLE;
                            end else begin
                                state_q <= ST_ADD_LAM_WAIT;
                            end
                        end
                    end

                    ST_ADD_LAM_WAIT: begin
                        if (mul_done) begin
                            lam_q   <= mul_res;
                            state_q <= ST_ADD_LAM2_WAIT;
                        end
                    end

                    ST_ADD_LAM2_WAIT: begin
                        if (mul_done) begin
                            tmp_q   <= mul_res;
                            state_q <= ST_ADD_X3_A;
                        end
                    end

                    ST_ADD_X3_A: begin
                        tmp_q   <= as_res;
                        state_q <= ST_ADD_X3_B;
                    end

                    ST_ADD_X3_B: begin
                        rx_q    <= as_res; // rx_q now holds x3_m
                        state_q <= ST_ADD_DX3;
                    end

                    ST_ADD_DX3: begin
                        state_q <= ST_ADD_TY_WAIT;
                    end

                    ST_ADD_TY_WAIT: begin
                        if (mul_done) begin
                            tmp_q   <= mul_res; // t_y
                            state_q <= ST_ADD_Y3;
                        end
                    end

                    ST_ADD_Y3: begin
                        ry_q    <= as_res; // ry_q now holds raw y3_m
                        state_q <= ST_ADD_COMMIT;
                    end

                    ST_ADD_COMMIT: begin
                        x_q <= commit_next_x;
                        y_q <= commit_next_y;
                        j_q <= commit_next_j;

                        if (esc_mode_q) begin
                            // Scanning all cycle_len vertices to select canonical min-x vertex
                            if (commit_next_lt_best) begin
                                best_x_q <= commit_next_x;
                                best_y_q <= commit_next_y;
                            end
                            if (esc_rem_q <= 8'd1) begin
                                state_q <= ST_DBL_INV_START;
                            end else begin
                                esc_rem_q <= esc_rem_q - 8'd1;
                                state_q   <= ST_TBL_READ;
                            end
                        end else begin
                            step_q <= commit_step_next;
                            if (commit_is_dp) begin
                                status_o <= STATUS_DP;
                                done_o   <= 1'b1;
                                state_q  <= ST_IDLE;
                            end else if (commit_m == 16'd0) begin
                                snap_q <= commit_stag;
                                if ((max_steps_i != 64'd0) && (commit_step_next >= max_steps_i)) begin
                                    status_o <= STATUS_MAX_STEPS;
                                    done_o   <= 1'b1;
                                    state_q  <= ST_IDLE;
                                end else begin
                                    state_q <= ST_TBL_READ;
                                end
                            end else if ((commit_m <= {8'd0, snap_window_i}) && (commit_stag == snap_q)) begin
                                // Detected cycle of length commit_m -> start canonical-vertex escape
                                best_x_q   <= commit_next_x;
                                best_y_q   <= commit_next_y;
                                esc_rem_q  <= commit_m[7:0];
                                esc_mode_q <= 1'b1;
                                state_q    <= ST_TBL_READ;
                            end else if ((max_steps_i != 64'd0) && (commit_step_next >= max_steps_i)) begin
                                status_o <= STATUS_MAX_STEPS;
                                done_o   <= 1'b1;
                                state_q  <= ST_IDLE;
                            end else begin
                                state_q <= ST_TBL_READ;
                            end
                        end
                    end

                    // Canonical-vertex doubling escape states
                    ST_DBL_INV_START: begin
                        if (as_res == '0) begin
                            status_o   <= STATUS_DEGEN;
                            done_o     <= 1'b1;
                            esc_mode_q <= 1'b0;
                            state_q    <= ST_IDLE;
                        end else begin
                            state_q <= ST_DBL_INV_WAIT;
                        end
                    end

                    ST_DBL_INV_WAIT: begin
                        if (inv_done) begin
                            if (inv_zero_err) begin
                                status_o   <= STATUS_DEGEN;
                                done_o     <= 1'b1;
                                esc_mode_q <= 1'b0;
                                state_q    <= ST_IDLE;
                            end else begin
                                inv_q   <= inv_res;
                                state_q <= ST_DBL_X2_WAIT;
                            end
                        end
                    end

                    ST_DBL_X2_WAIT: begin
                        if (mul_done) begin
                            tmp_q   <= mul_res; // x2_m
                            state_q <= ST_DBL_2X2;
                        end
                    end

                    ST_DBL_2X2: begin
                        lam_q   <= as_res; // 2 * x2_m
                        state_q <= ST_DBL_3X2;
                    end

                    ST_DBL_3X2: begin
                        tmp_q   <= as_res; // 3 * x2_m
                        state_q <= ST_DBL_NUM;
                    end

                    ST_DBL_NUM: begin
                        state_q <= ST_DBL_LAM_WAIT;
                    end

                    ST_DBL_LAM_WAIT: begin
                        if (mul_done) begin
                            lam_q   <= mul_res;
                            state_q <= ST_DBL_LAM2_WAIT;
                        end
                    end

                    ST_DBL_LAM2_WAIT: begin
                        if (mul_done) begin
                            tmp_q   <= mul_res; // lam2_m
                            state_q <= ST_DBL_X3_A;
                        end
                    end

                    ST_DBL_X3_A: begin
                        tmp_q   <= as_res; // lam2 - best_x
                        state_q <= ST_DBL_X3_B;
                    end

                    ST_DBL_X3_B: begin
                        rx_q    <= as_res; // esc_x
                        state_q <= ST_DBL_DX;
                    end

                    ST_DBL_DX: begin
                        state_q <= ST_DBL_TY_WAIT;
                    end

                    ST_DBL_TY_WAIT: begin
                        if (mul_done) begin
                            tmp_q   <= mul_res; // t_y
                            state_q <= ST_DBL_Y3;
                        end
                    end

                    ST_DBL_Y3: begin
                        ry_q    <= as_res; // raw esc_y
                        state_q <= ST_DBL_COMMIT;
                    end

                    ST_DBL_COMMIT: begin
                        x_q        <= rx_q;
                        y_q        <= dbl_final_y;
                        j_q        <= dbl_final_j;
                        snap_q     <= calc_snap_tag(rx_x_lo64[63-TABLE_BITS:0], dbl_final_j);
                        escapes_q  <= escapes_q + 16'd1;
                        esc_mode_q <= 1'b0;
                        // Exact C11/CUDA parity: post-escape DP takes priority over max_steps!
                        if (dbl_is_dp) begin
                            status_o <= STATUS_DP;
                            done_o   <= 1'b1;
                            state_q  <= ST_IDLE;
                        end else if ((max_steps_i != 64'd0) && (step_q >= max_steps_i)) begin
                            status_o <= STATUS_MAX_STEPS;
                            done_o   <= 1'b1;
                            state_q  <= ST_IDLE;
                        end else begin
                            state_q <= ST_TBL_READ;
                        end
                    end

                    default: state_q <= ST_IDLE;
                endcase
            end
        end
    end
endmodule
