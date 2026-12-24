// Formal verification harness for hw/rtl/ecc_mont_mul.sv (scaled 6-bit / 2-bit-limb model).
// Exhaustively proves variable-shift CIOS Montgomery multiplication across ALL
// valid odd moduli p < 64, operands a, b < p, active limb counts L in {2, 3},
// and variable final reduction shifts K in {1, 2}:
//   1. Clean reset outputs (busy_o == 0, done_o == 0, res_o == 0)
//   2. Exact busy_o lifecycle (high for exact compute window, low before & on done_o)
//   3. Spurious start_i while busy is ignored without corrupting result
//   4. Exact canonical output: 0 <= res_o < p
//   5. Exact algebraic semantics: (res_o * 2^((L-1)*W + K)) == (a * b) (mod p)
//   6. Exact deterministic latency: L * (2*L + 1) + 3 cycles after start_i edge
//   7. Non-vacuity cover checks across L=2/3 and K=1/2
module ecc_mont_mul_formal (
    input  logic       clk_i,
    input  logic [5:0] a_i,
    input  logic [5:0] b_i,
    input  logic [5:0] p_i,
    input  logic [1:0] mu_i,
    input  logic [1:0] num_limbs_i,
    input  logic [1:0] last_bits_i,
    input  logic       spurious_start_i,
    input  logic       abort_en_i,
    input  logic [4:0] abort_cyc_i
);
    localparam int MAX_BITS = 6;
    localparam int LIMB_W   = 2;

    logic rst_ni;
    logic start_i, abort_i;
    logic busy_o, done_o;
    logic [MAX_BITS-1:0] res_o;

    logic [5:0] cyc_q = 6'd0;
    logic       aborted_q = 1'b0;
    logic       prev_abort_q = 1'b0;
    logic [5:0] a_hold, b_hold, p_hold;
    logic [1:0] mu_hold;
    logic [1:0] l_hold;
    logic [1:0] k_hold;
    logic       abort_en_hold;
    logic [4:0] abort_cyc_hold;

    assign rst_ni  = (cyc_q != 6'd0);
    assign abort_i = abort_en_hold && (cyc_q == {1'b0, abort_cyc_hold}) && (cyc_q >= 6'd2);
    // Drive start_i on cyc_q==1, and allow arbitrary spurious_start_i while busy!
    assign start_i = (cyc_q == 6'd1) || (busy_o && spurious_start_i);

    always_ff @(posedge clk_i) begin
        if (cyc_q < 6'd40)
            cyc_q <= cyc_q + 6'd1;
        prev_abort_q <= abort_i;
        if (abort_i)
            aborted_q <= 1'b1;
    end

    always_ff @(posedge clk_i) begin
        if (cyc_q == 6'd0) begin
            a_hold         <= a_i;
            b_hold         <= b_i;
            p_hold         <= p_i;
            mu_hold        <= mu_i;
            l_hold         <= num_limbs_i;
            k_hold         <= last_bits_i;
            abort_en_hold  <= abort_en_i;
            abort_cyc_hold <= abort_cyc_i;
        end
    end

    ecc_mont_mul #(
        .MAX_BITS(MAX_BITS),
        .LIMB_W  (LIMB_W)
    ) dut (
        .clk_i      (clk_i),
        .rst_ni     (rst_ni),
        .start_i    (start_i),
        .abort_i    (abort_i),
        .a_i        (a_hold),
        .b_i        (b_hold),
        .p_i        (p_hold),
        .mu_i       (mu_hold),
        .num_limbs_i(l_hold),
        .last_bits_i(k_hold),
        .busy_o     (busy_o),
        .done_o     (done_o),
        .res_o      (res_o)
    );

    logic [3:0]  r_bits;
    logic [11:0] res_shifted, ab_prod, abs_diff;
    logic [5:0]  exp_done_cyc;

    always_comb begin
        r_bits       = ({2'd0, l_hold} - 4'd1) * 4'd2 + {2'd0, k_hold};
        res_shifted  = {6'd0, res_o} << r_bits;
        ab_prod      = {6'd0, a_hold} * {6'd0, b_hold};
        abs_diff     = (res_shifted >= ab_prod) ? (res_shifted - ab_prod) : (ab_prod - res_shifted);
        exp_done_cyc = 6'd1 + ({4'd0, l_hold} * ({3'd0, l_hold, 1'b0} + 6'd1)) + 6'd3;
    end

    always @(posedge clk_i) begin
        if (cyc_q == 6'd0) begin
            assume (num_limbs_i >= 2'd2 && num_limbs_i <= 2'd3);
            assume (last_bits_i >= 2'd1 && last_bits_i <= 2'd2);
            assume (p_i >= 6'd3);
            assume (p_i[0] == 1'b1);
            assume ({1'b0, p_i} < (7'd1 << (({2'd0, num_limbs_i} - 4'd1) * 4'd2 + {2'd0, last_bits_i})));
            assume (a_i < p_i);
            assume (b_i < p_i);
            // mu_i = -p_i^(-1) mod 2^2  <==>  (p_i * mu_i) mod 4 == 3
            assume ((p_i[1:0] * mu_i) == 2'h3);
        end

        // Check clean post-reset state before start_i edge takes effect
        if (cyc_q == 6'd1) begin
            assert (busy_o == 1'b0);
            assert (done_o == 1'b0);
            assert (res_o == 6'd0);
        end

        if (prev_abort_q) begin
            assert (busy_o == 1'b0);
            assert (done_o == 1'b0);
        end

        if (cyc_q > 6'd1 && !aborted_q) begin
            if (cyc_q < exp_done_cyc) begin
                assert (busy_o == 1'b1);
                assert (done_o == 1'b0);
            end else if (cyc_q == exp_done_cyc) begin
                assert (busy_o == 1'b0);
                assert (done_o == 1'b1);
                assert (res_o < p_hold);
                assert ((abs_diff % {6'd0, p_hold}) == 12'd0);
            end else begin
                assert (busy_o == 1'b0);
                assert (done_o == 1'b0);
            end
        end

        // Non-vacuity cover checks
        cover (done_o && !aborted_q && l_hold == 2'd2 && k_hold == 2'd1);
        cover (done_o && !aborted_q && l_hold == 2'd3 && k_hold == 2'd1);
        cover (done_o && !aborted_q && l_hold == 2'd3 && k_hold == 2'd2);
        cover (prev_abort_q && !busy_o && !done_o);
    end
endmodule
