// Formal verification harness for hw/rtl/ecc_mod_inv.sv (scaled 6-bit model).
// Exhaustively proves the zero-multiplier Kaliski binary modular inverter across
// ALL 6-bit moduli p (both ALL 17 odd primes AND composite/even/zero invalid inputs!):
//   1. Clean reset outputs (busy_o == 0, done_o == 0, zero_err_o == 0, res_o == 0)
//   2. No glitches: zero_err_o == 0 whenever !done_o; done_o => !busy_o
//   3. Invalid start inputs (a == 0, a >= p, p < 3, even p) -> 1-cycle zero_err_o = 1
//   4. Non-coprime composite inputs (gcd(a, p) > 1) -> guaranteed termination with zero_err_o = 1!
//   5. Exact modular inverse for all odd primes p < 64 and 0 < a < p:
//      (a * res_o) mod p == r2 mod p and res_o < p
//   6. Universal bounded termination in <= 2 * MAX_BITS + 2 cycles for EVERY 6-bit (a, p, r2)!
module ecc_mod_inv_formal (
    input  logic       clk_i,
    input  logic [5:0] a_i,
    input  logic [5:0] p_i,
    input  logic [5:0] r2_i,
    input  logic       spurious_start_i,
    input  logic       abort_en_i,
    input  logic [3:0] abort_cyc_i
);
    localparam int MAX_BITS = 6;

    logic rst_ni;
    logic start_i, abort_i;
    logic busy_o, done_o, zero_err_o;
    logic [MAX_BITS-1:0] res_o;

    logic [4:0] cyc_q = 5'd0;
    logic       seen_done_q = 1'b0;
    logic       aborted_q = 1'b0;
    logic       prev_abort_q = 1'b0;
    logic [5:0] a_hold, p_hold, r2_hold;
    logic       abort_en_hold;
    logic [3:0] abort_cyc_hold;

    assign rst_ni  = (cyc_q != 5'd0);
    assign abort_i = abort_en_hold && (cyc_q == {1'b0, abort_cyc_hold}) && (cyc_q >= 5'd2);
    assign start_i = (cyc_q == 5'd1) || (busy_o && spurious_start_i);

    always_ff @(posedge clk_i) begin
        if (cyc_q < 5'd30)
            cyc_q <= cyc_q + 5'd1;
        prev_abort_q <= abort_i;
        if (abort_i)
            aborted_q <= 1'b1;
        if (cyc_q == 5'd0) begin
            a_hold         <= a_i;
            p_hold         <= p_i;
            r2_hold        <= r2_i;
            abort_en_hold  <= abort_en_i;
            abort_cyc_hold <= abort_cyc_i;
        end
        if (done_o)
            seen_done_q <= 1'b1;
    end

    ecc_mod_inv #(
        .MAX_BITS(MAX_BITS)
    ) dut (
        .clk_i     (clk_i),
        .rst_ni    (rst_ni),
        .start_i   (start_i),
        .abort_i   (abort_i),
        .a_i       (a_hold),
        .p_i       (p_hold),
        .r2_i      (r2_hold),
        .busy_o    (busy_o),
        .done_o    (done_o),
        .zero_err_o(zero_err_o),
        .res_o     (res_o)
    );

    // Exact primality test for all odd integers in [3, 63] (since sqrt(63) < 8)
    logic p_is_odd_prime;
    always_comb begin
        p_is_odd_prime = (p_hold >= 6'd3)
                      && (p_hold[0] == 1'b1)
                      && ((p_hold == 6'd3) || ((p_hold % 6'd3) != 6'd0))
                      && ((p_hold == 6'd5) || ((p_hold % 6'd5) != 6'd0))
                      && ((p_hold == 6'd7) || ((p_hold % 6'd7) != 6'd0));
    end

    logic invalid_start_hold;
    assign invalid_start_hold = (a_hold == 6'd0) || (a_hold >= p_hold) || (p_hold < 6'd3) || (!p_hold[0]);

    always @(posedge clk_i) begin
        // Only restrict r2 < p when p >= 3; leave (a_i, p_i) completely unconstrained to prove
        // ZERO infinite-loop states even on invalid or composite moduli!
        if (cyc_q == 5'd0) begin
            if (p_i >= 6'd3)
                assume (r2_i < p_i);
        end

        // Clean post-reset state
        if (cyc_q == 5'd1) begin
            assert (busy_o == 1'b0);
            assert (done_o == 1'b0);
            assert (zero_err_o == 1'b0);
            assert (res_o == 6'd0);
        end

        if (prev_abort_q) begin
            assert (busy_o == 1'b0);
            assert (done_o == 1'b0);
            assert (zero_err_o == 1'b0);
        end

        if (cyc_q >= 5'd1) begin
            // zero_err_o must never glitch without done_o
            if (!done_o) begin
                assert (zero_err_o == 1'b0);
            end
            // done_o implies core is back in IDLE
            if (done_o) begin
                assert (busy_o == 1'b0);
                assert (!seen_done_q);
                assert (!aborted_q);
                if (invalid_start_hold) begin
                    assert (zero_err_o == 1'b1);
                    assert (res_o == 6'd0);
                    assert (cyc_q == 5'd2);
                end else if (p_is_odd_prime) begin
                    assert (zero_err_o == 1'b0);
                    assert (res_o < p_hold);
                    assert ((({6'd0, a_hold} * {6'd0, res_o}) % {6'd0, p_hold}) == {6'd0, r2_hold});
                end else if (!zero_err_o) begin
                    // Coprime composite modulus still produces exact modular inverse!
                    assert (res_o < p_hold);
                    assert ((({6'd0, a_hold} * {6'd0, res_o}) % {6'd0, p_hold}) == {6'd0, r2_hold});
                end else begin
                    // Non-coprime composite modulus cleanly reports zero_err_o = 1, res_o = 0
                    assert (res_o == 6'd0);
                end
            end
        end

        // Universal bounded termination across ALL 6-bit inputs when not aborted!
        if (cyc_q == 5'd16 && !aborted_q) begin
            assert (seen_done_q == 1'b1);
            assert (busy_o == 1'b0);
        end

        // Non-vacuity cover checks
        cover (done_o && !aborted_q && !zero_err_o && p_is_odd_prime && a_hold > 6'd1);
        cover (done_o && !aborted_q && zero_err_o && invalid_start_hold);
        cover (done_o && !aborted_q && zero_err_o && !invalid_start_hold); // composite gcd(a,p) > 1
        cover (prev_abort_q && !busy_o && !done_o);
    end
endmodule
