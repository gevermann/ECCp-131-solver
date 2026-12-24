// Generic hardware Kaliski binary modular inverter (zero multipliers).
//
// Computes: res_o = a_i^(-1) * r2_i mod p_i  (exact Montgomery inverse when r2_i = R^2 mod p_i).
// Invariant: a_i * x1 == u * r2_i (mod p_i),  a_i * x2 == v * r2_i (mod p_i).
//
// Pure shift-and-add datapath: 1 reduction step per clock cycle, guaranteed
// termination in <= 2 * bit_length(p_i) + 2 cycles from start_i edge to done_o
// (~185 avg for ECCp-131; ~360 avg for 256-bit curves). Zero multipliers!
//
// Defensive hardware termination guarantees (zero infinite-loop states):
//   - Invalid start inputs (a_i == 0, a_i >= p_i, p_i < 3, or even p_i) immediately
//     complete in 1 cycle with zero_err_o = 1, done_o = 1, res_o = 0.
//   - Non-coprime inputs (gcd(a_i, p_i) > 1 on composite p_i) detect u_q == v_q != 1
//     and immediately terminate with zero_err_o = 1, done_o = 1, res_o = 0.
//   - Synchronous abort_i immediately returns to ST_IDLE with busy_o = 0, done_o = 0.
module ecc_mod_inv #(
    parameter int MAX_BITS = 256
) (
    input  logic                clk_i,
    input  logic                rst_ni,
    input  logic                start_i,
    input  logic                abort_i,
    input  logic [MAX_BITS-1:0] a_i,
    input  logic [MAX_BITS-1:0] p_i,
    input  logic [MAX_BITS-1:0] r2_i,      // R^2 mod p_i for Montgomery inverse (or 1 for normal inverse)
    output logic                busy_o,
    output logic                done_o,
    output logic                zero_err_o,
    output logic [MAX_BITS-1:0] res_o
);
    typedef enum logic [0:0] {
        ST_IDLE = 1'b0,
        ST_RUN  = 1'b1
    } state_e;

    state_e state_q;

    logic [MAX_BITS-1:0] p_q;
    logic [MAX_BITS-1:0] u_q, v_q;
    logic [MAX_BITS-1:0] x1_q, x2_q;

    logic u_is_one, v_is_one, u_eq_v, u_ge_v;
    logic [MAX_BITS-1:0] u_sub_shr, v_sub_shr;
    logic invalid_start;

    // Shared modular subtractor for (x1 - x2) or (x2 - x1) mod p_q
    logic [MAX_BITS-1:0] x_sub_lhs, x_sub_rhs;
    logic [MAX_BITS:0]   x_diff;
    logic [MAX_BITS-1:0] x_diff_mod;

    // Shared modular halver: val/2 if even else (val + p_q)/2.
    // Since p_q is odd and the odd branch is only selected when halve_in[0]==1,
    // (halve_in + p_q)/2 == halve_in[MAX_BITS-1:1] + p_q[MAX_BITS-1:1] + 1,
    // which fits exactly in MAX_BITS without overflow or unused bits.
    logic [MAX_BITS-1:0] halve_in;
    logic [MAX_BITS-1:0] halve_odd_sum;
    logic [MAX_BITS-1:0] halve_out;

    always_comb begin
        invalid_start = (a_i == '0)
                     || (a_i >= p_i)
                     || (p_i < {{(MAX_BITS-2){1'b0}}, 2'd3})
                     || (!p_i[0]);

        u_is_one  = (u_q == {{(MAX_BITS-1){1'b0}}, 1'b1});
        v_is_one  = (v_q == {{(MAX_BITS-1){1'b0}}, 1'b1});
        u_eq_v    = (u_q == v_q);
        u_ge_v    = (u_q >= v_q);
        u_sub_shr = (u_q - v_q) >> 1;
        v_sub_shr = (v_q - u_q) >> 1;

        x_sub_lhs  = u_ge_v ? x1_q : x2_q;
        x_sub_rhs  = u_ge_v ? x2_q : x1_q;
        x_diff     = {1'b0, x_sub_lhs} - {1'b0, x_sub_rhs};
        x_diff_mod = x_diff[MAX_BITS] ? (x_diff[MAX_BITS-1:0] + p_q) : x_diff[MAX_BITS-1:0];

        if (!u_q[0]) begin
            halve_in = x1_q;
        end else if (!v_q[0]) begin
            halve_in = x2_q;
        end else begin
            halve_in = x_diff_mod;
        end

        halve_odd_sum = {1'b0, halve_in[MAX_BITS-1:1]}
                      + {1'b0, p_q[MAX_BITS-1:1]}
                      + {{(MAX_BITS-1){1'b0}}, 1'b1};
        halve_out     = halve_in[0] ? halve_odd_sum : {1'b0, halve_in[MAX_BITS-1:1]};
    end

    assign busy_o = (state_q != ST_IDLE);

    always_ff @(posedge clk_i or negedge rst_ni) begin
        if (!rst_ni) begin
            state_q    <= ST_IDLE;
            p_q        <= '0;
            u_q        <= '0;
            v_q        <= '0;
            x1_q       <= '0;
            x2_q       <= '0;
            done_o     <= 1'b0;
            zero_err_o <= 1'b0;
            res_o      <= '0;
        end else begin
            done_o     <= 1'b0;
            zero_err_o <= 1'b0;

            if (abort_i) begin
                state_q <= ST_IDLE;
            end else begin
                unique case (state_q)
                    ST_IDLE: begin
                        if (start_i) begin
                            if (invalid_start) begin
                                res_o      <= '0;
                                done_o     <= 1'b1;
                                zero_err_o <= 1'b1;
                            end else begin
                                p_q     <= p_i;
                                u_q     <= a_i;
                                v_q     <= p_i;
                                x1_q    <= r2_i;
                                x2_q    <= '0;
                                state_q <= ST_RUN;
                            end
                        end
                    end

                    ST_RUN: begin
                        if (u_is_one) begin
                            res_o   <= x1_q;
                            done_o  <= 1'b1;
                            state_q <= ST_IDLE;
                        end else if (v_is_one) begin
                            res_o   <= x2_q;
                            done_o  <= 1'b1;
                            state_q <= ST_IDLE;
                        end else if (!u_q[0]) begin
                            u_q  <= {1'b0, u_q[MAX_BITS-1:1]};
                            x1_q <= halve_out;
                        end else if (!v_q[0]) begin
                            v_q  <= {1'b0, v_q[MAX_BITS-1:1]};
                            x2_q <= halve_out;
                        end else if (u_eq_v) begin
                            // Both odd, u == v > 1 -> gcd(a, p) > 1 (non-invertible)
                            res_o      <= '0;
                            done_o     <= 1'b1;
                            zero_err_o <= 1'b1;
                            state_q    <= ST_IDLE;
                        end else if (u_ge_v) begin
                            // Both odd, u > v -> (u - v) is non-zero and even; fold sub + shift into 1 cycle.
                            u_q  <= u_sub_shr;
                            x1_q <= halve_out;
                        end else begin
                            v_q  <= v_sub_shr;
                            x2_q <= halve_out;
                        end
                    end

                    default: state_q <= ST_IDLE;
                endcase
            end
        end
    end
endmodule
