// Generic prime-field modular adder / subtractor / negator / comparator.
// Precondition: 0 <= a_i, b_i < p_i < 2^MAX_BITS (p_i odd prime).
// Combinational single-cycle datapath; zero vendor IP.
module ecc_mod_addsub #(
    parameter int MAX_BITS = 256
) (
    input  logic [MAX_BITS-1:0] a_i,
    input  logic [MAX_BITS-1:0] b_i,
    input  logic [MAX_BITS-1:0] p_i,
    input  logic [1:0]          op_i, // 2'b00: ADD, 2'b01: SUB, 2'b10: NEG(a_i)
    output logic [MAX_BITS-1:0] res_o,
    output logic                eq_o,
    output logic                lt_o
);
    localparam logic [1:0] OP_ADD = 2'b00;
    localparam logic [1:0] OP_SUB = 2'b01;
    localparam logic [1:0] OP_NEG = 2'b10;

    logic [MAX_BITS:0]   sum_ab;
    logic [MAX_BITS:0]   sum_minus_p;
    logic [MAX_BITS:0]   diff_ab;
    logic [MAX_BITS-1:0] diff_plus_p;
    logic [MAX_BITS-1:0] neg_a;

    always_comb begin
        sum_ab      = {1'b0, a_i} + {1'b0, b_i};
        sum_minus_p = sum_ab - {1'b0, p_i};

        diff_ab     = {1'b0, a_i} - {1'b0, b_i};
        // When a_i < b_i, diff_ab[MAX_BITS-1:0] = 2^MAX_BITS + a_i - b_i, so
        // (diff_ab[MAX_BITS-1:0] + p_i) mod 2^MAX_BITS == a_i - b_i + p_i in [1, p_i-1].
        diff_plus_p = diff_ab[MAX_BITS-1:0] + p_i;

        neg_a       = (a_i == '0) ? '0 : (p_i - a_i);

        eq_o        = (a_i == b_i);
        lt_o        = diff_ab[MAX_BITS];

        unique case (op_i)
            OP_ADD:  res_o = sum_minus_p[MAX_BITS] ? sum_ab[MAX_BITS-1:0] : sum_minus_p[MAX_BITS-1:0];
            OP_SUB:  res_o = diff_ab[MAX_BITS]     ? diff_plus_p          : diff_ab[MAX_BITS-1:0];
            OP_NEG:  res_o = neg_a;
            default: res_o = '0;
        endcase
    end

`ifdef FORMAL
    // Formal proof obligations (SymbiYosys): canonical output in [0, p_i-1] and exact mod-p semantics.
    always_comb begin
        assume (p_i >= 3);
        assume (p_i[0] == 1'b1);
        assume (a_i < p_i);
        assume (b_i < p_i);

        assert (res_o < p_i);
        assert (eq_o == (a_i == b_i));
        assert (lt_o == (a_i < b_i));

        if (op_i == OP_ADD) begin
            assert (({1'b0, res_o} == ({1'b0, a_i} + {1'b0, b_i})) ||
                    (({1'b0, res_o} + {1'b0, p_i}) == ({1'b0, a_i} + {1'b0, b_i})));
        end else if (op_i == OP_SUB) begin
            assert (({1'b0, res_o} + {1'b0, b_i} == {1'b0, a_i}) ||
                    ({1'b0, res_o} + {1'b0, b_i} == ({1'b0, a_i} + {1'b0, p_i})));
        end else if (op_i == OP_NEG) begin
            if (a_i == '0)
                assert (res_o == '0);
            else
                assert (({1'b0, res_o} + {1'b0, a_i}) == {1'b0, p_i});
        end else begin
            // Reserved opcode 2'b11 deterministically drives zero
            assert (res_o == '0);
        end

        // Non-vacuity cover checks across all opcodes and wrap branches
        cover (op_i == OP_ADD && ({1'b0, a_i} + {1'b0, b_i}) >= {1'b0, p_i});
        cover (op_i == OP_SUB && a_i < b_i);
        cover (op_i == OP_NEG && a_i != '0);
        cover (op_i == 2'b11);
    end
`endif
endmodule
