// Compact 8-pin SPI-controlled ECC Pollard's rho ASIC top-level.
//
// Pin-compatible with Tiny Tapeout (64-bit demo) and standalone MPW ASICs:
//   Inputs : clk_i, rst_ni, spi_cs_ni, spi_sck_i, spi_mosi_i
//   Outputs: spi_miso_o, busy_o, dp_irq_o
//
// SPI Mode 0 (CPOL=0, CPHA=0), MSB-first, 2-FF synchronized into clk_i domain.
// Timing contract for asynchronous SPI hosts:
//   - f_clk >= 8 * f_sck  (>= 10 * f_sck recommended with I/O pad delay)
//   - CS_N setup before first SCK rising edge: t_CSS >= 2 * T_clk
//
// Note on walk-table storage:
//   - Behavioral tbl_rx_mem / tbl_ry_mem synthesizes to FFs for small TABLE_BITS
//     (e.g. Tiny Tapeout 64-bit demo with TABLE_BITS=3) and FPGA BRAM/LUTRAM.
//   - For large ASIC dies with TABLE_BITS=8 (256 entries), instantiate ecc_rho_core
//     directly against a compiled single-port SRAM macro (e.g. OpenRAM / ASAP7 SRAM)
//     shared across 16-64 cores.
//
// Commands (1st byte after CS_N falls):
//   0x01 CMD_WRITE_CSR  : [0x01][csr_id][payload bytes, LSB-first] (ignored while busy_o==1)
//        csr_id 0x00: P          (FIELD_BYTES)
//        csr_id 0x01: A_M        (FIELD_BYTES)
//        csr_id 0x02: R2         (FIELD_BYTES)
//        csr_id 0x03: MU         (LIMB_W/8 bytes)
//        csr_id 0x04: INIT_X     (FIELD_BYTES)
//        csr_id 0x05: INIT_Y     (FIELD_BYTES)
//        csr_id 0x06: CFG        (15 bytes: num_limbs, last_bits, dp_w, use_neg_map,
//                                 snap_mask[7:0], snap_mask[15:8], snap_window,
//                                 max_steps[63:0] LSB-first)
//   0x02 CMD_WRITE_TBL  : [0x02][entry_idx][rx (FIELD_BYTES)][ry (FIELD_BYTES)] (ignored while busy_o==1 or entry_idx >= 2^TABLE_BITS)
//   0x03 CMD_START      : [0x03] -> pulses core start_i (ignored while busy_o==1)
//   0x04 CMD_ABORT      : [0x04] -> synchronously aborts core, u_mul, and u_inv
//   0x05 CMD_READ_STAT  : [0x05][dummy...] -> atomically snapshots & streams status packet:
//        byte 0                 : {5'b0, busy_o, status_o[1:0]}
//        bytes 1..8             : steps_o[63:0]   (LSB-first)
//        bytes 9..10            : escapes_o[15:0] (LSB-first)
//        byte 11                : cur_j_o (zero-extended)
//        bytes 12..12+FB-1      : cur_x_o (FIELD_BYTES, LSB-first)
//        bytes 12+FB..12+2*FB-1 : cur_y_o (FIELD_BYTES, LSB-first)
//   0x06 CMD_READ_ID    : [0x06][dummy x4] -> streams 0xEC, 0xC1, FIELD_BYTES[7:0], {LIMB_W_ENC[3:0], TABLE_BITS[3:0]}
module ecc_spi_top #(
    parameter int MAX_BITS   = 144,
    parameter int LIMB_W     = 16,
    parameter int TABLE_BITS = 8
) (
    input  logic clk_i,
    input  logic rst_ni,
    input  logic spi_cs_ni,
    input  logic spi_sck_i,
    input  logic spi_mosi_i,
    output logic spi_miso_o,
    output logic busy_o,
    output logic dp_irq_o
);
    localparam int FIELD_BYTES = MAX_BITS / 8;
    localparam int MU_BYTES    = LIMB_W / 8;
    localparam int TBL_DEPTH   = (1 << TABLE_BITS);
    localparam int L_W         = $clog2(MAX_BITS / LIMB_W + 1);
    localparam int SHIFT_W     = $clog2(LIMB_W + 1);

    localparam logic [7:0] CMD_WRITE_CSR = 8'h01;
    localparam logic [7:0] CMD_WRITE_TBL = 8'h02;
    localparam logic [7:0] CMD_START     = 8'h03;
    localparam logic [7:0] CMD_ABORT     = 8'h04;
    localparam logic [7:0] CMD_READ_STAT = 8'h05;
    localparam logic [7:0] CMD_READ_ID   = 8'h06;

    // 2-FF SPI input synchronizers
    logic [2:0] cs_sync_q, sck_sync_q;
    logic [1:0] mosi_sync_q;

    always_ff @(posedge clk_i or negedge rst_ni) begin
        if (!rst_ni) begin
            cs_sync_q   <= 3'b111;
            sck_sync_q  <= 3'b000;
            mosi_sync_q <= 2'b00;
        end else begin
            cs_sync_q   <= {cs_sync_q[1:0], spi_cs_ni};
            sck_sync_q  <= {sck_sync_q[1:0], spi_sck_i};
            mosi_sync_q <= {mosi_sync_q[0], spi_mosi_i};
        end
    end

    logic cs_active, cs_fall, sck_rise, sck_fall, mosi_in;
    assign cs_active = !cs_sync_q[1];
    assign cs_fall   =  cs_sync_q[2] && !cs_sync_q[1];
    assign sck_rise  = !sck_sync_q[2] &&  sck_sync_q[1];
    assign sck_fall  =  sck_sync_q[2] && !sck_sync_q[1];
    assign mosi_in   =  mosi_sync_q[1];

    // CSR registers (safe non-zero defaults)
    logic [MAX_BITS-1:0] csr_p_q, csr_am_q, csr_r2_q;
    logic [LIMB_W-1:0]   csr_mu_q;
    logic [MAX_BITS-1:0] csr_init_x_q, csr_init_y_q;
    logic [L_W-1:0]      csr_num_limbs_q;
    logic [SHIFT_W-1:0]  csr_last_bits_q;
    logic [5:0]          csr_dp_w_q;
    logic                csr_use_neg_q;
    logic [15:0]         csr_snap_mask_q;
    logic [7:0]          csr_snap_win_q;
    logic [63:0]         csr_max_steps_q;

    // Core interface signals
    logic                  core_start_q, core_abort_q;
    logic                  core_busy, core_done;
    logic [1:0]            core_status;
    logic [MAX_BITS-1:0]   core_cur_x, core_cur_y;
    logic [TABLE_BITS-1:0] core_cur_j;
    logic [63:0]           core_steps;
    logic [15:0]           core_escapes;
    logic [TABLE_BITS-1:0] core_tbl_addr;
    logic [MAX_BITS-1:0]   tbl_rx_q, tbl_ry_q;

    // Atomic CMD_READ_STAT snapshot registers (prevents torn multi-byte reads)
    logic                snap_busy_q;
    logic [1:0]          snap_status_q;
    logic [63:0]         snap_steps_q;
    logic [15:0]         snap_escapes_q;
    logic [7:0]          snap_j_q;
    logic [MAX_BITS-1:0] snap_x_q, snap_y_q;

    // Synchronous walk-table memory
    logic [MAX_BITS-1:0] tbl_rx_mem [0:TBL_DEPTH-1];
    logic [MAX_BITS-1:0] tbl_ry_mem [0:TBL_DEPTH-1];

    logic                  tbl_we;
    logic [TABLE_BITS-1:0] tbl_waddr;
    logic [MAX_BITS-1:0]   tbl_wrx_q, tbl_wry_q;

    always_ff @(posedge clk_i) begin
        if (tbl_we) begin
            tbl_rx_mem[tbl_waddr] <= tbl_wrx_q;
            tbl_ry_mem[tbl_waddr] <= tbl_wry_q;
        end
        tbl_rx_q <= tbl_rx_mem[core_tbl_addr];
        tbl_ry_q <= tbl_ry_mem[core_tbl_addr];
    end

    ecc_rho_core #(
        .MAX_BITS  (MAX_BITS),
        .LIMB_W    (LIMB_W),
        .TABLE_BITS(TABLE_BITS)
    ) u_core (
        .clk_i        (clk_i),
        .rst_ni       (rst_ni),
        .start_i      (core_start_q),
        .abort_i      (core_abort_q),
        .p_i          (csr_p_q),
        .a_m_i        (csr_am_q),
        .r2_i         (csr_r2_q),
        .mu_i         (csr_mu_q),
        .num_limbs_i  (csr_num_limbs_q),
        .last_bits_i  (csr_last_bits_q),
        .dp_w_i       (csr_dp_w_q),
        .use_neg_map_i(csr_use_neg_q),
        .snap_mask_i  (csr_snap_mask_q),
        .snap_window_i(csr_snap_win_q),
        .max_steps_i  (csr_max_steps_q),
        .init_x_i     (csr_init_x_q),
        .init_y_i     (csr_init_y_q),
        .tbl_addr_o   (core_tbl_addr),
        .tbl_rx_i     (tbl_rx_q),
        .tbl_ry_i     (tbl_ry_q),
        .busy_o       (core_busy),
        .done_o       (core_done),
        .status_o     (core_status),
        .cur_x_o      (core_cur_x),
        .cur_y_o      (core_cur_y),
        .cur_j_o      (core_cur_j),
        .steps_o      (core_steps),
        .escapes_o    (core_escapes)
    );

    // Sticky completion IRQ latch (asserts on ANY non-abort completion: DP, MAX_STEPS, or DEGEN)
    logic dp_irq_q;
    assign busy_o   = core_busy;
    assign dp_irq_o = dp_irq_q;

    // SPI byte transceiver & command state
    logic [6:0] rx_shift_q;
    logic [2:0] bit_cnt_q;
    logic [7:0] tx_shift_q;
    logic [7:0] cmd_q;
    logic [7:0] sub_id_q;
    logic [7:0] byte_idx_q;
    logic       have_cmd_q;
    logic       have_sub_q;

    // Zero-extended cur_j helper (portable for TABLE_BITS == 8 without zero-width replication)
    logic [7:0] core_cur_j_ext;
    always_comb begin
        core_cur_j_ext                  = 8'h00;
        core_cur_j_ext[TABLE_BITS-1:0]  = core_cur_j;
    end

    // Read-response byte lookup helper (reads from atomic snapshot registers)
    function automatic logic [7:0] read_stat_byte(input logic [7:0] idx);
        logic [7:0] val;
        val = 8'h00;
        if (idx == 8'd0) begin
            val = {5'b0, snap_busy_q, snap_status_q};
        end else if (idx == 8'd1) begin
            val = snap_steps_q[7:0];
        end else if (idx == 8'd2) begin
            val = snap_steps_q[15:8];
        end else if (idx == 8'd3) begin
            val = snap_steps_q[23:16];
        end else if (idx == 8'd4) begin
            val = snap_steps_q[31:24];
        end else if (idx == 8'd5) begin
            val = snap_steps_q[39:32];
        end else if (idx == 8'd6) begin
            val = snap_steps_q[47:40];
        end else if (idx == 8'd7) begin
            val = snap_steps_q[55:48];
        end else if (idx == 8'd8) begin
            val = snap_steps_q[63:56];
        end else if (idx == 8'd9) begin
            val = snap_escapes_q[7:0];
        end else if (idx == 8'd10) begin
            val = snap_escapes_q[15:8];
        end else if (idx == 8'd11) begin
            val = snap_j_q;
        end else begin
            for (int b = 0; b < FIELD_BYTES; b++) begin
                if ({24'd0, idx} == (12 + b))
                    val = snap_x_q[b*8 +: 8];
                if ({24'd0, idx} == (12 + FIELD_BYTES + b))
                    val = snap_y_q[b*8 +: 8];
            end
        end
        read_stat_byte = val;
    endfunction

    function automatic logic [7:0] read_id_byte(input logic [7:0] idx);
        logic [3:0] lw_enc;
        lw_enc = (LIMB_W == 16) ? 4'd1 : ((LIMB_W == 32) ? 4'd2 : 4'd3);
        unique case (idx)
            8'd0:    read_id_byte = 8'hEC;
            8'd1:    read_id_byte = 8'hC1;
            8'd2:    read_id_byte = FIELD_BYTES[7:0];
            8'd3:    read_id_byte = {lw_enc, TABLE_BITS[3:0]};
            default: read_id_byte = 8'h00;
        endcase
    endfunction

    assign spi_miso_o = cs_active ? tx_shift_q[7] : 1'b0;

    // Pulse walk-table write enable on the final byte of CMD_WRITE_TBL (gated on valid index & !core_busy)
    logic tbl_commit_q;
    logic [7:0] rx_byte;
    assign rx_byte   = {rx_shift_q, mosi_in};
    assign tbl_we    = tbl_commit_q && !core_busy;
    assign tbl_waddr = sub_id_q[TABLE_BITS-1:0];

    always_ff @(posedge clk_i or negedge rst_ni) begin
        if (!rst_ni) begin
            csr_p_q         <= {{(MAX_BITS-2){1'b0}}, 2'd3};
            csr_am_q        <= '0;
            csr_r2_q        <= {{(MAX_BITS-1){1'b0}}, 1'b1};
            csr_mu_q        <= '0;
            csr_init_x_q    <= '0;
            csr_init_y_q    <= '0;
            csr_num_limbs_q <= L_W'(2);
            csr_last_bits_q <= SHIFT_W'(LIMB_W);
            csr_dp_w_q      <= 6'd28;
            csr_use_neg_q   <= 1'b1;
            csr_snap_mask_q <= 16'd1023;
            csr_snap_win_q  <= 8'd16;
            csr_max_steps_q <= 64'd0;
            core_start_q    <= 1'b0;
            core_abort_q    <= 1'b0;
            dp_irq_q        <= 1'b0;
            snap_busy_q     <= 1'b0;
            snap_status_q   <= 2'd0;
            snap_steps_q    <= 64'd0;
            snap_escapes_q  <= 16'd0;
            snap_j_q        <= 8'd0;
            snap_x_q        <= '0;
            snap_y_q        <= '0;
            rx_shift_q      <= 7'h00;
            bit_cnt_q       <= 3'd0;
            tx_shift_q      <= 8'h00;
            cmd_q           <= 8'h00;
            sub_id_q        <= 8'h00;
            byte_idx_q      <= 8'd0;
            have_cmd_q      <= 1'b0;
            have_sub_q      <= 1'b0;
            tbl_wrx_q       <= '0;
            tbl_wry_q       <= '0;
            tbl_commit_q    <= 1'b0;
        end else begin
            core_start_q <= 1'b0;
            core_abort_q <= 1'b0;
            tbl_commit_q <= 1'b0;

            if (cs_fall || !cs_active) begin
                bit_cnt_q  <= 3'd0;
                have_cmd_q <= 1'b0;
                have_sub_q <= 1'b0;
                byte_idx_q <= 8'd0;
                tx_shift_q <= 8'h00;
            end else begin
                if (sck_rise) begin
                    rx_shift_q <= rx_byte[6:0];
                    if (bit_cnt_q == 3'd7) begin
                        bit_cnt_q <= 3'd0;
                        if (!have_cmd_q) begin
                            cmd_q      <= rx_byte;
                            have_cmd_q <= 1'b1;
                            byte_idx_q <= 8'd0;
                            if (rx_byte == CMD_START) begin
                                if (!core_busy) begin
                                    core_start_q <= 1'b1;
                                    dp_irq_q     <= 1'b0;
                                end
                            end else if (rx_byte == CMD_ABORT) begin
                                core_abort_q <= 1'b1;
                                dp_irq_q     <= 1'b0;
                            end else if (rx_byte == CMD_READ_STAT) begin
                                // Atomic snapshot of all status/point registers
                                snap_busy_q    <= core_busy;
                                snap_status_q  <= core_status;
                                snap_steps_q   <= core_steps;
                                snap_escapes_q <= core_escapes;
                                snap_j_q       <= core_cur_j_ext;
                                snap_x_q       <= core_cur_x;
                                snap_y_q       <= core_cur_y;
                                dp_irq_q       <= 1'b0;
                            end
                        end else if ((cmd_q == CMD_WRITE_CSR || cmd_q == CMD_WRITE_TBL) && !have_sub_q) begin
                            sub_id_q   <= rx_byte;
                            have_sub_q <= 1'b1;
                            byte_idx_q <= 8'd0;
                        end else begin
                            // Data byte handling (CSR and walk-table writes gated on !core_busy)
                            if (cmd_q == CMD_WRITE_CSR && !core_busy) begin
                                unique case (sub_id_q)
                                    8'h00: begin
                                        for (int b = 0; b < FIELD_BYTES; b++)
                                            if ({24'd0, byte_idx_q} == b) csr_p_q[b*8 +: 8] <= rx_byte;
                                    end
                                    8'h01: begin
                                        for (int b = 0; b < FIELD_BYTES; b++)
                                            if ({24'd0, byte_idx_q} == b) csr_am_q[b*8 +: 8] <= rx_byte;
                                    end
                                    8'h02: begin
                                        for (int b = 0; b < FIELD_BYTES; b++)
                                            if ({24'd0, byte_idx_q} == b) csr_r2_q[b*8 +: 8] <= rx_byte;
                                    end
                                    8'h03: begin
                                        for (int b = 0; b < MU_BYTES; b++)
                                            if ({24'd0, byte_idx_q} == b) csr_mu_q[b*8 +: 8] <= rx_byte;
                                    end
                                    8'h04: begin
                                        for (int b = 0; b < FIELD_BYTES; b++)
                                            if ({24'd0, byte_idx_q} == b) csr_init_x_q[b*8 +: 8] <= rx_byte;
                                    end
                                    8'h05: begin
                                        for (int b = 0; b < FIELD_BYTES; b++)
                                            if ({24'd0, byte_idx_q} == b) csr_init_y_q[b*8 +: 8] <= rx_byte;
                                    end
                                    8'h06: begin
                                        unique case (byte_idx_q)
                                            8'd0:  csr_num_limbs_q        <= rx_byte[L_W-1:0];
                                            8'd1:  csr_last_bits_q        <= rx_byte[SHIFT_W-1:0];
                                            8'd2:  csr_dp_w_q             <= rx_byte[5:0];
                                            8'd3:  csr_use_neg_q          <= rx_byte[0];
                                            8'd4:  csr_snap_mask_q[7:0]   <= rx_byte;
                                            8'd5:  csr_snap_mask_q[15:8]  <= rx_byte;
                                            8'd6:  csr_snap_win_q         <= rx_byte;
                                            8'd7:  csr_max_steps_q[7:0]   <= rx_byte;
                                            8'd8:  csr_max_steps_q[15:8]  <= rx_byte;
                                            8'd9:  csr_max_steps_q[23:16] <= rx_byte;
                                            8'd10: csr_max_steps_q[31:24] <= rx_byte;
                                            8'd11: csr_max_steps_q[39:32] <= rx_byte;
                                            8'd12: csr_max_steps_q[47:40] <= rx_byte;
                                            8'd13: csr_max_steps_q[55:48] <= rx_byte;
                                            8'd14: csr_max_steps_q[63:56] <= rx_byte;
                                            default: ;
                                        endcase
                                    end
                                    default: ;
                                endcase
                            end else if (cmd_q == CMD_WRITE_TBL && !core_busy && ({24'd0, sub_id_q} < TBL_DEPTH)) begin
                                for (int b = 0; b < FIELD_BYTES; b++) begin
                                    if ({24'd0, byte_idx_q} == b)
                                        tbl_wrx_q[b*8 +: 8] <= rx_byte;
                                    if ({24'd0, byte_idx_q} == (FIELD_BYTES + b))
                                        tbl_wry_q[b*8 +: 8] <= rx_byte;
                                end
                                if ({24'd0, byte_idx_q} == (2 * FIELD_BYTES - 1)) begin
                                    tbl_commit_q <= 1'b1;
                                end
                            end

                            // Saturate byte_idx_q at 255 to prevent wraparound corruption on >256B frames
                            if (byte_idx_q != 8'hFF) begin
                                byte_idx_q <= byte_idx_q + 8'd1;
                            end
                        end
                    end else begin
                        bit_cnt_q <= bit_cnt_q + 3'd1;
                    end
                end else if (sck_fall) begin
                    if (bit_cnt_q == 3'd0 && have_cmd_q) begin
                        if (cmd_q == CMD_READ_STAT) begin
                            tx_shift_q <= read_stat_byte(byte_idx_q);
                        end else if (cmd_q == CMD_READ_ID) begin
                            tx_shift_q <= read_id_byte(byte_idx_q);
                        end else begin
                            tx_shift_q <= 8'h00;
                        end
                    end else begin
                        tx_shift_q <= {tx_shift_q[6:0], 1'b0};
                    end
                end
            end

            // Evaluate completion IRQ set AFTER CMD_READ_STAT clear so simultaneous reads never
            // swallow an IRQ, then clear on core_start_q (when a new walk launches) so a
            // same-cycle CMD_START + prior core_done never leaves a stale IRQ during the new walk.
            if (core_done && (core_status != 2'd0)) begin
                dp_irq_q <= 1'b1;
            end
            if (core_start_q) begin
                dp_irq_q <= 1'b0;
            end
        end
    end
endmodule
