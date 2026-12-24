`default_nettype none

// Tiny Tapeout compliant (parameterless) top-level wrapper for a 64-bit prime-field
// ECC Pollard's rho SPI ASIC demo (e.g. ecdlp.live 48-64 bit curves).
//
// Sizing note (verified via Yosys sky130_fd_sc_hd area subset):
//   - Full 144-bit ECCp-131 (ecc_rho_core_144_16) requires ~0.273 mm^2 raw cells (~0.46 mm^2
//     @ 60% util) + 9 KB compiled OpenRAM SRAM (~0.45 mm^2) -> ~1.2 mm^2 SKY130 MPW / Caravel die.
//   - This 64-bit / 8-entry (TABLE_BITS=3) demo is 0.212 mm^2 raw cells (~0.35 mm^2 @ 60% util,
//     3,534 DFFs incl. 1,024 table FFs): fits a 1 mm^2 SKY130 MPW shuttle directly, or fits
//     Tiny Tapeout's max 8x2 tile (~0.26 mm^2 usable) if the 8-entry table is streamed over SPI.
//
// Pinout follows the official Tiny Tapeout `tt_um_*` specification (8 in, 8 out, 8 bidir):
//   ui_in[0]  : spi_cs_ni   (active-low SPI chip select, t_CSS >= 2 * T_clk)
//   ui_in[1]  : spi_sck_i   (SPI Mode 0 clock, f_sck <= f_clk / 8)
//   ui_in[2]  : spi_mosi_i  (SPI master-out slave-in)
//   uo_out[0] : spi_miso_o  (SPI master-in slave-out)
//   uo_out[1] : busy_o      (1 while Pollard's rho walk is running)
//   uo_out[2] : done_irq_o  (latched high when walk completes: DP, max_steps, or degen)
module tt_um_eccp131_rho (
    /* verilator lint_off UNUSEDSIGNAL */
    input  wire [7:0] ui_in,
    input  wire [7:0] uio_in,
    input  wire       ena,
    /* verilator lint_on UNUSEDSIGNAL */
    output wire [7:0] uo_out,
    output wire [7:0] uio_out,
    output wire [7:0] uio_oe,
    input  wire       clk,
    input  wire       rst_n
);
    wire spi_miso;
    wire core_busy;
    wire done_irq;

    ecc_spi_top #(
        .MAX_BITS  (64),
        .LIMB_W    (16),
        .TABLE_BITS(3)
    ) u_top (
        .clk_i     (clk),
        .rst_ni    (rst_n),
        .spi_cs_ni (ui_in[0]),
        .spi_sck_i (ui_in[1]),
        .spi_mosi_i(ui_in[2]),
        .spi_miso_o(spi_miso),
        .busy_o    (core_busy),
        .dp_irq_o  (done_irq)
    );

    assign uo_out  = {5'b0, done_irq, core_busy, spi_miso};
    assign uio_out = 8'h00;
    assign uio_oe  = 8'h00;
endmodule

`default_nettype wire
