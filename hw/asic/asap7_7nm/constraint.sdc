# ASAP7 7nm SDC timing constraints (time unit = ps in ASAP7 Liberty libraries).
# Target frequency: 833 MHz (clock period = 1200.0 ps), matching unpipelined
# Arch A ecc_rho_core_256_64 (~55-65 FO4 critical path) in hw/asic/perf_model.py.
set clk_name  clk_i
set clk_port_name clk_i
set clk_period 1200.0
set clk_io_pct 0.2

set clk_port [get_ports $clk_port_name]
create_clock -name $clk_name -period $clk_period $clk_port

set non_clock_inputs [lsearch -inline -all -not -exact [all_inputs] $clk_port]
set_input_delay  [expr $clk_period * $clk_io_pct] -clock $clk_name $non_clock_inputs
set_output_delay [expr $clk_period * $clk_io_pct] -clock $clk_name [all_outputs]
