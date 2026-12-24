# OpenROAD-flow-scripts (ORFS) ASAP7 7nm physical design configuration.
# Usage (with OpenROAD-flow-scripts installed at $ORFS_DIR):
#   make -C $ORFS_DIR/flow DESIGN_CONFIG=/path/to/hw/asic/asap7_7nm/config.mk
DESIGN_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))

export DESIGN_NAME     = ecc_rho_core_256_64
export PLATFORM        = asap7
export DESIGN_NICKNAME = ecc_rho_core_256_64

export VERILOG_FILES = \
  $(DESIGN_DIR)/../../rtl/ecc_mod_addsub.sv \
  $(DESIGN_DIR)/../../rtl/ecc_mont_mul.sv \
  $(DESIGN_DIR)/../../rtl/ecc_mod_inv.sv \
  $(DESIGN_DIR)/../../rtl/ecc_rho_core.sv \
  $(DESIGN_DIR)/ecc_rho_core_256_64.sv

export SDC_FILE = $(DESIGN_DIR)/constraint.sdc

export CORE_UTILIZATION = 65
export PLACE_DENSITY    = 0.70
export TNS_END_PERCENT  = 100
