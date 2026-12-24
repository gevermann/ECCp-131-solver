# Open-source ASIC design, verification, formal proof, and synthesis Makefile.
# Works out of the box with local hw/.tools/oss-cad-suite and hw/.venv, or system tools.
# Prerequisite for `test`: build native/libeccp131_cpu_replay.{dylib,so} at repo root.

SHELL     := /bin/sh
TOOLS_BIN := $(abspath .tools/oss-cad-suite/bin)
VENV_PY   := $(if $(wildcard .venv/bin/python),$(abspath .venv/bin/python),python3)
VERILATOR := $(if $(wildcard $(TOOLS_BIN)/verilator),$(TOOLS_BIN)/verilator,verilator)
YOSYS     := $(if $(wildcard $(TOOLS_BIN)/yosys),$(TOOLS_BIN)/yosys,yosys)
SBY       := $(if $(wildcard $(TOOLS_BIN)/sby),$(TOOLS_BIN)/sby,sby)
ORFS_DIR  ?= $(HOME)/OpenROAD-flow-scripts

RTL_CORE := rtl/ecc_mod_addsub.sv rtl/ecc_mont_mul.sv rtl/ecc_mod_inv.sv rtl/ecc_rho_core.sv
RTL_ALL  := $(RTL_CORE) rtl/ecc_spi_top.sv

.PHONY: all lint test-model test-rtl test formal synth perf diagrams gds-sky130 gds-asap7 clean

all: lint test formal synth perf

lint:
	$(VERILATOR) --lint-only -Wall --top-module ecc_mod_addsub rtl/ecc_mod_addsub.sv
	$(VERILATOR) --lint-only -Wall --top-module ecc_mont_mul -GMAX_BITS=144 -GLIMB_W=16 rtl/ecc_mont_mul.sv
	$(VERILATOR) --lint-only -Wall --top-module ecc_mont_mul -GMAX_BITS=256 -GLIMB_W=32 rtl/ecc_mont_mul.sv
	$(VERILATOR) --lint-only -Wall --top-module ecc_mont_mul -GMAX_BITS=256 -GLIMB_W=64 rtl/ecc_mont_mul.sv
	$(VERILATOR) --lint-only -Wall --top-module ecc_mod_inv rtl/ecc_mod_inv.sv
	$(VERILATOR) --lint-only -Wall --top-module ecc_rho_core -GMAX_BITS=64 -GLIMB_W=16 -GTABLE_BITS=3 $(RTL_CORE)
	$(VERILATOR) --lint-only -Wall --top-module ecc_rho_core -GMAX_BITS=256 -GLIMB_W=64 $(RTL_CORE)
	$(VERILATOR) --lint-only -Wall --top-module ecc_spi_top -GMAX_BITS=144 -GLIMB_W=16 -GTABLE_BITS=8 $(RTL_ALL)
	$(VERILATOR) --lint-only -Wall --top-module tt_um_eccp131_rho $(RTL_ALL) asic/sky130_tt/tt_um_eccp131_rho.sv
	$(VERILATOR) --lint-only -Wall --top-module ecc_rho_core_144_16 $(RTL_CORE) asic/sky130_tt/ecc_rho_core_144_16.sv
	$(VERILATOR) --lint-only -Wall --top-module ecc_rho_core_256_64 $(RTL_CORE) asic/asap7_7nm/ecc_rho_core_256_64.sv

test-model:
	cd .. && $(VENV_PY) -m pytest -v hw/model/test_model_parity.py

test-rtl:
	cd .. && $(VENV_PY) -m pytest -v hw/tb/test_mont_mul.py hw/tb/test_mod_inv.py hw/tb/test_rho_core.py hw/tb/test_spi_top.py

test: test-model test-rtl

formal:
	mkdir -p build/formal
	cd formal && $(SBY) -f --prefix ../build/formal/ecc_mod_addsub ecc_mod_addsub.sby
	cd formal && $(SBY) -f --prefix ../build/formal/ecc_mont_mul ecc_mont_mul.sby
	cd formal && $(SBY) -f --prefix ../build/formal/ecc_mod_inv ecc_mod_inv.sby

build/synth/results.json: $(RTL_ALL) asic/sky130_tt/tt_um_eccp131_rho.sv synth/run_synth.py synth/cmos_ge.lib synth/sky130_hd_subset.lib synth/asap7_7p5t_subset.lib
	YOSYS=$(YOSYS) $(VENV_PY) synth/run_synth.py

synth: build/synth/results.json

perf: build/synth/results.json
	$(VENV_PY) asic/perf_model.py

diagrams: build/synth/results.json
	$(VENV_PY) asic/generate_diagrams.py

# Physical RTL-to-GDSII hardening:
#   - SKY130 Tiny Tapeout 64-bit demo via LibreLane (requires Docker or Nix LibreLane)
#   - ASAP7 7nm 256-bit core via OpenROAD-flow-scripts (ORFS_DIR=/path/to/OpenROAD-flow-scripts)
gds-sky130:
	librelane --dockerized --pdk sky130A asic/sky130_tt/config.json

gds-asap7:
	$(MAKE) -C $(ORFS_DIR)/flow DESIGN_CONFIG=$(abspath asic/asap7_7nm/config.mk)

clean:
	rm -rf build
	find . -maxdepth 3 -name '__pycache__' -exec rm -rf {} +
	find . -maxdepth 3 -name 'sim_build' -exec rm -rf {} +
	find . -maxdepth 3 -name 'results.xml' -delete
