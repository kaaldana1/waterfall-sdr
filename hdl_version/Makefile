# Mac-side lint + simulation. Quartus on Windows uses hdl_version.qip instead.
#
#   make butterfly            fft_butterfly unit test
#   make pipeline             whole pipeline on the samples in CFG_DIR, dumps sim/build/rtl_power.txt
#   make reference            C program's DSP chain on the same samples -> sim/build/c_power.txt
#   make compare              rtl vs bit-exact model vs C
#   make check                all of the above
#
#   CFG_DIR picks the sample_cfg.svh (and through it the hex files):
#     ../output     radio samples from  sudo ./build/waterfall --get-samples 32 --fft_size 256
#     sim/vectors   synthetic tone from  make vectors
#   e.g. make vectors check CFG_DIR=sim/vectors
#   WAVES=1 also dumps sim/build/tb_top.vcd
TB      ?= tb_smoke
BUILD   := sim/build
CFG_DIR ?= ../output
CFG     := $(CFG_DIR)/sample_cfg.svh
RTL     := $(shell grep -v -E '^(//|\+)' hdl_version.f)
IVFLAGS := -g2012 -Irtl/pkg -I$(CFG_DIR)
PLUSARGS := $(if $(WAVES),+waves,)
PY      ?= python3
CC      ?= cc

# reads a `define out of sample_cfg.svh
cfg = $(shell sed -n 's/^`define SAMPLE_$(1) *"*\([^"]*\)"*/\1/p' $(CFG))

.PHONY: lint sim butterfly pipeline reference compare check vectors clean

lint:
	verible-verilog-lint --rules_config .verible_lint.rules $(RTL) tb/*.sv
	verilator --lint-only -Wall -f hdl_version.f

sim:
	mkdir -p $(BUILD)
	iverilog $(IVFLAGS) -o $(BUILD)/$(TB).vvp $(RTL) tb/$(TB).sv
	cd $(BUILD) && vvp $(TB).vvp $(PLUSARGS)

butterfly:
	$(MAKE) sim TB=tb_fft_butterfly

pipeline:
	@test -f "$(call cfg,HANN_HEX_FILE)" || { echo "missing $(call cfg,HANN_HEX_FILE): regenerate samples (see top of Makefile) or use CFG_DIR=sim/vectors"; exit 1; }
	@test -f "$(call cfg,TWIDDLE_HEX_FILE)" || { echo "missing $(call cfg,TWIDDLE_HEX_FILE)"; exit 1; }
	$(MAKE) sim TB=tb_top

$(BUILD)/c_reference: scripts/c_reference.c
	mkdir -p $(BUILD)
	$(CC) -O2 -o $@ $< -lm

reference: $(BUILD)/c_reference
	$(BUILD)/c_reference "$(call cfg,HEX_FILE)" $(call cfg,FFT_SIZE) $(call cfg,NUM_FRAMES) > $(BUILD)/c_power.txt

compare:
	$(PY) scripts/compare.py --cfg $(CFG) --rtl $(BUILD)/rtl_power.txt --c-ref $(BUILD)/c_power.txt --csv $(BUILD)/compare.csv

check: butterfly pipeline reference compare

vectors:
	$(PY) scripts/gen_test_vectors.py --out sim/vectors --fft-size 256 --frames 32

clean:
	rm -rf $(BUILD)
