# Mac-side lint + simulation. Quartus on Windows uses hdl_version.qip instead.
TB      ?= tb_smoke
BUILD   := sim/build
RTL     := $(shell grep -v -E '^(//|\+)' hdl_version.f)

.PHONY: lint sim clean

lint:
	verible-verilog-lint --rules_config .verible_lint.rules $(RTL) tb/*.sv
	verilator --lint-only -Wall -f hdl_version.f

sim:
	mkdir -p $(BUILD)
	iverilog -g2012 -Irtl/pkg -I../output -o $(BUILD)/$(TB).vvp $(RTL) tb/$(TB).sv
	cd $(BUILD) && vvp $(TB).vvp

clean:
	rm -rf $(BUILD)
