# Timing constraints for the waterfall pipeline on the DE1-SoC.
# clk = CLOCK_50 (PIN_AF14), 50 MHz.
create_clock -name clk -period 20.000 [get_ports clk]
derive_clock_uncertainty
