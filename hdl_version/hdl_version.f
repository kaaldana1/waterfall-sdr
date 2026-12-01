// Filelist for simulators/linters (Verilator, Icarus). Paths relative to hdl_version/.
// Compile order: package first. Add new modules to BOTH this file and hdl_version.qip.
+incdir+rtl/pkg
+incdir+../output
rtl/pkg/dsp_pkg.sv
rtl/sample_rom.sv
lib/rtl_lib/rtl_lib/bit_reversal.sv
rtl/hann_rom.sv
rtl/dual_port_ram.sv
rtl/loader.sv
rtl/fft_twiddle.sv
rtl/fft_radix_2.sv
rtl/fft_controller.sv
rtl/power_spectrum.sv
rtl/top.sv
