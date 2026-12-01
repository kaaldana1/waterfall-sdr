// Filelist for simulators/linters (Verilator, Icarus). Paths relative to hdl_version/.
// Compile order: package first. Add new modules to BOTH this file and hdl_version.qip.
+incdir+rtl/pkg
+incdir+../output
rtl/pkg/dsp_pkg.sv
rtl/sample_rom.sv
rtl/sample_buffer.sv
lib/rtl_lib/rtl_lib/bit_reversal.sv
rtl/hann_rom.sv
rtl/work_ram.sv
rtl/loader.sv
rtl/fft.sv
rtl/power_spectrum.sv
