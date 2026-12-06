// Filelist for simulation (sim/questa/run.do reads it). Paths relative to hdl_version/.
// Compile order: package first. Add new modules to BOTH this file and hdl_version.qip.
+incdir+rtl/pkg
+incdir+../output
rtl/pkg/dsp_pkg.sv
rtl/bit_reversal.sv
rtl/unpack_re_im.sv
rtl/roms/hann_rom.sv
rtl/dual_port_ram.sv
rtl/loader.sv
rtl/roms/fft_twiddle_rom.sv
rtl/fft_butterfly.sv
rtl/fft_controller.sv
rtl/power_spectrum.sv
rtl/power_bram.sv
rtl/top.sv
