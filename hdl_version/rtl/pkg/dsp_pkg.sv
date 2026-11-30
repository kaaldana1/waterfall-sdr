//------------------------------------------------------------------------------
// File        : rtl/pkg/dsp_pkg.sv
// Description : Shared DSP parameters and types for the waterfall pipeline
//               (sample_buffer -> hann_window -> fft -> power_spectrum).
//               Compile first: every other module imports this package.
//------------------------------------------------------------------------------
// Package constants are consumed by other modules, not here.
/* verilator lint_off UNUSEDPARAM */
package dsp_pkg;

  // TODO(human): pick the pipeline's core sizes. The C version uses
  // 8-bit unsigned I/Q from the RTL-SDR and an 8192-point FFT in doubles.
  // The values below are placeholders so the workspace lints; replace them.
  localparam int unsigned FftN     = 256;           // points per FFT frame (power of 2)
  localparam int unsigned SampleW  = 8;             // raw I or Q width from the radio
  localparam int unsigned DataW    = 16;            // internal fixed-point width after windowing

  localparam int unsigned FftLog2N = $clog2(FftN);

  typedef struct packed {
    logic signed [DataW-1:0] re;
    logic signed [DataW-1:0] im;
  } cplx_t;

endpackage : dsp_pkg
/* verilator lint_on UNUSEDPARAM */
