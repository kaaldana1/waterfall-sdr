//------------------------------------------------------------------------------
// File        : rtl/pkg/dsp_pkg.sv
// Description : Shared DSP parameters and types for the waterfall pipeline
//               (sample_buffer -> hann_window -> fft -> power_spectrum).
//               Compile first: every other module imports this package.
//------------------------------------------------------------------------------
// Sizes of the recorded samples, written by c_version --get-samples.
`include "sample_cfg.svh"

// Package constants are consumed by other modules, not here.
/* verilator lint_off UNUSEDPARAM */
package dsp_pkg;

  // TODO(human): pick the pipeline's core sizes. The C version uses
  // 8-bit unsigned I/Q from the RTL-SDR and an 8192-point FFT in doubles.
  // The values below are placeholders so the workspace lints; replace them.
  localparam int unsigned FftN     = `SAMPLE_FFT_SIZE; // points per FFT frame, from sample_cfg.svh
  localparam int unsigned SampleW  = 8;             // raw I or Q width from the radio
  localparam int unsigned DataW    = 16;            // internal fixed-point width after windowing

  localparam int unsigned FftLog2N = $clog2(FftN);

  // Recorded sample memory (output/memory.hex): one {I[7:0], Q[7:0]} word per address.
  localparam int unsigned SampleFrames = `SAMPLE_NUM_FRAMES;
  localparam int unsigned SampleDepth  = `SAMPLE_DEPTH;      // FftN * SampleFrames
  localparam int unsigned SampleWordW  = `SAMPLE_DATA_WIDTH;
  localparam int unsigned SampleAddrW  = $clog2(SampleDepth);

  typedef struct packed {
    logic signed [DataW-1:0] re;
    logic signed [DataW-1:0] im;
  } cplx_t;

endpackage : dsp_pkg
/* verilator lint_on UNUSEDPARAM */
