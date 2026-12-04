//------------------------------------------------------------------------------
// File        : rtl/pkg/dsp_pkg.sv
// Description : Shared DSP parameters and types for the waterfall pipeline
//               (sample_buffer -> hann_window -> fft -> power_spectrum).
//               Compile first: every other module imports this package.
//------------------------------------------------------------------------------
// Sizes of the recorded samples, written by c_version --get-samples.
`include "sample_cfg.svh"

// Package constants are consumed by other modules, not here
/* verilator lint_off UNUSEDPARAM */
package dsp_pkg;

  localparam int unsigned FftN     = `SAMPLE_FFT_SIZE;              // points per FFT frame, from sample_cfg.svh
  localparam int unsigned SampleWordW  = `SAMPLE_DATA_WIDTH;
  localparam int unsigned TwiddleWordW = SampleWordW;               // {re, im} twiddle ROM word

  localparam int unsigned FftLog2N = $clog2(FftN);

  // Recorded sample memory (output/memory.hex): one {I[7:0], Q[7:0]} word per address
  localparam int unsigned SampleFrames = `SAMPLE_NUM_FRAMES;
  localparam int unsigned SampleDepth  = `SAMPLE_DEPTH;      // FftN * SampleFrames
  localparam int unsigned SampleAddrW  = $clog2(SampleDepth);

  localparam int unsigned FftStages = FftLog2N;
  localparam int unsigned RawSampleW = SampleWordW / 2;             // one of I or Q from the radio
  // {re, im} RAM word, 1 bit growth both components per stage 
  // hann window saves 1 bit
  localparam int unsigned FftMaxGrowth = 2 * (FftStages + RawSampleW); 

  // Frames the FFT works on at once: one RAM bank + one butterfly per lane
  // This is a hardware choice, not from the recording; SampleFrames should be a multiple of it or itll break
  localparam int unsigned FftLanes = 4;

  // ARM window into the power bram (Avalon word address, 2^18 words = 1 MB of the lightweight bridge)
  // lower half = power words in {frame, bin} order, upper half = status registers
  // fixed so the ARM reader knows where the registers are without knowing SampleDepth
  localparam int unsigned AvalonAddrW = 18;

  // one work RAM word: {re, im}, each FftMaxGrowth/2 bits
  typedef struct packed {
    logic signed [FftMaxGrowth/2-1:0] re;
    logic signed [FftMaxGrowth/2-1:0] im;
  } cplx_t;

endpackage : dsp_pkg
/* verilator lint_on UNUSEDPARAM */
