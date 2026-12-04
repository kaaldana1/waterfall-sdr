/*
Of the three methods discussed here:
https://medium.com/@pqshedy33/method-for-calculating-the-sine-and-cosine-values-of-angles-in-fpga-56296e34b991
I am doing method 1

Precompute the twiddles 
itll be a 128-word file for a 256 point fft since
the arrows on one half of the circle are exactly 
the first half pointing the opposite way
W^4 = -W^0
*/

// will need to update this and c program to adjust
// twiddle width for larger fft points
// 8 bit allows 500 distinct 8-bit arrows

// address = twiddle_index: which arrow W^p, p = 0 .. FftN/2 - 1
// data = {re[7:0], im[7:0]} signed Q1.7, im already holds -sin
`include "sample_cfg.svh"

module fft_twiddle_rom
  import dsp_pkg::*; (
    input logic clk,
    input logic [FftLog2N-2:0] address,
    output logic [TwiddleWordW-1:0] data
);
    logic [TwiddleWordW-1:0] mem[FftN/2];

    initial $readmemh(`SAMPLE_TWIDDLE_HEX_FILE, mem);

    always_ff @(posedge clk) data <= mem[address];
endmodule : fft_twiddle_rom