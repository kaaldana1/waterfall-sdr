//------------------------------------------------------------------------------
// File        : tb/tb_smoke.sv
// Description : Toolchain smoke test: proves the package resolves in the
//               simulator, linter, and editor. Replace with real testbenches.
//------------------------------------------------------------------------------
`timescale 1ns / 1ps

module tb_smoke;
  import dsp_pkg::*;

  cplx_t sample;

  initial begin
    sample.re = 1;
    sample.im = -1;
    $display("dsp_pkg: FftN=%0d log2=%0d FftMaxGrowth=%0d sample=(%0d,%0d)", FftN, FftLog2N, FftMaxGrowth,
             sample.re, sample.im);
    $finish;
  end
endmodule : tb_smoke
