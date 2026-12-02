module fft_butterfly
  import dsp_pkg::*; (
    input logic [SampleWordW-1:0] twiddle,
    input logic [SampleWordW-1:0] a,
    input logic [SampleWordW-1:0] b,
    output logic [SampleWordW-1:0] result_a, //to write back to a
    output logic [SampleWordW-1:0] result_b //to write back to b
);
    assign result_a = a + b;
    assign result_b = a - twiddle * b;
endmodule : fft_butterfly