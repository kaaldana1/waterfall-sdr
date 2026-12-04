module fft_butterfly
  import dsp_pkg::*; (
    input logic [TwiddleWordW-1:0] twiddle,
    input logic [FftMaxGrowth-1:0] complex_a,
    input logic [FftMaxGrowth-1:0] complex_b,
    output logic [FftMaxGrowth-1:0] result_a_out, //to write back to a
    output logic [FftMaxGrowth-1:0] result_b_out //to write back to b
);
    localparam TwiddleComponentW = TwiddleWordW / 2;
    localparam TwiddleFractionalW = TwiddleComponentW - 1;
    localparam ComponentW = FftMaxGrowth / 2;

    // Q16.0 if ComponentW = 16
    logic signed [ComponentW-1:0] real_a, real_b, imag_a, imag_b;

    // Q1.7 for W
    logic signed [TwiddleComponentW-1:0] real_twiddle, imag_twiddle;

    // Q17.7, or 24 bits, for B * W
    logic signed [(ComponentW + TwiddleComponentW)-1:0]
                  real_product_b_twiddle, imag_product_b_twiddle,
                  ri_product_b_twiddle, ir_product_b_twiddle;

    // Q18.7 for re_product - im_product
    localparam SumW = ComponentW + TwiddleComponentW + 1;
    logic signed [SumW-1:0] real_unrounded_t, imag_unrounded_t;
    
    // Q18.0 for rounding (adding 0.5 and removing fraction bits)
    logic signed [(SumW - TwiddleFractionalW) - 1:0]
                  real_t, imag_t;
    
    // Q19.0 for results sum of A.re/im - t.re/im and A.re + t.re/im
    logic signed [((SumW - TwiddleFractionalW) + 1) - 1:0]
                  result_real_a, result_imag_a, result_real_b, result_imag_b;


    assign real_a = complex_a[FftMaxGrowth-1:ComponentW];
    assign real_b = complex_b[FftMaxGrowth-1:ComponentW];
    assign real_twiddle = twiddle[TwiddleWordW-1:TwiddleWordW/2];

    assign imag_a = complex_a[ComponentW-1:0];
    assign imag_b = complex_b[ComponentW-1:0];
    assign imag_twiddle = twiddle[TwiddleWordW/2-1:0];

    // Q16 * Q1.7 -> Q17.7 or 24 bits
    assign real_product_b_twiddle = real_b * real_twiddle;
    assign imag_product_b_twiddle = imag_b * imag_twiddle;
    assign ri_product_b_twiddle = real_b * imag_twiddle;
    assign ir_product_b_twiddle = imag_b * real_twiddle;

    assign real_unrounded_t = real_product_b_twiddle - imag_product_b_twiddle;
    assign imag_unrounded_t = ri_product_b_twiddle + ir_product_b_twiddle;

    assign real_t = (real_unrounded_t + SumW'(64)) >>> TwiddleFractionalW;
    assign imag_t = (imag_unrounded_t + SumW'(64)) >>> TwiddleFractionalW;

    assign result_real_a = real_a + real_t;
    assign result_imag_a = imag_a + imag_t;
    assign result_real_b = real_a - real_t;
    assign result_imag_b = imag_a - imag_t;

    assign result_a_out = {result_real_a[(FftMaxGrowth/2)-1:0], result_imag_a[(FftMaxGrowth/2)-1:0]};
    assign result_b_out = {result_real_b[(FftMaxGrowth/2)-1:0], result_imag_b[(FftMaxGrowth/2)-1:0]};

endmodule : fft_butterfly