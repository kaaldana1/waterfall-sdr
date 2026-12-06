//------------------------------------------------------------------------------
// File        : tb/tb_fft_butterfly.sv
// Description : Unit test for fft_butterfly (combinational).
//               A' = A + round(B * W), B' = A - round(B * W) with W in signed Q1.7,
//               round = (+64) >>> 7, results truncated to ComponentW like the RTL.
//               1. directed vectors with hand-worked answers
//               2. random vectors against an integer model of the same arithmetic
//               3. sanity check of the model against real-valued math (error <= ~1 LSB
//                  from rounding, plus the 127/128 gain of the Q1.7 "1.0")
//               Widths come from dsp_pkg, so it follows FftN.
// Run         : sim/questa:  set TB tb_fft_butterfly; do run.do
//------------------------------------------------------------------------------
`timescale 1ns / 1ps

module tb_fft_butterfly;
  import dsp_pkg::*;

  // same names as fft_butterfly
  localparam int ComponentW         = FftMaxGrowth / 2;
  localparam int TwiddleComponentW  = TwiddleWordW / 2;
  localparam int TwiddleFractionalW = TwiddleComponentW - 1;
  localparam int RandomVectors      = 5000;

  logic [TwiddleWordW-1:0] twiddle;
  logic [FftMaxGrowth-1:0] complex_a, complex_b, result_a_out, result_b_out;

  fft_butterfly dut (.twiddle, .complex_a, .complex_b, .result_a_out, .result_b_out);

  int errors = 0;
  int checks = 0;

  function automatic logic [FftMaxGrowth-1:0] pack_complex(input longint real_, input longint imag);
    logic [ComponentW-1:0] real_bits, imag_bits;
    real_bits = real_[ComponentW-1:0];
    imag_bits = imag[ComponentW-1:0];
    return {real_bits, imag_bits};
  endfunction

  function automatic logic [TwiddleWordW-1:0] pack_twiddle(input int real_, input int imag);
    logic [TwiddleComponentW-1:0] real_bits, imag_bits;
    real_bits = real_[TwiddleComponentW-1:0];
    imag_bits = imag[TwiddleComponentW-1:0];
    return {real_bits, imag_bits};
  endfunction

  function automatic longint signed_real(input logic [FftMaxGrowth-1:0] complex_word);
    logic signed [ComponentW-1:0] component;
    component = complex_word[FftMaxGrowth-1:ComponentW];
    return longint'(component);
  endfunction

  function automatic longint signed_imag(input logic [FftMaxGrowth-1:0] complex_word);
    logic signed [ComponentW-1:0] component;
    component = complex_word[ComponentW-1:0];
    return longint'(component);
  endfunction

  // wrap to a signed ComponentW-bit value (what the RTL's truncation does)
  function automatic longint wrap_to_component(input longint value);
    logic signed [ComponentW-1:0] wrapped;
    wrapped = value[ComponentW-1:0];
    return longint'(wrapped);
  endfunction

  // integer model of the same arithmetic as fft_butterfly
  task automatic butterfly_model(input longint real_a, imag_a, real_b, imag_b,
                                 input int real_twiddle, imag_twiddle,
                                 output longint expected_real_a, expected_imag_a,
                                                expected_real_b, expected_imag_b);
    longint real_t, imag_t;
    real_t = (real_b * real_twiddle - imag_b * imag_twiddle + (1 <<< (TwiddleFractionalW - 1))) >>> TwiddleFractionalW;
    imag_t = (real_b * imag_twiddle + imag_b * real_twiddle + (1 <<< (TwiddleFractionalW - 1))) >>> TwiddleFractionalW;
    expected_real_a = wrap_to_component(real_a + real_t);
    expected_imag_a = wrap_to_component(imag_a + imag_t);
    expected_real_b = wrap_to_component(real_a - real_t);
    expected_imag_b = wrap_to_component(imag_a - imag_t);
  endtask

  task automatic apply_and_check(input string test_name, input longint real_a, imag_a, real_b, imag_b,
                                 input int real_twiddle, imag_twiddle);
    longint expected_real_a, expected_imag_a, expected_real_b, expected_imag_b;
    complex_a = pack_complex(real_a, imag_a);
    complex_b = pack_complex(real_b, imag_b);
    twiddle   = pack_twiddle(real_twiddle, imag_twiddle);
    #1;
    butterfly_model(real_a, imag_a, real_b, imag_b, real_twiddle, imag_twiddle,
                    expected_real_a, expected_imag_a, expected_real_b, expected_imag_b);
    checks++;
    if (signed_real(result_a_out) !== expected_real_a || signed_imag(result_a_out) !== expected_imag_a ||
        signed_real(result_b_out) !== expected_real_b || signed_imag(result_b_out) !== expected_imag_b) begin
      errors++;
      if (errors <= 20)
        $display("FAIL %s: A=(%0d,%0d) B=(%0d,%0d) W=(%0d,%0d) -> A'=(%0d,%0d) B'=(%0d,%0d), expected A'=(%0d,%0d) B'=(%0d,%0d)",
                 test_name, real_a, imag_a, real_b, imag_b, real_twiddle, imag_twiddle,
                 signed_real(result_a_out), signed_imag(result_a_out),
                 signed_real(result_b_out), signed_imag(result_b_out),
                 expected_real_a, expected_imag_a, expected_real_b, expected_imag_b);
    end
  endtask

  // directed case with a hand-worked answer, independent of butterfly_model()
  task automatic expect_exact(input string test_name, input longint real_a, imag_a, real_b, imag_b,
                              input int real_twiddle, imag_twiddle,
                              input longint expected_real_a, expected_imag_a, expected_real_b, expected_imag_b);
    complex_a = pack_complex(real_a, imag_a);
    complex_b = pack_complex(real_b, imag_b);
    twiddle   = pack_twiddle(real_twiddle, imag_twiddle);
    #1;
    checks++;
    if (signed_real(result_a_out) !== expected_real_a || signed_imag(result_a_out) !== expected_imag_a ||
        signed_real(result_b_out) !== expected_real_b || signed_imag(result_b_out) !== expected_imag_b) begin
      errors++;
      $display("FAIL %s: got A'=(%0d,%0d) B'=(%0d,%0d), expected A'=(%0d,%0d) B'=(%0d,%0d)", test_name,
               signed_real(result_a_out), signed_imag(result_a_out),
               signed_real(result_b_out), signed_imag(result_b_out),
               expected_real_a, expected_imag_a, expected_real_b, expected_imag_b);
    end
  endtask

  longint real_a, imag_a, real_b, imag_b;
  int real_twiddle, imag_twiddle;
  real angle, max_error, error, exact_real_a, exact_imag_a;
  longint component_limit;

  initial begin
    $display("tb_fft_butterfly: FftN=%0d ComponentW=%0d TwiddleComponentW=%0d (Q1.%0d)", FftN, ComponentW,
             TwiddleComponentW, TwiddleFractionalW);

    // ---- 1. directed -------------------------------------------------------
    //                               A            B            W              A'          B'
    // W = 0: B is ignored, both outputs are A
    expect_exact("W=0",             100, -50,  77, 33,     0,    0,   100, -50, 100, -50);
    // W = -1 (Q1.7 0x80 = -1.0 exactly): t = -B
    expect_exact("W=-1",            100,  20,  30, -40, -128,    0,    70,  60, 130, -20);
    // W = -j (0, -128): B*(-j) = (imag_b, -real_b) = (-40, -30)
    expect_exact("W=-j",            100,  20,  30, -40,    0, -128,    60, -10, 140,  50);
    // W^0 as stored = 127/128: 128 * 127/128 = 127 -> (+64)>>>7 rounds 127 -> 127
    expect_exact("W0 gain 127/128",   0,   0, 128,   0,  127,    0,   127,   0, -127,   0);
    // rounding: B = 1, W = 127 -> (127 + 64) >>> 7 = 1
    expect_exact("round up",          0,   0,   1,   0,  127,    0,     1,   0,  -1,   0);
    // rounding of negatives: B = -1, W = 127 -> (-127 + 64) >>> 7 = -1
    expect_exact("round negative",    0,   0,  -1,   0,  127,    0,    -1,   0,   1,   0);
    // half way: B = 1, W = 64 (0.5) -> (64 + 64) >>> 7 = 1 (rounds half up)
    expect_exact("half up",           0,   0,   1,   0,   64,    0,     1,   0,  -1,   0);
    // half way negative: B = -1, W = 64 -> (-64 + 64) >>> 7 = 0 (half rounds toward +inf)
    expect_exact("half negative",     0,   0,  -1,   0,   64,    0,     0,   0,   0,   0);

    // ---- 2. random against the integer model -------------------------------
    // keep |A| + |B| inside ComponentW bits most of the time, but also hit the edges
    component_limit = (64'sd1 <<< (ComponentW - 1)) - 1;
    for (int vector = 0; vector < RandomVectors; vector++) begin
      if (vector % 10 == 0) begin // full-range values, exercises the wrap
        real_a = $signed($urandom) % (component_limit + 1); imag_a = $signed($urandom) % (component_limit + 1);
        real_b = $signed($urandom) % (component_limit + 1); imag_b = $signed($urandom) % (component_limit + 1);
      end else begin
        real_a = $signed($urandom) % (component_limit / 2); imag_a = $signed($urandom) % (component_limit / 2);
        real_b = $signed($urandom) % (component_limit / 2); imag_b = $signed($urandom) % (component_limit / 2);
      end
      real_twiddle = $signed($urandom) % 128; imag_twiddle = $signed($urandom) % 128;
      if (vector % 7 == 0) real_twiddle = -128;
      apply_and_check($sformatf("random #%0d", vector), real_a, imag_a, real_b, imag_b, real_twiddle, imag_twiddle);
    end

    // ---- 3. model vs real math with the real twiddles ----------------------
    // same quantization as generate_twiddle_lut: round(x * 128), clamp to 127
    max_error = 0.0;
    for (int twiddle_index = 0; twiddle_index < FftN / 2; twiddle_index++) begin
      angle = 2.0 * 3.14159265358979 * twiddle_index / FftN;
      real_twiddle = $rtoi($floor($cos(angle) * 128.0 + 0.5));  if (real_twiddle > 127) real_twiddle = 127;
      imag_twiddle = $rtoi($floor(-$sin(angle) * 128.0 + 0.5)); if (imag_twiddle > 127) imag_twiddle = 127;
      for (int trial = 0; trial < 20; trial++) begin
        // |A| + sqrt(2)|B| must stay inside ComponentW bits here, or the wrap dominates the error
        real_a = $signed($urandom) % (component_limit / 4); imag_a = $signed($urandom) % (component_limit / 4);
        real_b = $signed($urandom) % (component_limit / 4); imag_b = $signed($urandom) % (component_limit / 4);
        apply_and_check($sformatf("twiddle k=%0d", twiddle_index), real_a, imag_a, real_b, imag_b,
                        real_twiddle, imag_twiddle);
        // A' against A + B * e^{-j angle} in real numbers
        exact_real_a = real_a + real_b * $cos(angle) + imag_b * $sin(angle);
        exact_imag_a = imag_a + imag_b * $cos(angle) - real_b * $sin(angle);
        error = (signed_real(result_a_out) - exact_real_a); if (error < 0) error = -error;
        if (error > max_error) max_error = error;
        error = (signed_imag(result_a_out) - exact_imag_a); if (error < 0) error = -error;
        if (error > max_error) max_error = error;
      end
    end
    // Q1.7 twiddles are only 8 bits, so |B| * (1/256) is the expected size of the error
    $display("info: worst |A' - exact| over all %0d twiddles = %0.1f LSB (inputs up to %0d, Q1.7 step = 1/128)",
             FftN / 2, max_error, component_limit / 4);

    if (errors == 0) $display("PASS tb_fft_butterfly: %0d checks", checks);
    else $fatal(1, "FAIL tb_fft_butterfly: %0d of %0d checks failed", errors, checks);
    $finish;
  end
endmodule : tb_fft_butterfly
