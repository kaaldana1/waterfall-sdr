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
// Run         : make butterfly
//------------------------------------------------------------------------------
`timescale 1ns / 1ps

module tb_fft_butterfly;
  import dsp_pkg::*;

  localparam int CompW = FftMaxGrowth / 2;
  localparam int TwW   = TwiddleWordW / 2;
  localparam int Frac  = TwW - 1;
  localparam int NumRandom = 5000;

  logic [TwiddleWordW-1:0] twiddle;
  logic [FftMaxGrowth-1:0] complex_a, complex_b, result_a_out, result_b_out;

  fft_butterfly dut (.twiddle, .complex_a, .complex_b, .result_a_out, .result_b_out);

  int errors = 0;
  int checks = 0;

  function automatic logic [FftMaxGrowth-1:0] pack_c(input longint re, input longint im);
    logic [CompW-1:0] r, i;
    r = re[CompW-1:0];
    i = im[CompW-1:0];
    return {r, i};
  endfunction

  function automatic logic [TwiddleWordW-1:0] pack_w(input int re, input int im);
    logic [TwW-1:0] r, i;
    r = re[TwW-1:0];
    i = im[TwW-1:0];
    return {r, i};
  endfunction

  function automatic longint s_re(input logic [FftMaxGrowth-1:0] w);
    logic signed [CompW-1:0] v;
    v = w[FftMaxGrowth-1:CompW];
    return longint'(v);
  endfunction

  function automatic longint s_im(input logic [FftMaxGrowth-1:0] w);
    logic signed [CompW-1:0] v;
    v = w[CompW-1:0];
    return longint'(v);
  endfunction

  // wrap to a signed CompW-bit value (what the RTL's truncation does)
  function automatic longint wrap(input longint v);
    logic signed [CompW-1:0] t;
    t = v[CompW-1:0];
    return longint'(t);
  endfunction

  // integer model, mirrors scripts/fft_model.py butterfly()
  task automatic model(input longint ar, ai, br, bi, input int wr, wi,
                       output longint xr, xi, yr, yi);
    longint tr, ti;
    tr = (br * wr - bi * wi + (1 <<< (Frac - 1))) >>> Frac;
    ti = (br * wi + bi * wr + (1 <<< (Frac - 1))) >>> Frac;
    xr = wrap(ar + tr);
    xi = wrap(ai + ti);
    yr = wrap(ar - tr);
    yi = wrap(ai - ti);
  endtask

  task automatic apply_and_check(input string name, input longint ar, ai, br, bi, input int wr, wi);
    longint xr, xi, yr, yi;
    complex_a = pack_c(ar, ai);
    complex_b = pack_c(br, bi);
    twiddle   = pack_w(wr, wi);
    #1;
    model(ar, ai, br, bi, wr, wi, xr, xi, yr, yi);
    checks++;
    if (s_re(result_a_out) !== xr || s_im(result_a_out) !== xi ||
        s_re(result_b_out) !== yr || s_im(result_b_out) !== yi) begin
      errors++;
      if (errors <= 20)
        $display("FAIL %s: A=(%0d,%0d) B=(%0d,%0d) W=(%0d,%0d) -> A'=(%0d,%0d) B'=(%0d,%0d), expected A'=(%0d,%0d) B'=(%0d,%0d)",
                 name, ar, ai, br, bi, wr, wi,
                 s_re(result_a_out), s_im(result_a_out), s_re(result_b_out), s_im(result_b_out),
                 xr, xi, yr, yi);
    end
  endtask

  // directed case with a hand-worked answer, independent of model()
  task automatic expect_exact(input string name, input longint ar, ai, br, bi, input int wr, wi,
                              input longint xr, xi, yr, yi);
    complex_a = pack_c(ar, ai);
    complex_b = pack_c(br, bi);
    twiddle   = pack_w(wr, wi);
    #1;
    checks++;
    if (s_re(result_a_out) !== xr || s_im(result_a_out) !== xi ||
        s_re(result_b_out) !== yr || s_im(result_b_out) !== yi) begin
      errors++;
      $display("FAIL %s: got A'=(%0d,%0d) B'=(%0d,%0d), expected A'=(%0d,%0d) B'=(%0d,%0d)", name,
               s_re(result_a_out), s_im(result_a_out), s_re(result_b_out), s_im(result_b_out),
               xr, xi, yr, yi);
    end
  endtask

  longint ar, ai, br, bi;
  int wr, wi;
  real ang, max_err, err, fr, fi;
  longint xr, xi, yr, yi;
  longint lim;

  initial begin
    $display("tb_fft_butterfly: FftN=%0d ComponentW=%0d TwiddleW=%0d (Q1.%0d)", FftN, CompW, TwW, Frac);

    // ---- 1. directed -------------------------------------------------------
    // W = 0: B is ignored, both outputs are A
    expect_exact("W=0",             100, -50,  77, 33,     0,    0,   100, -50, 100, -50);
    // W = -1 (Q1.7 0x80 = -1.0 exactly): t = -B
    expect_exact("W=-1",            100,  20,  30, -40, -128,    0,    70,  60, 130, -20);
    // W = -j (0, -128): B*(-j) = (bi, -br) = (-40, -30)
    expect_exact("W=-j",            100,  20,  30, -40,    0, -128,    60, -10, 140,  50);
    // W^0 as stored = 127/128: 128 * 127/128 = 127 -> (+64)>>>7 rounds 127 -> 127
    expect_exact("W0 gain 127/128",   0,   0, 128,   0,  127,    0,   127,   0, -127,   0);
    // rounding: B = 1, W = 127 -> (127 + 64) >>> 7 = 1
    expect_exact("round up",          0,   0,   1,   0,  127,    0,     1,   0,  -1,   0);
    // rounding of negatives: B = -1, W = 127 -> (-127 + 64) >>> 7 = -1
    expect_exact("round neg",         0,   0,  -1,   0,  127,    0,    -1,   0,   1,   0);
    // half way: B = 1, W = 64 (0.5) -> (64 + 64) >>> 7 = 1 (rounds half up)
    expect_exact("half up",           0,   0,   1,   0,   64,    0,     1,   0,  -1,   0);
    // half way negative: B = -1, W = 64 -> (-64 + 64) >>> 7 = 0 (half rounds toward +inf)
    expect_exact("half neg",          0,   0,  -1,   0,   64,    0,     0,   0,   0,   0);

    // ---- 2. random against the integer model -------------------------------
    // keep |A| + |B| inside CompW bits most of the time, but also hit the edges
    lim = (64'sd1 <<< (CompW - 1)) - 1;
    for (int n = 0; n < NumRandom; n++) begin
      if (n % 10 == 0) begin // full-range values, exercises the wrap
        ar = $signed($urandom) % (lim + 1); ai = $signed($urandom) % (lim + 1);
        br = $signed($urandom) % (lim + 1); bi = $signed($urandom) % (lim + 1);
      end else begin
        ar = $signed($urandom) % (lim / 2); ai = $signed($urandom) % (lim / 2);
        br = $signed($urandom) % (lim / 2); bi = $signed($urandom) % (lim / 2);
      end
      wr = $signed($urandom) % 128; wi = $signed($urandom) % 128;
      if (n % 7 == 0) wr = -128;
      apply_and_check($sformatf("random #%0d", n), ar, ai, br, bi, wr, wi);
    end

    // ---- 3. model vs real math with the real twiddles ----------------------
    // same quantization as generate_twiddle_lut: round(x * 128), clamp to 127
    max_err = 0.0;
    for (int k = 0; k < FftN / 2; k++) begin
      ang = 2.0 * 3.14159265358979 * k / FftN;
      wr = $rtoi($floor($cos(ang) * 128.0 + 0.5)); if (wr > 127) wr = 127;
      wi = $rtoi($floor(-$sin(ang) * 128.0 + 0.5)); if (wi > 127) wi = 127;
      for (int r = 0; r < 20; r++) begin
        // |A| + sqrt(2)|B| must stay inside CompW bits here, or the wrap dominates the error
        ar = $signed($urandom) % (lim / 4); ai = $signed($urandom) % (lim / 4);
        br = $signed($urandom) % (lim / 4); bi = $signed($urandom) % (lim / 4);
        apply_and_check($sformatf("twiddle k=%0d", k), ar, ai, br, bi, wr, wi);
        // A' against A + B * e^{-j ang} in real numbers
        fr = ar + br * $cos(ang) + bi * $sin(ang);
        fi = ai + bi * $cos(ang) - br * $sin(ang);
        err = (s_re(result_a_out) - fr); if (err < 0) err = -err;
        if (err > max_err) max_err = err;
        err = (s_im(result_a_out) - fi); if (err < 0) err = -err;
        if (err > max_err) max_err = err;
      end
    end
    // Q1.7 twiddles are only 8 bits, so |B| * (1/256) is the expected size of the error
    $display("info: worst |A' - exact| over all %0d twiddles = %0.1f LSB (inputs up to %0d, Q1.7 step = 1/128)",
             FftN / 2, max_err, lim / 4);

    if (errors == 0) $display("PASS tb_fft_butterfly: %0d checks", checks);
    else $fatal(1, "FAIL tb_fft_butterfly: %0d of %0d checks failed", errors, checks);
    $finish;
  end
endmodule : tb_fft_butterfly
