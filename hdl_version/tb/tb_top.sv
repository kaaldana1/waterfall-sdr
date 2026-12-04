//------------------------------------------------------------------------------
// File        : tb/tb_top.sv
// Description : Whole-pipeline testbench on the recorded (or synthetic) samples:
//               hann_rom -> loader -> dual_port_ram -> fft_controller -> power_spectrum
//               -> power_bram -> Avalon read, the same path the ARM uses.
//
//   1. resets top and lets the LOAD -> FFT -> FLUSH -> DONE state machine run
//   2. after every LOAD, checks each RAM bank against hann.hex: word n of the frame
//      must sit at bit-reversed address, sign extended to {re, im}
//   3. taps power_spectrum's write strobe and records every (frame, bin) it
//      produces, checking each one is written exactly once
//   4. at DONE, reads the power_bram registers and every power word over Avalon
//      and checks they match the tap (catches address-map / lane mix-ups)
//   5. writes sim/build/rtl_power.txt  "frame bin re im power"  (for compare.py)
//             sim/build/rtl_power.hex  one power word per line, frame-major
//             sim/build/waterfall.bin  little-endian uint32 rows, same format
//                                      arm/waterfall_read writes, so
//                                      ./build/waterfall --fpga-file can show it
//   Sizes and hex files come from sample_cfg.svh through dsp_pkg; nothing is hard coded.
// Run         : make pipeline            (radio samples, CFG_DIR=../output)
//               make vectors pipeline CFG_DIR=sim/vectors   (synthetic tone)
//------------------------------------------------------------------------------
`timescale 1ns / 1ps
`include "sample_cfg.svh"

module tb_top;
  import dsp_pkg::*;

  localparam int CompW   = FftMaxGrowth / 2;
  localparam int Batches = (SampleFrames + FftLanes - 1) / FftLanes;
  localparam int Total   = SampleFrames * FftN;
  localparam int LaneW   = $clog2(FftLanes);
  // LOAD + FFT + FLUSH per batch, with lots of slack
  localparam int FftCycles  = 2 * (FftN / 2) * FftLog2N + 2;
  localparam int MaxCycles  = 4 * Batches * (FftN * FftLanes + FftCycles + FftN + 16) + 1000;

  localparam logic [1:0] S_LOAD = 2'd0, S_FFT = 2'd1, S_FLUSH = 2'd2, S_DONE = 2'd3;

  logic clk = 0;
  logic rst = 1;
  logic [AvalonAddrW-1:0] avs_address = '0;
  logic avs_read = 0;
  logic [31:0] avs_readdata;
  logic avs_readdatavalid, avs_waitrequest;

  always #5 clk = ~clk; // 100 MHz

  top dut (.clk, .rst, .avs_address, .avs_read, .avs_readdata, .avs_readdatavalid, .avs_waitrequest);

  // ---------------------------------------------------------------- reference input
  logic [SampleWordW-1:0] hann_mem [SampleDepth];
  initial $readmemh(`SAMPLE_HANN_HEX_FILE, hann_mem);

  // ---------------------------------------------------------------- bookkeeping
  logic [1:0] state, prev_state;
  assign state = dut.current_state;

  int batch = 0;           // batches finished (FLUSH -> next state)
  int cycles = 0;
  int load_cycles = 0, fft_cycles = 0, flush_cycles = 0;
  int errors = 0;

  // what power_spectrum produced (tap), and what the ARM would read back (avalon)
  longint unsigned tap_power [Total];
  int              tap_re    [Total];
  int              tap_im    [Total];
  int              tap_count [Total];
  logic [31:0]     bus_power [Total];

  always_ff @(posedge clk) begin
    prev_state <= state;
    if (!rst) begin
      cycles <= cycles + 1;
      case (state)
        S_LOAD:  load_cycles  <= load_cycles + 1;
        S_FFT:   fft_cycles   <= fft_cycles + 1;
        S_FLUSH: flush_cycles <= flush_cycles + 1;
        default: ;
      endcase
      if (prev_state == S_FLUSH && state != S_FLUSH) batch <= batch + 1;
    end
  end

  // ---------------------------------------------------------------- per-lane checks
  function automatic logic [FftLog2N-1:0] bitrev(input logic [FftLog2N-1:0] v);
    for (int b = 0; b < FftLog2N; b++) bitrev[b] = v[FftLog2N-1-b];
  endfunction

  // what the loader should have put in the RAM for word n of a frame: {sext(I), sext(Q)}
  function automatic logic [FftMaxGrowth-1:0] expected_ram_word(input int frame, input int n);
    logic [SampleWordW-1:0] w;
    logic signed [SampleWordW/2-1:0] i8, q8;
    logic signed [CompW-1:0] re_x, im_x;
    w = hann_mem[frame * FftN + n];
    i8 = w[SampleWordW-1:SampleWordW/2];
    q8 = w[SampleWordW/2-1:0];
    re_x = i8;
    im_x = q8;
    return {re_x, im_x};
  endfunction

  task automatic record_power(input int frame, input int bin, input longint unsigned p,
                              input logic signed [CompW-1:0] re_v, input logic signed [CompW-1:0] im_v);
    automatic int i = frame * FftN + bin;
    automatic longint r = re_v;
    automatic longint q = im_v;
    automatic longint expect_p = r * r + q * q;
    tap_power[i] = p;
    tap_re[i] = re_v;
    tap_im[i] = im_v;
    tap_count[i]++;
    // power_spectrum's own math, re^2 + im^2
    if (longint'(p) != expect_p) begin
      errors++;
      if (errors <= 20) $display("FAIL power: frame %0d bin %0d: %0d != %0d^2 + %0d^2", frame, bin, p, re_v, im_v);
    end
  endtask

  for (genvar l = 0; l < FftLanes; l++) begin : gen_lane
    int frame;
    logic [FftMaxGrowth-1:0] got, want;
    logic signed [CompW-1:0] re1, im1, re2, im2;

    assign frame = batch * FftLanes + l;
    assign re1 = dut.power.read_data_1[l][FftMaxGrowth-1:CompW];
    assign im1 = dut.power.read_data_1[l][CompW-1:0];
    assign re2 = dut.power.read_data_2[l][FftMaxGrowth-1:CompW];
    assign im2 = dut.power.read_data_2[l][CompW-1:0];

    // 2. RAM contents right after LOAD: frame word n at address bitrev(n)
    always @(posedge clk) begin
      if (!rst && prev_state == S_LOAD && state == S_FFT && frame < SampleFrames) begin
        for (int n = 0; n < FftN; n++) begin
          got = dut.ram.gen_banks[l].mem[bitrev(n)];
          want = expected_ram_word(frame, n);
          if (got !== want) begin
            errors++;
            if (errors <= 20)
              $display("FAIL load: frame %0d n %0d bank %0d addr %0d: RAM %h, expected %h", frame, n, l,
                       bitrev(n), got, want);
          end
        end
      end
    end

    // 3. tap the flush: bins 2*pair and 2*pair+1 of every lane each WRITE
    always @(posedge clk) begin
      if (!rst && state == S_FLUSH && dut.power.write_enable && frame < SampleFrames) begin
        record_power(frame, dut.power.address_1, dut.power.write_data_1[l], re1, im1);
        record_power(frame, dut.power.address_2, dut.power.write_data_2[l], re2, im2);
      end
    end
  end

  // ---------------------------------------------------------------- Avalon reads
  task automatic avs_read_word(input logic [AvalonAddrW-1:0] addr, output logic [31:0] data);
    @(negedge clk);
    avs_address = addr;
    avs_read = 1;
    @(negedge clk);
    avs_read = 0;
    if (avs_waitrequest) begin errors++; $display("FAIL avalon: waitrequest high"); end
    if (!avs_readdatavalid) begin errors++; $display("FAIL avalon: no readdatavalid one cycle after read"); end
    data = avs_readdata;
  endtask

  task automatic check_reg(input int offset, input string name, input longint expected);
    logic [31:0] v;
    avs_read_word(AvalonAddrW'(1) << (AvalonAddrW - 1) | AvalonAddrW'(offset), v);
    $display("  reg %-12s = %0d", name, v);
    if (v != expected) begin
      errors++;
      $display("FAIL reg %s: %0d, expected %0d", name, v, expected);
    end
  endtask

  // ---------------------------------------------------------------- main sequence
  int fd;
  int missing, duplicates, mismatches, overflow, word;
  logic [31:0] v;

  initial begin
    $display("tb_top: FftN=%0d frames=%0d lanes=%0d batches=%0d ComponentW=%0d", FftN, SampleFrames,
             FftLanes, Batches, CompW);
    $display("        hann: %s", `SAMPLE_HANN_HEX_FILE);
    if (SampleFrames % FftLanes != 0)
      $display("WARNING: SampleFrames (%0d) is not a multiple of FftLanes (%0d); the last batch is partial",
               SampleFrames, FftLanes);
    for (int i = 0; i < Total; i++) begin tap_count[i] = 0; tap_power[i] = 0; end

    repeat (5) @(posedge clk);
    rst = 0;

    // 1. run to DONE
    fork
      wait (state == S_DONE);
      begin
        repeat (MaxCycles) @(posedge clk);
        $display("FAIL timeout: still in state %0d after %0d cycles (batch %0d)", state, MaxCycles, batch);
        $fatal(1, "tb_top timeout");
      end
    join_any
    disable fork;
    repeat (3) @(posedge clk);

    $display("reached DONE after %0d cycles: LOAD %0d, FFT %0d, FLUSH %0d (per batch %0d / %0d / %0d)",
             cycles, load_cycles, fft_cycles, flush_cycles,
             load_cycles / Batches, fft_cycles / Batches, flush_cycles / Batches);
    if (batch != Batches) begin
      errors++;
      $display("FAIL: ran %0d batches, expected %0d", batch, Batches);
    end

    // 3. every (frame, bin) written exactly once
    missing = 0; duplicates = 0; overflow = 0;
    for (int i = 0; i < Total; i++) begin
      if (tap_count[i] == 0) missing++;
      if (tap_count[i] > 1) duplicates++;
      if (tap_power[i] > 64'hFFFF_FFFF) overflow++;
    end
    if (missing || duplicates) begin
      errors++;
      $display("FAIL flush coverage: %0d bins never written, %0d written more than once", missing, duplicates);
    end
    if (overflow) $display("WARNING: %0d powers exceed 32 bits and are truncated by power_bram", overflow);

    // 4. power_bram over Avalon
    $display("power_bram registers:");
    check_reg(0, "STATUS", 1);
    check_reg(1, "FRAMES", SampleFrames);
    check_reg(2, "BINS", FftN);
    check_reg(3, "LANES", FftLanes);
    check_reg(4, "ROWS_WRITTEN", Batches * FftN / 2);

    mismatches = 0;
    for (int f = 0; f < SampleFrames; f++) begin
      for (int k = 0; k < FftN; k++) begin
        // word = (batch * FftN + bin) * FftLanes + lane
        word = ((f / FftLanes) * FftN + k) * FftLanes + (f % FftLanes);
        avs_read_word(AvalonAddrW'(word), v);
        bus_power[f * FftN + k] = v;
        if (v !== tap_power[f * FftN + k][31:0]) begin
          mismatches++;
          if (mismatches <= 10)
            $display("FAIL avalon: frame %0d bin %0d word %0d: read %0d, flush wrote %0d", f, k, word, v,
                     tap_power[f * FftN + k]);
        end
      end
    end
    if (mismatches) begin
      errors++;
      $display("FAIL avalon readback: %0d of %0d words differ from what the flush wrote", mismatches, Total);
    end else
      $display("avalon readback: all %0d power words match the flush", Total);

    // 5. dumps
    fd = $fopen("rtl_power.txt", "w");
    $fdisplay(fd, "# frame bin re im power   (tb_top, %0d-point FFT, %0d frames)", FftN, SampleFrames);
    for (int f = 0; f < SampleFrames; f++)
      for (int k = 0; k < FftN; k++)
        $fdisplay(fd, "%0d %0d %0d %0d %0d", f, k, tap_re[f * FftN + k], tap_im[f * FftN + k],
                  bus_power[f * FftN + k]);
    $fclose(fd);
    $writememh("rtl_power.hex", bus_power);
    fd = $fopen("waterfall.bin", "wb");
    for (int i = 0; i < Total; i++)
      $fwrite(fd, "%c%c%c%c", bus_power[i][7:0], bus_power[i][15:8], bus_power[i][23:16], bus_power[i][31:24]);
    $fclose(fd);
    $display("wrote rtl_power.txt, rtl_power.hex, waterfall.bin");

    if (errors == 0) $display("PASS tb_top: pipeline ran %0d frames, all checks passed", SampleFrames);
    else $fatal(1, "FAIL tb_top: %0d errors", errors);
    $finish;
  end

  // optional waves: make pipeline WAVES=1
  initial if ($test$plusargs("waves")) begin
    $dumpfile("tb_top.vcd");
    $dumpvars(0, tb_top);
  end
endmodule : tb_top
