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
//   5. writes rtl_power.txt  "frame bin re im power"  (for compare.py)
//             rtl_power.hex  one power word per line, frame-major
//             waterfall.bin  little-endian uint32 rows, same format
//                            arm/waterfall_read writes, so
//                            ./build/waterfall --fpga-file can show it
//   Sizes and hex files come from sample_cfg.svh through dsp_pkg; nothing is hard coded.
// Run         : sim/questa:  do run.do                                  (synthetic, ../vectors)
//                            set CFG_DIR ../../../output; do run.do     (radio samples)
//------------------------------------------------------------------------------
`timescale 1ns / 1ps
`include "sample_cfg.svh"

module tb_top;
  import dsp_pkg::*;

  localparam int ComponentW = FftMaxGrowth / 2;
  localparam int Batches    = (SampleFrames + FftLanes - 1) / FftLanes;
  localparam int TotalBins  = SampleFrames * FftN;
  localparam int LaneW      = $clog2(FftLanes);
  // LOAD + FFT + FLUSH per batch, with lots of slack
  localparam int FftCycles  = 2 * (FftN / 2) * FftLog2N + 2;
  localparam int MaxCycles  = 4 * Batches * (FftN * FftLanes + FftCycles + FftN + 16) + 1000;

  // same encoding as top's state enum
  localparam logic [1:0] LOAD = 2'd0, FFT = 2'd1, FLUSH = 2'd2, DONE = 2'd3;

  logic clk = 0;
  logic rst = 1;
  logic [AvalonAddrW-1:0] avs_address = '0;
  logic avs_read = 0;
  logic [31:0] avs_readdata;
  logic avs_readdatavalid, avs_waitrequest;

  always #5 clk = ~clk; // 100 MHz

  top dut (.clk, .rst, .avs_address, .avs_read, .avs_readdata, .avs_readdatavalid, .avs_waitrequest);

  // ---------------------------------------------------------------- reference input
  logic [SampleWordW-1:0] hann_memory [SampleDepth];
  initial $readmemh(`SAMPLE_HANN_HEX_FILE, hann_memory);

  // ---------------------------------------------------------------- bookkeeping
  logic [1:0] state, previous_state;
  assign state = dut.current_state;

  int batch = 0;           // batches finished (FLUSH -> next state)
  int cycles = 0;
  int load_cycles = 0, fft_cycles = 0, flush_cycles = 0;
  int errors = 0;

  // what power_spectrum produced (tap), and what the ARM would read back (avalon)
  longint unsigned tap_power [TotalBins];
  int              tap_real  [TotalBins];
  int              tap_imag  [TotalBins];
  int              tap_count [TotalBins];
  logic [31:0]     bus_power [TotalBins];

  always_ff @(posedge clk) begin
    previous_state <= state;
    if (!rst) begin
      cycles <= cycles + 1;
      case (state)
        LOAD:  load_cycles  <= load_cycles + 1;
        FFT:   fft_cycles   <= fft_cycles + 1;
        FLUSH: flush_cycles <= flush_cycles + 1;
        default: ;
      endcase
      if (previous_state == FLUSH && state != FLUSH) batch <= batch + 1;
    end
  end

  // ---------------------------------------------------------------- per-lane checks
  function automatic logic [FftLog2N-1:0] bit_reverse(input logic [FftLog2N-1:0] address);
    for (int bit_index = 0; bit_index < FftLog2N; bit_index++) bit_reverse[bit_index] = address[FftLog2N-1-bit_index];
  endfunction

  // what the loader should have put in the RAM for sample n of a frame: {sign extended I, sign extended Q}
  function automatic logic [FftMaxGrowth-1:0] expected_ram_word(input int frame, input int sample_index);
    logic [SampleWordW-1:0] hann_word;
    logic signed [SampleWordW/2-1:0] raw_real, raw_imag;
    logic signed [ComponentW-1:0] real_extended, imag_extended;
    hann_word = hann_memory[frame * FftN + sample_index];
    raw_real = hann_word[SampleWordW-1:SampleWordW/2];
    raw_imag = hann_word[SampleWordW/2-1:0];
    real_extended = raw_real;
    imag_extended = raw_imag;
    return {real_extended, imag_extended};
  endfunction

  task automatic record_power(input int frame, input int bin, input longint unsigned power_value,
                              input logic signed [ComponentW-1:0] real_,
                              input logic signed [ComponentW-1:0] imag);
    automatic int bin_index = frame * FftN + bin;
    automatic longint real_wide = real_;
    automatic longint imag_wide = imag;
    automatic longint expected_power = real_wide * real_wide + imag_wide * imag_wide;
    tap_power[bin_index] = power_value;
    tap_real[bin_index] = real_;
    tap_imag[bin_index] = imag;
    tap_count[bin_index]++;
    // power_spectrum's own math, re^2 + im^2
    if (longint'(power_value) != expected_power) begin
      errors++;
      if (errors <= 20)
        $display("FAIL power: frame %0d bin %0d: %0d != %0d^2 + %0d^2", frame, bin, power_value, real_, imag);
    end
  endtask

  for (genvar lane = 0; lane < FftLanes; lane++) begin : gen_lane
    int frame;
    logic [FftMaxGrowth-1:0] ram_word, expected_word;
    logic signed [ComponentW-1:0] real_1, imag_1, real_2, imag_2;

    assign frame = batch * FftLanes + lane;
    assign real_1 = dut.power.read_data_1[lane][FftMaxGrowth-1:ComponentW];
    assign imag_1 = dut.power.read_data_1[lane][ComponentW-1:0];
    assign real_2 = dut.power.read_data_2[lane][FftMaxGrowth-1:ComponentW];
    assign imag_2 = dut.power.read_data_2[lane][ComponentW-1:0];

    // 2. RAM contents right after LOAD: frame sample n at address bit_reverse(n)
    always @(posedge clk) begin
      if (!rst && previous_state == LOAD && state == FFT && frame < SampleFrames) begin
        for (int sample_index = 0; sample_index < FftN; sample_index++) begin
          ram_word = dut.ram.gen_banks[lane].bank.mem[bit_reverse(sample_index)];
          expected_word = expected_ram_word(frame, sample_index);
          if (ram_word !== expected_word) begin
            errors++;
            if (errors <= 20)
              $display("FAIL load: frame %0d n %0d bank %0d address %0d: RAM %h, expected %h", frame,
                       sample_index, lane, bit_reverse(sample_index), ram_word, expected_word);
          end
        end
      end
    end

    // 3. tap the flush: bins 2*pair and 2*pair+1 of every lane each WRITE
    always @(posedge clk) begin
      if (!rst && state == FLUSH && dut.power.write_enable && frame < SampleFrames) begin
        record_power(frame, dut.power.address_1, dut.power.write_data_1[lane], real_1, imag_1);
        record_power(frame, dut.power.address_2, dut.power.write_data_2[lane], real_2, imag_2);
      end
    end
  end

  // ---------------------------------------------------------------- Avalon reads
  task automatic avalon_read_word(input logic [AvalonAddrW-1:0] address, output logic [31:0] data);
    @(negedge clk);
    avs_address = address;
    avs_read = 1;
    @(negedge clk);
    avs_read = 0;
    if (avs_waitrequest) begin errors++; $display("FAIL avalon: waitrequest high"); end
    if (!avs_readdatavalid) begin errors++; $display("FAIL avalon: no readdatavalid one cycle after read"); end
    data = avs_readdata;
  endtask

  task automatic check_register(input int offset, input string name, input longint expected);
    logic [31:0] read_value;
    avalon_read_word(AvalonAddrW'(1) << (AvalonAddrW - 1) | AvalonAddrW'(offset), read_value);
    $display("  register %-12s = %0d", name, read_value);
    if (read_value != expected) begin
      errors++;
      $display("FAIL register %s: %0d, expected %0d", name, read_value, expected);
    end
  endtask

  // ---------------------------------------------------------------- main sequence
  int file;
  int missing, duplicates, mismatches, overflow, word;
  logic [31:0] read_value;

  initial begin
    $display("tb_top: FftN=%0d frames=%0d lanes=%0d batches=%0d ComponentW=%0d", FftN, SampleFrames,
             FftLanes, Batches, ComponentW);
    $display("        hann: %s", `SAMPLE_HANN_HEX_FILE);
    if (SampleFrames % FftLanes != 0)
      $display("WARNING: SampleFrames (%0d) is not a multiple of FftLanes (%0d); the last batch is partial",
               SampleFrames, FftLanes);
    for (int bin_index = 0; bin_index < TotalBins; bin_index++) begin
      tap_count[bin_index] = 0;
      tap_power[bin_index] = 0;
    end

    repeat (5) @(posedge clk);
    rst = 0;

    // 1. run to DONE
    fork
      wait (state == DONE);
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
    for (int bin_index = 0; bin_index < TotalBins; bin_index++) begin
      if (tap_count[bin_index] == 0) missing++;
      if (tap_count[bin_index] > 1) duplicates++;
      if (tap_power[bin_index] > 64'hFFFF_FFFF) overflow++;
    end
    if (missing || duplicates) begin
      errors++;
      $display("FAIL flush coverage: %0d bins never written, %0d written more than once", missing, duplicates);
    end
    if (overflow) $display("WARNING: %0d powers exceed 32 bits and are truncated by power_bram", overflow);

    // 4. power_bram over Avalon
    $display("power_bram registers:");
    check_register(0, "STATUS", 1);
    check_register(1, "FRAMES", SampleFrames);
    check_register(2, "BINS", FftN);
    check_register(3, "LANES", FftLanes);
    check_register(4, "ROWS_WRITTEN", Batches * FftN / 2);

    mismatches = 0;
    for (int frame = 0; frame < SampleFrames; frame++) begin
      for (int bin = 0; bin < FftN; bin++) begin
        // word = (batch * FftN + bin) * FftLanes + lane
        word = ((frame / FftLanes) * FftN + bin) * FftLanes + (frame % FftLanes);
        avalon_read_word(AvalonAddrW'(word), read_value);
        bus_power[frame * FftN + bin] = read_value;
        if (read_value !== tap_power[frame * FftN + bin][31:0]) begin
          mismatches++;
          if (mismatches <= 10)
            $display("FAIL avalon: frame %0d bin %0d word %0d: read %0d, flush wrote %0d", frame, bin, word,
                     read_value, tap_power[frame * FftN + bin]);
        end
      end
    end
    if (mismatches) begin
      errors++;
      $display("FAIL avalon readback: %0d of %0d words differ from what the flush wrote", mismatches, TotalBins);
    end else
      $display("avalon readback: all %0d power words match the flush", TotalBins);

    // 5. dumps
    file = $fopen("rtl_power.txt", "w");
    $fdisplay(file, "# frame bin re im power   (tb_top, %0d-point FFT, %0d frames)", FftN, SampleFrames);
    for (int frame = 0; frame < SampleFrames; frame++)
      for (int bin = 0; bin < FftN; bin++)
        $fdisplay(file, "%0d %0d %0d %0d %0d", frame, bin, tap_real[frame * FftN + bin],
                  tap_imag[frame * FftN + bin], bus_power[frame * FftN + bin]);
    $fclose(file);
    $writememh("rtl_power.hex", bus_power);
    file = $fopen("waterfall.bin", "wb");
    for (int bin_index = 0; bin_index < TotalBins; bin_index++)
      $fwrite(file, "%c%c%c%c", bus_power[bin_index][7:0], bus_power[bin_index][15:8],
              bus_power[bin_index][23:16], bus_power[bin_index][31:24]);
    $fclose(file);
    $display("wrote rtl_power.txt, rtl_power.hex, waterfall.bin");

    if (errors == 0) $display("PASS tb_top: pipeline ran %0d frames, all checks passed", SampleFrames);
    else $fatal(1, "FAIL tb_top: %0d errors", errors);
    $finish;
  end

  // optional VCD dump: vsim ... +waves (run.do's WAVES 1 uses the Questa wave window instead)
  initial if ($test$plusargs("waves")) begin
    $dumpfile("tb_top.vcd");
    $dumpvars(0, tb_top);
  end
endmodule : tb_top
