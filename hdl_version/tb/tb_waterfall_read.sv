//------------------------------------------------------------------------------
// File        : tb/tb_waterfall_read.sv
// Description : End-to-end test of the ARM path: runs top, then reads every power
//               word over Avalon back to back (like the lightweight bridge can), so
//               scripts/run_waterfall_read_test.sh can feed those reads to the real
//               arm/waterfall_read.c and compare its waterfall.bin to the bit-exact model.
//               (tb_top covers the per-stage checks; this covers the C reader.)
//
//   dump.txt    FFT bins straight from the work RAM after each batch   (frame bin word)
//   power.txt   what power_spectrum hands the bram                     (frame bin power)
//   avalon.txt  every bus read and its answer                          (word_address data)
// Run         : scripts/run_waterfall_read_test.sh   (writes its own sample_cfg.svh)
//------------------------------------------------------------------------------
`timescale 1ns / 1ps

module tb_waterfall_read;
  import dsp_pkg::*;

  localparam int Batches = (SampleFrames + FftLanes - 1) / FftLanes;

  logic clk = 0, rst = 1;
  always #5 clk = ~clk;

  logic [AvalonAddrW-1:0] avs_address = 0;
  logic avs_read = 0;
  logic [31:0] avs_readdata;
  logic avs_readdatavalid, avs_waitrequest;

  top dut (.clk, .rst, .avs_address, .avs_read, .avs_readdata, .avs_readdatavalid, .avs_waitrequest);

  int dump_file, power_file, avalon_file;
  int batch = 0, bus_reads = 0, bus_responses = 0;
  logic [AvalonAddrW-1:0] last_address;

  initial begin
    dump_file   = $fopen("dump.txt", "w");
    power_file  = $fopen("power.txt", "w");
    avalon_file = $fopen("avalon.txt", "w");
    repeat (3) @(posedge clk);
    rst = 0;
  end

  for (genvar lane = 0; lane < FftLanes; lane++) begin : gen_dump
    // FFT finished this batch: dump the bank (results are in natural bin order)
    always @(posedge clk) if (dut.current_state == dut.FFT && dut.fft_done) begin
      #1 for (int bin = 0; bin < FftN; bin++)
        $fwrite(dump_file, "%0d %0d %h\n", batch*FftLanes + lane, bin, dut.ram.gen_banks[lane].mem[bin]);
    end
    // skip the stale lanes of a partial last batch
    always @(posedge clk) if (dut.power_write_enable && batch*FftLanes + lane < SampleFrames) begin
      $fwrite(power_file, "%0d %0d %h\n", batch*FftLanes + lane, dut.power_address_1, dut.power_out_1[lane]);
      $fwrite(power_file, "%0d %0d %h\n", batch*FftLanes + lane, dut.power_address_2, dut.power_out_2[lane]);
    end
  end

  always @(posedge clk) if (dut.current_state == dut.FLUSH && dut.flush_done) #2 batch++;

  // bus monitor: data comes back the cycle after the read
  always @(posedge clk) begin
    if (avs_readdatavalid) begin
      $fwrite(avalon_file, "%0d %h\n", last_address, avs_readdata);
      bus_responses++;
    end
    last_address <= avs_address;
  end

  task automatic bus_read(int address);
    avs_address <= address;
    avs_read <= 1;
    bus_reads++;
    @(posedge clk);
  endtask

  initial begin
    wait (dut.current_state == dut.DONE);
    repeat (5) @(posedge clk);
    for (int register_index = 0; register_index < 5; register_index++)
      bus_read((1 << (AvalonAddrW - 1)) + register_index);              // registers
    for (int word = 0; word < Batches * FftN * FftLanes; word++) bus_read(word); // every power word, back to back
    avs_read <= 0;
    repeat (5) @(posedge clk);
    $display("DONE after %0d batches, %0d bus reads, %0d responses, waitrequest=%0d",
             batch, bus_reads, bus_responses, avs_waitrequest);
    $fclose(dump_file); $fclose(power_file); $fclose(avalon_file);
    $finish;
  end

  initial begin
    #5000000 $display("TIMEOUT");
    $finish;
  end
endmodule : tb_waterfall_read
