
`include "sample_cfg.svh"
/*
1. since this is not live data, hann window can be pre-computed through 
the existing C software 
2. loads writes to RAM at bit reversed address

`define SAMPLE_FFT_SIZE 256
`define SAMPLE_NUM_FRAMES 4
`define SAMPLE_DEPTH 1024
`define SAMPLE_DATA_WIDTH 16
*/
module loader
  import dsp_pkg::*; (
    input rst,
    input logic clk,
    input logic start, // top holds this high while it wants the next batch loaded
    // write port into the ram that top instantiates
    output logic [$clog2(SampleDepth)-1:0] ram_address,
    output logic [FftMaxGrowth-1:0] ram_data,
    output logic ram_write_enable,
    output logic done,      // high once the batch's last word is written, until start drops
    output logic last_batch // high once the end of the rom has been read, stays high until rst
);

    logic [SampleWordW-1:0] sample_buffer;
    logic signed[SampleWordW-1:0] real_, im;
    logic [$clog2(SampleDepth)-1:0] read_rom_address;
    logic [$clog2(SampleDepth)-1:0] rom_data_address; // address of the word hann_buffer holds (ROM has 1-cycle latency)
    logic write_enable;
    logic reading; // still reading this batch out of the rom
    logic read_batch_end, data_batch_end;
    logic [$clog2(FftN)-1:0] reversed_n;
    logic [$clog2(SampleDepth)-1:0] write_ram_address;
    logic [$clog2(SampleDepth)-1:0] next_read_address;

    // if 256 fft points, 4 fft lanes handle 4 frames at a time, that is 1024 fft points per batch
    localparam BATCH_WORDS = FftN * FftLanes;
    localparam ComponentW = FftMaxGrowth / 2; // each of re/im in the RAM word

    // last word of a batch (or of the whole rom, if the final batch is short)
    assign read_batch_end = (read_rom_address % BATCH_WORDS == BATCH_WORDS - 1) || (read_rom_address == SampleDepth - 1);
    assign data_batch_end = (rom_data_address % BATCH_WORDS == BATCH_WORDS - 1) || (rom_data_address == SampleDepth - 1);
    assign next_read_address = read_rom_address + 1;

    // only bit reverse addresses within the same fft frame (or every 256-word block if its 256-point fft)
    bit_reversal #(.BITS($clog2(FftN))) write_ram_address_reversed
                  (.bitfield(rom_data_address[$clog2(FftN)-1:0]),
                   .reversed_bitfield(reversed_n));
    assign write_ram_address = {rom_data_address[$clog2(SampleDepth)-1:$clog2(FftN)], reversed_n};

    hann_rom hann_sample (.address(read_rom_address), .clk(clk), .data(sample_buffer));

    // my c program packs the I (real) and Q (imaginary) into a 16 bit word
    // this unpakcs them and sign extends them. keeps each component 16 bit since each fft stage can grow each
    // component by 1 bit (starting from 8 bits)
    unpack_re_im #(.WIDTH(SampleWordW)) unpack_sample
                  (.packed_word_in(sample_buffer), .real_out(real_), .imag_out(im));

    assign ram_address = write_ram_address;
    // sign extend each component again to the RAM's ComponentW (same layout the butterfly unpacks)
    assign ram_data = {ComponentW'(real_), ComponentW'(im)};
    assign ram_write_enable = write_enable;

    always @(posedge clk) begin
    // 1. read n samples from sample_rom 
        if (rst) begin
            read_rom_address <= 0;
            rom_data_address <= 0;
            write_enable <= 0;
            reading <= 0;
            last_batch <= 0;
            done <= 0;
        end
        else begin
            // begin a batch once top asks and the previous one is fully written and handed off
            if (start && !reading && !write_enable && !done) reading <= 1;
            if (!start) done <= 0; // top took the batch
            if (write_enable && data_batch_end) done <= 1; // last word of the batch is written this cycle
            rom_data_address <= read_rom_address;
            // 2. write each word one cycle after it was read, including the last one
            write_enable <= reading;
            if (reading) begin
                read_rom_address <= next_read_address; // keeps going where it left off next batch
                if (read_batch_end) reading <= 0;
                if (read_rom_address == SampleDepth - 1) last_batch <= 1; // nothing left in the rom
            end
        end
    end

endmodule : loader