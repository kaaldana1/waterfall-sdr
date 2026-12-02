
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
module loader (
    input rst,
    input logic clk, 
    // write port into the ram that top instantiates
    output logic [$clog2(`SAMPLE_DEPTH)-1:0] ram_address,
    output logic [`SAMPLE_DATA_WIDTH-1:0] ram_data,
    output logic ram_write_enable,
    output logic done // high once the last word is written, stays high until rst
);

    reg [`SAMPLE_DATA_WIDTH-1:0] sample_buffer;
    reg [$clog2(`SAMPLE_DEPTH)-1:0] read_rom_address;
    reg [$clog2(`SAMPLE_DEPTH)-1:0] rom_data_address; // address of the word hann_buffer holds (ROM has 1-cycle latency)
    reg write_enable;
    wire work_ram_ready;
    wire [$clog2(`SAMPLE_FFT_SIZE)-1:0] reversed_n;
    wire [$clog2(`SAMPLE_DEPTH)-1:0] write_ram_address;
    wire [$clog2(`SAMPLE_DEPTH)-1:0] next_read_address;

    assign work_ram_ready = (read_rom_address == `SAMPLE_DEPTH - 1);
    assign next_read_address = read_rom_address + 1;

    // only bit reverse addresses within the same fft frame (or every 256-word block if its 256-point fft)
    bit_reversal #(.BITS($clog2(`SAMPLE_FFT_SIZE))) write_ram_address_reversed
                  (.bitfield(rom_data_address[$clog2(`SAMPLE_FFT_SIZE)-1:0]),
                   .reversed_bitfield(reversed_n));
    assign write_ram_address = {rom_data_address[$clog2(`SAMPLE_DEPTH)-1:$clog2(`SAMPLE_FFT_SIZE)], reversed_n};

    hann_rom hann_sample (.address(read_rom_address), .clk(clk), .data(sample_buffer));

    assign ram_address = write_ram_address;
    assign ram_data = sample_buffer;
    assign ram_write_enable = write_enable;

    always @(posedge clk) begin
    // 1. read n samples from sample_rom 
        if (rst) begin
            read_rom_address <= 0;
            rom_data_address <= 0;
            write_enable <= 0;
            done <= 0;
        end
        else begin
            if (write_enable && rom_data_address == `SAMPLE_DEPTH - 1) done <= 1; // last word is written this cycle
            rom_data_address <= read_rom_address;
            // 2. write each word one cycle after it was read, including the last one
            write_enable <= (rom_data_address != `SAMPLE_DEPTH - 1);
            if(!work_ram_ready) begin
                read_rom_address <= next_read_address;
            end
        end
    end

endmodule : loader