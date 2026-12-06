//------------------------------------------------------------------------------
// File        : rtl/power_bram.sv
// Description : Holds every power word of the recording until the ARM reads it.
//               Flush side: power_spectrum hands over 2 bins x FftLanes lanes per WRITE,
//               so there are 2 * FftLanes parallel 32-bit memories, all written at
//               the same row {batch, pair}.
//               ARM side: Avalon-MM slave behind the HPS lightweight bridge,
//               one 32-bit word per read, answers the cycle after the read.
//------------------------------------------------------------------------------
/*
    ARM word address map (AvalonAddrW = 18 word address bits, byte offset = word * 4)
    ==========================================================================================
    word address [17] = 0: power words, interleaved the way the flush writes them

        word address =   row {batch, pair}   |  parity  |   lane
                                             |  bin bit 0 | frame % FftLanes
                     = {batch, bin, lane}     (bin = {pair, parity})

        so power[frame][bin] is at word (batch * FftN + bin) * FftLanes + lane,
        where batch = frame / FftLanes and lane = frame % FftLanes

    word address [17] = 1: registers (byte offset 0x80000)
        0  STATUS        bit 0 = top reached DONE, every frame is written
        1  FRAMES        SampleFrames
        2  BINS          FftN
        3  LANES         FftLanes
        4  ROWS_WRITTEN  {batch, pair} rows written so far
    ==========================================================================================
*/
// One write port, one read port, 1-cycle read latency. Its own module so Quartus
// infers block RAM (a memory declared inside a generate loop is built from
// registers instead).
module simple_dual_port_ram #(
    parameter int unsigned Width = 32,
    parameter int unsigned Depth = 256
) (
    input  logic clk,
    input  logic we,
    input  logic [$clog2(Depth)-1:0] write_addr,
    input  logic [Width-1:0] write_data,
    input  logic [$clog2(Depth)-1:0] read_addr,
    output logic [Width-1:0] read_data
);
    logic [Width-1:0] mem [Depth];

    always @(posedge clk) begin
        if (we) mem[write_addr] <= write_data;
        read_data <= mem[read_addr];
    end
endmodule : simple_dual_port_ram

module power_bram
  import dsp_pkg::*; (
    input  logic clk,
    input  logic rst,
    // flush side
    input  logic write_enable,                                    // power_spectrum is in WRITE
    input  logic [FftLanes-1:0][FftMaxGrowth*2-1:0] write_data_1, // bin 2*pair, one per lane
    input  logic [FftLanes-1:0][FftMaxGrowth*2-1:0] write_data_2, // bin 2*pair + 1
    input  logic done,                                            // top reached DONE
    // ARM side, Avalon-MM slave
    input  logic [AvalonAddrW-1:0] avs_address,                   // word address
    input  logic avs_read,
    output logic [31:0] avs_readdata,
    output logic avs_readdatavalid,
    output logic avs_waitrequest
);
    localparam LaneW = $clog2(FftLanes);
    localparam Batches = (SampleFrames + FftLanes - 1) / FftLanes; // last batch may be partial
    localparam Rows = Batches * FftN / 2;                          // one row per {batch, pair}
    localparam RowW = $clog2(Rows);
    // re^2 + im^2 <= 2^31 for 16-bit components, and the lightweight bridge is 32 bits
    localparam PowerW = 32;

    logic [RowW:0] write_row;                      // one extra bit so it can count past the last row
    logic [RowW-1:0] read_row;
    logic [LaneW:0] read_select, read_select_q;    // {parity, lane}
    logic register_select_q;
    logic [FftLanes-1:0][PowerW-1:0] even_q, odd_q;
    logic [31:0] register_q;

    assign read_row = avs_address[LaneW + RowW:LaneW + 1];
    assign read_select = avs_address[LaneW:0];
    assign avs_waitrequest = 0; // never stalls the bridge

    // rows arrive in order (batch 0 pair 0, pair 1, ... batch 1 pair 0, ...), so just count them
    always_ff @(posedge clk) begin
        if (rst) write_row <= 0;
        else if (write_enable) write_row <= write_row + 1;
    end

    // one memory per {parity, lane}, every one of them written and read at the same row
    logic row_write;
    assign row_write = write_enable && write_row < Rows;

    generate
    genvar f;
    for (f = 0; f < FftLanes; f++) begin : gen_lanes
        // bins 2*pair
        simple_dual_port_ram #(.Width(PowerW), .Depth(Rows)) mem_even (
            .clk, .we(row_write), .write_addr(write_row[RowW-1:0]), .write_data(write_data_1[f][PowerW-1:0]),
            .read_addr(read_row), .read_data(even_q[f])
        );
        // bins 2*pair + 1
        simple_dual_port_ram #(.Width(PowerW), .Depth(Rows)) mem_odd (
            .clk, .we(row_write), .write_addr(write_row[RowW-1:0]), .write_data(write_data_2[f][PowerW-1:0]),
            .read_addr(read_row), .read_data(odd_q[f])
        );
    end
    endgenerate

    always_ff @(posedge clk) begin
        if (rst) avs_readdatavalid <= 0;
        else avs_readdatavalid <= avs_read; // memories answer next cycle, so does the bus

        read_select_q <= read_select;
        register_select_q <= avs_address[AvalonAddrW-1];
        case (avs_address[2:0])
            0: register_q <= 32'(done);
            1: register_q <= SampleFrames;
            2: register_q <= FftN;
            3: register_q <= FftLanes;
            4: register_q <= 32'(write_row);
            default: register_q <= 0;
        endcase
    end

    // pick the memory the address pointed at last cycle
    assign avs_readdata = register_select_q    ? register_q :
                          read_select_q[LaneW] ? odd_q[read_select_q[LaneW-1:0]] :
                                                 even_q[read_select_q[LaneW-1:0]];

endmodule : power_bram
