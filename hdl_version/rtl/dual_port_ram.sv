//------------------------------------------------------------------------------
// File        : rtl/dual_port_ram.sv
// Description : Dual-port working RAM the loader fills (bit-reversed, port a only
//               while init_mode) and the FFT works on in place. One 16-bit word per address,
//               1-cycle read latency. Depth comes from sample_cfg.svh.
//               One bank per frame so the FFT works on every frame at once;
//               all banks share the same addresses.
//------------------------------------------------------------------------------
`include "sample_cfg.svh"

// One bank as its own module so Quartus infers a true dual-port block RAM
// (a memory written from two always blocks inside a generate scope fails
// elaboration with "multiple constant drivers" before RAM inference runs).
module dual_port_ram_bank #(
    parameter int unsigned Width = 32,
    parameter int unsigned Depth = 256
) (
    input  logic clk,
    input  logic we_a,
    input  logic [$clog2(Depth)-1:0] addr_a,
    input  logic [Width-1:0] data_a,
    output logic [Width-1:0] q_a,
    input  logic we_b,
    input  logic [$clog2(Depth)-1:0] addr_b,
    input  logic [Width-1:0] data_b,
    output logic [Width-1:0] q_b
);
  logic [Width-1:0] mem [Depth];

  // Same-port read-during-write returns the new data (Intel's true dual-port
  // template; M10K can't do old-data here). The FFT never uses a read issued
  // on a write cycle, so this doesn't change behaviour.

  // port a
  always @(posedge clk) begin
    if (we_a) begin
      mem[addr_a] <= data_a;
      q_a <= data_a;
    end else begin
      q_a <= mem[addr_a];
    end
  end

  // port b
  always @(posedge clk) begin
    if (we_b) begin
      mem[addr_b] <= data_b;
      q_b <= data_b;
    end else begin
      q_b <= mem[addr_b];
    end
  end
endmodule : dual_port_ram_bank

module dual_port_ram
  import dsp_pkg::*; (
    input  logic clk,
    input  logic init_mode,
    input  logic [FftLog2N-1:0] address_a, // n: index within a frame
    input  logic [FftLog2N-1:0] address_b,
    input  logic [FftLanes-1:0] write_enable, // one per bank
    input  logic [FftLanes-1:0][FftMaxGrowth-1:0] data_in_a,
    input  logic [FftLanes-1:0][FftMaxGrowth-1:0] data_in_b,
    output logic [FftLanes-1:0][FftMaxGrowth-1:0] data_out_a,
    output logic [FftLanes-1:0][FftMaxGrowth-1:0] data_out_b
);
  generate
  genvar f;
  for (f = 0; f < FftLanes; f++) begin : gen_banks
    dual_port_ram_bank #(.Width(FftMaxGrowth), .Depth(FftN)) bank (
      .clk,
      .we_a(write_enable[f]), .addr_a(address_a), .data_a(data_in_a[f]), .q_a(data_out_a[f]),
      .we_b(write_enable[f] && !init_mode), .addr_b(address_b), .data_b(data_in_b[f]), .q_b(data_out_b[f])
    );
  end
  endgenerate

endmodule : dual_port_ram
