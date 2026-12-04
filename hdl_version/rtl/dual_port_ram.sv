//------------------------------------------------------------------------------
// File        : rtl/dual_port_ram.sv
// Description : Dual-port working RAM the loader fills (bit-reversed, port a only
//               while init_mode) and the FFT works on in place. One 16-bit word per address,
//               1-cycle read latency. Depth comes from sample_cfg.svh.
//               One bank per frame so the FFT works on every frame at once;
//               all banks share the same addresses.
//------------------------------------------------------------------------------
`include "sample_cfg.svh"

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
  for (genvar f = 0; f < FftLanes; f++) begin : gen_banks
    logic [FftMaxGrowth-1:0] mem[FftN];

    // may need two blocks for quartus to synthesize
    // into dual port ram

    // port a
    always @(posedge clk) begin
      if (write_enable[f]) mem[address_a] <= data_in_a[f];
      data_out_a[f] <= mem[address_a];
    end

    // port b
    always @(posedge clk) begin
      if (write_enable[f] && !init_mode) mem[address_b] <= data_in_b[f];
      data_out_b[f] <= mem[address_b];
    end
  end

endmodule : dual_port_ram
