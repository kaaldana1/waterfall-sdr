//------------------------------------------------------------------------------
// File        : rtl/dual_port_ram.sv
// Description : Dual-port working RAM the loader fills (bit-reversed, port a only
//               while init_mode) and the FFT works on in place. One 16-bit word per address,
//               1-cycle read latency. Depth comes from sample_cfg.svh.
//------------------------------------------------------------------------------
`include "sample_cfg.svh"

module dual_port_ram
  import dsp_pkg::*; (
    input  logic clk,
    input  logic init_mode,
    input  logic [SampleAddrW-1:0] address_a,
    input  logic [SampleAddrW-1:0] address_b,
    input  logic write_enable,
    input  logic [SampleWordW-1:0] data_in_a,
    input  logic [SampleWordW-1:0] data_in_b,
    output logic [SampleWordW-1:0] data_out_1,
    output logic [SampleWordW-1:0] data_out_2
);
  logic [SampleWordW-1:0] mem[SampleDepth];

  // may need two blocks for quartus to synthesize
  // into dual port ram

  // port a
  always @(posedge clk) begin
    if (write_enable) mem[address_a] <= data_in_a;
    data_out_1 <= mem[address_a];
  end

  // port b
  always @(posedge clk) begin
    if (write_enable && !init_mode) mem[address_b] <= data_in_b;
    data_out_2 <= mem[address_b];
  end

endmodule : dual_port_ram
