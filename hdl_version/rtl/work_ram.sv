//------------------------------------------------------------------------------
// File        : rtl/work_ram.sv
// Description : Single-port working RAM the loader fills (bit-reversed) and the
//               FFT works on in place. One 16-bit word per address,
//               1-cycle read latency. Depth comes from sample_cfg.svh.
//------------------------------------------------------------------------------
`include "sample_cfg.svh"

module dual_port_ram
  import dsp_pkg::*; (
    input  logic clk,
    input  logic [SampleAddrW-1:0] address_a,
    input  logic [SampleAddrW-1:0] address_b,
    input  logic write_enable,
    input  logic [SampleWordW-1:0] data_in,
    output logic [SampleWordW-1:0] data_out_1,
    output logic [SampleWordW-1:0] data_out_2
);
  logic [SampleWordW-1:0] mem[SampleDepth];

  always_ff @(posedge clk) begin
    if (write_enable) mem[address] <= data_in; begin
        data_out_1 <= mem[address_a];
        data_out_2 <= mem[address_b];
    end
  end

endmodule : work_ram
