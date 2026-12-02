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
    input  logic [SampleFrames-1:0] write_enable, // one per bank
    input  logic [SampleFrames-1:0][SampleWordW-1:0] data_in_a,
    input  logic [SampleFrames-1:0][SampleWordW-1:0] data_in_b,
    output logic [SampleFrames-1:0][SampleWordW-1:0] data_out_1,
    output logic [SampleFrames-1:0][SampleWordW-1:0] data_out_2
);
  for (genvar f = 0; f < SampleFrames; f++) begin : gen_banks
    logic [SampleWordW-1:0] mem[FftN];

    // may need two blocks for quartus to synthesize
    // into dual port ram

    // port a
    always @(posedge clk) begin
      if (write_enable[f]) mem[address_a] <= data_in_a[f];
      data_out_1[f] <= mem[address_a];
    end

    // port b
    always @(posedge clk) begin
      if (write_enable[f] && !init_mode) mem[address_b] <= data_in_b[f];
      data_out_2[f] <= mem[address_b];
    end
  end

endmodule : dual_port_ram
