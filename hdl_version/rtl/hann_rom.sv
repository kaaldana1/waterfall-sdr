`include "sample_cfg.svh"

module hann_rom 
  import dsp_pkg::*; (
    input  logic clk,
    input  logic [SampleAddrW-1:0] address,
    output logic [SampleWordW-1:0] data
);
  logic [SampleWordW-1:0] mem[SampleDepth];

  initial $readmemh(`SAMPLE_HANN_HEX_FILE, mem);

  always_ff @(posedge clk) data <= mem[address];

endmodule : hann_rom

