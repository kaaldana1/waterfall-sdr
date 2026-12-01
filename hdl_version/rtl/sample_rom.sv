//------------------------------------------------------------------------------
// File        : rtl/sample_rom.sv
// Description : Recorded IQ samples from the C version (output/memory.hex),
//               one {I[7:0], Q[7:0]} word per address, 1-cycle read latency.
//               Depth and init file come from sample_cfg.svh.
//------------------------------------------------------------------------------
`include "sample_cfg.svh"

module sample_rom
  import dsp_pkg::*; (
    input  logic clk,
    input  logic [SampleAddrW-1:0] address,
    output logic [SampleWordW-1:0] data
);
  logic [SampleWordW-1:0] mem[SampleDepth];

  initial $readmemh(`SAMPLE_HEX_FILE, mem);

  always_ff @(posedge clk) data <= mem[address];

endmodule : sample_rom
