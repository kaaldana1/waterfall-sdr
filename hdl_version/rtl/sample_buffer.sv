//------------------------------------------------------------------------------
// File        : rtl/sample_buffer.sv
// Description : Ping-pong IQ sample buffer (BRAM), collects N complex samples per frame
// Status      : TODO - not implemented
//------------------------------------------------------------------------------

module sample_buffer (
    input logic clk, 
    input logic write_enable,
    input logic [7:0] address,
    output logic [7:0] data_out
);
endmodule : sample_buffer