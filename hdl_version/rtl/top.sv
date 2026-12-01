module top import dsp_pkg::*; (
    input logic clk, 
    input logic rst
);
  logic [SampleAddrW-1:0] load_address, fft_address_a, fft_address_b;
  logic [SampleWordW-1:0] load_data, fft_data_a, fft_data_b, ram_out_a, ram_out_b;
  logic load_write_enable, fft_write_enable, load_done;

  loader loader (.clk, .rst, .ram_address(load_address), .ram_data(load_data),
                 .ram_write_enable(load_write_enable), .done(load_done));

  fft_controller fft (.clk, .rst, .start(load_done),
                      .address_a(fft_address_a), .address_b(fft_address_b),
                      .data_in_a(fft_data_a), .data_in_b(fft_data_b),
                      .write_enable(fft_write_enable),
                      .data_out_a(ram_out_a), .data_out_b(ram_out_b));

  // whoever owns the RAM this phase drives port a; port b is only used by the FFT
  dual_port_ram ram (.clk, .init_mode(!load_done),
                     .address_a (load_done ? fft_address_a : load_address),
                     .data_in_a (load_done ? fft_data_a : load_data),
                     .write_enable(load_done ? fft_write_enable : load_write_enable),
                     .address_b(fft_address_b), .data_in_b(fft_data_b),
                     .data_out_1(ram_out_a), .data_out_2(ram_out_b));
endmodule