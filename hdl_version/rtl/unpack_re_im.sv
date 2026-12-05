module unpack_re_im #(parameter int WIDTH = 16)(
  input wire [WIDTH-1:0] packed_word_in,
  output logic signed [WIDTH-1:0] real_out,
  output logic signed [WIDTH-1:0] imag_out
);
  initial begin
    if (WIDTH % 2 != 0)
      $fatal(1, "WIDTH must be even");
    if (WIDTH < 2)
      $fatal(1, "WIDTH must be >= 2");
  end

  assign real_out = {{(WIDTH/2){packed_word_in[WIDTH-1]}}, packed_word_in[WIDTH-1:WIDTH/2]};
  assign imag_out = {{(WIDTH/2){packed_word_in[WIDTH/2-1]}}, packed_word_in[WIDTH/2-1:0]};
endmodule : unpack_re_im
