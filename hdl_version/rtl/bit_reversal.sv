module bit_reversal #(parameter int BITS = 4)(
  input wire [BITS-1:0] bitfield,
  output logic [BITS-1:0] reversed_bitfield
);
  initial begin
    if (BITS <= 1)
      $fatal(1, "BITS must be >= 1");
  end
  generate
  genvar i;
  for (i = 0; i < BITS; i++) begin : g_reverse_bits
    assign reversed_bitfield[i] = bitfield[BITS - 1 - i];
  end
  endgenerate
endmodule
