//------------------------------------------------------------------------------
// File        : rtl/power_spectrum.sv
// Description : |X[k]|^2 = re^2 + im^2 per FFT bin
// Status      : implemented
//------------------------------------------------------------------------------
module power_spectrum 
  import dsp_pkg::*; (
    input  logic rst,
    input  logic start,
    input  logic clk,
    // one lane per frame
    output logic write_enable,
    output logic [FftLanes-1:0][FftMaxGrowth*2-1:0] write_data_1, // bin powers -> power bram
    output logic [FftLanes-1:0][FftMaxGrowth*2-1:0] write_data_2,
    output logic [FftLog2N-1:0] address_1,
    output logic [FftLog2N-1:0] address_2,
    input  logic [FftLanes-1:0][FftMaxGrowth-1:0] read_data_1,  // FFT bins from work RAM
    input  logic [FftLanes-1:0][FftMaxGrowth-1:0] read_data_2,
    output logic done
);
    // taking advantage of the dual port of each bank,
    // calculate powers two at a time for each bank
    localparam MAX_WORK_PAIRS = FftN / 2;
    localparam ComponentW = FftMaxGrowth/2;

    logic signed [ComponentW-1:0] real_1 [FftLanes], imag_1 [FftLanes], real_2 [FftLanes], imag_2 [FftLanes];
    logic signed [(FftMaxGrowth)-1:0] power_real_1 [FftLanes], power_imag_1 [FftLanes],
                                      power_real_2 [FftLanes], power_imag_2 [FftLanes];
    logic [$clog2(MAX_WORK_PAIRS)-1:0] worked_pairs;

    typedef enum logic [1:0] {
        IDLE = 2'b00,
        READ = 2'b01,  
        WRITE = 2'b10, 
        DONE = 2'b11
    } state;

    state current_state, next_state;

    assign address_1 = worked_pairs * 2;
    assign address_2 = address_1 + 1;

    // power words are valid while in WRITE (RAM answered the READ addresses)
    assign write_enable = (current_state == WRITE);

    always_comb begin
        next_state = current_state;
        done = 0;
        case(current_state) 
            IDLE: begin
                if (start) next_state = READ;
            end
            
            READ: begin
                next_state = WRITE;
            end

            WRITE: begin
                if (worked_pairs == MAX_WORK_PAIRS - 1) begin // last pair
                    next_state = DONE;
                end
                else begin
                    next_state = READ;
                end
            end

            DONE: begin
               done = 1;
               if (!start) next_state = IDLE; // top dropped start, ready for the next batch
            end

            default: next_state = IDLE;
        endcase
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            current_state <= IDLE;
            worked_pairs <= 0;
        end
        else begin
            current_state <= next_state;
            if (current_state == IDLE) worked_pairs <= 0;  // rewind for the next batch
            else if (current_state == WRITE) worked_pairs <= worked_pairs + 1;
        end

    end

    generate
    genvar f;
    for (f = 0; f < FftLanes; f++) begin : power
        assign real_1[f] = read_data_1[f][FftMaxGrowth-1:ComponentW];
        assign imag_1[f] = read_data_1[f][ComponentW-1:0];
        assign power_real_1[f] = real_1[f] * real_1[f];
        assign power_imag_1[f] = imag_1[f] * imag_1[f];
        assign write_data_1[f] = power_real_1[f] + power_imag_1[f]; // |X|^2 = re^2 + im^2

        assign real_2[f] = read_data_2[f][FftMaxGrowth-1:ComponentW];
        assign imag_2[f] = read_data_2[f][ComponentW-1:0];
        assign power_real_2[f] = real_2[f] * real_2[f];
        assign power_imag_2[f] = imag_2[f] * imag_2[f];
        assign write_data_2[f] = power_real_2[f] + power_imag_2[f];
    end
    endgenerate
endmodule

