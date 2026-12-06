//------------------------------------------------------------------------------
// File        : rtl/fft.sv
// Description : Radix-2 FFT over one frame of windowed IQ samples
// Status      : TODO - not implemented
//------------------------------------------------------------------------------

// Gonna do fft in place because samples are in bram and are not
// streamed live

/*

1. Each Stage does N/2 butterflies
2. A block is the smaller DFTs per stage
    A 256-point FFT -> stage 0 will have 8 size-2 DFTs/blocks
3. DFT/block size grows 2 ^ (stage + 1)
4. Blocks/DFTs on the same stage just need the same set of twiddles 
5. j = butterfly_position within a block, stage 0 starts at 1 butterfly per stage

Which twiddle exponent:
    Twiddle exponent = twiddle address = number of notches clockwise from 0 degrees

    6. Stage 0: There is no butterfly, j starts at 0
    7. Stage 1 onwards:
    8. The ROM stores the overall N-notch clock
       While each stage uses a 2^(s+1)-notch circle
        9. One notch from a smaller clock is N/2^(s+1) of the full N-notch clock

    Example:
    Stage 0 (1-point -> 2-point): j = 0     ; twiddle exponent = 0
    Stage 1 (2-point -> 4-point): j = 0,1   ; twiddle exponent = 0,2
    Stage 3 (4-point -> 8 point): j = 0,1,2 ; twiddle exponent = 0,1,2,3
    
    butterfly_position = butterfly_counter & ((1 << stage) - 1)
    10. twiddle address / exponent = butterfly_position * N / 2 ^ (s+1)
*/


module fft_controller
  import dsp_pkg::*; (
    input  logic rst,
    input  logic start,
    input  logic clk,
    // one lane per frame
    output logic write_enable,
    output logic [FftLanes-1:0][FftMaxGrowth-1:0] write_data_a, // butterfly results -> RAM
    output logic [FftLanes-1:0][FftMaxGrowth-1:0] write_data_b,
    output logic [FftLog2N-1:0] address_a,
    output logic [FftLog2N-1:0] address_b,
    input  logic [FftLanes-1:0][FftMaxGrowth-1:0] read_data_a,  // RAM words -> butterflies
    input  logic [FftLanes-1:0][FftMaxGrowth-1:0] read_data_b,
    output logic done
);

    localparam num_fft_points = FftN;
    // 1. Each Stage does N/2 butterflies
    localparam MAX_STAGES = $clog2(num_fft_points);
    localparam MAX_BUTTERFLIES = (num_fft_points / 2) - 1;

    typedef enum logic [1:0] {
        IDLE = 2'b00,
        READ = 2'b01,  // present addresses, RAMs and twiddle ROM answer next cycle
        WRITE = 2'b10, // words have arrived, write results back to the same addresses
        DONE = 2'b11
    } state;

    state current_state, next_state;

    logic [$clog2(MAX_STAGES)-1:0] stage;
    // 3. DFT/block size grows 2 ^ (stage + 1)
    logic [MAX_STAGES:0] block_size; // up to num_fft_points, so one extra bit
    logic [MAX_STAGES:0] block_half;
    logic [MAX_STAGES:0] block_start;
    logic [MAX_STAGES-2:0] twiddle_address;
    logic [$clog2(MAX_BUTTERFLIES)-1:0] j;
    logic [TwiddleWordW-1:0] twiddle;
    logic last_block, reset_j;

    assign block_half = block_size / 2;

    // 5. j = butterfly_position within a block, stage 0 starts at 1 butterfly per stage
    assign reset_j = (j == block_half - 1);                           // last butterfly in this block
    assign last_block = (block_start + block_size == num_fft_points); // last block in this stage

    // 10. twiddle address / exponent = butterfly_position * N / 2 ^ (s+1)
    //     * N / 2^(s+1) is the same as << (log2(N) - 1 - s)
    assign twiddle_address = j << (MAX_STAGES - 1 - stage);

    // a and b are block_half apart inside the current block, same n for every frame
    assign address_a = block_start + j;
    assign address_b = block_start + j + block_half;

    // counters only move at the end of WRITE, so READ and WRITE see the same addresses
    assign write_enable = (current_state == WRITE);
    assign done = (current_state == DONE);

    always_comb begin
        next_state = current_state;

        // all 4 frames run in lockstep (one RAM + butterfly each, same addresses),
        // so there is no frame loop: finish after the last butterfly of the last stage
        case (current_state)
            IDLE: begin
                if (start) begin
                    next_state = READ;
                end
            end

            READ: begin
                next_state = WRITE; // RAMs and twiddle ROM answer next cycle
            end

            WRITE: begin
                if (reset_j && last_block && (stage == MAX_STAGES - 1)) begin
                    next_state = DONE;
                end
                else begin
                    next_state = READ;
                end
            end

            DONE: begin
                if (!start) next_state = IDLE; // top dropped start, ready for the next batch
            end

            default: next_state = IDLE;
        endcase
    end

    always_ff @(posedge clk) begin
        if (rst) begin
           current_state <= IDLE;
           block_size <= 2;
           block_start <= 0;
           j <= 0;
           stage <= 0;
        end
        else begin
            current_state <= next_state;
            // counters wrap by the end of a batch, so rewind them before every new one
            if (current_state == IDLE) begin
                block_size <= 2;
                block_start <= 0;
                j <= 0;
                stage <= 0;
            end
            // step to the next butterfly at the end of WRITE, innermost loop first
            else if (current_state == WRITE) begin
                if (reset_j) begin
                    j <= 0;
                    if (last_block) begin // New stage
                        block_start <= 0;
                        block_size <= block_size << 1; // block_size = block_size * 2^n
                        stage <= stage + 1;
                    end
                    else begin // next block in this stage
                        block_start <= block_start + block_size;
                    end
                end
                else begin
                    j <= j + 1;
                end
            end
        end
    end

    fft_twiddle_rom twiddle_rom (.clk, .address(twiddle_address), .data(twiddle));

    // one butterfly per frame, all fed the same twiddle since the frames run in lockstep
    generate
        genvar f;
        for (f = 0; f < FftLanes; f++) begin : gen_butterflies
            fft_butterfly butterfly(.twiddle(twiddle),
                                    .complex_a(read_data_a[f]), .complex_b(read_data_b[f]),
                                    .result_a_out(write_data_a[f]), .result_b_out(write_data_b[f]));
        end
    endgenerate




endmodule