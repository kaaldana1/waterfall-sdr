module top import dsp_pkg::*; (
    input logic clk,
    input logic rst,
    // ARM reads the power bram through these (exported Avalon bridge on the lightweight HPS bridge)
    input  logic [AvalonAddrW-1:0] avs_address,
    input  logic avs_read,
    output logic [31:0] avs_readdata,
    output logic avs_readdatavalid,
    output logic avs_waitrequest
);
  logic [SampleAddrW-1:0] load_address;
  logic [FftLog2N-1:0] fft_address_a, fft_address_b, power_address_1, power_address_2;
  logic [FftMaxGrowth-1:0] load_data;
  logic [FftLanes-1:0][FftMaxGrowth-1:0] fft_data_a, fft_data_b, ram_out_a, ram_out_b;
  logic [FftLanes-1:0] load_bank;
  logic [FftLanes-1:0][FftMaxGrowth*2-1:0] power_out_1, power_out_2;
  logic load_write_enable, fft_write_enable, power_write_enable, load_done, fft_done, power_done, flush_done;
  logic load_start, fft_start, flush_start, last_batch;

    /*
    Assume SampleAddrW = 10,
            FftLog2N = 8
            SampleFrames = 4
            Fft_lanes = 4
    ==========================================================================================
                              SampleAddrW-1:FftLog2N]            address_a RAM
    load_address (10 bits) =          b9 b8           |      b7 b6 b5 b4 b3 b2 b1 b0
                                      frame           |  n (bit-reversed by the loader)
                                      [9:8]           |              [7:0]  
    ==========================================================================================

    ==========================================================================================
    Each sample frame = 256 pre-windowed samples, 
    the loader loads one bank at a time in reversed bit address order

    loader address                bank (frame bits)        local address in bank (n)
    0 -  255                          bank 0                       0 - 255
    256 -  511                        bank 1                       0 - 255
    512 -  767                        bank 2                       0 - 255
    768 - 1023                        bank 3                       0 - 255

    The loaders load_data is repeated for FftLanes amount, and can go to any of those
    banks. but its the hot encoded load_bank that allows writes to 1 bank
    ==========================================================================================

    The FFT has FftLanes amount of butterflies. So the fft reads and writes to all banks, processing
    FftLanes frames at a time (one batch). LOAD -> FFT -> FLUSH repeats until the rom runs out

    */

    typedef enum logic [1:0] {
        LOAD = 2'b00,
        FFT = 2'b01,  
        FLUSH = 2'b10, 
        DONE = 2'b11
    } state;

    state current_state, next_state;

    always_comb begin
        next_state = current_state;
        case(current_state)
            LOAD: begin
                if (load_done) next_state = FFT;
            end

            FFT: begin
                if (fft_done) next_state = FLUSH;
            end

            FLUSH: begin
                // last_batch goes high once the loader has read the end of the rom
                if (flush_done) begin
                    if (last_batch) next_state = DONE;
                    else next_state = LOAD;
                end
            end

            DONE: begin
                next_state = DONE; // stays until rst
            end

            default: next_state = LOAD;
        endcase
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            current_state <= LOAD;
        end
        else begin
            current_state <= next_state;
        end
    end

    // each block runs while its start is held high, and goes back to idle once it drops
    assign load_start = (current_state == LOAD);
    assign fft_start = (current_state == FFT);
    assign flush_start = (current_state == FLUSH);
    // the bram stores each power word the cycle it comes out, so the flush is done when power is
    assign flush_done = power_done;

    // uses the log2(fftlanes) bits of the frame number to loop the one hot encoder between just
    // the available fftlanes
    assign load_bank = load_write_enable << load_address[FftLog2N + $clog2(FftLanes) - 1:FftLog2N];

    loader loader (.clk, .rst, .start(load_start), .ram_address(load_address), .ram_data(load_data),
                    .ram_write_enable(load_write_enable), .done(load_done), .last_batch(last_batch));

    fft_controller fft (.clk, .rst, .start(fft_start),
                        .address_a(fft_address_a), .address_b(fft_address_b),
                        .write_data_a(fft_data_a), .write_data_b(fft_data_b),
                        .write_enable(fft_write_enable),
                        .read_data_a(ram_out_a), .read_data_b(ram_out_b),
                        .done(fft_done));

    power_spectrum power(.rst, .start(flush_start), .clk, .write_enable(power_write_enable) /*bram write strobe*/,
                          .write_data_1(power_out_1), .write_data_2(power_out_2),
                          .address_1(power_address_1), .address_2(power_address_2), 
                          .read_data_1(ram_out_a), .read_data_2(ram_out_b), 
                          .done(power_done));
    // whoever owns the RAM this state drives port a; port b is used by the FFT and the flush
    dual_port_ram ram (.clk, .init_mode(current_state != FFT && current_state != FLUSH),
                        .address_a (current_state == FFT   ? fft_address_a :
                                    current_state == FLUSH ? power_address_1 : load_address[FftLog2N-1:0]),
                        .data_in_a (current_state == FFT ? fft_data_a : {FftLanes{load_data}}),
                        .write_enable(current_state == FFT  ? {FftLanes{fft_write_enable}} :
                                      current_state == LOAD ? load_bank : '0),
                        .address_b(current_state == FLUSH ? power_address_2 : fft_address_b), .data_in_b(fft_data_b),
                        .data_out_a(ram_out_a), .data_out_b(ram_out_b));

    power_bram bram (.clk, .rst, .write_enable(power_write_enable),
                     .write_data_1(power_out_1), .write_data_2(power_out_2),
                     .done(current_state == DONE),
                     .avs_address, .avs_read, .avs_readdata, .avs_readdatavalid, .avs_waitrequest);


endmodule