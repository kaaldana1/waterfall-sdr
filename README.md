# Waterfall SDR: C and FPGA
<img width="2044" height="2812" alt="image" src="https://github.com/user-attachments/assets/2f4575fa-b803-48e3-b62f-f5ad6ebe5ca2" />

A waterfall (spectrogram) display for an RTL-SDR Blog V3 dongle. The DSP chain is
**Hann window → in-place radix-2 FFT → power spectrum**, and it exists twice:

| Folder | What it is |
|--------|-----------|
| `c_version/` | The original program, `main.c`. It reads IQ samples from the dongle, runs the DSP in C and draws the waterfall with SDL3. It also records samples for the FPGA (`--get-samples`) and displays FPGA results (`--fpga-file`). |
| `hdl_version/` | The same DSP in SystemVerilog for the DE1-SoC (Cyclone V `5CSEMA5F31C6`), built with Quartus Prime Lite. It is verified in simulation against a bit-exact Python model and the C code. |
| `output/` | Samples recorded by `c_version` (`memory.hex`, `hann.hex`, `twiddle.hex`, `sample_cfg.svh`, plus `.mif` copies). The FPGA ROMs are filled from these. |

The working flow right now:
<img width="1364" height="437" alt="image" src="https://github.com/user-attachments/assets/e96f6e9d-3b09-47dd-84c7-20c12b7ffd32" />

Running the same reader on the DE1-SoC's ARM (HPS) instead of the testbench is a stretch goal.

---

## 1. Running the HDL in Quartus Prime Lite

The step-by-step version, with sample passing output and troubleshooting, is
**[hdl_version/QUARTUS_GUIDE.md](hdl_version/QUARTUS_GUIDE.md)**. The short version follows.

### Pipeline

```
hann_rom (pre-windowed IQ, from hann.hex)
  → loader (bit-reversed addresses, sign-extends to {re16, im16})
  → dual_port_ram (4 banks × 256 × 32: 4 frames per batch)
  ⇄ fft_controller + fft_butterfly (in place, radix-2 DIT, Q1.7 twiddles from twiddle.hex)
  → power_spectrum (re² + im²)
  → power_bram (Avalon-MM slave the ARM or a JTAG master can read)
```
`top.sv` steps through LOAD → FFT → FLUSH for each batch of 4 frames and then holds in DONE. Sizes (FFT points,
frame count) come from `sample_cfg.svh`, so nothing is hard-coded. The current setup is 256 points × 32 frames.

### Setup (Windows PC)

1. Install Quartus Prime Lite with Cyclone V support and **Questa - Intel FPGA Starter Edition**. Get the free
   Questa license from the Intel/Altera Self-Service Licensing Center and point `LM_LICENSE_FILE` at it.
2. `git clone https://github.com/kaaldana1/waterfall-sdr`
3. Get a sample set onto the PC: either the synthetic tone
   (`python hdl_version/scripts/gen_test_vectors.py --out hdl_version/sim/vectors --fft-size 256 --frames 32`)
   or the radio samples in `output/` (see [2.3](#23-record-samples-for-the-fpga)).
   The absolute paths inside `sample_cfg.svh` are rewritten for your machine by `scripts/localize_cfg.tcl`.

### Simulate (Questa)

In the Questa transcript:
```tcl
cd C:/path/to/waterfall-sdr/hdl_version/sim/questa
do run.do                                  ;# tb_top, synthetic tone
set TB tb_fft_butterfly; do run.do         ;# butterfly unit test
set TB tb_top; set CFG_DIR ../../../output; do run.do   ;# radio samples
```
`tb_top` should end with `PASS tb_top: pipeline ran 32 frames, all checks passed` and leaves
`rtl_power.txt` and **`waterfall.bin`** in `sim/questa/`. Check bit-exactness with
`python scripts/compare.py --cfg sim/questa/cfg/sample_cfg.svh --rtl sim/questa/rtl_power.txt` (from `hdl_version/`).

### Synthesize and program

```sh
cd hdl_version/quartus
quartus_sh -t create_project.tcl            # or: create_project.tcl ../../output  for the radio samples
```
Open `waterfall.qpf`, run **Processing → Start Compilation**, then **Tools → Programmer** → Auto Detect → put
`output_files/waterfall.sof` on the **5CSEMA5** device (the second one, after `SOCVHPS`) → Start.
The project targets `5CSEMA5F31C6` with `clk` on CLOCK_50 (PIN_AF14, 50 MHz). The Avalon port is set up as
virtual pins until it is connected to a bridge. See guide part B for reading results off the board.

### Repository rules for `hdl_version/`

- When adding a module, add it to both `hdl_version.f` (Questa) and `hdl_version.qip` (Quartus).
- Commit `quartus/*.qpf`, `*.qsf`, `*.sdc` and `create_project.tcl`. Don't commit `quartus/sample_cfg.svh`
  (it is generated, with paths for one machine) or anything Quartus or Questa builds. `.gitignore` covers these.

---

## 2. `main.c` (c_version)

### 2.1 Build

Dependencies: CMake ≥ 3.16, a C compiler, `librtlsdr`, `libusb-1.0`, and SDL3 (built from source by CMake).

```sh
# macOS
brew install cmake librtlsdr libusb
# Ubuntu / Debian / WSL
sudo apt install -y build-essential cmake pkg-config librtlsdr-dev libusb-1.0-0-dev
```

SDL3 is expected at `c_version/vendored/SDL`. It is not tracked as a submodule right now, so clone it once:
```sh
cd c_version
git clone --depth 1 --branch release-3.2.x https://github.com/libsdl-org/SDL.git vendored/SDL
```

Build from `c_version/`:
```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```
The binary is `c_version/build/waterfall`. Run the commands below from `c_version/`.

### 2.2 Live waterfall from the dongle

```sh
sudo ./build/waterfall                                  # 433.92 MHz, 2.048 MS/s, 8192-point FFT
sudo ./build/waterfall --center-freq 915000000
sudo ./build/waterfall --sample-rate 2400000 --fft_size 2048
./build/waterfall --help
```

| Option | Meaning (default) |
|--------|-------------------|
| `--sample-rate <Hz>` | sample rate (2048000) |
| `--center-freq <Hz>` | center frequency (433920000) |
| `--tuner-gain-mode <0/1>` | 0 = auto gain, 1 = manual (1) |
| `--tuner-gain <tenths of dB>` | e.g. 400 = 40.0 dB |
| `--fft_size <N>` | power of 2 (8192) |
| `--get-samples <frames>` | record samples for the FPGA instead of drawing |
| `--fpga-file <path>` | draw a `waterfall.bin` instead of using the dongle |

`sudo` is needed because the program opens the USB dongle directly.

### 2.3 Record samples for the FPGA

```sh
sudo ./build/waterfall --get-samples 32 --fft_size 256
```
This records **32 frames × 256 samples** (8192 IQ samples) and writes them into the repo-root `output/` folder, wherever
you run it from:

| File | Contents |
|------|----------|
| `memory.hex` / `.mif` | raw samples, one `{I[7:0], Q[7:0]}` word per line |
| `hann.hex` / `.mif` | the same samples, Hann-windowed per frame. This is what `hann_rom` loads. |
| `twiddle.hex` / `.mif` | 128 Q1.7 twiddle factors `{re, im}` for the 256-point FFT |
| `sample_cfg.svh` | FFT size, frame count, depth and file paths, `include`d by the RTL |

`--fft_size 256` matters, because the default is 8192 and the FPGA is built for 256. The frame count should be a
multiple of 4 (one batch = 4 frames).

### 2.4 Show the FPGA / testbench result in the SDL GUI

```sh
./build/waterfall --fpga-file path/to/sim/questa/waterfall.bin           # from Questa
```
- The file is little-endian `uint32` |X[k]|² values, one row of 256 bins per frame, frames in order. `tb_top`
  writes it, and so will `arm/waterfall_read.c` on the board, so the same command works for both.
- No dongle or `sudo` is needed. Bins per row default to 256 in this mode (override with `--fft_size`).
- Rows are drawn one per frame tick, top to bottom, on one dB color scale for the whole file. The window is
  800 × 100, so 32 frames fill about a third of it.
- The default synthetic tone shows a diagonal line, because frame *f* peaks at bin 10 + *f*.
- For a capture-like picture (noise floor, DC spike, steady/weak/drifting carriers, an FM-like band, key-fob
  bursts and a chirp) that fills the window, from `hdl_version/`:
  `python3 scripts/gen_test_vectors.py --out sim/vectors --frames 96 --scene realistic`, then `do run.do` in `sim/questa`.

---

## 3. Next steps / stretch goals

- **Hardware readback without the ARM:** a JTAG to Avalon Master Bridge plus System Console reads `power_bram` into
  `waterfall.bin` over the USB-Blaster cable.
- **ARM (HPS) path:** a Platform Designer HPS system with `top` on the lightweight bridge at `0x0010_0000`, then
  `arm/waterfall_read.c` on the board's Linux and `scp` the file to the laptop.
- **Live samples:** streaming from the dongle into the FPGA instead of a ROM.
