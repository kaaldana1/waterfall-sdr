# Running the waterfall HDL in Quartus Prime Lite (DE1-SoC)

This guide takes the pipeline in `hdl_version/` (sample ROM → loader → FFT → power spectrum → power BRAM) through
**simulation first**, then **synthesis and programming** on the DE1-SoC (Cyclone V `5CSEMA5F31C6`).

The current goal is simulation. The testbench writes `waterfall.bin`, and `c_version`'s `--fpga-file` mode draws it in
the SDL GUI on the laptop. Running the reader on the DE1-SoC's ARM is a stretch goal (see [B5](#b5-getting-results-off-the-board-through-the-arm-stretch-goal)).

![Data flow: main.c records samples, the FPGA testbench turns them into waterfall.bin, main.c --fpga-file draws it](../docs/data_flow.svg)

`docs/data_flow.png` is a PNG copy of the same diagram for the report. To change the diagram, edit the SVG.

Paths below are relative to `hdl_version/` unless they start with the repo root.

---

## 0. One-time setup (Windows PC)

1. **Quartus Prime Lite** with **Cyclone V** device support. In the installer, also tick
   **Questa - Intel FPGA Starter Edition**. Quartus 20.1 and older ship ModelSim-Intel FPGA Starter
   instead; the same `.do` script works there.
2. **Questa license.** Questa Starter is free but needs a license file:
   - Get one at the Intel/Altera **Self-Service Licensing Center**. Choose *Questa\*-Intel FPGA Starter Edition*,
     enter your PC's NIC (MAC) address (`ipconfig /all`, "Physical Address"), and download the `.dat` file.
   - Save it somewhere permanent (e.g. `C:\intelFPGA_lite\license.dat`), then set the environment variable
     `LM_LICENSE_FILE` to that path (Start → "Edit the system environment variables").
   - Restart Questa. If it says "Unable to checkout a license", the path or NIC address is wrong.
3. **Clone the repo:**
   ```sh
   git config --global core.autocrlf false
   git clone https://github.com/kaaldana1/waterfall-sdr
   ```
4. **Sample files.** The ROMs are filled from `.hex` files that are not all in git:

   | Set | Folder | How to get it on the PC |
   |-----|--------|------------------------|
   | Synthetic tone (known answer: frame *f* peaks at bin 10 + *f*) | `sim/vectors/` (git-ignored) | `python scripts/gen_test_vectors.py --out sim/vectors --fft-size 256 --frames 32` |
   | Radio samples | repo root `output/` (git-ignored) | On the machine with the dongle: `sudo ./build/waterfall --get-samples 32 --fft_size 256` (see the README), then copy `output/` over |

   `sample_cfg.svh` stores **absolute paths** for the machine that generated it. You don't need to edit it:
   `scripts/localize_cfg.tcl` rewrites the paths for the machine you're on, and both scripts below call it.

---

## Part A: Simulation (Questa Intel FPGA Starter)

`sim/questa/run.do` compiles the sources listed in `hdl_version.f` plus one testbench from `tb/`.

| Testbench | Checks |
|-----------|--------|
| `tb_fft_butterfly` | the butterfly arithmetic: directed vectors, 5000 random vectors, and a check against real-valued math |
| `tb_top` | the whole pipeline: RAM contents after each LOAD, every (frame, bin) written once, power = re² + im², `power_bram` registers and every word read back over Avalon. Writes `rtl_power.txt`, `rtl_power.hex`, `waterfall.bin` |

### A1. Run from the Questa GUI

1. Start **Questa** (Start menu → *Questa - Intel FPGA Starter Edition*). You don't need Quartus open.
2. In the Transcript window at the bottom:
   ```tcl
   cd C:/path/to/waterfall-sdr/hdl_version/sim/questa
   do run.do
   ```
   This compiles everything into `work/` and runs `tb_top` on `sim/vectors`.
3. Other runs. Variables stay set for the rest of the Questa session, so set them back when you switch:
   ```tcl
   set TB tb_fft_butterfly; do run.do      # butterfly unit test
   set TB tb_top; do run.do                # back to the pipeline
   set CFG_DIR ../../../output; do run.do  # pipeline on the radio samples
   set WAVES 1; do run.do                  # opens the Wave window with top's signals
   ```
   Use forward slashes in Questa paths, even on Windows.

### A2. Run without the GUI

From a terminal with Questa on the PATH (e.g. `C:\intelFPGA_lite\<version>\questa_fse\win64`):
```sh
cd hdl_version/sim/questa
vsim -c -do "do run.do; quit -f"
vsim -c -do "set TB tb_fft_butterfly; do run.do; quit -f"
```

### A3. What a pass looks like

`tb_top` on the 32-frame synthetic tone:
```
tb_top: FftN=256 frames=32 lanes=4 batches=8 ComponentW=16
reached DONE after 26682 cycles: LOAD 8216, FFT 16400, FLUSH 2064 (per batch 1027 / 2050 / 258)
power_bram registers:
  register STATUS       = 1
  register FRAMES       = 32
  register BINS         = 256
  register LANES        = 4
  register ROWS_WRITTEN = 1024
avalon readback: all 8192 power words match the flush
wrote rtl_power.txt, rtl_power.hex, waterfall.bin
PASS tb_top: pipeline ran 32 frames, all checks passed
```
`tb_fft_butterfly` ends with `PASS tb_fft_butterfly: 7568 checks`. A failure prints `FAIL ...` lines and stops on `$fatal`.

### A4. Compare against the model and the C code

`tb_top` writes `rtl_power.txt` into `sim/questa/`. From `hdl_version/`:
```sh
python scripts/compare.py --cfg sim/questa/cfg/sample_cfg.svh --rtl sim/questa/rtl_power.txt
```
- `PASS bit-exact` means every bin matches the Python fixed-point model (`scripts/fft_model.py`).
- To compare against the **C program's** DSP chain as well, build `scripts/c_reference.c` (any C compiler), run it
  on the same `memory.hex`, and pass `--c-ref`:
  ```sh
  cc -O2 -o c_reference scripts/c_reference.c -lm
  ./c_reference sim/vectors/memory.hex 256 32 > c_power.txt
  python scripts/compare.py --cfg sim/questa/cfg/sample_cfg.svh --rtl sim/questa/rtl_power.txt --c-ref c_power.txt
  ```
- `--csv out.csv` writes every bin (RTL, model, C, dB) for plots in the report.

### A5. Waveforms

`set WAVES 1; do run.do` adds clk, rst, `current_state` (LOAD/FFT/FLUSH/DONE), the Avalon port and top's internal
wires. To look deeper, drag signals from the *Objects* window, or type `add wave sim:/tb_top/dut/fft/*`. Then
`restart -f; run -all`. The full run is about 0.43 ms of simulated time.

### A6. Show the result in the SDL GUI (laptop)

`sim/questa/waterfall.bin` holds little-endian uint32 power values, one 256-bin row per frame. That is the same
format `arm/waterfall_read.c` produces on the board. Copy it to the laptop and run:
```sh
cd c_version
./build/waterfall --fpga-file path/to/waterfall.bin
```
(Build steps are in the README.)

### A7. Troubleshooting

| Symptom | Fix |
|---------|-----|
| `Unable to checkout a license` | `LM_LICENSE_FILE` is wrong or the license is for another NIC. Restart Questa after changing it. |
| `localize_cfg: ... sample_cfg.svh not found` | That sample set isn't on this PC (see step 0.4). |
| `WARNING no SAMPLE_HANN_HEX_FILE` / `undefined macro SAMPLE_HANN_HEX_FILE` | Old `output/sample_cfg.svh`. Regenerate the samples or use `sim/vectors`. |
| `$readmemh: unable to open file` | The `.hex` named in `sim/questa/cfg/sample_cfg.svh` is missing. |
| tb_top `timeout` | The FSM is stuck. Rerun with `set WAVES 1` and look at `current_state` and the `*_done` wires. |

Quartus also has *Tools → Run Simulation Tool* (NativeLink). It doesn't know the testbench include folders, so
`run.do` is the supported path.

---

## Part B: Synthesis and programming

### B1. Create the project

The script does what the New Project Wizard would do and keeps the settings in git-friendly form:
```sh
cd hdl_version/quartus
quartus_sh -t create_project.tcl                 # ROMs from sim/vectors (synthetic tone)
quartus_sh -t create_project.tcl ../../output    # ROMs from the radio samples
```
It creates `waterfall.qpf/.qsf` with:
- Device **5CSEMA5F31C6**, top level **`top`**, all sources through `../hdl_version.qip`, timing from `waterfall.sdc`.
- `clk` on **CLOCK_50 (PIN_AF14)**, constrained to 50 MHz.
- `rst` and the `avs_*` Avalon port as **virtual pins**. They are meant for the HPS bridge, not board pins, and
  virtual pins keep the whole design in the netlist, so the resource and timing numbers are real.
- `quartus/sample_cfg.svh`, a copy of the chosen config with this PC's paths. Quartus searches the project folder
  first, so it overrides `../output`. **Rerun the script whenever the samples change**, because the ROM contents
  are baked in at compile time from those hex files.

Doing it by hand instead: File → New Project Wizard, folder `hdl_version/quartus`, name `waterfall`, top `top`,
add no files, then choose Cyclone V `5CSEMA5F31C6`. Then go to Assignments → Settings → Files and add
`../hdl_version.qip` and `waterfall.sdc`. Run `quartus_sh -t ../scripts/localize_cfg.tcl ../sim/vectors .` and
add the pin and virtual-pin assignments from the script in the Assignment Editor.

### B2. Compile

Open `waterfall.qpf` and run **Processing → Start Compilation** (Ctrl+L). Check these in the Compilation Report:

| Report | Look for |
|--------|----------|
| Analysis & Synthesis → **RAM Summary** | `hann_rom` (8192 × 16, from `hann.hex`), `fft_twiddle_rom` (128 × 16), the 4 RAM banks (256 × 32) and the `power_bram` memories should all map to **M10K** blocks. If they turn into registers, the RAM template isn't being inferred. |
| Fitter → **Resource Usage Summary** | ALMs, M10K blocks and DSP blocks used vs. available (397 M10K, 87 DSP on this device) |
| Timing Analyzer → **Slow 1100mV 85C Model → Fmax / Setup summary** | positive setup slack on `clk` at 50 MHz. Negative slack shows the critical path (likely RAM read → butterfly multiply → RAM write). |

Warnings about virtual pins and "no output dependent on input pin" for `rst` are expected.

### B3. Program the board

1. Connect the DE1-SoC's **USB-Blaster II** port (the USB-B next to the power jack) and power the board on.
2. **Tools → Programmer → Hardware Setup** → choose **DE-SoC [USB-1]**.
3. Click **Auto Detect**. If it asks, pick **5CSEMA5**. The chain shows **two devices**, `SOCVHPS` (the ARM) and
   `5CSEMA5` (the FPGA).
4. Select the **5CSEMA5** row → **Change File** → `output_files/waterfall.sof` → tick **Program/Configure** → **Start**.

Command line: `quartus_pgm -m jtag -c 1 -o "p;output_files/waterfall.sof@2"` (`@2` = second device in the chain).

### B4. What you can see after programming

The current `top` has no LEDs or display pins. It runs once after configuration and parks in DONE with the powers
in `power_bram`, so programming it only shows that it fits and configures. Next steps, smallest first:

- **Status LEDs (sanity check):** add a small `de1soc_top.sv` wrapper that drives `rst` from `~KEY[0]`
  (PIN_AA14), ties `avs_read` low and shows `current_state` on `LEDR[1:0]` (PIN_V16, PIN_W16).
- **Read the BRAM over JTAG, no ARM needed:** in Platform Designer, connect a *JTAG to Avalon Master Bridge* to
  `top`'s Avalon slave. From the laptop/PC, System Console can then `master_read_32` the power words over the same
  USB cable and write them out in `waterfall.bin` order (word = (frame/4 × 256 + bin) × 4 + frame%4, see
  `rtl/power_bram.sv`). This puts real hardware results into the SDL GUI without Linux on the board.

### B5. Getting results off the board through the ARM (stretch goal)

This is already designed for in `rtl/power_bram.sv` and `arm/waterfall_read.c`:
1. Platform Designer: HPS component, with `top` as an Avalon-MM slave (word addressing, 18 address bits,
   uses `readdatavalid`) on **h2f_lw_axi_master at base 0x0010_0000**.
2. Boot Linux on the HPS from the SD card, then `gcc -O2 -o waterfall_read waterfall_read.c` and
   `sudo ./waterfall_read waterfall.bin` on the board.
3. `scp root@<board ip>:waterfall.bin .` and run `./build/waterfall --fpga-file waterfall.bin` on the laptop.
