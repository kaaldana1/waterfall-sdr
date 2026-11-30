# hdl_version

FPGA port of the waterfall SDR DSP chain: **sample buffer → Hann window → FFT → power spectrum**.
Verified in simulation against the C implementation in `../c_version`, then synthesized in Quartus Prime Lite.
Written on macOS (VS Code), synthesized on Windows (Quartus).

## Layout

```
hdl_version/
├── rtl/
│   ├── pkg/dsp_pkg.sv     shared sizes + cplx_t type (compile first)
│   ├── sample_buffer.sv
│   ├── hann_window.sv
│   ├── fft.sv
│   └── power_spectrum.sv
├── tb/                    testbenches (tb_smoke.sv checks the toolchain)
├── sim/vectors/           IQ input + expected spectra dumped from the C code
├── scripts/               helpers (vector generation, compare against C)
├── quartus/               Quartus project (.qpf/.qsf) lives here; build outputs are git-ignored
├── hdl_version.f          filelist for Verilator / Icarus
├── hdl_version.qip        Quartus include file (relative paths)
├── verible.filelist       file list for the Verible language server (go-to-definition)
└── Makefile               make lint / make sim on the Mac
```

When adding a module, add it to `hdl_version.f`, `hdl_version.qip`, and `verible.filelist`.
Every path is relative to this folder, so it can be copied or cloned anywhere.

## Editor setup (Mac)

Same toolchain as `rtl_lib` (Verilator, Icarus, Verible in `~/.local/bin`, both VS Code extensions), already installed.

1. Open this folder itself, not the repo root: `code hdl_version`. The settings use paths relative to it.
2. Accept the recommended extensions if prompted (`mshr-h.veriloghdl`, `eirikpre.systemverilog`).
3. Reload the window. Lint runs on save; F12 / Cmd-click jumps to definitions.

From the terminal:
```sh
make lint            # Verible style lint + Verilator -Wall over the RTL
make sim             # Icarus, runs tb/tb_smoke.sv
make sim TB=tb_fft   # any other testbench in tb/
```

## Moving to the Lenovo (Quartus)

Use git. The repo is already on GitHub, so:

1. On the Mac: commit and `git push`.
2. On the Lenovo (first time): `git config --global core.autocrlf false`, then `git clone https://github.com/kaaldana1/waterfall-sdr`.
   Afterwards just `git pull`.
3. In Quartus, create the project inside `hdl_version/quartus/`, then add the sources once:
   **Assignments → Settings → Files → add `../hdl_version.qip`**, or in the `.qsf`:
   `set_global_assignment -name QIP_FILE ../hdl_version.qip`
4. Commit the `.qpf`, `.qsf`, and any `.sdc` from the Lenovo so pin assignments travel back to the Mac.
   `.gitignore` already skips `db/`, `output_files/`, and other Quartus build outputs.

Keep RTL edits on the Mac and pin/constraint edits on the Lenovo, so the two machines never edit the same file.

`.gitattributes` keeps files LF in the repo and CRLF for `.qpf`/`.qsf`, so Mac/Windows diffs stay clean.
