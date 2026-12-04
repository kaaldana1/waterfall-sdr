#!/usr/bin/env bash
# Full-pipeline test: sample ROM -> loader -> FFT -> power_spectrum -> power_bram -> Avalon reads
# -> arm/waterfall_read.c (built for this machine, reading a fake /dev/mem) -> compared to the bit-exact model.
#
# usage (from anywhere):  hdl_version/scripts/run_waterfall_read_test.sh [frames ...]
#   default runs 12 frames (full batches) and 10 frames (partial last batch)
#   VERBOSE=1 also prints the per-frame peak bins
# needs: iverilog, python3, cc. Builds in sim/build/waterfall_read_<frames>/ (gitignored).
set -euo pipefail
cd "$(dirname "$0")/.."
HDL=$PWD
TWIDDLE=$HDL/sim/vectors/twiddle_256.hex   # 256-point Q1.7 twiddles from c_version --get-samples

if [ $# -eq 0 ]; then set -- 12 10; fi
RTL=($(grep -v -E '^(//|\+)' hdl_version.f))

for FR in "$@"; do
    echo "======== $FR frames"
    B=$HDL/sim/build/waterfall_read_$FR
    mkdir -p "$B"

    # test-only config: same macros c_version writes to output/sample_cfg.svh, pointed at the test vectors
    cat > "$B/sample_cfg.svh" <<EOF
\`ifndef SAMPLE_CFG_SVH
\`define SAMPLE_CFG_SVH
\`define SAMPLE_FFT_SIZE 256
\`define SAMPLE_NUM_FRAMES $FR
\`define SAMPLE_DEPTH $((FR * 256))
\`define SAMPLE_DATA_WIDTH 16
\`define SAMPLE_HEX_FILE "$B/hann.hex"
\`define SAMPLE_HANN_HEX_FILE "$B/hann.hex"
\`define SAMPLE_TWIDDLE_HEX_FILE "$TWIDDLE"
\`endif
EOF

    (cd "$B" && FRAMES=$FR python3 "$HDL/scripts/waterfall_read_model.py" gen)
    iverilog -g2012 -I"$B" -o "$B/tb_waterfall_read.vvp" "${RTL[@]}" tb/tb_waterfall_read.sv

    cd "$B"
    vvp -n tb_waterfall_read.vvp | grep -v '\$finish'
    FRAMES=$FR python3 "$HDL/scripts/waterfall_read_model.py" check "$TWIDDLE"
    python3 "$HDL/scripts/fake_mem.py"
    cc -Wall -Wextra -O2 -DMEM_PATH='"fake_mem.bin"' -DLW_BRIDGE_BASE=0 -o waterfall_read "$HDL/arm/waterfall_read.c"
    ./waterfall_read waterfall.bin
    cmp waterfall.bin expected.bin
    echo "PASS: waterfall.bin matches the model ($(wc -c < waterfall.bin | tr -d ' ') bytes)"
    cd "$HDL"
done
