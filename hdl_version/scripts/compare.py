#!/usr/bin/env python3
"""
Compare the RTL's power spectrum (tb_top's rtl_power.txt) against

  1. the bit-exact fixed-point model (fft_model.py): must match exactly.
     A mismatch here is an RTL bug, and the first bad (frame, bin) is printed
     along with the complex FFT value so you can find it in the waves.

  2. the C program's floating-point DSP chain (c_reference, built from the
     functions in c_version/src/main.c): cannot match bit for bit (8-bit
     Q1.7 twiddles, 8-bit windowed input, rounding per stage), so it reports
     how close the hardware is:
       - peak bin per frame (should be identical)
       - dB error over the bins within --range-db of each frame's peak
       - correlation of the dB spectra
     Bin 0 differs on purpose: main.c's DSP_iq_to_complex subtracts 127.5,
     the hardware subtracts 128, so C has an extra +0.5 DC offset.

usage: compare.py --cfg ../output/sample_cfg.svh --rtl sim/build/rtl_power.txt
                  [--c-ref sim/build/c_power.txt] [--csv sim/build/compare.csv]
exit status 0 = RTL matches the model and every peak matches C
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fft_model  # noqa: E402


def db(p):
    return 10.0 * math.log10(p + 1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--rtl', required=True)
    ap.add_argument('--c-ref', help='output of c_reference (frame bin power)')
    ap.add_argument('--csv', help='write frame,bin,rtl,model,c,rtl_db,c_db per bin')
    ap.add_argument('--range-db', type=float, default=30.0,
                    help='compare dB only for C bins within this much of the frame peak (default 30)')
    a = ap.parse_args()

    cfg = fft_model.read_cfg(a.cfg)
    n, frames = cfg['FFT_SIZE'], cfg['NUM_FRAMES']
    print(f'config: {n}-point FFT, {frames} frames, ComponentW {fft_model.component_width(n)}')

    rtl_bins, rtl_p = fft_model.read_rtl_dump(a.rtl, frames, n)
    model_bins, model_p = fft_model.fixed_point_model(cfg)
    ok = True

    # ---- 1. bit exact -------------------------------------------------------
    bad = [(f, k) for f in range(frames) for k in range(n) if rtl_p[f][k] != model_p[f][k]]
    missing = sum(1 for f in range(frames) for k in range(n) if rtl_p[f][k] is None)
    if missing:
        print(f'FAIL: {missing} bins missing from {a.rtl}')
        ok = False
    if bad:
        ok = False
        print(f'FAIL bit-exact: {len(bad)} of {frames * n} bins differ from the fixed-point model')
        for f, k in bad[:10]:
            print(f'  frame {f} bin {k}: rtl X={rtl_bins[f][k]} P={rtl_p[f][k]}   '
                  f'model X={model_bins[f][k]} P={model_p[f][k]}')
    else:
        print(f'PASS bit-exact: all {frames * n} bins match the fixed-point model')

    # ---- 2. against the C program --------------------------------------------
    c_p = None
    if a.c_ref:
        c_p = fft_model.read_power_table(a.c_ref, frames, n)
        peak_fail, errs, worst = [], [], (0.0, None)
        xs, ys = [], []
        for f in range(frames):
            pr = max(range(n), key=lambda k: rtl_p[f][k])
            pc = max(range(n), key=lambda k: c_p[f][k])
            if pr != pc:
                peak_fail.append((f, pr, pc))
            floor = db(c_p[f][pc]) - a.range_db
            for k in range(1, n):  # skip DC, see docstring
                cd, rd = db(c_p[f][k]), db(rtl_p[f][k])
                xs.append(cd)
                ys.append(rd)
                if cd >= floor:
                    e = rd - cd
                    errs.append(e)
                    if abs(e) > abs(worst[0]):
                        worst = (e, (f, k))
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        sxx = sum((x - mx) ** 2 for x in xs)
        syy = sum((y - my) ** 2 for y in ys)
        corr = sxy / math.sqrt(sxx * syy) if sxx and syy else float('nan')

        if peak_fail:
            ok = False
            print(f'FAIL peak bin: {len(peak_fail)} of {frames} frames peak in a different bin than C')
            for f, pr, pc in peak_fail[:10]:
                print(f'  frame {f}: rtl peak bin {pr}, C peak bin {pc}')
        else:
            print(f'PASS peak bin: all {frames} frames peak in the same bin as the C program')
        if errs:
            mean = sum(errs) / len(errs)
            mae = sum(abs(e) for e in errs) / len(errs)
            print(f'info vs C ({len(errs)} bins within {a.range_db:g} dB of each peak, DC excluded): '
                  f'mean {mean:+.2f} dB, mean |err| {mae:.2f} dB, worst {worst[0]:+.2f} dB at frame/bin {worst[1]}')
        print(f'info vs C: correlation of dB spectra (all bins but DC) = {corr:.4f}')

    if a.csv:
        with open(a.csv, 'w') as fh:
            fh.write('frame,bin,rtl_power,model_power,c_power,rtl_db,c_db\n')
            for f in range(frames):
                for k in range(n):
                    cp = c_p[f][k] if c_p else ''
                    cdb = f'{db(cp):.3f}' if c_p else ''
                    fh.write(f'{f},{k},{rtl_p[f][k]},{model_p[f][k]},{cp},{db(rtl_p[f][k]):.3f},{cdb}\n')
        print(f'wrote {a.csv}')

    print('RESULT:', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
