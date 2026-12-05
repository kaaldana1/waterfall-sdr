#!/usr/bin/env python3
"""
Make synthetic test vectors in the same format the C program's --get-samples
writes, so the testbenches can run without the radio:

  memory.hex      {I[7:0], Q[7:0]} two's complement samples
  hann.hex        same samples, Hann-windowed (port of hann_window_packed_IQ)
  twiddle.hex     W_N^k, k < N/2, {re, im} Q1.7 (port of generate_twiddle_lut)
  sample_cfg.svh  sizes + absolute paths to the files above

Two scenes:
  --scene tone (default)  a complex tone that steps one bin per frame
      (bin = start + frame) plus a little noise, so the expected waterfall is a
      diagonal line and the peak bin of every frame is known in advance.
  --scene realistic       looks like an RTL-SDR capture: Gaussian noise floor,
      DC spike, a strong and a weak steady carrier, a slowly drifting carrier,
      an FM-like wideband signal, bursty key-fob style packets and a short
      chirp. Samples are continuous across frames, like a real recording.
      Bin numbers below assume 256 points and scale with --fft-size.

usage: gen_test_vectors.py --out sim/vectors [--fft-size 256] [--frames 32] [--scene realistic]
       then simulate from sim/questa with  do run.do  (CFG_DIR defaults to ../vectors)
"""
import argparse
import math
import random
from pathlib import Path


def c_round(v):  # C round(): halves away from zero (Python's round() is banker's)
    return int(math.floor(abs(v) + 0.5)) * (1 if v >= 0 else -1)


def s8(v):
    return ((v + 128) & 0xFF) - 128


def hann_window_packed_iq(word, n, fft_points):
    window = 0.5 * (1.0 - math.cos((2.0 * math.pi * n) / (fft_points - 1)))
    i_w = s8(c_round(s8(word >> 8) * window))
    q_w = s8(c_round(s8(word & 0xFF) * window))
    return ((i_w & 0xFF) << 8) | (q_w & 0xFF)


def twiddle_word(k, fft_points):
    re = math.cos(2.0 * math.pi * k / fft_points)
    im = -math.sin(2.0 * math.pi * k / fft_points)
    q = lambda v: s8(int(min(c_round(v * 128.0), 127)))
    return ((q(re) & 0xFF) << 8) | (q(im) & 0xFF)


def realistic_iq(n, frames, rng):
    """(I, Q) floats for every sample of a capture-like scene, |I|,|Q| < ~110 so nothing clips."""
    scale = n / 256.0                      # signal layout is drawn for 256 bins
    total = n * frames
    two_pi = 2.0 * math.pi

    def phase_step(bins):                  # radians per sample for a tone at a (fractional) bin
        return two_pi * bins / n

    # key-fob style packets: (first frame, frames on), repeated 3 times with gaps
    bursts = []
    for start in (int(frames * 0.15), int(frames * 0.55)):
        for rep in range(3):
            bursts.append((start + rep * 4, 2))
    chirp_start, chirp_frames = int(frames * 0.78), max(2, frames // 12)

    ph = {k: rng.uniform(0, two_pi) for k in ('steady', 'weak', 'drift', 'fm', 'burst', 'chirp')}
    audio = audio_slow = 0.0
    out = []
    for t in range(total):
        f = t // n                          # frame index
        x = complex(rng.gauss(0, 3.0), rng.gauss(0, 3.0))   # noise floor, ~3 LSB like an 8-bit ADC
        x += complex(1.5, -1.0)             # DC offset -> spike at bin 0

        # strong steady carrier (fractional bin, so it leaks a little like a real one)
        ph['steady'] += phase_step(40.3 * scale)
        x += 34.0 * complex(math.cos(ph['steady']), math.sin(ph['steady']))

        # weak steady carrier near the noise floor
        ph['weak'] += phase_step(205.0 * scale)
        x += 5.0 * complex(math.cos(ph['weak']), math.sin(ph['weak']))

        # carrier drifting slowly upward (oscillator warming up), fading in and out
        drift_bin = (95.0 + 0.05 * t / n + 0.8 * math.sin(two_pi * t / (n * 40.0))) * scale
        ph['drift'] += phase_step(drift_bin)
        fade = 0.6 + 0.4 * math.sin(two_pi * t / (n * frames * 0.7))
        x += 16.0 * fade * complex(math.cos(ph['drift']), math.sin(ph['drift']))

        # FM-like wideband signal: deviation up to ~+-8 bins, modulated by low-passed noise ("audio")
        audio += 0.02 * (rng.gauss(0, 1.0) - audio)
        audio_slow += 0.0005 * (rng.gauss(0, 1.0) - audio_slow)
        dev = 8.0 * scale * max(-1.0, min(1.0, 4.0 * audio + 10.0 * audio_slow))
        ph['fm'] += phase_step(150.0 * scale + dev)
        x += 18.0 * complex(math.cos(ph['fm']), math.sin(ph['fm']))

        # bursty OOK packets: on/off keyed inside the frame
        if any(b <= f < b + d for b, d in bursts):
            ph['burst'] += phase_step(70.0 * scale)
            if (t // (n // 4)) % 3 != 2:    # keying pattern
                x += 24.0 * complex(math.cos(ph['burst']), math.sin(ph['burst']))

        # short chirp sweeping across the band
        if chirp_start <= f < chirp_start + chirp_frames:
            sweep = (t - chirp_start * n) / (chirp_frames * n)
            ph['chirp'] += phase_step((175.0 + 25.0 * sweep) * scale)
            x += 20.0 * complex(math.cos(ph['chirp']), math.sin(ph['chirp']))

        out.append((x.real, x.imag))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True, help='output directory (absolute paths go into sample_cfg.svh)')
    ap.add_argument('--fft-size', type=int, default=256)
    ap.add_argument('--frames', type=int, default=32)
    ap.add_argument('--start-bin', type=int, default=10, help='tone bin of frame 0')
    ap.add_argument('--amplitude', type=float, default=100.0, help='tone amplitude, I/Q are 8-bit')
    ap.add_argument('--noise', type=float, default=4.0, help='uniform noise amplitude')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--scene', choices=('tone', 'realistic'), default='tone',
                    help='tone = diagonal test line, realistic = SDR-capture-like scene')
    a = ap.parse_args()

    n, frames = a.fft_size, a.frames
    if n & (n - 1) or n < 4:
        raise SystemExit('--fft-size must be a power of 2')
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)

    if a.scene == 'realistic':
        samples = realistic_iq(n, frames, rng)
    else:
        samples = []
        for f in range(frames):
            k = (a.start_bin + f) % n
            for i in range(n):
                ph = 2.0 * math.pi * k * i / n
                samples.append((a.amplitude * math.cos(ph) + rng.uniform(-a.noise, a.noise),
                                a.amplitude * math.sin(ph) + rng.uniform(-a.noise, a.noise)))

    raw, hann = [], []
    clipped = 0
    for t, (i_f, q_f) in enumerate(samples):
        iv, qv = c_round(i_f), c_round(q_f)
        clipped += not (-128 <= iv <= 127 and -128 <= qv <= 127)
        iv = s8(max(-128, min(127, iv)))
        qv = s8(max(-128, min(127, qv)))
        word = ((iv & 0xFF) << 8) | (qv & 0xFF)
        raw.append(word)
        hann.append(hann_window_packed_iq(word, t % n, n))
    if clipped:
        print(f'note: {clipped} samples clipped to 8 bits')

    (out / 'memory.hex').write_text(''.join(f'{w:04X}\n' for w in raw))
    (out / 'hann.hex').write_text(''.join(f'{w:04X}\n' for w in hann))
    (out / 'twiddle.hex').write_text(''.join(f'{twiddle_word(k, n):04X}\n' for k in range(n // 2)))
    (out / 'sample_cfg.svh').write_text(
        f'// Generated by scripts/gen_test_vectors.py (synthetic {a.scene} scene, not radio samples).\n'
        '`ifndef SAMPLE_CFG_SVH\n`define SAMPLE_CFG_SVH\n\n'
        f'`define SAMPLE_FFT_SIZE {n}\n'
        f'`define SAMPLE_NUM_FRAMES {frames}\n'
        f'`define SAMPLE_DEPTH {n * frames}\n'
        '`define SAMPLE_DATA_WIDTH 16\n'
        f'`define SAMPLE_HEX_FILE "{out}/memory.hex"\n'
        f'`define SAMPLE_HANN_HEX_FILE "{out}/hann.hex"\n'
        f'`define SAMPLE_TWIDDLE_HEX_FILE "{out}/twiddle.hex"\n' +
        (f'// expected peak bin of frame f: ({a.start_bin} + f) % {n}\n' if a.scene == 'tone' else '') +
        '\n`endif\n')
    print(f'wrote {frames} frames x {n} points ({a.scene}) to {out}')


if __name__ == '__main__':
    main()
