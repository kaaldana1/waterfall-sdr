"""Bit-exact model of the hardware FFT + power spectrum, used by scripts/run_waterfall_read_test.sh.

  FRAMES=12 python3 waterfall_read_model.py gen               write hann.hex: pre-windowed test tones, one per frame
  FRAMES=12 python3 waterfall_read_model.py check <twiddle>   compare dump.txt / power.txt against the model,
                                                   write expected.bin (what waterfall_read should produce)

Mirrors the RTL exactly: bit-reversed load, radix-2 DIT, Q1.7 twiddles, +64 >>> 7 rounding,
16-bit wrap per component, power = re^2 + im^2. Exits 1 on any mismatch.
"""
import math, os, random, struct, sys

N, LOG2N = 256, 8
FRAMES = int(os.environ.get('FRAMES', 12))

def s8(v): v &= 0xff; return v - 256 if v & 0x80 else v
def s16(v): v &= 0xffff; return v - 65536 if v & 0x8000 else v
def bitrev(v): return int(format(v, '08b')[::-1], 2)

def gen():
    random.seed(1)
    with open('hann.hex', 'w') as f:
        for fr in range(FRAMES):
            k0 = 5 + 17 * fr + 0.3          # off-bin tone so the window matters
            amp = 120 if fr % 3 == 0 else 60
            for n in range(N):
                w = 0.5 * (1 - math.cos(2 * math.pi * n / N))
                i = amp * math.cos(2 * math.pi * k0 * n / N) + random.gauss(0, 4)
                q = amp * math.sin(2 * math.pi * k0 * n / N) + random.gauss(0, 4)
                I = max(-128, min(127, round(i * w))); Q = max(-128, min(127, round(q * w)))
                f.write('%04x\n' % (((I & 0xff) << 8) | (Q & 0xff)))

def check():
    tw = [int(l, 16) for l in open(sys.argv[2])]
    x = [int(l, 16) for l in open('hann.hex')]
    rtl = {}
    for l in open('dump.txt'):
        fr, k, v = l.split(); rtl[(int(fr), int(k))] = int(v, 16)
    want = {}; mism = 0; peak_inter = 0; worst_err = 0; report = []
    for fr in range(FRAMES):
        a = [(s8(x[fr*N + bitrev(n)] >> 8), s8(x[fr*N + bitrev(n)])) for n in range(N)]
        for s in range(LOG2N):
            h = 1 << s
            for bs in range(0, N, 2 * h):
                for j in range(h):
                    w = tw[j << (LOG2N - 1 - s)]; wr, wi = s8(w >> 8), s8(w)
                    (ar, ai), (br, bi) = a[bs+j], a[bs+j+h]
                    tr = (br*wr - bi*wi + 64) >> 7; ti = (br*wi + bi*wr + 64) >> 7
                    for v in (ar+tr, ai+ti, ar-tr, ai-ti): peak_inter = max(peak_inter, abs(v))
                    a[bs+j] = (s16(ar+tr), s16(ai+ti)); a[bs+j+h] = (s16(ar-tr), s16(ai-ti))
        # rtl vs bit-exact model
        for k in range(N):
            v = rtl.get((fr, k))
            if v is None or (s16(v >> 16), s16(v)) != a[k]: mism += 1
        # power words the bram should hold
        for k in range(N): want[(fr, k)] = a[k][0]**2 + a[k][1]**2
        # model vs ideal float DFT
        xs = [complex(s8(x[fr*N+n] >> 8), s8(x[fr*N+n])) for n in range(N)]
        X = [sum(xs[n] * complex(math.cos(-2*math.pi*k*n/N), math.sin(-2*math.pi*k*n/N)) for n in range(N)) for k in range(N)]
        pk = max(range(N), key=lambda k: abs(X[k]))
        err = max(abs(complex(*a[k]) - X[k]) for k in range(N)); worst_err = max(worst_err, err / abs(X[pk]))
        report.append('frame %2d: peak bin %3d (ideal %3d), |X| hw %7.0f ideal %7.0f' %
                      (fr, max(range(N), key=lambda k: abs(complex(*a[k]))), pk, abs(complex(*a[pk])), abs(X[pk])))
    got = {}
    for l in open('power.txt'):
        fr, k, v = l.split(); got.setdefault((int(fr), int(k)), []).append(int(v, 16))
    pm = sum(1 for key in want if got.get(key) != [want[key]])
    open('expected.bin', 'wb').write(b''.join(struct.pack('<I', want[(fr, k)]) for fr in range(FRAMES) for k in range(N)))
    if os.environ.get('VERBOSE'): print('\n'.join(report))
    print('FFT bins:    %d frames, rtl vs bit-exact model mismatches: %d' % (FRAMES, mism))
    print('power words: %d bins, %d written, mismatches/missing/dupes: %d' % (len(want), sum(map(len, got.values())), pm))
    print('largest |component| at any stage: %d (16-bit signed max 32767)' % peak_inter)
    print('worst error vs ideal float DFT: %.3f%% of the frame peak' % (100 * worst_err))
    sys.exit(1 if mism or pm else 0)

{'gen': gen, 'check': check}[sys.argv[1]]()
