"""
Shared helpers for the FFT pipeline testbench scripts.

  read_cfg()        parses output/sample_cfg.svh (sizes + hex file paths)
  read_hex()        reads a $readmemh-style file (one hex word per line)
  fixed_point_model bit-exact copy of the RTL datapath:
                      hann.hex word -> unpack_re_im (sign extend I, Q)
                      -> bit-reversed load -> radix-2 DIT stages with the
                      fft_butterfly arithmetic (Q1.7 twiddle, +64 >>> 7,
                      truncate to ComponentW) -> re^2 + im^2 (power_spectrum),
                      truncated to 32 bits like power_bram
  read_rtl_dump()   reads the rtl_power.txt the tb_top testbench writes

Widths follow dsp_pkg.sv: ComponentW = FftLog2N + RawSampleW, RawSampleW = 8.
"""
import re
from pathlib import Path

RAW_SAMPLE_W = 8          # dsp_pkg RawSampleW = SampleWordW / 2
TWIDDLE_COMPONENT_W = 8   # dsp_pkg TwiddleWordW / 2 (Q1.7)
POWER_W = 32              # power_bram PowerW


def read_cfg(path):
    """Return {'FFT_SIZE': 256, 'NUM_FRAMES': 32, ..., 'HANN_HEX_FILE': '/abs/hann.hex', ...}."""
    cfg = {}
    for m in re.finditer(r'`define[ \t]+SAMPLE_(\w+)[ \t]+(.+)', Path(path).read_text()):
        key, val = m.group(1), m.group(2).strip()
        cfg[key] = val.strip('"') if val.startswith('"') else int(val, 0)
    for need in ('FFT_SIZE', 'NUM_FRAMES', 'DEPTH'):
        if need not in cfg:
            raise SystemExit(f'{path}: missing `define SAMPLE_{need}')
    return cfg


def read_hex(path):
    words = []
    for line in Path(path).read_text().splitlines():
        line = line.split('//')[0].strip()
        if line and not line.startswith('@'):
            words.append(int(line, 16))
    return words


def to_signed(v, bits):
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


def bit_reverse(i, bits):
    r = 0
    for _ in range(bits):
        r = (r << 1) | (i & 1)
        i >>= 1
    return r


def component_width(fft_size):
    return (fft_size.bit_length() - 1) + RAW_SAMPLE_W  # FftMaxGrowth / 2


def butterfly(a, b, w, comp_w):
    """One fft_butterfly.sv evaluation. a, b, w are (re, im) ints; returns (A', B')."""
    frac = TWIDDLE_COMPONENT_W - 1
    half = 1 << (frac - 1)                          # the RTL's SumW'(64)
    t_re = (b[0] * w[0] - b[1] * w[1] + half) >> frac  # >> on Python ints is arithmetic, like >>>
    t_im = (b[0] * w[1] + b[1] * w[0] + half) >> frac
    return ((to_signed(a[0] + t_re, comp_w), to_signed(a[1] + t_im, comp_w)),
            (to_signed(a[0] - t_re, comp_w), to_signed(a[1] - t_im, comp_w)))


def unpack_word(word, word_w=16):
    """unpack_re_im: upper half = I (re), lower half = Q (im), both sign extended."""
    h = word_w // 2
    return to_signed(word >> h, h), to_signed(word, h)


def fixed_point_fft(frame_words, twiddles, comp_w):
    """frame_words: N packed {I, Q} words (already windowed). Returns N (re, im) bins."""
    n = len(frame_words)
    log2n = n.bit_length() - 1
    x = [None] * n
    for i, wd in enumerate(frame_words):          # loader writes word i at address bitrev(i)
        x[bit_reverse(i, log2n)] = unpack_word(wd)
    tw = [unpack_word(t) for t in twiddles]
    for stage in range(log2n):                    # same loop order as fft_controller
        block = 2 << stage
        half = block // 2
        for start in range(0, n, block):
            for j in range(half):
                w = tw[j << (log2n - 1 - stage)]
                x[start + j], x[start + j + half] = butterfly(x[start + j], x[start + j + half], w, comp_w)
    return x


def fixed_point_model(cfg):
    """Returns (bins[frame][k] = (re, im), power[frame][k]) for the whole recording."""
    n, frames = cfg['FFT_SIZE'], cfg['NUM_FRAMES']
    hann = read_hex(cfg['HANN_HEX_FILE'])
    tw = read_hex(cfg['TWIDDLE_HEX_FILE'])
    if len(hann) < n * frames:
        raise SystemExit(f"{cfg['HANN_HEX_FILE']}: {len(hann)} words, need {n * frames}")
    if len(tw) < n // 2:
        raise SystemExit(f"{cfg['TWIDDLE_HEX_FILE']}: {len(tw)} words, need {n // 2}")
    comp_w = component_width(n)
    bins, power = [], []
    for f in range(frames):
        x = fixed_point_fft(hann[f * n:(f + 1) * n], tw[:n // 2], comp_w)
        bins.append(x)
        power.append([(re * re + im * im) & ((1 << POWER_W) - 1) for re, im in x])
    return bins, power


def read_rtl_dump(path, frames, n):
    """rtl_power.txt lines: frame bin re im power. Returns (bins, power) like fixed_point_model."""
    bins = [[None] * n for _ in range(frames)]
    power = [[None] * n for _ in range(frames)]
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        f, k, re_, im_, p = (int(v) for v in line.split())
        bins[f][k] = (re_, im_)
        power[f][k] = p
    return bins, power


def read_power_table(path, frames, n):
    """frame bin power lines (c_reference output). Returns power[frame][k] as floats."""
    power = [[None] * n for _ in range(frames)]
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        f, k, p = line.split()
        if int(f) < frames:
            power[int(f)][int(k)] = float(p)
    return power
