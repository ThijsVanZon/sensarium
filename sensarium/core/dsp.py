"""Signal building blocks every production uses: notes, levels, noise, placing, filters, shaping, oscillators and space.

Everything runs at 48 kHz. Oscillators are band-limited (PolyBLEP), the state-variable filter takes a cutoff per sample,
drive is run oversampled (`over`), and reverbs are convolutions with synthesised stereo impulse responses.
"""
import numpy as np
from numba import njit
from scipy import signal

SR = 48000
TAU = 2 * np.pi
NOTE = {n: i for i, n in enumerate(['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'])}
NOTE.update({'Db': 1, 'Eb': 3, 'Gb': 6, 'Ab': 8, 'Bb': 10})


# ---------------------------------------------------------------------- notes and levels
def midi(name):
    """'G1' -> 31, 'Ab4' -> 68."""
    return 12 * (int(name[-1]) + 1) + NOTE[name[:-1]]


def hz(m):
    m = midi(m) if isinstance(m, str) else m
    return 440.0 * 2 ** ((np.asarray(m, dtype=np.float64) - 69) / 12)


def dbg(v):
    return 10 ** (np.asarray(v, dtype=np.float64) / 20.0)


def db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-12))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)) + 1e-30))


# ---------------------------------------------------------------------- noise
def rng(seed):
    return np.random.default_rng(seed)


def white(n, seed):
    return rng(seed).standard_normal(n)


def slow_noise(n, rate_hz, seed):
    """Smooth random motion with unit standard deviation, its spectrum falling above rate_hz."""
    k = max(int(SR / (rate_hz * 8)), 1)
    m = n // k + 16
    c = signal.sosfilt(signal.butter(2, 0.25, 'lp', output='sos'), white(m + 64, seed))[64:]
    c /= np.std(c) + 1e-12
    return np.interp(np.arange(n) / k, np.arange(m), c)


# ---------------------------------------------------------------------- placing
def n_of(s):
    return int(round(s * SR))


def pan_st(mono, pan):
    """Constant-power pan, pan in [-1, 1]."""
    return np.stack([mono * np.sqrt(0.5 * (1 - pan)), mono * np.sqrt(0.5 * (1 + pan))], 1)


def put(buf, t0, sig, gain=1.0, pan=None):
    """Add sig into buf at t0 seconds. Mono goes to both sides at the same level, or panned (constant power)."""
    i0 = n_of(t0)
    if sig.ndim == 1:
        sig = np.stack([sig, sig], 1) if pan is None else pan_st(sig, pan) * np.sqrt(2)
    if i0 < 0:
        sig, i0 = sig[-i0:], 0
    n = min(len(sig), len(buf) - i0)
    if n > 0:
        buf[i0:i0 + n] += gain * sig[:n]


def fade_edges(x, fin=0.002, fout=0.006):
    n = len(x)
    a, b = min(n_of(fin), n), min(n_of(fout), n)
    w = np.ones(n)
    if a:
        w[:a] = 0.5 - 0.5 * np.cos(np.pi * np.arange(a) / a)
    if b:
        w[n - b:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(b) / b)
    return x * (w if x.ndim == 1 else w[:, None])


# ---------------------------------------------------------------------- filters
def sos(x, s, zero=False):
    return signal.sosfiltfilt(s, x, axis=0) if zero else signal.sosfilt(s, x, axis=0)


def hp(x, f, order=2, zero=False):
    return sos(x, signal.butter(order, f, 'hp', fs=SR, output='sos'), zero)


def lp(x, f, order=2, zero=False):
    return sos(x, signal.butter(order, min(f, 0.49 * SR), 'lp', fs=SR, output='sos'), zero)


def bp(x, lo, hi, order=2, zero=False):
    return sos(x, signal.butter(order, [lo, min(hi, 0.49 * SR)], 'bp', fs=SR, output='sos'), zero)


def biquad(kind, f0, gain_db=0.0, q=0.707):
    """An RBJ cookbook 'peak' or 'highshelf' as one sos row."""
    A = 10 ** (gain_db / 40.0)
    w0 = 2 * np.pi * f0 / SR
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2 * q)
    if kind == "peak":
        b = [1 + alpha * A, -2 * cw, 1 - alpha * A]
        a = [1 + alpha / A, -2 * cw, 1 - alpha / A]
    elif kind == "highshelf":
        s2 = 2 * np.sqrt(A) * alpha
        b = [A * ((A + 1) + (A - 1) * cw + s2), -2 * A * ((A - 1) + (A + 1) * cw),
             A * ((A + 1) + (A - 1) * cw - s2)]
        a = [(A + 1) - (A - 1) * cw + s2, 2 * ((A - 1) - (A + 1) * cw),
             (A + 1) - (A - 1) * cw - s2]
    else:
        raise ValueError(kind)
    b = np.array(b) / a[0]
    a = np.array(a) / a[0]
    return np.concatenate([b, a])[None, :]


def peak(x, f0, q, gain_db):
    """A bell (RBJ)."""
    return signal.sosfilt(biquad('peak', f0, gain_db, q), x, axis=0)


@njit(cache=True, fastmath=True)
def svf(x, fc, q, mode, sr):
    """TPT state-variable filter (Zavalishin), the cutoff fc per sample. mode 0 low-pass, 1 band-pass, 2 high-pass."""
    n = x.shape[0]
    y = np.empty(n)
    ic1 = 0.0
    ic2 = 0.0
    k = 1.0 / q
    for i in range(n):
        f = fc[i]
        if f > 0.45 * sr:
            f = 0.45 * sr
        if f < 5.0:
            f = 5.0
        g = np.tan(np.pi * f / sr)
        a1 = 1.0 / (1.0 + g * (g + k))
        a2 = g * a1
        a3 = g * a2
        v3 = x[i] - ic2
        v1 = a1 * ic1 + a2 * v3
        v2 = ic2 + a2 * ic1 + a3 * v3
        ic1 = 2.0 * v1 - ic1
        ic2 = 2.0 * v2 - ic2
        if mode == 0:
            y[i] = v2
        elif mode == 1:
            y[i] = v1
        else:
            y[i] = x[i] - k * v1 - v2
    return y


# ---------------------------------------------------------------------- shaping
def cos_gate(t, a, b):
    """0 before a, a raised cosine up to 1 at b."""
    return 0.5 - 0.5 * np.cos(np.pi * np.clip((t - a) / max(b - a, 1e-9), 0.0, 1.0))


def knee(v, start=0.7):
    """Linear up to `start`, then a tanh knee that ends at 1."""
    u = np.abs(v)
    return np.sign(v) * (np.minimum(u, start) + (1 - start) * np.tanh(np.maximum(u - start, 0.0) / (1 - start)))


def over(x, f, k=4):
    """f on x at k times the sample rate."""
    y = signal.resample_poly(x, k, 1, axis=0)
    return signal.resample_poly(f(y), 1, k, axis=0)[:len(x)]


def mono_low(y, f=200.0):
    """From f down both sides carry the same signal (the house rule: everything from 200 Hz down is mono)."""
    m, s = (y[:, 0] + y[:, 1]) / 2, (y[:, 0] - y[:, 1]) / 2
    s = hp(s, f, 4, zero=True)
    return np.stack([m + s, m - s], 1)


# ---------------------------------------------------------------------- oscillators
@njit(cache=True, fastmath=True)
def blep(t, dt):
    """The PolyBLEP correction for a saw at phase t (0..1) that moves dt per sample."""
    if t < dt:
        t = t / dt
        return t + t - t * t - 1.0
    elif t > 1.0 - dt:
        t = (t - 1.0) / dt
        return t * t + t + t + 1.0
    return 0.0


@njit(cache=True, fastmath=True)
def osc_saw(freq, phase0, sr):
    n = freq.shape[0]
    out = np.empty(n)
    ph = phase0
    for i in range(n):
        dt = freq[i] / sr
        out[i] = 2.0 * ph - 1.0 - blep(ph, dt)
        ph += dt
        if ph >= 1.0:
            ph -= 1.0
    return out


@njit(cache=True, fastmath=True)
def osc_pulse(freq, pw, phase0, sr):
    """Band-limited pulse = difference of two BLEP saws, DC removed."""
    n = freq.shape[0]
    out = np.empty(n)
    ph = phase0
    for i in range(n):
        dt = freq[i] / sr
        ph2 = ph + pw[i]
        if ph2 >= 1.0:
            ph2 -= 1.0
        s1 = 2.0 * ph - 1.0 - blep(ph, dt)
        s2 = 2.0 * ph2 - 1.0 - blep(ph2, dt)
        out[i] = (s1 - s2) + (2.0 * pw[i] - 1.0)
        ph += dt
        if ph >= 1.0:
            ph -= 1.0
    return out


# ---------------------------------------------------------------------- space
@njit(cache=True, fastmath=True)
def _pingpong(L, R, dl, dr, fb, damp_a, hp_a):
    n = L.shape[0]
    bl = np.zeros(dl + 1)
    br = np.zeros(dr + 1)
    wl = 0
    wr = 0
    oL = np.empty(n)
    oR = np.empty(n)
    lpL = 0.0
    lpR = 0.0
    hpL = 0.0
    hpR = 0.0
    for i in range(n):
        yl = bl[wl]
        yr = br[wr]
        # damping in the loop: one-pole LP then one-pole HP
        lpL += damp_a * (yl - lpL)
        lpR += damp_a * (yr - lpR)
        hpL += hp_a * (lpL - hpL)
        hpR += hp_a * (lpR - hpR)
        fl = lpL - hpL
        fr = lpR - hpR
        oL[i] = yl
        oR[i] = yr
        # cross feedback: L feeds R and vice versa (ping-pong); input mono into L
        bl[wl] = 0.5 * (L[i] + R[i]) + fb * fr
        br[wr] = fb * fl
        wl += 1
        if wl > dl:
            wl = 0
        wr += 1
        if wr > dr:
            wr = 0
    return oL, oR


def pingpong(x_st, delay_s, fb=0.4, damp_hz=5000, hp_hz=250):
    """A stereo echo whose repeats cross from side to side, each darker (damp_hz) and thinner (hp_hz) than the last."""
    dl = dr = int(delay_s * SR)
    damp_a = 1 - np.exp(-2 * np.pi * damp_hz / SR)
    hp_a = 1 - np.exp(-2 * np.pi * hp_hz / SR)
    oL, oR = _pingpong(np.ascontiguousarray(x_st[:, 0]), np.ascontiguousarray(x_st[:, 1]),
                       dl, dr, fb, damp_a, hp_a)
    return np.stack([oL, oR], 1)


def make_ir(rt60_low=3.2, rt60_high=1.1, predelay=0.02, seed=1, width=1.0):
    """A stereo hall: sparse early reflections and a dense tail, different per side, whose decay time falls with
    frequency from rt60_low to rt60_high (as in a real hall). width 0 is mono, 1 as made."""
    rng = np.random.default_rng(seed)
    early_span = 0.08
    n = int(rt60_low * 1.15 * SR)
    t = np.arange(n) / SR
    edges = [0, 150, 400, 1000, 2500, 5000, 9000, 24000]
    rts = np.geomspace(rt60_low, rt60_high, len(edges) - 1)
    ir = np.zeros((n, 2))
    for ch in range(2):
        noise = rng.standard_normal(n)
        tail = np.zeros(n)
        for k in range(len(edges) - 1):
            lo, hi = edges[k], edges[k + 1]
            if lo == 0:
                band = signal.sosfilt(signal.butter(4, hi, "lp", fs=SR, output="sos"), noise)
            elif hi >= SR / 2:
                band = signal.sosfilt(signal.butter(4, lo, "hp", fs=SR, output="sos"), noise)
            else:
                band = signal.sosfilt(signal.butter(4, [lo, hi], "bandpass", fs=SR, output="sos"), noise)
            tail += band * np.exp(-6.91 * t / rts[k])
        # diffuse build-up of the tail
        tail *= 1 - np.exp(-t / 0.012)
        ir[:, ch] = tail
    # early reflections
    er = np.zeros((n, 2))
    for k in range(14):
        d = predelay + rng.uniform(0.004, early_span)
        idx = int(d * SR)
        g = rng.uniform(0.3, 1.0) * (1 - (d - predelay) / (early_span * 1.3))
        p = rng.uniform(-1, 1)
        er[idx, 0] += g * np.sqrt(0.5 * (1 - p))
        er[idx, 1] += g * np.sqrt(0.5 * (1 + p))
    er = signal.sosfilt(signal.butter(2, 7000, "lp", fs=SR, output="sos"), er, axis=0)
    shift = int(predelay * SR)
    tail = np.zeros_like(ir)
    tail[shift:] = ir[: n - shift]
    ir = tail / np.sqrt((tail ** 2).sum() / 2) + 0.9 * er / max(np.sqrt((er ** 2).sum() / 2), 1e-9)
    m = (ir[:, 0] + ir[:, 1]) / 2
    s = (ir[:, 0] - ir[:, 1]) / 2 * width
    ir = np.stack([m + s, m - s], 1)
    ir /= np.sqrt((ir ** 2).sum() / 2)
    return ir


def convolve_st(x_st, ir):
    """Each side through its own side of the IR, plus a little of the other side for size."""
    L = signal.oaconvolve(x_st[:, 0], ir[:, 0])[: len(x_st)]
    R = signal.oaconvolve(x_st[:, 1], ir[:, 1])[: len(x_st)]
    Lx = signal.oaconvolve(x_st[:, 1], ir[:, 0])[: len(x_st)]
    Rx = signal.oaconvolve(x_st[:, 0], ir[:, 1])[: len(x_st)]
    return np.stack([L + 0.35 * Lx, R + 0.35 * Rx], 1) / 1.35
