"""What can be measured of a master or a stem: loudness, balance, width, which way time runs, and a picture.
Measuring shows distance, not taste: only the ear decides."""
import numpy as np
import pyloudnorm as pyln
from scipy import signal
from .dsp import SR, bp, hp, rms

METER = pyln.Meter(SR)
THIRD = [31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000,
         5000, 6300, 8000, 10000, 12500, 16000]


def lufs(y):
    """Integrated loudness (LUFS) of a stereo or mono signal; NaN under half a second."""
    if len(y) <= 0.5 * SR:
        return float('nan')
    if y.ndim == 1:
        y = np.stack([y, y], 1)
    return METER.integrated_loudness(y.astype(np.float64))


def third(y):
    """The level in each third-octave band of THIRD, in dB under the strongest band."""
    f, p = signal.welch(y.mean(1), SR, nperseg=16384)
    out = []
    for fc in THIRD:
        sel = (f >= fc / 2 ** (1 / 6)) & (f < fc * 2 ** (1 / 6))
        out.append(10 * np.log10(p[sel].sum() + 1e-20))
    out = np.array(out)
    return out - out.max()


def share_below(y, fc=120.0):
    """The share of the power below fc."""
    f, p = signal.welch(y.mean(1), SR, nperseg=16384)
    return float(p[f < fc].sum() / (p.sum() + 1e-30))


def band_rms(y, lo, hi):
    return rms(bp(y, lo, hi, 4))


def a_weighted(x):
    """A-weighted level (dB) of a stereo signal."""
    f, p = signal.welch(x.mean(1), SR, nperseg=8192)
    f2 = f ** 2
    a = (12194.0 ** 2 * f2 ** 2) / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194.0 ** 2) + 1e-30)
    return 10 * np.log10(np.sum(p * (a * 1.2589) ** 2) * (f[1] - f[0]) + 1e-20)


def direction(x):
    """Which way time runs, from the sound alone: the level above 1 kHz in 2 ms steps; the mean of its steepest 2 % of rises
    minus the mean of its steepest 2 % of falls (dB per step). Struck and plucked sounds rise faster than they fall: positive.
    The same audio backwards gives the same number with the other sign."""
    v = hp(x.mean(1), 1000.0, 4)
    k = SR // 500
    e = 10 * np.log10(np.mean(v[:len(v) // k * k].reshape(-1, k) ** 2, 1) + 1e-9)
    d = np.diff(e)
    m = max(len(d) // 50, 1)
    return float(np.sort(d)[-m:].mean() - np.sort(-d)[-m:].mean())


def picture(z, grid, sections, png):
    """Peak level and spectrogram of a master over its bars, with a line and a name where each section starts.
    sections: {name: (first bar, bar after the last)}."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    f, t, sp = signal.spectrogram(z.mean(1), SR, nperseg=4096, noverlap=2048)
    level = 10 * np.log10(sp + 1e-14)
    fig, ax = plt.subplots(2, 1, figsize=(18, 9), gridspec_kw=dict(height_ratios=[1, 3]), sharex=True)
    k = SR // 50
    e = 20 * np.log10(np.abs(z[:len(z) // k * k]).max(1).reshape(-1, k).max(1) + 1e-6)
    ax[0].plot(np.arange(len(e)) * k / SR / grid.bar + 1, e, lw=0.5, color='k')
    ax[0].set_ylim(-50, 0)
    ax[0].set_ylabel('peak dBFS')
    ax[1].pcolormesh(t / grid.bar + 1, f, level, vmin=level.max() - 85, vmax=level.max() - 5, cmap='magma', shading='auto')
    ax[1].set_yscale('log')
    ax[1].set_ylim(25, 20000)
    ax[1].set_xlabel('bar')
    for name, (a, _) in sections.items():
        for x in ax:
            x.axvline(a, color='c', lw=0.7)
        ax[0].text(a + 0.3, -6, name, fontsize=9)
    ax[1].set_xticks(range(1, grid.bars + 1, 8))
    plt.tight_layout()
    plt.savefig(png, dpi=70)
    plt.close(fig)
