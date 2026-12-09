"""Filters that move: a high-pass that climbs over bar spans, and four-pole filters with the cutoff per sample.
Generic tools a production's mix calls; the mix itself stays with the production."""
import numpy as np
from numba import njit
from .dsp import SR, cos_gate, n_of, svf


def hp4(x, fc):
    """Four poles of high-pass on a mono signal, the cutoff per sample."""
    return svf(svf(np.ascontiguousarray(x), fc, 0.7071, 2, SR), fc, 0.7071, 2, SR)


def hp_sweep(y, spans, grid, poles=4):
    """A high-pass that climbs over each span (bars a..b, from f0 to f1); outside the spans the signal is untouched."""
    y = y.copy()
    for a, b, f0, f1 in spans:
        i0, i1 = n_of(grid.at(a)), min(len(y), n_of(grid.at(b)))
        u = np.linspace(0, 1, i1 - i0)
        fc = f0 * (f1 / f0) ** (u ** 1.3)
        seg = y[i0:i1]
        one = hp4 if poles == 4 else (lambda v, fc: svf(np.ascontiguousarray(v), fc, 0.7071, 2, SR))
        f = one(seg, fc) if seg.ndim == 1 else np.stack([one(seg[:, c], fc) for c in (0, 1)], 1)
        w = cos_gate(np.arange(i1 - i0) / SR, 0.0, 0.04)
        y[i0:i1] = seg * (1 - w if seg.ndim == 1 else (1 - w)[:, None]) + f * (w if seg.ndim == 1 else w[:, None])
    return y


@njit(cache=True, fastmath=True)
def _svf_lp(x, fc, q):
    """TPT state-variable low-pass like dsp.svf's, but with the resonance per sample too."""
    n = x.shape[0]
    y = np.empty(n)
    ic1 = 0.0
    ic2 = 0.0
    for i in range(n):
        g = np.tan(np.pi * min(max(fc[i], 5.0), 21000.0) / SR)
        k = 1.0 / q[i]
        a1 = 1.0 / (1.0 + g * (g + k))
        a2 = g * a1
        a3 = g * a2
        v3 = x[i] - ic2
        v1 = a1 * ic1 + a2 * v3
        v2 = ic2 + a2 * ic1 + a3 * v3
        ic1 = 2.0 * v1 - ic1
        ic2 = 2.0 * v2 - ic2
        y[i] = v2
    return y


def lp4(y, fc, q=None):
    """Four poles on a stereo signal: a plain two-pole low-pass, then one with the resonance q (none = no resonance)."""
    flat = np.full(len(y), 0.7071)
    q = flat if q is None else q
    return np.stack([_svf_lp(_svf_lp(np.ascontiguousarray(y[:, c]), fc, flat), fc, q) for c in (0, 1)], 1)
