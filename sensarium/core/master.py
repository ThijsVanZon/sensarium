"""The master's last steps: a true-peak limiter, true peak, the finish to a loudness target under a ceiling, and delivery
as a 24-bit wav and a 320 kbps mp3."""
import hashlib
import json
import os
import subprocess
import lameenc
import numpy as np
import soundfile as sf
from numba import njit
from scipy.signal import resample_poly
from .dsp import SR, db, dbg, knee, over
from .measure import lufs


@njit(cache=True)
def _sliding_min(r, w):
    n = r.shape[0]
    out = np.empty(n)
    # monotonic deque (indices)
    dq = np.empty(n, np.int64)
    head = 0
    tail = 0
    j = 0
    for i in range(n):
        while j < n and j <= i + w:
            while tail > head and r[dq[tail - 1]] >= r[j]:
                tail -= 1
            dq[tail] = j
            tail += 1
            j += 1
        while dq[head] < i:
            head += 1
        out[i] = r[dq[head]]
    return out


@njit(cache=True)
def _release(s, a):
    out = np.empty_like(s)
    prev = s[0]
    for i in range(s.shape[0]):
        v = s[i]
        if v < prev:
            prev = v
        else:
            prev = prev + a * (v - prev)
        out[i] = prev
    return out


def limiter_gain(x, ceil_lin, look_ms=1.6, rel_ms=70.0):
    """True-peak lookahead limiter -> per-sample gain (never lets a 4x
    oversampled peak exceed ceil_lin)."""
    up = resample_poly(x, 4, 1, axis=0)
    pk = np.abs(up).max(axis=1)
    n = len(x)
    pk = pk[: n * 4].reshape(n, 4).max(axis=1)
    r = np.minimum(1.0, ceil_lin / np.maximum(pk, 1e-9))
    w = int(look_ms / 1000 * SR)
    h = _sliding_min(r, w)
    # box average over w keeps the ramp below the requirement
    c = np.cumsum(np.concatenate([[0.0], h]))
    idx = np.arange(n)
    lo = np.maximum(idx - w, 0)
    s = (c[idx + 1] - c[lo]) / (idx + 1 - lo)
    s = np.minimum(s, h)  # safety
    a = 1 - np.exp(-1 / (rel_ms / 1000 * SR))
    return _release(s, a)


def true_peak_db(x):
    up = resample_poly(x, 4, 1, axis=0)
    return db(np.abs(up).max())


def write_mp3(path, x):
    """320 kbps MP3 via LAME, from 16-bit with TPDF dither."""
    rng = np.random.default_rng(0)
    d = (rng.uniform(-1, 1, x.shape) + rng.uniform(-1, 1, x.shape)) / 32768.0
    pcm = np.clip(np.round((x + d) * 32767), -32768, 32767).astype("<i2")
    enc = lameenc.Encoder()
    enc.set_bit_rate(320)
    enc.set_in_sample_rate(SR)
    enc.set_channels(2)
    enc.set_quality(2)
    with open(path, "wb") as f:
        f.write(enc.encode(pcm.tobytes()) + enc.flush())


def identity():
    """The sensarium checkout this runs from: its full commit, after the last tag (<tag>-<commits since>-g<commit>) if there
    is one, '-dirty' when it has changes or untracked files; or why it can't tell."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        with open(os.path.join(root, 'multi-repo-stack.json'), encoding='utf-8') as f:
            named = json.load(f).get('repository')
    except (OSError, ValueError):
        named = None
    if not str(named).endswith('/sensarium'):                # the package copied elsewhere, a repository's root included; a fork counts
        return 'unknown (not a sensarium checkout)'
    git = lambda *a: subprocess.run(['git', '-C', root, *a], capture_output=True, text=True).stdout.strip()
    try:
        top = git('rev-parse', '--show-toplevel')
    except OSError:
        return 'unknown (no git)'
    if not top or not os.path.samefile(top, root):          # sensarium's tree as a plain copy, maybe inside another repository
        return 'unknown (not a sensarium checkout)'
    described = git('describe', '--tags', '--long', '--always', '--abbrev=40')
    return described + '-dirty' if git('status', '--porcelain', '--untracked-files=normal') else described


def finish(y, grid, windows, target_lufs, ceil_db):
    """The master's last step: one gain that brings the loudest of the bar spans in windows to target_lufs, a knee from about
    1.1 dB below ceil_db to 0.3 dB above it (oversampled), and the limiter at ceil_db. The limiter takes some loudness back,
    so the gain is measured again and the step made once more. Prints where the peaks were before the knee; returns the master,
    the gain it used and the limiter's gain."""
    loudest = lambda x: max(lufs(grid.seg(x, a, b)) for a, b in windows)
    c = dbg(ceil_db + 0.3)

    def step(g):
        z = over(y * g, lambda v: c * knee(v / c, 0.85), 4)
        lim = limiter_gain(z, dbg(ceil_db), look_ms=2.0, rel_ms=90.0)
        return z * lim[:, None], lim

    g = dbg(target_lufs - loudest(y))
    z, _ = step(g)
    g *= dbg(target_lufs - loudest(z))
    z, lim = step(g)
    pre = np.abs(y * g).max(1)
    top = []
    for i in np.argsort(pre)[::-1]:
        if all(abs(i - j) > SR // 4 for j in top):
            top.append(i)
        if len(top) == 8:
            break
    at = lambda i: (i / SR / grid.bar + 1, (i / SR / grid.bar % 1) * 16)
    print('highest moments before the knee: ' + ', '.join('%+.1f at bar %d step %.1f' % (db(pre[i]), *at(i)) for i in top), flush=True)
    print('before the knee: peak %.2f dBFS; share of time above the knee %.4f %%, above the ceiling %.4f %%' % (
        db(pre.max()), 100 * np.mean(pre > 0.85 * c), 100 * np.mean(pre > dbg(ceil_db))), flush=True)
    return z, g, lim


def deliver(z, path):
    """Write the master z as path.wav (24-bit) and path.mp3, and print for the production's notes which sensarium made them,
    the sha256 of each, and what the mp3 decodes to."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sf.write(path + '.wav', z, SR, subtype='PCM_24')
    write_mp3(path + '.mp3', z)
    d, _ = sf.read(path + '.mp3')
    who = identity()
    def sha(ext):
        with open(path + ext, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()
    print('delivered %s.wav (sha256 %s) and .mp3 (sha256 %s) with sensarium %s; the mp3 decodes to %d samples against %d, '
          'true peak %.2f dBTP, %.2f LUFS' % (path, sha('.wav'), sha('.mp3'), who, len(d), len(z), true_peak_db(d), lufs(d)), flush=True)
    return who
