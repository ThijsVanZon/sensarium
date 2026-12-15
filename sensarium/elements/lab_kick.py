"""Use when a Lab sound is a kick: the kick as a Lab kind, with its patterns, its plan, its measures and its checks."""
import numpy as np
from scipy import signal

SR = 48000
PATTERNS = {'four': 'X...X...X...X... X...X...X...X...',
            'check': 'X...XX..m...X... X...............'}   # main, main, roll, a muted slot, main; a hit with a bar to ring in
LIMITS = dict(crackle_db=14.0, step=0.25)


def plan(pattern, tempo, loop=True):
    """The hits a pattern resolves to: X a hit, m a hit planned and muted, anything else a rest, on sixteenths. A hit one
    step after the last is a roll unless it stands on a bar line. A loop gets the first hit of its next round appended."""
    s = pattern.replace(' ', '').replace('|', '')
    marks = [(i, c) for i, c in enumerate(s) if c in 'Xm']
    end = len(s)
    if loop and marks:
        end = len(s) + (marks[1][0] if len(marks) > 1 else len(s))
        marks.append((len(s) + marks[0][0], marks[0][1]))
    at = lambda i: int(round(i * 15.0 / tempo * SR))
    n, hits, mute, prev = at(end), [], [], None
    for k, (i, c) in enumerate(marks):
        roll = prev is not None and i - prev < 1.6 and i % 16 != 0
        cut = at(marks[k + 1][0]) if k + 1 < len(marks) else n
        hits.append({'at': at(i), 'cls': 'roll' if roll else 'main', 'pitch': 0.0, 'vel': 0.6 if roll else 1.0, 'cut': cut})
        if c == 'm':
            mute.append(k)
        prev = i
    return {'n': n, 'hits': hits, 'mute': mute, 'loop': loop}


def bars(pattern):
    s = pattern.replace(' ', '').replace('|', '')
    return [s[i:i + 16] for i in range(0, len(s), 16)]


def join(bars):
    return ''.join(bars)


def _band(y, f, kind):
    return signal.sosfiltfilt(signal.butter(4, f, kind, fs=SR, output='sos'), y, axis=0)


def _db(x):
    return 20 * np.log10(max(float(x), 1e-12))


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def crackle(y, plan):
    """kick.report's count: 1 ms peaks above 4 kHz more than 14 dB over the 30 ms around them, from 120 ms after each hit
    to 360 ms or the next hit, whichever is first. A hit whose slot ends before that window starts has no tail to count."""
    env = np.abs(_band(y, 4000.0, 'hp')).max(1)
    count = 0
    for h in plan['hits']:
        e = env[h['at'] + int(0.12 * SR):min(h['at'] + int(0.36 * SR), h['cut'])]
        if len(e) < 1000:
            continue
        k = (len(e) - 48) // 48
        peaks = e[:k * 48].reshape(k, 48).max(1)
        c = np.concatenate([[0.0], np.cumsum(e ** 2)])
        i = np.arange(k) * 48
        lo, hi = np.maximum(i - 720, 0), np.minimum(i + 720, len(e))
        base = np.sqrt((c[hi] - c[lo]) / (hi - lo))
        count += int((20 * np.log10(peaks / np.maximum(base, 1e-9)) > LIMITS['crackle_db']).sum())
    return count


def clean(y, plan, fn):
    """A kick's part of Clean, after the Lab's own: no steps at the joins, no crackle above 4 kHz in the tail."""
    for k, h in enumerate(plan['hits']):
        if 0 < h['at'] < len(y) and np.abs(y[h['at']] - y[h['at'] - 1]).max() > LIMITS['step']:
            return 'Clean: a step at the join of hit %d' % k
    c = crackle(y, plan)
    return 'Clean: crackle, %d peaks' % c if c else None


def no_bleed(y, plan, fn):
    """Each hit played alone, every other muted: it must equal the full render y in its own slot, and be silent elsewhere.
    Every hit is looked at outside its slot first, so a leak names the hit that leaks, not the slot it reaches."""
    H = plan['hits']
    solos = [fn(plan, sorted(set(range(len(H))) - {i} | set(plan['mute']))) for i in range(len(H))]
    for inside in (False, True):
        for i, h in enumerate(H):
            want, slot = np.zeros_like(y), np.zeros(len(y), bool)
            want[h['at']:h['cut']], slot[h['at']:h['cut']] = y[h['at']:h['cut']], True
            bad = np.argwhere((solos[i] != want) & (slot == inside)[:, None])
            if len(bad):
                j, c = bad[0]
                where = 'in its slot' if inside else ('before its onset' if j < h['at'] else 'after its cut')
                return 'no bleed: hit %d (%s%s) differs %s at sample %d, %s, by %.3g' % (
                    i, h['cls'], ', muted' if i in plan['mute'] else '', where, j, 'left right'.split()[c], solos[i][j, c] - want[j, c])
    return None


CHECKS = {'clean': clean, 'no bleed': no_bleed}


def lean(y, plan):
    """The worst moment's lean: the largest |L-R| in dB over every 60 ms window of every tail, from 110 ms to the cut;
    nan when a window is silent on a side."""
    w, worst = int(0.06 * SR), 0.0
    for k, h in enumerate(plan['hits']):
        if k in plan['mute']:
            continue
        for a in range(h['at'] + int(0.11 * SR), h['cut'] - w + 1, w):
            l, r = _rms(y[a:a + w, 0]), _rms(y[a:a + w, 1])
            if min(l, r) < 1e-9:
                return float('nan')
            worst = max(worst, abs(_db(l) - _db(r)))
    return worst


MEASURES = {'lean': lean}
