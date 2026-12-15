"""Use when a Lab sound is a lead: one line of notes that may slide into each other. The lead as a Lab kind: its patterns, its
plan and its measures. It adds no check to the Lab's own (Valid, Clean, Unchanged).

A pattern has one token per 16th: a note's name where it starts (A#5), '-' where it holds, '.' where it rests; '|' marks bars."""
import numpy as np
from scipy import signal

SR = 48000
NAMES = {n: i for i, n in enumerate('C C# D D# E F F# G G# A A# B'.split())}
PATTERNS = {'check': 'A#5 - - - - - B5 B5 G#5 C#6 D#5 - . A#4 - -'}    # a long note (its vibrato), a slide up, the same note again,
CHECKS = {}                                                              # a slide down, a leap up, a leap down, a rest, a new attack


def _slots(pattern):
    return [x for x in pattern.split() if x != '|']


def bars(pattern):
    s = _slots(pattern)
    return [' '.join(s[i:i + 16]) for i in range(0, len(s), 16)]


def join(bars):
    return ' '.join(bars)


def plan(pattern, tempo, loop=True):
    """The notes a pattern resolves to, each {at (sample), t0, t1 (s), note (midi)}. A loop gets its next round's first beat
    appended, so its last note slides on as it will when it repeats."""
    s = _slots(pattern)
    s += s[:4] if loop else []
    step, notes = 15.0 / tempo, []
    for i, x in enumerate(s):
        if x == '-' and notes and notes[-1][1] == i:
            notes[-1][1] = i + 1
        elif x not in '-.':
            notes.append([i, i + 1, 12 * (int(x[-1]) + 1) + NAMES[x[:-1]]])
    hits = [{'at': int(round(a * step * SR)), 't0': a * step, 't1': b * step, 'note': m} for a, b, m in notes]
    return {'n': int(round(len(s) * step * SR)), 'hits': hits, 'mute': [], 'loop': loop}


def _band(y, f, kind):
    return signal.sosfiltfilt(signal.butter(4, f, kind, fs=SR, output='sos'), y, axis=0)


def _share(part, whole):
    return 10 * np.log10(max(float(np.sum(part ** 2)), 1e-30) / max(float(np.sum(whole ** 2)), 1e-30))


def low(y, plan):
    """The share below 200 Hz, dB."""
    return _share(_band(y, 200.0, 'lp'), y)


def top(y, plan):
    """The share above 4 kHz, dB: where the drive's grit and the saws' edge are."""
    return _share(_band(y, 4000.0, 'hp'), y)


def width(y, plan):
    """The side against the mid from 200 Hz up, dB."""
    h = _band(y, 200.0, 'hp')
    return _share(h[:, 0] - h[:, 1], h[:, 0] + h[:, 1])


MEASURES = {'low': low, 'top': top, 'width': width}
