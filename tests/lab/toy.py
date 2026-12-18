"""A made-up lead for the Lab's dry run: each note a sine with a sub three octaves under it in the middle and its third
harmonic in the side, faded in and out within its own slots, with no DC. The setting 'fault' plants one fault; voices 1 to 4
give the search its cases. Nothing here is a real sound."""
import numpy as np

SR = 48000
VOICE = {1: (0.5, 1.0), 2: (0.25, 1.0), 3: (1.0, 4.0), 4: (0.95, 1.0)}   # (the side against the middle, a gain): width
                                                                          # -6, -12, 0 (but over 0 dBFS) and -0.4 dB


def note(s, h, m):
    """One note, m samples long, stereo."""
    t = np.arange(m) / SR
    f = 440.0 * 2 ** ((h['note'] - 69) / 12)
    side, gain = VOICE[s['voice']]
    sub = s['sub'] * np.sin(2 * np.pi * f / 8 * t)
    mid = np.sin(2 * np.pi * f * t) + sub
    side = side * np.sin(2 * np.pi * 3 * f * t) + (sub if s['fault'] == 'wide' else 0.0)
    fade = np.minimum(1.0, np.minimum(np.arange(m), np.arange(m)[::-1]) / 240)
    x = np.stack([mid + side, mid - side], 1) * (fade * s['level'] * gain)[:, None]
    x -= np.outer(fade, x.sum(0) / fade.sum())
    if s['fault'] == 'long-over' and m > 2 * SR:
        x *= 4.0                                     # clips only when a note is longer than 2 s (no check's is)
    return x


def render(s, plan, mute):
    fault, n = s['fault'], plan['n']
    if fault == 'raise':
        raise RuntimeError('a planted error')
    y = np.zeros((n, 2))
    for i, h in enumerate(plan['hits']):
        if i not in mute:
            b = int(round(h['t1'] * SR))
            y[h['at']:b] += note(s, h, b - h['at'])
    if fault == 'length':
        y *= (SR / n) ** 0.25                        # a level set by the line's length
    if fault == 'over':
        y *= 4.0
    if fault == 'dc':
        y += 0.01
    if fault == 'silent':
        y[:] = 0.0
    if fault == 'nan':
        y[0, 0] = np.nan
    if fault == 'mono':
        y = y[:, :1]
    if fault == 'short':
        y = y[:-1]
    return y
