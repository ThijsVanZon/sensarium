"""A production's timeline: its tempo and length, and places on it. Bars count from 1; a step is a 16th."""
import numpy as np
from .dsp import SR, dbg, n_of


class Grid:
    def __init__(self, bpm, bars):
        self.bpm = float(bpm)
        self.beat = 60.0 / self.bpm
        self.bar = 4 * self.beat
        self.step = self.bar / 16
        self.bars = bars
        self.n = int(round(bars * self.bar * SR))

    def at(self, bar, step=0.0):
        """Seconds of a bar and a step in 16ths (fractions allowed)."""
        return (bar - 1) * self.bar + step * self.step

    def seg(self, y, a, b):
        """Bars a up to b of y (b not included)."""
        return y[n_of(self.at(a)):n_of(self.at(b))]

    def new(self, n=None):
        """A silent stereo buffer, the whole timeline long unless n is given."""
        return np.zeros((self.n if n is None else n, 2))

    def curve(self, points, n=None, db_=False):
        """A value per sample from (bar, value) points, straight between them and held outside. db_=True: a gain."""
        xs = np.array([(b - 1) * self.bar for b, _ in points])
        v = np.interp(np.arange(self.n if n is None else n) / SR, xs, [p for _, p in points])
        return dbg(v) if db_ else v

    def expcurve(self, points, n=None):
        """Like curve, but straight in log (for frequencies)."""
        return np.exp(self.curve([(b, np.log(v)) for b, v in points], n))

    def gain(self, points):
        """A stereo gain per sample from (bar, dB) points."""
        return self.curve(points, db_=True)[:, None]
