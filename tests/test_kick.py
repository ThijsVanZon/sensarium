import unittest

import numpy as np

from sensarium.core.dsp import SR, TAU, n_of
from sensarium.core.grid import Grid
from sensarium.elements.kick import Kick, duck

P = dict(blast=-28.0, room_t60=0.40, room_side=(0.020, 0.100), close=-9.0, knee=0.72, glue=1.5, side_hp=200.0,
         deep=dict(room_t60=1.5, blast=5.0))


def hit(kind, semis, length):
    """A plain sine thump, the room fed by its first 20 ms."""
    t = np.arange(n_of(length)) / SR
    y = np.sin(TAU * 50.0 * 2 ** (semis / 12) * t) * np.exp(-t / 0.12)
    return y, y * np.exp(-t / 0.02)


class KickTest(unittest.TestCase):
    def setUp(self):
        self.grid = Grid(128, 4)
        self.kick = Kick(self.grid, hit, P, {'deep': 1.2}, room_seed=1)

    def test_rolls_only_off_the_bar_line(self):
        g = self.grid
        kinds = [h['kind'] for h in self.kick.classify([dict(t=g.at(1, 14)), dict(t=g.at(1, 15)), dict(t=g.at(2)),
                                                        dict(t=g.at(2, 4)), dict(t=g.at(2, 4.5), kind='deep')])]
        self.assertEqual(kinds, ['main', 'roll', 'main', 'main', 'deep'])

    def test_plain_hit_peaks_at_full_scale_and_repeats(self):
        g = self.grid
        y, parts = self.kick.render([dict(t=j * g.beat) for j in range(16)], g.n, parts=True)
        self.assertEqual(y.shape, (g.n, 2))
        self.assertAlmostEqual(np.abs(y[:n_of(2 * g.bar)]).max(), 1.0, delta=0.02)
        self.assertEqual(parts['kinds'], ['main'] * 16)
        np.testing.assert_array_equal(self.kick.render([dict(t=0.0)], g.n), self.kick.render([dict(t=0.0)], g.n))

    def test_duck_dips_at_each_hit_and_comes_back(self):
        g = self.grid
        parts = dict(onsets=[g.at(2), g.at(3)], kinds=['main', 'roll'])
        d = duck(parts, g.n, 0.5)
        self.assertAlmostEqual(d[n_of(g.at(2))], 0.5)
        self.assertAlmostEqual(d[n_of(g.at(3))], 0.7)
        self.assertEqual(d[n_of(g.at(2)) - n_of(0.01)], 1.0)
        self.assertGreater(d[n_of(g.at(2) + 0.5)], 0.98)
