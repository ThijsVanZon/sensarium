import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf

from sensarium.core import dsp, master, measure
from sensarium.core.dsp import SR, TAU
from sensarium.core.grid import Grid
from sensarium.core.sweep import hp_sweep


def sine(f, seconds, amp=1.0):
    return amp * np.sin(TAU * f * np.arange(int(seconds * SR)) / SR)


class GridTest(unittest.TestCase):
    def test_places_and_curves(self):
        g = Grid(120, 8)          # a bar is 2 s
        self.assertEqual(g.n, 16 * SR)
        self.assertEqual(g.at(3, 4), 4.5)
        self.assertEqual(len(g.seg(g.new(), 2, 4)), 4 * SR)
        gain = g.gain([(1, 0.0), (2, -6.0)])
        self.assertEqual(gain.shape, (g.n, 1))
        self.assertAlmostEqual(gain[2 * SR, 0], dsp.dbg(-6.0))
        self.assertAlmostEqual(g.expcurve([(1, 100.0), (3, 400.0)])[2 * SR], 200.0)


class DspTest(unittest.TestCase):
    def test_noise_is_seeded(self):
        np.testing.assert_array_equal(dsp.white(1000, 7), dsp.white(1000, 7))

    def test_filters_keep_their_side(self):
        low, high = sine(100.0, 1.0), sine(5000.0, 1.0)
        self.assertLess(dsp.rms(dsp.hp(low, 1000.0, 4)[SR // 2:]), 0.01 * dsp.rms(low))
        self.assertGreater(dsp.rms(dsp.hp(high, 1000.0, 4)[SR // 2:]), 0.95 * dsp.rms(high))
        self.assertLess(dsp.rms(dsp.lp(high, 1000.0, 4)[SR // 2:]), 0.01 * dsp.rms(high))

    def test_saw_is_in_tune_and_in_range(self):
        y = dsp.osc_saw(np.full(SR, 110.0), 0.0, SR)
        self.assertLess(np.abs(y).max(), 1.2)
        self.assertIn(np.sum((y[:-1] < 0) & (y[1:] >= 0)), (109, 110))          # one rising zero crossing per cycle


class MixTest(unittest.TestCase):
    def test_sweep_leaves_the_rest_alone(self):
        g = Grid(120, 4)
        y = np.stack([dsp.white(g.n, 1), dsp.white(g.n, 2)], 1)
        z = hp_sweep(y, [(2, 3, 30.0, 400.0)], g)
        outside = np.r_[0:dsp.n_of(g.at(2)), dsp.n_of(g.at(3)):g.n]
        np.testing.assert_array_equal(z[outside], y[outside])
        self.assertFalse(np.array_equal(g.seg(z, 2, 3), g.seg(y, 2, 3)))


class MeasureTest(unittest.TestCase):
    def test_lufs(self):
        y = np.stack([sine(997.0, 5.0, dsp.dbg(-20.0))] * 2, 1)
        self.assertAlmostEqual(measure.lufs(y), -20.0, delta=0.1)
        self.assertTrue(np.isnan(measure.lufs(y[:SR // 4])))

    def test_direction_tells_time(self):
        t = np.arange(SR // 4) / SR
        pluck = np.tile(np.sin(TAU * 3000.0 * t) * np.exp(-t / 0.03), 8)
        x = np.stack([pluck, pluck], 1)
        self.assertGreater(measure.direction(x), 0)
        self.assertLess(measure.direction(x[::-1]), 0)


class MasterTest(unittest.TestCase):
    def test_limiter_holds_the_ceiling(self):
        y = np.stack([sine(60.0, 2.0, 3.0) + dsp.white(2 * SR, 3) * 0.5] * 2, 1)
        ceil = dsp.dbg(-1.0)
        z = y * master.limiter_gain(y, ceil)[:, None]
        self.assertLessEqual(master.true_peak_db(z), -1.0 + 0.1)

    def test_finish_brings_the_loudest_window_to_the_target_under_the_ceiling(self):
        g = Grid(120.0, 8)
        y = np.stack([dsp.white(g.n, 1), dsp.white(g.n, 2)], 1) * 0.1
        y[:g.n // 2] *= 0.25
        z, _, _ = master.finish(y, g, [(1, 5), (5, 9)], -9.0, -1.0)
        self.assertAlmostEqual(measure.lufs(g.seg(z, 5, 9)), -9.0, delta=0.1)       # one step alone lands near -9.3
        self.assertLessEqual(master.true_peak_db(z), -1.0 + 0.1)

    def test_deliver_writes_both_files_and_names_the_engine(self):
        z = np.stack([sine(440.0, 1.0, 0.5)] * 2, 1)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'out', 'track')
            who = master.deliver(z, path)
            wav, sr = sf.read(path + '.wav')
            mp3, _ = sf.read(path + '.mp3')
        self.assertEqual(sr, SR)
        self.assertLess(np.abs(wav - z).max(), 2.0 ** -23)
        self.assertGreater(len(mp3), 0.9 * len(z))
        self.assertIsInstance(who, str)
        self.assertTrue(who)

    def test_stamp_names_only_a_sensarium_checkout(self):
        package = os.path.dirname(os.path.dirname(os.path.abspath(master.__file__)))
        code = 'import sys; sys.path.insert(0, sys.argv[1]); from sensarium.core.master import identity; print(identity())'
        stamp = lambda root: subprocess.run([sys.executable, '-I', '-B', '-c', code, root], capture_output=True, text=True).stdout.strip()
        git = lambda d, *a: subprocess.run(['git', '-C', d, '-c', 'user.name=t', '-c', 'user.email=t@localhost',
                                            '-c', 'commit.gpgsign=false', '-c', 'tag.gpgsign=false', *a],
                                           check=True, capture_output=True, text=True).stdout.strip()
        ours = '{"repository": "someone/sensarium"}'          # sensarium or a fork of it
        with tempfile.TemporaryDirectory() as d:
            checkout, outer, track = os.path.join(d, 'checkout'), os.path.join(d, 'outer'), os.path.join(d, 'track')
            vendor = os.path.join(outer, 'vendor')
            for root, at, selector in ((checkout, checkout, ours), (outer, vendor, ours),
                                       (track, track, '{"repository": "someone/a-track"}')):
                os.makedirs(at)
                git(root, 'init', '-q')
                shutil.copytree(package, os.path.join(at, 'sensarium'), ignore=shutil.ignore_patterns('__pycache__'))
                with open(os.path.join(at, 'multi-repo-stack.json'), 'w', encoding='utf-8') as f:
                    f.write(selector)
                git(root, 'add', '-A')
                git(root, 'commit', '-q', '-m', 'x')
            head = git(checkout, 'rev-parse', 'HEAD')
            self.assertEqual(stamp(checkout), head)
            git(checkout, 'tag', '26.1.0')
            self.assertEqual(stamp(checkout), '26.1.0-0-g' + head)          # the full commit, at a tag too
            open(os.path.join(checkout, 'sensarium', 'elements', 'stray.py'), 'w').close()
            self.assertEqual(stamp(checkout), '26.1.0-0-g' + head + '-dirty')    # an untracked file counts as a change
            self.assertEqual(stamp(vendor), 'unknown (not a sensarium checkout)')    # sensarium's tree inside another repository
            self.assertEqual(stamp(track), 'unknown (not a sensarium checkout)')     # the package at another repository's root
