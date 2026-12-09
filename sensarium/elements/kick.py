"""Use when the production has a kick. The production brings the sound of one hit; this plays a part of hits the house way.

The house way, kept from track to track: the bass is in the hit, each layer has its own
time window, the next hit chokes the last, everything from 200 Hz down is one signal, the hit stays in the centre and only
the room that answers it is wide, and nothing clips without oversampling. A hit that follows another closely is a 'roll'
(lighter), except on a bar line; 'long' kinds such as a big hit ring on in a room of their own.
Also here: the duck that lets the other voices breathe with the kick, and a report that measures a kick on a plain beat.
"""
import numpy as np
from scipy import signal
from ..core.dsp import SR, TAU, bp, cos_gate, db, dbg, hp, knee, lp, mono_low, n_of, over, rms, white


def dark(noise):
    """The default colour of the room: dark noise."""
    return lp(lp(bp(noise, 500.0, 6000.0), 3000.0, 1), 8000.0)


class Kick:
    """grid: the production's Grid. hit(kind, semis, length) -> (the dry mono hit, what the room is fed), the production's
    own sound and its own cache. p: the levels and times of the house way (blast, room_t60, room_side, close, knee, glue,
    side_hp, and room_t60 and blast for each long kind). long: {kind: seconds of it to make}."""

    def __init__(self, grid, hit, p, long, room_seed, room_color=dark):
        self.grid, self.hit, self.p, self.long = grid, hit, p, long
        self.room_seed, self.room_color = room_seed, room_color
        self.roll_gap = 1.6 * grid.step
        self._rooms, self._g = {}, None

    def classify(self, hits):
        """hits: dicts with t (s) and optional vel, semis, kind. A hit without a kind that follows another by less than
        roll_gap is a 'roll', unless it stands on a bar line (a bar line always gets a full kick); else 'main'."""
        out = []
        for h in sorted(hits, key=lambda h: h['t']):
            h = dict(h)
            if 'kind' not in h:
                prev = out[-1]['t'] if out else -9.0
                on_bar = abs(h['t'] / self.grid.bar - round(h['t'] / self.grid.bar)) < 1e-6
                h['kind'] = 'roll' if (h['t'] - prev < self.roll_gap and not on_bar) else 'main'
            out.append(h)
        return out

    def render(self, hits, n, parts=False):
        """The kick part for these hits, n samples, stereo, the plain main hit peaking at 1.0. parts=True also returns the
        dry and the room apart, with the onsets and kinds (what duck needs)."""
        hits = self.classify(hits)
        dry, feed = np.zeros(n), np.zeros(n)
        feed_long = {k: np.zeros(n) for k in self.long}
        ons = [n_of(h['t']) for h in hits] + [n]
        for i, h in enumerate(hits):
            a, b = ons[i], min(ons[i + 1], n)
            if a >= n:
                continue
            y, f = self.hit(h['kind'], h.get('semis', 0.0), self.long.get(h['kind'], 0.6))
            m = min(len(y), b - a)
            seg, fs = y[:m].copy() * h.get('vel', 1.0), f[:m] * h.get('vel', 1.0)
            if b < n and m == b - a:          # the next hit cuts this one off: a 2.5 ms raised cosine ending on it
                c = min(n_of(0.0025), m)
                seg[-c:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(c) / c)
            dry[a:a + m] += seg
            feed_long.get(h['kind'], feed)[a:a + m] += fs
        g = self._gain()
        bl = self._blast(feed, hits, n, self.p['room_t60']) * g[1]
        for k, f in feed_long.items():
            if np.any(f):
                bl = bl + self._blast(f, hits, n, self.p[k]['room_t60'], closing=False) * g[1] * dbg(self.p[k]['blast'])
        y = self._glue(dry, bl) * g[0]
        if parts:
            return y, dict(dry=dry * g[0], blast=bl * g[0], onsets=[h['t'] for h in hits], kinds=[h['kind'] for h in hits])
        return y

    def room(self, t60):
        """The room: decaying coloured noise. The middle from the start, the sides in over room_side (the hit stays in the
        centre). The side is the middle itself turned a quarter cycle: both sides answer every frequency equally loud and
        only their phase differs, so no note can lean left or right."""
        if t60 not in self._rooms:
            n = n_of(t60 * 1.3)
            t = np.arange(n) / SR
            e = np.exp(-6.908 * t / t60) * (1 - np.exp(-t / 0.003))
            mid = self.room_color(white(n, self.room_seed)) * e
            w = cos_gate(t, *self.p['room_side'])
            side = np.imag(signal.hilbert(mid)) * w / np.sqrt(2.0)
            mid_w = mid * np.sqrt(1 - w ** 2 / 2.0)
            g = 1.0 / np.sqrt(np.sum(mid ** 2))
            self._rooms[t60] = np.stack([(mid_w + side) * g, (mid_w - side) * g], 1)
        return self._rooms[t60]

    def _blast(self, feed, hits, n, t60, closing=True):
        """The room's answer to the feed. closing: after each hit the room's top closes, and is gone by the next hit."""
        ir = self.room(t60)
        x = hp(feed, 700.0)
        y = np.stack([signal.oaconvolve(x, ir[:, c])[:n] for c in (0, 1)], 1)
        if not closing:
            return y
        lo = lp(y, 2600.0)
        g = np.ones(n)
        ons = [n_of(h['t']) for h in hits] + [n]
        for a, b in zip(ons[:-1], ons[1:]):
            if a >= n:
                continue
            tt = np.arange(min(b, n) - a) / SR
            g[a:min(b, n)] = dbg(np.interp(tt, [0.0, 0.10, 0.36, 0.8], [0.0, 0.0, self.p['close'], self.p['close'] - 6.0]))
        return lo + (y - lo) * g[:, None]

    def _glue(self, dry, bl):
        y = dry[:, None] + bl
        y = mono_low(y, self.p['side_hp'])
        y = signal.lfilter([1.0, -1.0], [1.0, -np.exp(-TAU * 5.0 / SR)], y, axis=0)
        y = over(y * dbg(self.p['glue']), lambda v: 0.97 * knee(v / 0.97, self.p['knee']), 4)
        return lp(np.clip(y, -1.0, 1.0), 16000.0, 4)

    def _gain(self):
        """(the kick's level: the plain main hit peaks at 1.0; the room's level), set once on a plain beat."""
        if self._g is None:
            self._g = (1.0, 1.0)
            n = n_of(2 * self.grid.bar)
            hits = [dict(t=j * self.grid.beat) for j in range(8)]
            _, pr = self.render(hits, n, parts=True)
            q = n_of(self.grid.beat)
            tail = np.concatenate([pr['blast'][4 * q + j * q + n_of(0.110):4 * q + j * q + n_of(0.300)] for j in range(4)])
            g_bl = dbg(self.p['blast']) / rms(tail)
            self._g = (1.0, g_bl)
            y = self.render(hits, n)
            self._g = (1.0 / np.abs(y).max(), g_bl)
        return self._g


def duck(parts, n, depth, tau=0.10, hold=0.02):
    """A gain that dips at each kick and comes back along an exponential, so the other voices breathe with the kick.
    parts: what Kick.render(..., parts=True) returns. A roll dips to 0.6 of depth, under a big hit ('deep') the others stay
    back three times as long, and a 'closer' doesn't duck them."""
    g = np.ones(n)
    for t0, kind in zip(parts['onsets'], parts['kinds']):
        if kind == 'closer':
            continue
        d = depth * (0.6 if kind == 'roll' else 1.0)
        tk = tau * (3.0 if kind == 'deep' else 1.0)
        i0 = n_of(t0)
        m = min(n_of(0.6 if kind != 'deep' else 1.2), n - i0)
        tt = np.arange(m) / SR
        g[i0:i0 + m] = np.minimum(g[i0:i0 + m], 1 - d * np.exp(-np.maximum(tt - hold, 0) / tk))
        c = min(n_of(0.005), i0)
        g[i0 - c:i0] = np.minimum(g[i0 - c:i0], 1 - d * (0.5 - 0.5 * np.cos(np.pi * np.arange(c) / c)))
    return g


BANDS = [(25, 45), (45, 70), (70, 110), (110, 180), (180, 280), (280, 450), (450, 900), (900, 1800), (1800, 3500),
         (3500, 7000), (7000, 12000), (12000, 20000)]
WINDOWS = [(0, 10), (10, 30), (30, 70), (70, 110), (110, 160), (160, 220), (220, 300), (300, 370)]


def report(y, onsets, name='kick'):
    """Print what can be measured of a kick on a plain beat: level over the beat, bands for hit and tail, the tail's lines,
    width and lean, crackle, steps, and the side below 200 Hz. onsets: the hits to measure, in seconds."""
    band = lambda x, lo, hi: signal.sosfiltfilt(signal.butter(4, [lo, min(hi, 0.49 * SR)], 'bp', fs=SR, output='sos'), x, axis=0)
    segs = lambda x, a, b: np.concatenate([x[int(o * SR) + int(a * SR / 1000):int(o * SR) + int(b * SR / 1000)] for o in onsets])
    m = y.mean(1)
    print('==', name, 'peak %.2f dBFS  rms %.2f dBFS  crest %.2f' % (db(np.abs(y).max()), db(rms(y)), db(np.abs(y).max()) - db(rms(y))))
    print('level over the beat (ms: dBFS):', '  '.join('%d-%d: %.1f' % (a, b, db(rms(segs(y, a, b)))) for a, b in WINDOWS))
    hit = lambda z: segs(z, 0, 70)
    tail = lambda z: segs(z, 110, 360)
    print('band        hit0-70  tail110-360  side-mid(hit) side-mid(tail)  L-R(tail)')
    for lo, hi in BANDS:
        yb = band(y, lo, hi)
        mb, sb = yb.mean(1), (yb[:, 0] - yb[:, 1]) / 2
        print('%5d-%-5d  %6.1f   %6.1f      %6.1f        %6.1f        %+5.2f' % (lo, hi, db(rms(hit(yb))), db(rms(tail(yb))), db(rms(hit(sb))) - db(rms(hit(mb))),
              db(rms(tail(sb))) - db(rms(tail(mb))), db(rms(tail(yb[:, 0]))) - db(rms(tail(yb[:, 1])))))
    t = tail(m)
    f, p = signal.welch(t, SR, nperseg=min(len(t), 16384))
    pk, _ = signal.find_peaks(10 * np.log10(p + 1e-30), prominence=6)
    top = sorted(pk, key=lambda i: -p[i])[:8]
    ref = p[top[0]]
    print('tail lines (Hz, dB re strongest):', '  '.join('%.0f (%.1f)' % (f[i], 10 * np.log10(p[i] / ref)) for i in top))
    b, a = signal.bilinear(*signal.zpk2tf([0, 0, 0, 0], [-2 * np.pi * 20.6] * 2 + [-2 * np.pi * 12194] * 2 + [-2 * np.pi * 107.7, -2 * np.pi * 737.9], 1), SR)
    ya = signal.lfilter(b, a, y, axis=0)
    print('A-weighted hit(0-120) minus tail(120-370): %.1f dB' % (db(rms(segs(ya, 0, 120))) - db(rms(segs(ya, 120, 370)))))
    # crackle: above 4 kHz in the tail, 1 ms peaks against the RMS of the 30 ms around them
    env = np.abs(signal.sosfilt(signal.butter(4, 4000, 'hp', fs=SR, output='sos'), y, axis=0)).max(1)
    cnt, worst = 0, 0.0
    for o in onsets:
        e = env[int(o * SR) + int(.12 * SR):int(o * SR) + int(.36 * SR)]
        if len(e) < 1000:
            continue
        w = 48
        pkenv = np.array([e[i:i + w].max() for i in range(0, len(e) - w, w)])
        base = np.array([np.sqrt(np.mean(e[max(0, i - 720):i + 720] ** 2)) for i in range(0, len(e) - w, w)])
        r = db(pkenv / np.maximum(base, 1e-9))
        cnt += int((r > 14).sum())
        worst = max(worst, float(r.max()))
    print('tail >4 kHz: 1 ms peaks more than 14 dB over the 30 ms RMS: %d per %d hits; worst %.1f dB' % (cnt, len(onsets), worst))
    d = np.abs(np.diff(y, axis=0)).max(1)
    print('biggest sample step, 4 ms before hits / first ms: %.1f / %.1f dBFS' % (db(max(d[int(o * SR) - 192:int(o * SR)].max() for o in onsets if o > 0.01)),
                                                                             db(max(d[int(o * SR):int(o * SR) + 48].max() for o in onsets))))
    lowb = band(y, 20, 200)
    print('side re mid below 200 Hz: %.1f dB' % (db(rms((lowb[:, 0] - lowb[:, 1]) / 2)) - db(rms(lowb.mean(1)))))
