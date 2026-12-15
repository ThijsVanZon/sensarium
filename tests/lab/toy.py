"""A made-up kick for the Lab's dry run: each hit rendered by itself into its own slot. The setting 'fault' plants one fault;
room seeds 1 to 5 give the search its cases. Nothing here is a real sound."""
import numpy as np

SR = 48000
ROOM = {1: dict(lean=(3.0, -3.0)),             # two tail windows leaning 3 dB opposite ways: level on average
        3: dict(lean=(0.5, 0.5), gain=1.6),    # level enough, but over 0 dBFS
        4: dict(lean=(0.4, -0.3)),
        5: dict(gate=0.1)}                     # silent after 100 ms: no tail to measure


def one(s, h, m):
    """One hit, m samples long, stereo: a falling sine (mono) and a quiet high noise (wide), faded out over 2.5 ms."""
    t = np.arange(m) / SR
    f = s['pitch_hz'] * 2 ** (h['pitch'] / 12) * (1 + 3 * np.exp(-t / 0.02))
    body = np.sin(2 * np.pi * (np.cumsum(f) - f[0]) / SR) * np.exp(-t / s['decay'])
    noise = np.diff(np.random.default_rng(s['room_seed']).standard_normal((m + 2, 2)), 2, axis=0) * 0.004 * np.exp(-t / 0.15)[:, None]
    x = (body[:, None] + noise) * h['vel'] * s['level']
    x -= x.mean(0)                                   # no DC
    room = ROOM.get(s['room_seed'], {})
    for k, d in enumerate(room.get('lean', ())):
        a, b = int((0.11 + 0.06 * k) * SR), int((0.17 + 0.06 * k) * SR)
        x[a:b] *= [10 ** (d / 40), 10 ** (-d / 40)]
    if 'gate' in room:
        x[int(room['gate'] * SR):] = 0.0
    x *= room.get('gain', 1.0)
    if s['fault'] == 'long-over' and h['cls'] == 'main' and m > 2 * SR:
        x *= 1.6                                     # clips only when a main hit's slot is longer than 2 s (no check's is)
    c = min(120, m)
    x[m - c:] *= (0.5 + 0.5 * np.cos(np.pi * np.arange(c) / c))[:, None]
    return x


def render(s, plan, mute):
    fault, H, n = s['fault'], plan['hits'], plan['n']
    if fault == 'raise':
        raise RuntimeError('a planted error')
    y = np.zeros((n, 2))
    if fault == 'ignore-mute':
        mute = ()
    for i, h in enumerate(H):
        if i in mute:
            continue
        a, b = h['at'], h['cut']
        if fault == 'leak-other':                  # rings on through muted slots, to the next hit that plays
            b = next((H[j]['at'] for j in range(i + 1, len(H)) if j not in mute), H[-1]['cut'])
        y[a:b] += one(s, h, b - a)
        if b < n and (fault == 'leak-main' and h['cls'] == 'main' or fault == 'leak-roll' and h['cls'] == 'roll'
                      or fault == 'leak-seam' and plan['loop'] and i == len(H) - 2):
            y[b] += 1e-3                             # one sample past the cut
        if fault == 'leak-pre' and a > 0:
            y[a - 1] += 1e-3                         # one sample before the onset
    if fault == 'loudest' and np.abs(y).max() > 0:
        y *= 0.5 / np.abs(y).max()                   # levels the line by its loudest hit
    if fault == 'length':
        y *= (SR / n) ** 0.25                        # a level set by the line's length
    if fault == 'over':
        y *= 1.6
    if fault == 'silent':
        y[:] = 0.0
    return y
