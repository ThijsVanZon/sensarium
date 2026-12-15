"""A made-up track: Nova 1.1 and 1.2 take turns on one line, each with the other's hits muted, and its sixth hit is
pitched up 3 semitones, which no pattern of the kind plays."""


def stem(lab, which):
    p = lab.kind(which).plan('X...X...X...X... X...X...X...X...', 164, loop=False)
    p['hits'][5]['pitch'] = 3.0
    ids = ['1.1' if k % 2 == 0 else '1.2' for k in range(len(p['hits']))]
    return sum(lab.renderer(v, which)(p, [k for k, x in enumerate(ids) if x != v]) for v in ('1.1', '1.2'))
