"""A made-up track: Nova 1.1 and 1.2 take turns on one line, each with the other's notes muted, as the accepted code plays
them; it names no code, as a production's track does not. Its last note, NOTE, is one that no pattern of the dry run plays."""
NOTE = 'D6'


def stem(lab):
    p = lab.kind().plan('C5 - E5 - G5 - - - C6 - - - %s - - -' % NOTE, 164, loop=False)
    ids = ['1.1' if k % 2 == 0 else '1.2' for k in range(len(p['hits']))]
    return sum(lab.renderer(v)(p, [k for k, x in enumerate(ids) if x != v]) for v in ('1.1', '1.2'))
