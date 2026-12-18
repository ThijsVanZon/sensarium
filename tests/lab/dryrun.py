"""The Lab's dry run: the design's tests on a made-up lead, each in an instance of its own. Every check is kept with what it
found, and `results.md` is printed from them into the folder it runs in: a temporary one, removed when every check passes,
or the one `--work <folder>` names, which is kept. It exits 1 if any check fails. The declared check runs it
(`tests/test_lab.py`); alone, run it with the checkout on PYTHONPATH. `--no-timing` leaves out the timing."""
import ast
import builtins
import datetime
import importlib
import importlib.util
import json
import os
import platform
import py_compile
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from sensarium.core.master import identity  # noqa: E402
from sensarium.elements import lab as L, lab_lead as lead  # noqa: E402

WORK = sys.argv[sys.argv.index('--work') + 1] if '--work' in sys.argv else tempfile.mkdtemp(prefix='lab dry run ')
KIND, TOY, TRACK = lead.__file__, os.path.join(HERE, 'toy.py'), os.path.join(HERE, 'track.py')
BASE = {'sub': 0.3, 'level': 0.3, 'voice': 2, 'fault': None}
PAT = {'bar': 'C5 - - - D#5 - - - G5 - - - A#5 - - -',
       'phrase': 'F5 - - - . . A#5 - C6 - - - . . G5 - | F5 - - - D#5 - - - C5 - - - . . . .'}
PAT2 = {'bar': 'C5 - D#5 - G5 - - - A#5 - - - G5 - - -', 'phrase': 'F5 - - - G5 - - - | A#5 - - - C6 - . .'}
BRIEF = {'title': 'Nova', 'artist': 'Toy', 'prompt': 'a made-up lead', 'card': ['low', 'top', 'width'], 'format': 'mp3',
         'level': 'loudness', 'tempo': 164, 'patterns': PAT}
HASH_1_1 = '32203cb501fe37f8800853385e025eb6b823bc65db4d520b838055368a7393a9'   # 1.1's row hash: BASE, no parent, no seed
AT = "    x = np.stack([mid + side, mid - side], 1) * (fade * s['level'] * gain)[:, None]\n"   # in the toy's note()
END = '    return y\n'                                                                          # the toy's render() ends
RESULTS = []


def open(path, mode='r', **kw):
    """Text as the files it edits hold it, on every OS: UTF-8, lines ending in LF."""
    return builtins.open(path, mode, **kw) if 'b' in mode else builtins.open(path, mode, encoding='utf-8', newline='\n', **kw)


def check(test, what, ok, found=''):
    RESULTS.append((test, what, bool(ok), str(found)))
    print('%s  %s | %s | %s' % ('PASS' if ok else 'FAIL', test, what, found), flush=True)


def refused(test, what, fn, *expect):
    """fn must be refused, for a reason that holds every expected phrase."""
    try:
        got = fn()
    except L.Refused as e:
        return check(test, what, all(x in str(e) for x in expect), 'refused: ' + str(e))
    check(test, what, False, 'not refused: %r' % (got,))


def instance(name, brief=BRIEF, machine=None):
    d = os.path.join(WORK, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(WORK, exist_ok=True)
    return L.Lab.new(d, KIND, TOY, brief, machine=machine)


def record(lab):
    return L.parse(open(lab.rec, 'rb').read())


def same(lab):
    return open(lab.rec, 'rb').read() == open(lab.copy, 'rb').read()


def track(note):
    """The made-up track's text, its last note `note`."""
    return open(TRACK).read().replace("NOTE = 'D6'", 'NOTE = %r' % note)


def unchanged(lab):
    """Unchanged against the working code, written into accepted/ as accept() writes it, but not accepted."""
    return lab._unchanged(record(lab), lab._write_code(lab._code('working')))


def cut(lab, path, keep=None):
    """The next write to path is cut off: keep(data) reaches the disk (nothing if keep is None), then the write fails."""
    def put(p, data, real=lab._put):
        if p != path:
            return real(p, data)
        del lab._put
        if keep:
            real(p, keep(data))
        raise OSError('cut off')
    lab._put = put


def attempt(fn):
    try:
        fn()
    except OSError as e:
        return str(e)


def session(folder, machine, code, env=None):
    """code, run as a session of its own on machine: a new process, a new Lab. Returns its `out`."""
    pre = ('import json, sys\nsys.path.insert(0, %r)\nfrom sensarium.elements import lab as L\nlab, out = L.Lab(%r, %r, %r), {}\n'
           'def tryit(k, f):\n    try:\n        out[k] = f()\n    except L.Refused as e:\n        out[k] = "refused: " + str(e)\n'
           % (ROOT, folder, KIND, machine))
    r = subprocess.run([sys.executable, '-B', '-c', pre + code + '\nprint(json.dumps(out))'], capture_output=True, text=True,
                       env={**os.environ, **(env or {})})
    if r.returncode:
        raise RuntimeError(r.stderr[-1500:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def make(lab, set_=None, title=None, **kw):
    """A test, then its save, as when the producer says "save"."""
    r = lab.test(set_, **kw)
    return r if 'failed' in r else dict(r, id=lab.save(r['test'], title))


def tests(lab):
    return [e[2] for e in record(lab)['LOG'] if e[1] == 'test']


def logged(lab):
    """Every audition file the log names, with its hash: {name: sha256}."""
    return {n: f if isinstance(f, str) else f[0] for e in record(lab)['LOG'] if e[1] in ('played', 'ab') for n, f in e[2]['files'].items()}


def on_disk(lab):
    d = os.path.join(lab.folder, 'auditions')
    return {n: L.sha(open(os.path.join(d, n), 'rb').read()) for n in os.listdir(d)}


def t1():
    """1 Record"""
    T = t1.__doc__
    lab = instance('1 record')
    make(lab, BASE, words='the first')
    make(lab, {'sub': 0.35}, words='more sub')
    lab.verdict('1.2', 'better')
    note = os.path.join(lab.folder, 'Nova Lab (what is where).md')
    before = open(note, 'rb').read()
    os.remove(note)
    lab.note()
    check(T, 'the note, deleted, prints again the same from variants.py alone', open(note, 'rb').read() == before,
          '%d bytes, byte for byte' % len(before))
    n = sorted(record(lab)['VARIANTS'])
    refused(T, 'an infinite setting', lambda: lab.test({'sub': float('inf')}), 'set.sub: inf is not a setting')
    refused(T, 'a nested integer settings key', lambda: lab.test({'eq': {1: 0.5}}), 'set.eq: key 1 is not a string')
    check(T, 'the refusals wrote no row, no test and used no number', sorted(record(lab)['VARIANTS']) == n and len(tests(lab)) == 2, n)
    text = open(lab.rec).read()
    bad = text.replace("'1.1': {'set':", "'1.1': {'set': {}, 'set':", 1)
    open(lab.rec, 'w').write(bad)
    refused(T, 'a duplicate key (which literal_eval would drop silently)', lab.revision, "a duplicate key 'set'")
    lab.restore()
    check(T, 'restored from the copy', same(lab) and bad != text)
    h = record(lab)['VARIANTS']['1.1']['made']['hash']
    check(T, "1.1's row hash equals the fixed value", h == HASH_1_1, h[:16])
    refused(T, "a brief whose title holds a path separator starts no instance: it goes into file names",
            lambda: instance('1 a slash', dict(BRIEF, title='Nova/2')), "the brief's title")
    check(T, '... and nothing is made', not os.path.exists(os.path.join(WORK, '1 a slash')))
    refused(T, '... nor is a brief entry taken whose artist holds a colon', lambda: lab.brief_entry(artist='Toy: B'), "the brief's artist")
    refused(T, '... or whose pattern name holds a path', lambda: lab.brief_entry(patterns={'x/../../escape': 'C5 - - -'}),
            "the brief's pattern 'x/../../escape'")
    for n in ('check', 'probe'):
        refused(T, '... or that names a pattern %s, which is the kind\'s or the Lab\'s' % n, lambda: lab.brief_entry(patterns={n: 'C5 - - -'}),
                "the brief's patterns: check and probe")
    refused(T, '... or whose level is not one by name', lambda: lab.brief_entry(level='loud'), "the brief's level: one of loudness, peak")
    refused(T, '... or whose format is not one by name', lambda: lab.brief_entry(format='../x'), "the brief's format: one of mp3, wav, both")
    keep = open(lab.rec, 'rb').read()
    for what, fn in (('a numpy number in a brief entry', lambda: lab.brief_entry(tempo=np.float64(150))),
                     ('an infinite tempo', lambda: lab.brief_entry(tempo=float('inf'))),
                     ('a numpy text as a verdict', lambda: lab.verdict('1.1', np.str_('thin')))):
        refused(T, what + ' is refused: it would not read back as written', fn, 'would not read back')
    check(T, '... and nothing is written: the record reads as before', open(lab.rec, 'rb').read() == keep and same(lab) and lab.revision())
    refused(T, '... nor does an instance start from a brief with a numpy tempo', lambda: instance('1 numpy', dict(BRIEF, tempo=np.float64(150))),
            'would not read back')
    check(T, '... and nothing is made', not os.path.exists(os.path.join(WORK, '1 numpy')))
    refused(T, '... nor from a brief without a title, which the Lab reads', lambda: instance('1 no title', {k: v for k, v in BRIEF.items()
                                                                                                         if k != 'title'}), 'the brief has no title')
    check(T, '... and nothing is made', not os.path.exists(os.path.join(WORK, '1 no title')))
    refused(T, 'a new instance in a folder that holds one is refused', lambda: L.Lab.new(lab.folder, KIND, TOY, BRIEF), 'holds a record already')
    shutil.rmtree(os.path.join(lab.folder, 'accepted'))
    refused(T, '... even with its accepted/ gone', lambda: L.Lab.new(lab.folder, KIND, TOY, BRIEF), 'holds a record already')
    check(T, '... and its record is as it was', open(lab.rec, 'rb').read() == keep)


def t2():
    """2 Edits and writes"""
    T = t2.__doc__
    lab = instance('2 edits and writes')
    make(lab, BASE)
    make(lab, {'sub': 0.35})
    make(lab, {'level': 0.25}, on='1.1')
    lab.lock('1.2', 'Nova 1')
    lab.verdict('1.3', 'too quiet')
    k = len(record(lab)['LOG'])
    for what, change, name in (
            ('a digest', lambda R: R['VARIANTS']['1.1']['made']['digests'].update(bar='0' * 64), 'VARIANTS 1.1 differs'),
            ('a lock', lambda R: R['TRUNK'].__setitem__(0, (1, '1.3') + R['TRUNK'][0][2:]), 'TRUNK entry 1 differs'),
            ('a verdict', lambda R: R['LOG'].__setitem__(k - 1, R['LOG'][k - 1][:3] + ('loud enough',)), 'LOG entry %d differs' % k),
            ('a brief entry', lambda R: R['BRIEF'][0].update(tempo=170), 'BRIEF entry 1 differs')):
        keep = open(lab.rec, 'rb').read()
        R = record(lab)
        change(R)
        open(lab.rec, 'wb').write(L.dump(R))
        refused(T, what + ', changed outside lab.py', lab.revision, name, 'an edit made outside lab.py')
        lab.restore()
        check(T, what + ', restored from the copy', open(lab.rec, 'rb').read() == keep and same(lab))
    behind = open(lab.copy, 'rb').read()
    lab.verdict('1.1', 'kept by restore')
    held = open(lab.rec, 'rb').read()
    open(lab.copy, 'wb').write(behind)                                       # the copy one write behind: a backup of accepted/ put back
    refused(T, 'a copy one write behind the record is refused too', lab.revision, 'LOG entry', 'an edit made outside lab.py')
    lab.restore()
    kept = lab.rec + '.' + L.sha(held)[:7]
    check(T, '... and restore() keeps the record it replaces beside it, so no entry is lost', same(lab) and os.path.isfile(kept)
          and open(kept, 'rb').read() == held, os.path.basename(kept))

    keep = open(lab.rec, 'rb').read()
    lab._put = lambda p, data: None
    refused(T, 'a write that does not reach the disk', lambda: lab.verdict('1.2', 'never written'), 'the write did not read back')
    del lab._put
    check(T, '... and the record reads as before', open(lab.rec, 'rb').read() == keep and same(lab))
    rev0 = lab.revision()
    lab.verdict('1.1', 'thin')
    refused(T, 'a write built from an older revision', lambda: lab.verdict('1.2', 'late', base=rev0), 'stale: built from revision ' + rev0[:7])
    new, real, n = L.Lab(lab.folder, KIND), lab._check, len(record(lab)['VARIANTS'])
    lab._check = lambda *a: (new.verdict('1.3', 'from the new writer'), real(*a))[1]
    refused(T, 'handover: the old writer writes after the new one did, mid-build', lambda: lab.test({'sub': 0.4}),
            'stale: the record moved since revision')
    del lab._check
    R = record(lab)
    check(T, "the old writer's test is not written; the new writer's verdict is", len(R['VARIANTS']) == n and
          R['LOG'][-1][3] == 'from the new writer')

    cut(lab, lab.rec)                                                        # copy written, record not
    attempt(lambda: lab.verdict('1.2', 'kept through a cut'))
    stale = open(lab.rec, 'rb').read() != open(lab.copy, 'rb').read()
    L.Lab(lab.folder, KIND).kind()
    check(T, "a track's render, which only reads, completes no write it finds cut off (a second writer would race the first)",
          open(lab.rec, 'rb').read() != open(lab.copy, 'rb').read())
    L.Lab(lab.folder, KIND).revision()
    check(T, 'a write cut off after the copy is completed from it on the next run', stale and same(lab) and
          record(lab)['LOG'][-1][3] == 'kept through a cut')

    before = open(lab.rec, 'rb').read()
    cut(lab, lab.copy, lambda d: d[:len(d) // 2])                            # the copy half written
    attempt(lambda: lab.verdict('1.2', 'never reported'))
    half, torn = L.parse(open(lab.copy, 'rb').read()) is None, open(lab.copy, 'rb').read()
    L.Lab(lab.folder, KIND).renderer('1.2')
    check(T, '... nor undoes one: a copy it finds half written (mid-write, to it) is left to the writer', open(lab.copy, 'rb').read() == torn)
    L.Lab(lab.folder, KIND).revision()
    check(T, 'a write cut off inside the copy is undone from the record (it was never reported)', half and same(lab) and
          open(lab.rec, 'rb').read() == before)

    cut(lab, lab.copy, lambda d: d[:d.index(b'RULES = ')])                   # a copy-and-lock, copy cut between structures
    attempt(lambda: lab.lock('1.3', 'Nova 2'))
    t = open(lab.copy, 'rb').read()
    python = ast.parse(t) is not None and L.parse(t) is None
    L.Lab(lab.folder, KIND).revision()
    R = record(lab)
    check(T, 'a copy-and-lock cut between two structures of the copy (still parses as Python) is undone',
          python and same(lab) and open(lab.rec, 'rb').read() == before and len(R['TRUNK']) == 1 and '2.1' not in R['VARIANTS'],
          'copy held %s' % ', '.join(n.targets[0].id for n in ast.parse(t).body))

    cut(lab, lab.rec, lambda d: d[:d.index(b'RULES = ')])                    # the same, the record cut instead
    attempt(lambda: lab.lock('1.3', 'Nova 2'))
    t = open(lab.rec, 'rb').read()
    python = ast.parse(t) is not None and L.parse(t) is None
    L.Lab(lab.folder, KIND).revision()
    R = record(lab)
    check(T, 'a copy-and-lock cut between two structures of the record (still parses as Python) is completed',
          python and same(lab) and R['TRUNK'][-1][:2] == (2, '2.1') and R['VARIANTS']['2.1']['made'].get('copy'),
          'record held %s' % ', '.join(n.targets[0].id for n in ast.parse(t).body))


def t3():
    """3 Unchanged"""
    T = t3.__doc__
    lab = instance('3 unchanged')
    make(lab, BASE)
    make(lab, {'sub': 0.35})
    sound = os.path.join(lab.folder, 'sound.py')
    orig, acc0 = open(sound).read(), lab.accepted(record(lab))
    trk = os.path.join(lab.folder, 'track.py')          # a track, held by its path from the Lab folder
    shutil.copyfile(TRACK, trk)
    stem0 = lab._stem(trk, 'accepted')
    assert orig.count(AT) == 1 and orig.count(END) == 1

    open(sound, 'w').write(orig.replace(AT, AT + "    if h['note'] == 82:\n        x *= 0.999\n"))
    refused(T, 'an edit to one note the check pattern plays', lambda: lab.accept(), 'Unchanged: 1.1 differs on check', 'the accepted code stays')
    open(sound, 'w').write(orig.replace(END, "    y[min(n, int(round(plan['hits'][-1]['t1'] * SR))):] += 1e-4\n" + END))
    refused(T, "an edit that sounds only after a line's last note shows on the probe alone: check, a second longer",
            lambda: lab.accept(), 'Unchanged: 1.1 differs on probe;')
    check(T, 'the accepted code is kept', lab.accepted(record(lab)) == acc0, acc0[:7])
    refused(T, 'nothing new is made while the code is not the accepted code', lambda: lab.test({'sub': 0.4}),
            'the code is not the accepted code')

    d6 = orig.replace(AT, AT + "    if h['note'] == 86:\n        x *= 0.5\n")
    open(sound, 'w').write(d6)
    check(T, 'an edit to a note no pattern plays (D6) passes Unchanged', unchanged(lab) is None)
    refused(T, "... and is refused by a made-up track's stem: with no digest yet, against the accepted code's own render of it",
            lambda: lab.accept(tracks=[trk]), "the stem of track.py differs from that of code", 'the accepted code stays')
    own = os.path.join(lab.folder, 'own.py')
    open(own, 'w').write('import os\nfrom sensarium.elements.lab import Lab\n' + track('D6').replace(
        'def stem(lab):\n', 'def stem(given):\n    lab = Lab(os.path.dirname(os.path.abspath(__file__)), %r)\n' % KIND))
    refused(T, '... as by one that renders through a Lab of its own, as a draft does, not through the one it is given',
            lambda: lab.accept(tracks=[own]), "the stem of own.py differs from that of code", 'the accepted code stays')
    open(sound, 'w').write(orig)
    out = lab.accept(tracks=[trk])
    e = record(lab)['LOG'][-1]
    check(T, "with the code in force, accept records the track, held by its path, and its stem's digest", out == 'recorded the stems of track.py'
          and e[2] == {'fp': acc0, 'machine': lab.machine, 'tracks': {'track.py': L.digest(stem0)}}, '%s; LOG %s' % (out, e[2]))
    open(sound, 'w').write(d6)
    refused(T, '... then the D6 edit is refused by the track held, unnamed', lambda: lab.accept(), "the stem of track.py differs from that of code")
    open(sound, 'w').write(orig)
    release = os.path.join(WORK, 'lab release.py')
    src, fn = open(L.__file__).read(), "sound.render(S, plan, mute)"
    assert src.count(fn) == 1
    open(release, 'w').write(src.replace(fn, fn + " * (0.5 if any(h['note'] == 86 for h in plan['hits']) else 1.0)"))
    here, L.__file__ = L.__file__, release
    L._runtime.clear()
    try:
        refused(T, "a new lab.py (a release) that changes what a track plays, and no pattern, is refused, in a fresh session too: "
                   "the accepted code runs under the lab.py kept beside it", lambda: L.Lab(lab.folder, KIND).accept(),
                "the stem of track.py differs from that of code")
        refused(T, "... and while it is in place, nothing plays the accepted code, a track included", lambda: lab.renderer('1.1'),
                'is not what runs: lab.py, python or a library differs')
    finally:
        L.__file__ = here
        L._runtime.clear()
    again = L.Lab(lab.folder, KIND)
    did = again.open()
    check(T, 'the track renders as before after reopening', np.array_equal(again._stem(trk, 'accepted'), stem0),
          'open() did %s; %d samples equal' % (did or 'nothing', len(stem0)))

    cur = orig + '# a comment, which changes no sample\n'
    open(sound, 'w').write(cur)
    cut(lab, lab.copy)
    attempt(lambda: lab.accept())
    fp = lab.fingerprint(lab._code('working'))
    check(T, 'an acceptance cut off between the code and its log entry leaves the code unreferenced',
          os.path.isdir(os.path.join(lab.folder, 'accepted', fp[:12])) and lab.accepted(record(lab)) == acc0)
    refused(T, '... so nothing new is made until it runs again', lambda: lab.test({'sub': 0.4}), 'not the accepted code')
    out = lab.accept()
    e = record(lab)['LOG'][-1]
    check(T, 'an edit that changes no sample is accepted and logged (Unchanged and the stem held run again)',
          out == 'accepted ' + fp[:7] and e[1] == 'accepted' and e[2] == {'fp': fp, 'machine': lab.machine, 'tracks': {'track.py': L.digest(stem0)}},
          '%s; LOG %s' % (out, e[2]))
    check(T, '... and the lab.py it was accepted with is kept beside it, to be put back',
          open(os.path.join(lab.folder, 'accepted', fp[:12], 'lab.py'), 'rb').read() == open(L.__file__, 'rb').read())
    open(trk, 'w').write(track('E6'))
    cur += '# and another\n'
    open(sound, 'w').write(cur)
    out = lab.accept()
    e = record(lab)['LOG'][-1]
    check(T, "a track edited since its digest: the change plays it as the accepted code does, so it is accepted, the digest "
             "recorded anew, and the move reported", out == 'accepted %s; changed since their digest: track.py' % e[2]['fp'][:7]
          and e[2]['tracks']['track.py'] != L.digest(stem0), out)
    other = os.path.join(lab.folder, 'other', 'track.py')
    os.makedirs(os.path.dirname(other))
    open(other, 'w').write(track('G6'))
    out = lab.accept(tracks=[other])
    check(T, 'a second track of the same file name is held apart, by its path', out == 'recorded the stems of track.py, other/track.py', out)
    g6 = cur.replace(AT, AT + "    if h['note'] == 91:\n        x *= 0.5\n")
    open(sound, 'w').write(g6)
    refused(T, '... so a change to it alone is refused', lambda: lab.accept(), "the stem of other/track.py differs from that of code")
    refused(T, 'only a track held is dropped', lambda: lab.accept(drop=[os.path.join(lab.folder, 'none.py')]), 'only a track held')
    open(sound, 'w').write(cur)
    refused(T, '... and not one named as well', lambda: lab.accept(tracks=[other], drop=[other]), 'other/track.py: only a track held, and not named')
    out = lab.accept(drop=[other])
    e = record(lab)['LOG'][-1]
    open(sound, 'w').write(g6)
    out2 = lab.accept()
    check(T, 'a track leaves only when dropped by its path, which the log keeps; then that change is accepted',
          out == 'recorded the stems of track.py' and e[2]['dropped'] == ['other/track.py'] and out2.startswith('accepted'), '%s; %s' % (out, out2))
    open(sound, 'w').write(cur + '# back\n')
    refused(T, 'a track dropped, then named again with a change, is held to the accepted code, not to its digest from before',
            lambda: lab.accept(tracks=[other]), 'the stem of other/track.py differs from that of code')
    cur = g6
    os.rename(trk, trk + ' away')
    open(sound, 'w').write(cur + '# a comment\n')
    refused(T, 'a held track moved away holds a change back', lambda: lab.accept(), 'track.py: not found; put it back, or drop it; the accepted code stays')
    os.rename(trk + ' away', trk)
    open(sound, 'w').write(cur)

    lab.brief_entry(tempo=150, patterns=PAT2)
    r = make(lab, {'sub': 0.375})
    R = record(lab)
    check(T, 'a variant made under a new brief entry (new tempo and patterns)', 'card' in r and R['VARIANTS'][r['id']]['made']['brief'] == 2, r['id'])
    check(T, 'every earlier row still passes Unchanged, each under its own entry', lab._unchanged(R, lab.accepted(R)) is None)
    _, snd, kd = lab._load(lab.accepted(R))
    y = lab._fn(snd, lab.settings(R, '1.1'))(kd.plan(PAT2['phrase'], 150))
    check(T, "(1.1 under the newest entry would not match its digest: its own entry is what counts)",
          L.digest(y) != R['VARIANTS']['1.1']['made']['digests']['phrase'])

    open(sound, 'w').write(cur.replace(END, "    if plan['loop']:\n        y = y * 0.999\n" + END))
    check(T, 'an edit that changes only looped lines is refused while nothing is locked: every save answers on every pattern',
          unchanged(lab) == 'Unchanged: 1.1 differs on bar, phrase', unchanged(lab))
    lab.lock('1.2')
    c = lab.lock('1.1')
    check(T, '1.2 and 1.1 locked, 1.1 through a copy', c != '1.1' and record(lab)['VARIANTS'][c]['made'].get('copy'), c)
    check(T, "... and still after the locks, the copy's source too", unchanged(lab) == 'Unchanged: 1.1 differs on bar, phrase', unchanged(lab))

    lib = os.path.join(lab.folder, 'lib')
    os.makedirs(os.path.join(lib, 'toyns'))                                  # toyns: a namespace package, which has no __file__
    open(os.path.join(lib, 'toylib.py'), 'w').write('G = 1.0\n')
    open(os.path.join(lib, 'toyns', 'g.py'), 'w').write('G = 1.0\n')
    open(sound, 'w').write(cur.replace(END, '    y = y * __import__("toylib").G * __import__("toyns.g").g.G   # imported as it renders\n' + END))
    out = lab.accept()
    open(os.path.join(lib, 'toylib.py'), 'w').write('G = 0.5\n')
    refused(T, "a change to the sound's lib/, made in the session that accepted the lib (%s), is seen by Unchanged" % out,
            lambda: lab.accept(), 'Unchanged: 1.1 differs on')
    R = record(lab)
    y = lab.renderer('1.1')(lab.kind().plan(PAT['bar'], 164))
    check(T, '... and meanwhile the accepted code plays its own lib/, imported as it renders, not the edited one',
          L.digest(y) == R['VARIANTS']['1.1']['made']['digests']['bar'])
    acc_dir = os.path.join(os.path.abspath(lab.folder), 'accepted')
    check(T, "... and once it has rendered, its lib/ is off sys.path and its modules out of sys.modules, for no other code to find",
          not [p for p in sys.path if p.startswith(acc_dir)] and not {'toylib', 'toyns', 'toyns.g'} & set(sys.modules))
    pyc = importlib.util.cache_from_source(os.path.join(lab._dir(lab.fingerprint(lab._code('working'))), 'lib', 'toylib.py'))
    with tempfile.TemporaryDirectory() as d:
        builtins.open(os.path.join(d, 'toylib.py'), 'w').write('G = 1.0\n')
        py_compile.compile(os.path.join(d, 'toylib.py'), pyc, invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
    refused(T, '... and a bytecode file of the old lib/ beside the code accept() writes, which Python would load unchecked, is not '
               'read: Unchanged renders the source', lambda: lab.accept(), 'Unchanged: 1.1 differs on')
    open(os.path.join(lib, 'toylib.py'), 'w').write('G = 1.0\n')
    r = make(lab, {'sub': 0.38})
    s = session(lab.folder, None, "R = lab._read()[0]\nout['u'] = lab._unchanged(R, lab.accepted(R))")
    check(T, '... and once it is put back, what is saved in that session is what a new session renders', s['u'] is None and 'id' in r,
          '%s; a new session: %s' % (r.get('id'), s['u'] or 'Unchanged passed'))
    lab2 = instance('3 a second sound')
    os.makedirs(os.path.join(lab2.folder, 'lib'))
    open(os.path.join(lab2.folder, 'lib', 'toylib.py'), 'w').write('G = 0.5\n')
    s2 = os.path.join(lab2.folder, 'sound.py')
    src = open(s2).read()
    open(s2, 'w').write(src.replace(END, '    y = y * __import__("toylib").G\n' + END))
    out = lab2.accept()
    ids = [make(lab2, BASE).get('id'), make(lab, {'sub': 0.385}).get('id'), make(lab2, {'sub': 0.35}).get('id')]
    u = [session(x.folder, None, "R = lab._read()[0]\nout['u'] = lab._unchanged(R, lab.accepted(R))")['u'] for x in (lab, lab2)]
    check(T, "two sounds, each with its own lib/ of one module name, saved in turn in one session (%s): each renders its own, as a "
             "new session does" % out, u == [None, None] and None not in ids, '%s; new sessions: %s' % (ids, u))
    mine = os.path.join(lab.folder, 'production')
    os.makedirs(mine)
    open(os.path.join(mine, 'toylib.py'), 'w').write('G = 0.5\n')
    clash = os.path.join(mine, 'track.py')
    open(clash, 'w').write('import os\nimport sys\nsys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\nimport toylib  # noqa\n'
                           + open(TRACK).read())
    print('(a traceback from a track that imports its own toylib follows)', flush=True)
    refused(T, "a track whose process imports a module of its own under a name the sound's lib/ holds is not recorded: the sound "
               "would play the track's", lambda: lab.accept(tracks=[clash]), 'track.py: its stem cannot be rendered')
    sys.path.insert(0, mine)
    importlib.import_module('toylib')
    try:
        refused(T, '... nor played in a process that did, which says why', lambda: lab.renderer('1.1')(lab.kind().plan(PAT['bar'], 164)),
                "toylib: imported in this process from outside the sound's lib/")
    finally:
        sys.path.remove(mine)
        del sys.modules['toylib']
    keep = open(sound).read()
    for how, line in (('an import', 'import sensarium.core.master'), ('__import__', 'M = __import__("sensarium.core.master")'),
                      ('import_module', 'import importlib\nM = importlib.import_module("sensarium.core.master")'),
                      ('from … import', 'from sensarium.core import master'), ('a name computed as it runs', 'M = __import__("sensarium" + ".core")')):
        open(sound, 'w').write(line + '\n' + keep)
        refused(T, 'code that imports from outside its lib/, the standard library and LIBS is not accepted: ' + how, lambda: lab.accept(),
                'imports %s from outside' % ('a name computed as it runs' if 'computed' in how else 'sensarium'))
    open(sound, 'w').write(keep)
    for f in ('toyhelp.pyc', 'toyhelp.pyd', 'toyhelp.PY', 'toyhelp.so', 'toyhelp.pyw'):
        open(os.path.join(lib, 'toyns', f), 'w').write('import sensarium.core.master  # noqa\n')
        refused(T, '... nor code whose lib/ holds %s in a folder, which Python imports (on one OS or another), though what it imports '
                   'cannot be read' % f, lambda: lab.accept(), 'lib/toyns/%s: Python imports it' % f)
        os.remove(os.path.join(lib, 'toyns', f))
    open(sound, 'w').write('import sensarium.core.master  # noqa\n' + keep)
    open(os.path.join(lib, 'sensarium.txt'), 'w').write('not a module\n')
    refused(T, "... nor code that imports sensarium beside a file in lib/ that is named so but is not a module",
            lambda: lab.accept(), 'imports sensarium from outside')
    os.remove(os.path.join(lib, 'sensarium.txt'))
    refused(T, 'only a saved variant plays in a track', lambda: lab.renderer('9.9'), '9.9: only a saved variant is put in a track')
    open(sound, 'w').write(keep + '\ndef (\n')
    refused(T, 'code that does not parse is refused, not a crash', lambda: lab.accept(), 'sound.py does not parse')
    open(sound, 'w').write(keep + '# a comment\n')
    f0, real = lab.fingerprint(lab._code('working')), lab._unchanged

    def meanwhile(R, which):
        out = real(R, which)
        open(sound, 'a').write('# an edit while it is checked\n')
        return out
    lab._unchanged = meanwhile
    out = lab.accept()
    del lab._unchanged
    check(T, 'what accept() checks is the copy it wrote: an edit made meanwhile is not accepted with it', out == 'accepted ' + f0[:7]
          and lab.accepted(record(lab)) == f0 != lab.fingerprint(lab._code('working')), out)
    refused(T, '... and is not the accepted code', lambda: lab.test({'sub': 0.39}), 'not the accepted code')
    open(sound, 'w').write(keep + '# a comment\n')
    open(trk, 'w').write(track('F6'))
    out = lab.accept(tracks=[trk])
    check(T, "a track's stem recorded again with the code in force says what changed since its digest",
          out == 'recorded the stems of track.py; changed since their digest: track.py', out)
    bad = os.path.join(WORK, 'a sound that imports sensarium.py')
    open(bad, 'w').write('import sensarium.core.master\n' + open(TOY).read())
    refused(T, '... nor a new sound whose code does', lambda: L.Lab.new(os.path.join(WORK, '3 foreign'), KIND, bad, BRIEF),
            'imports sensarium from outside')
    broken = os.path.join(WORK, 'a sound that does not parse.py')
    open(broken, 'w').write(open(TOY).read() + '\ndef (\n')
    refused(T, '... nor one that does not parse', lambda: L.Lab.new(os.path.join(WORK, '3 broken'), KIND, broken, BRIEF), 'does not parse')
    bad = os.path.join(lab.folder, 'a track that fails.py')
    open(bad, 'w').write(open(TRACK).read() + '\nraise RuntimeError("a track that fails")\n')
    print('(a traceback from a track that fails follows)', flush=True)
    refused(T, 'a track whose stem fails as it renders is refused; nothing is written', lambda: lab.accept(tracks=[bad]),
            'a track that fails.py: its stem cannot be rendered')
    cache = os.path.join(lab.folder, 'a track from a cache.py')
    open(cache, 'w').write('import numpy as np\n\n\ndef stem(lab):\n    return np.zeros((%d, 2))\n' % len(stem0))
    refused(T, "... and so is one whose stem renders nothing through a Lab in its own process (a worker's or a cache's), which "
               "no change would move", lambda: lab.accept(tracks=[cache]), 'a track from a cache.py: its stem cannot be rendered')
    beside = os.path.join(lab.folder, 'production 2', 'track.py')
    os.makedirs(os.path.dirname(beside))
    open(os.path.join(os.path.dirname(beside), 'kick.py'), 'w').write("NOTE = 'D6'\n")     # named as sensarium/elements' own kick.py
    open(beside, 'w').write('import kick\n' + open(TRACK).read().replace("NOTE = 'D6'", 'NOTE = kick.NOTE'))
    lab.accept(tracks=[beside])
    check(T, "a track that imports the module beside it, as a production's does, has its stem rendered with that module, even one "
             "named as sensarium's own", lab._tracks(record(lab))[1]['production 2/track.py'] == L.digest(lab._stem(TRACK, lab.accepted(
                 record(lab)))))
    lab.accept(drop=[beside])
    f0 = lab.fingerprint(lab._code('working'))
    shutil.copyfile(L.__file__, os.path.join(WORK, 'lab copy.py'))
    open(os.path.join(WORK, 'lab copy.py'), 'a').write('# a comment\n')
    here, L.__file__ = L.__file__, os.path.join(WORK, 'lab copy.py')
    L._runtime.clear()
    f1 = lab.fingerprint(lab._code('working'))
    L.__file__ = here
    L._runtime.clear()
    check(T, "the fingerprint follows lab.py (and python, LIBS), not sensarium's release",
          f1 != f0 and lab.fingerprint(lab._code('working')) == f0 and identity() not in L._runtime[0], L._runtime[0][:90])
    s = session(lab.folder, None, "L.__file__ = %r\nL._runtime.clear()\ntryit('accept', lab.accept)" % os.path.join(WORK, 'lab copy.py'))
    check(T, '... and that release, which moves no sample, is accepted in a fresh session, though every save holds a probe',
          s['accept'] == 'accepted ' + f1[:7], s['accept'])


def t4():
    """4 Machines"""
    T = t4.__doc__
    lab = instance('4 machines')
    make(lab, BASE)
    make(lab, {'sub': 0.35})
    A, B, f = lab.machine, 'Linux kind-B (named)', lab.folder
    probe = ("tryit('open', lab.open)\nR = lab._read()[0]\nout['same'] = all(lab._render_digests(R, v, lab.accepted(R), "
             "lab._digests(R, v)) == lab._digests(R, v) for v in R['VARIANTS'] if lab._digests(R, v))\n")
    s = session(f, B, probe + "tryit('make', lambda: lab.save(lab.test({'level': 0.25}, on='1.1')['test']))")
    check(T, 'a second session on kind B: Unchanged first, then each variant records its digests there', s['open'] == [
        'Unchanged passed on ' + B] + ['%s recorded its digests on %s, equal to those of %s' % (v, B, A) for v in ('1.1', '1.2')], s['open'])
    check(T, 'whether the kinds differ is reported', 'equal to those of' in ' '.join(s['open']),
          'this container has one CPU kind (%s); kind B is named, so they are equal' % A)
    check(T, 'a variant made on kind B', s['make'] == '1.3', s['make'])
    sound = os.path.join(f, 'sound.py')
    orig = open(sound).read()
    open(sound, 'w').write(orig + '# a comment\n')
    refused(T, 'no code is accepted on kind A while a save made on kind B has no digests there', lambda: lab.accept(), 'open() first')
    open(sound, 'w').write(orig)
    s = session(f, None, probe)
    check(T, 'kind A, a new session: the variant made on B is held on A', s['open'] == ['1.3 recorded its digests on %s, equal to those of %s' % (A, B)], s['open'])
    check(T, 'within kind A the digests match', s['same'] is True)
    s = session(f, B, probe)
    check(T, 'kind B, a new session: nothing to do, and within kind B the digests match', s['open'] == [] and s['same'] is True)
    trk = os.path.join(f, 'track.py')
    shutil.copyfile(TRACK, trk)
    lab.accept(tracks=[trk])
    open(sound, 'w').write('import os\n' + orig.replace(AT, AT + "    if os.environ.get('TOY_KIND') == 'B' and h['note'] == 86:\n        x *= 0.5\n"))
    out = lab.accept()
    s = session(f, B, "tryit('play', lambda: str(lab.renderer('1.1')))\ntryit('open', lab.open)\n"
                      "tryit('again', lambda: str(lab.renderer('1.1')))\ntry:\n    out['named'] = str(lab.renderer('1.1', "
                      "lab.accepted(lab._read()[0])))\nexcept TypeError:\n    out['named'] = 'no code can be named'", env={'TOY_KIND': 'B'})
    check(T, "a track held from kind A, with no digest on B; a change accepted on A (%s) that moves it only on B stops work on B "
             "when B opens it: its stem against the one the code B last passed renders" % out, s['open'].startswith(
              'refused: work stops on %s until you decide: the stem of track.py differs from that of code' % B), s['open'])
    check(T, '... and nothing on B plays the accepted code, a track included, before B opens it or after it stops',
          s['play'] == s['again'] == 'refused: %s has not passed the accepted code: open() first' % B, s['play'])
    check(T, '... nor by naming it: a track names no code', s['named'] == 'no code can be named', s['named'])

    open(sound, 'w').write('import os\n' + orig.replace(END, "    if os.environ.get('TOY_KIND') == 'B':\n        y = y * (1 + 1e-12)\n" + END))
    out = lab.accept()
    check(T, 'a change accepted on kind A (no sample moves there)', out.startswith('accepted'), out)
    s = session(f, B, "tryit('open', lab.open)\ntryit('make', lambda: lab.test({'level': 0.2})['test'])", env={'TOY_KIND': 'B'})
    check(T, 'met on kind B with a planted mismatch, work stops there', s['open'].startswith(
        'refused: work stops on %s until you decide: Unchanged: 1.1 differs on' % B) and 'probe' in s['open'], s['open'])
    check(T, '... and nothing new is made on B', 'refused: %s has not passed the accepted code' % B in s['make'], s['make'])
    s = session(f, None, "tryit('open', lab.open)", env={'TOY_KIND': 'B'})
    check(T, 'on kind A, which passed that code, the same change from outside the fingerprint stops work when A opens it: the '
             'newest save renders differently on its probe', s['open'] == 'refused: work stops on %s until you decide: 1.3 renders '
          'differently on its probe with the accepted code, which this kind passed: something outside the fingerprint changed' % A, s['open'])
    s = session(f, None, "tryit('test', lambda: lab.test({'level': 0.21}))\ntryit('play', lambda: str(lab.renderer('1.1')))\n"
                         "tryit('stems', lambda: lab.accept(tracks=[%r]))" % trk, env={'TOY_KIND': 'B'})
    check(T, '... and so does a session that never calls open(): at its first test, its first render for a track, and its first '
             'record of stems', s['test'] == s['play'] == s['stems'] and 'renders differently on its probe' in s['test'], s)
    r = make(lab, {'level': 0.2})
    check(T, 'kind A carries on', 'card' in r, r['id'])
    open(trk, 'w').write(track('E6'))
    open(sound, 'a').write('# a comment\n')
    out = lab.accept()
    s = session(f, B, "tryit('open', lab.open)")
    check(T, 'the track edited, a change that moves nothing is accepted on A (%s), and B, with no digest of the track yet, opens it'
          % out, out.startswith('accepted') and s['open'][:1] == ['Unchanged passed on ' + B], s['open'])
    open(trk, 'w').write(track('F6'))
    open(sound, 'a').write('# another\n')
    lab.accept()
    os.rename(trk, trk + ' away')
    s = session(f, B, "tryit('open', lab.open)")
    os.rename(trk + ' away', trk)
    s2 = session(f, B, "tryit('open', lab.open)")
    check(T, 'a held track not found when kind B opens a change: work stops there, until it is back; then B says that the track '
             'moved since its digest there', s['open'] == 'refused: work stops on %s until you decide: track.py: not found; put it back, '
          'or drop it on a kind that has passed the accepted code' % B and s2['open'][:1] == [
              'Unchanged passed on %s; changed since their digest: track.py' % B], (s['open'], s2['open']))
    open(sound, 'w').write('import os\n' + orig.replace(AT, AT + "    if os.environ.get('TOY_KIND') == 'B' and s['sub'] == 0.4:\n        x *= 0.5\n"))
    lab.accept()
    t = lab.test({'sub': 0.4})['test']
    s = session(f, B, "tryit('open', lab.open)\ntryit('alone', lambda: lab.alone(%r))" % t, env={'TOY_KIND': 'B'})
    s2 = session(f, B, "tryit('alone', lambda: sorted(lab.alone(%r)))" % t)
    check(T, 'a test made on kind A, played on kind B, renders there first: refused where it differs, played where it does not',
          s['alone'] == 'refused: test %s renders differently here than on %s, where it was made: test it again' % (t, A) and
          isinstance(s2['alone'], list) and len(s2['alone']) == 2, (s['alone'], s2['alone']))
    lab = instance('4 rollback')
    make(lab, BASE)
    f, sound = lab.folder, os.path.join(lab.folder, 'sound.py')
    c1 = open(sound).read()
    session(f, B, "tryit('open', lab.open)")
    open(sound, 'w').write('import os\n' + c1.replace(AT, AT + "    if os.environ.get('TOY_KIND') == 'B' and s['sub'] == 0.35:\n        x *= 0.5\n"))
    lab.accept()
    make(lab, {'sub': 0.35})
    s = session(f, B, "tryit('open', lab.open)", env={'TOY_KIND': 'B'})
    open(sound, 'w').write(c1)
    out = lab.accept()
    s2 = session(f, B, "tryit('open', lab.open)", env={'TOY_KIND': 'B'})
    check(T, 'a code accepted again after another (%s, a rollback): kind B, which passed it before but the other since, runs '
             'Unchanged again and stops on the save it holds otherwise' % out, s['open'][0] == 'Unchanged passed on ' + B and
          s2['open'].startswith('refused: work stops on %s until you decide: Unchanged: 1.2 differs' % B), s2['open'])


def t5():
    """5 Failed start"""
    T = t5.__doc__
    lab = instance('5 failed start', dict(BRIEF, seed=7))
    r1, r2, r3 = (lab.test(dict(BASE, fault=x)) for x in ('silent', 'raise', 'over'))
    check(T, 'a seeded first test, silent, fails, with no number', r1 == {'test': r1['test'], 'failed': 'Valid: loudness not finite, on check'},
          r1['failed'])
    check(T, 'the next raises and fails', r2['failed'] == 'render raised RuntimeError: a planted error, on check', r2['failed'])
    check(T, 'the next, over 0 dBFS, fails', r3['failed'].startswith('Clean: an over'), r3['failed'])
    R = record(lab)
    check(T, 'no row: each failure is one log entry, a root test', R['VARIANTS'] == {} and len(tests(lab)) == 3 and
          all('failed' in e and e['on'] is None for e in tests(lab)))
    r4 = lab.test(BASE, words='from the brief')
    R = record(lab)
    check(T, 'a passing root test is played alone, still with no number', R['LOG'][-1][1] == 'played' and
          R['LOG'][-1][2]['id'].startswith(r4['test']) and len(r4['auditions'][0]) == 2 and R['VARIANTS'] == {}, sorted(r4['auditions'][0]))
    lab.brief_entry(seed=8)
    refused(T, 'a new seed before its save: the test is not its own recipe any more', lambda: lab.save(r4['test']),
            'is not its own recipe any more', 'test it again')
    lab.brief_entry(seed=7)
    v = lab.save(r4['test'])
    R = record(lab)
    want = L.jhash({'settings': BASE, 'parent': None, 'takes': [], 'seed': L.jhash(7)})
    check(T, '(the seed put back) saved, it is 1.1, a root with the seed in its hash: the failures used no number', v == '1.1' and
          'on' not in R['VARIANTS']['1.1'] and R['VARIANTS']['1.1']['made']['hash'] == want and want.startswith(r4['test']), v)
    refused(T, 'the seed is fixed once 1.1 is made', lambda: lab.brief_entry(seed=9), 'the seed is fixed once 1.1 is made')
    make(lab, {'sub': 0.35})
    R = record(lab)
    check(T, "its child 1.2 resolves its settings through 1.1 alone", R['VARIANTS']['1.2'].get('on') == '1.1' and
          lab.settings(R, '1.2') == dict(BASE, sub=0.35), lab.settings(R, '1.2'))
    f = r1['test']
    refused(T, 'a failed test cannot be built on', lambda: lab.test({'sub': 0.4}, on=f), 'cannot be built on: only a saved variant')
    refused(T, '... played', lambda: lab.alone(f), 'a failed test is never played: test %s failed' % f)
    refused(T, '... compared', lambda: lab.ab(f, '1.1'), 'a failed test is never played')
    refused(T, '... saved', lambda: lab.save(f), 'failed and is never saved')
    refused(T, '... locked', lambda: lab.lock(f), 'only a saved variant can be locked')
    refused(T, '... searched on', lambda: lab.search(f, 'voice', 1, {'width': 1.5}), 'cannot be searched on')
    refused(T, 'a take from what is not saved', lambda: lab.test({'sub': 0.4}, on='1.1', takes={'1.9': 'sub'}), 'takes 1.9: a source must be a saved variant')
    refused(T, '... or from the parent', lambda: lab.test({'sub': 0.4}, on='1.1', takes={'1.1': 'sub'}), 'cannot be the parent')
    r6 = lab.test({'fault': 'silent'}, on='1.1')
    R = record(lab)
    check(T, "a failed recipe can be tested again: it fails again, with no number", r6['failed'] == 'Valid: loudness not finite, on check' and
          list(R['VARIANTS']) == ['1.1', '1.2'], list(R['VARIANTS']))
    for fault, what, expect in (('length', "a level set by the line's length", "Valid: two renders differ, the first a second longer: "
                                 "the line's length changes the sound, on check"), ('dc', 'DC', 'Clean: DC 0.01, on check'),
                                ('wide', 'a wide low end', 'dB re mid below 200 Hz, on check'),
                                ('mono', 'a mono line', 'Valid: not a stereo line of 64-bit floats, on check'),
                                ('nan', 'a sample not finite', 'Valid: samples not finite, on check'),
                                ('short', 'a line a sample short', 'samples, not')):
        r = lab.test({'fault': fault}, on='1.1')
        check(T, what + ' fails', expect in r.get('failed', ''), r.get('failed', 'passed'))
    lab.lock('1.2', 'Nova 1')
    early = lab.test({'level': 0.2})
    lab.rule('sub 0.4 from now on', 'more sub, from now on', defaults={'sub': 0.4})
    refused(T, 'a test made before a new rule is not saved as it was', lambda: lab.save(early['test']), 'test it again')
    lab.brief_entry(tempo=170)
    c = lab.lock('1.1', 'Nova 2: back to 1.1')
    R = record(lab)
    m = R['VARIANTS'][c]['made']
    check(T, 'after a rule and a brief entry, a copy that locks 1.1 keeps its settings and brief entry', c == '2.1' and
          m.get('copy') and lab.settings(R, c) == lab.settings(R, '1.1') and m['brief'] == R['VARIANTS']['1.1']['made']['brief'] == 1
          and R['TRUNK'][-1][:2] == (2, '2.1'), 'settings %s, entry %d' % (lab.settings(R, c), m['brief']))
    r7 = make(lab, {'level': 0.25})
    R = record(lab)
    check(T, '(the next new row takes the rule and the new entry)', R['VARIANTS'][r7['id']]['set'] == {'sub': 0.4, 'level': 0.25}
          and R['VARIANTS'][r7['id']]['made']['brief'] == len(R['BRIEF']), '%s: %s' % (r7['id'], R['VARIANTS'][r7['id']]['set']))
    mid = lab.test({'level': 0.22})
    lab.rule('sub 0.45 from now on', 'more, from now on', defaults={'sub': 0.45})
    refused(T, 'a test made under an older rule, on a key a newer rule sets, is not saved as it was', lambda: lab.save(mid['test']),
            'is not its own recipe any more')
    t45 = lab.test({'level': 0.2})
    check(T, 'a newer rule on the same key wins', tests(lab)[-1]['set'] == {'sub': 0.45, 'level': 0.2}, tests(lab)[-1]['set'])
    lab.rule('back to sub 0.4', 'not so much', replaces=1)
    refused(T, '... nor one made under a rule that a later one ends', lambda: lab.save(t45['test']), 'is not its own recipe any more')
    lab.test({'level': 0.15})
    check(T, '... and a rule that replaces it ends it: the older one holds again', tests(lab)[-1]['set'] == {'sub': 0.4, 'level': 0.15},
          tests(lab)[-1]['set'])
    refused(T, 'a rule that replaces no rule', lambda: lab.rule('x', 'y', replaces=7), 'no such rule to replace')
    refused(T, 'a rule with an infinite default', lambda: lab.rule('x', 'y', defaults={'sub': float('inf')}), 'is not a setting')
    bare = instance('5 no patterns', {k: v for k, v in BRIEF.items() if k != 'patterns'})
    refused(T, 'a brief and a kind that leave no pattern after check: refused before a test is logged', lambda: bare.test(BASE),
            'no pattern after check')
    check(T, '... and nothing is logged', tests(bare) == [])
    bare.brief_entry(patterns={'bar': PAT['bar'] + ' C5 - - - - - - -'})
    refused(T, 'a brief pattern that is not whole bars of 16 slots, by which an A/B gives each hit its side, is refused too',
            lambda: bare.test(BASE), 'bar: not whole bars of 16 slots')


def t6():
    """6 Auditions"""
    T = t6.__doc__
    lab = instance('6 auditions')
    make(lab, BASE)
    r = lab.test({'sub': 0.35})
    e = record(lab)['LOG'][-1]
    check(T, "a test's automatic A/B before a lock: its parent, then it, named by its hash, with no number", e[1] == 'ab' and
          e[2]['pair'][0] == '1.1' and e[2]['pair'][1].startswith(r['test']) and list(record(lab)['VARIANTS']) == ['1.1'] and
          all(n.startswith('Toy - Nova 1.1 then test %s on 1.1 (' % r['test']) for n in e[2]['files']), sorted(e[2]['files'])[0])
    zero = lambda p, m: np.zeros((p['n'], 2))
    lv = {nm: L.levels(sf.read(os.path.join(lab.folder, 'auditions', 'Toy - Nova 1.1 then test %s on 1.1 (%s, loudness-matched).mp3'
                                            % (r['test'], nm)))[0], L.Lab._line(zero, zero, lead, pt, 164, nm)[1], L.codec_delay(), 'loudness')
          for nm, pt, _ in lab._patterns(lab.brief(record(lab)), lead)[1:]}
    tp = [f[2] for f in e[2]['files'].values()]
    check(T, '... loudness-matched like any A/B, each side measured on its own bars; its true peak logged, no over',
          len(lv) == 2 and all(abs(x['A'] - x['B']) <= L.TOL for x in lv.values()) and all(t <= 0 for t in tp),
          'A-B %s LU; true peak %s dBTP' % (', '.join('%.3f' % (x['A'] - x['B']) for x in lv.values()), tp))
    lab.save(r['test'])
    make(lab, {'level': 0.25}, on='1.1')
    R = record(lab)
    _, snd, kd = lab._load(lab.accepted(R))
    files = lab.ab('1.2', '1.1')
    e = record(lab)['LOG'][-1]
    names = ['Toy - Nova 1.2 then 1.1 (%s, loudness-matched).mp3' % p for p in PAT]
    ends = all(max(sp['B'])[1] > max(sp['A'])[1] for sp in (L.Lab._line(zero, zero, kd, p, 164, nm)[1] for nm, p, _ in lab._patterns(lab.brief(R), kd)[1:]))
    there = all(L.sha(open(os.path.join(lab.folder, 'auditions', n), 'rb').read()) == files[n][0] for n in names)
    check(T, 'an asked pair in reverse order: 1.2 then 1.1, ending on 1.1, one file per pattern, logged', sorted(files) == sorted(names)
          and e[1] == 'ab' and e[2]['pair'] == ('1.2', '1.1') and e[2]['files'] == files and ends and there,
          '; '.join('%s %s' % (n[len('Toy - Nova '):], files[n][1]) for n in names))

    lab.lock('1.2', 'Nova 1')
    c = lab.lock('1.3', 'Nova 2')
    r = make(lab, {'sub': 0.25}, on='1.3', title='Bright Room')
    e = record(lab)['LOG'][-1]
    check(T, 'an automatic A/B whose two A sides are one recipe (Nova 2 is a copy of 1.3): one A/B, the other side named',
          c == '2.1' and r['id'] == '3.1' and len(r['auditions']) == 1 and e[2]['pair'][0] == '2.1' and e[2]['pair'][1].startswith(r['test'])
          and e[2]['also'] == ['1.3'] and all(n.startswith('Toy - Nova 2.1 (Nova 2) then test %s on 1.3 (' % r['test']) for n in e[2]['files']),
          sorted(e[2]['files'])[0])

    lab.brief_entry(format='both')
    files = lab.ab('3.1', '1.2')
    R = record(lab)
    check(T, 'both formats: an mp3 and a wav per pattern, logged', sorted(os.path.splitext(n)[1] for n in files) == ['.mp3'] * 2 + ['.wav'] * 2
          and R['LOG'][-1][2]['files'] == files and R['LOG'][-1][2]['brief'] == 2)
    B = lab.brief(R)
    fa, fb = lab._fn(snd, lab.settings(R, '3.1')), lab._fn(snd, lab.settings(R, '1.2'))
    name = lab._name(R, '3.1', '1.2', tail='bar, loudness-matched') + '.wav'
    check(T, "a saved title and an Iteration name show in brackets beside the id, as labels", name in files and
          name.startswith('Toy - Nova 3.1 (Bright Room) then 1.2 (Nova 1) ('), name)
    (vid, db), = files[name][1].items()
    w = sf.read(os.path.join(lab.folder, 'auditions', name))[0]
    err = []
    for x, y in ((fa, fb), (fb, fa)):
        z, spans = L.Lab._line(x, y, kd, PAT['bar'], B['tempo'], 'bar')
        g = np.ones(len(z))
        for a, b in spans['A' if vid == '3.1' else 'B']:
            g[a:b] = 10 ** (db / 20)
        err.append(float(np.abs(w - z * g[:, None]).max()))
    check(T, 'the wav decodes to 3.1 then 1.2, trimmed as logged (within the logged trim\'s rounding), not the other way round',
          err[0] < 1e-3 < err[1], 'max difference %.1e as logged, %.1e reversed' % tuple(err))
    tol, keep = L.TOL, lab.master
    L.TOL = -1.0
    try:
        refused(T, 'an A/B not matched within TOL on what is written is refused', lambda: lab.ab('1.1', '1.2'), 'not within -1.0')
    finally:
        L.TOL = tol
    L.TOL, lab.master = 99.0, (lambda y: y * 10)
    try:
        refused(T, 'an A/B whose master pushes a peak over 0 dBTP is refused', lambda: lab.ab('1.1', '1.2'), 'dBTP, an over')
    finally:
        L.TOL, lab.master = tol, keep
    check(T, '... and neither leaves a file the log does not hold', on_disk(lab) == logged(lab), '%d files' % len(on_disk(lab)))

    lab.brief_entry(tempo=150, level='peak', patterns=PAT2)
    files = lab.ab('1.2', '3.1')
    R = record(lab)
    e = R['LOG'][-1][2]
    z, spans = L.Lab._line(fa, fb, kd, PAT2['bar'], 150, 'bar')
    w = sf.read(os.path.join(lab.folder, 'auditions', lab._name(R, '1.2', '3.1', tail='bar, peak-matched') + '.wav'))[0]
    lv = L.levels(w, spans, 0, 'peak')
    check(T, "a change of the brief's defaults (tempo 150, peak level, new patterns): files and entry follow it", len(files) == 4 and
          all('peak-matched' in n for n in files) and e['level'] == 'peak' and e['brief'] == 3 and abs(lv['A'] - lv['B']) <= L.TOL,
          'true peaks A %.2f, B %.2f dBTP' % (lv['A'], lv['B']))

    bar = lambda k: int(round(16 * k * 15.0 / 164 * L.SR))
    burst = (np.hanning(720) * np.sin(2 * np.pi * 1000 * np.arange(720) / L.SR))[:, None]
    y = np.zeros((bar(8), 2))
    for k in range(8):                                   # R2's fixture: A and B bars, a burst each, and one late in each A bar
        y[bar(k) + 2400:bar(k) + 3120] += (0.6 if k % 2 == 0 else 0.2) * burst
        if k % 2 == 0:
            y[bar(k + 1) - 900:bar(k + 1) - 180] += 0.635 * burst
    spans = {'A': [(bar(k), bar(k + 1)) for k in range(0, 8, 2)], 'B': [(bar(k), bar(k + 1)) for k in range(1, 8, 2)]}
    path = os.path.join(lab.folder, 'auditions', 'R2 fixture.mp3')
    lab._write(path, y, 'mp3')
    d, delay = sf.read(path)[0], L.codec_delay()
    nom, own = L.levels(d, spans, 0, 'loudness'), L.levels(d, spans, delay, 'loudness')
    check(T, 'the fixture would pass on the nominal bars', abs(nom['A'] - nom['B']) <= L.TOL, 'A-B %.4f LU' % (nom['A'] - nom['B']))
    check(T, "... and is refused on each side's own bars of the decoded file", abs(own['A'] - own['B']) > L.TOL,
          'A-B %.2f LU, codec delay %d samples' % (own['A'] - own['B'], delay))
    _, trim, _ = lab._matched(os.path.join(lab.folder, 'auditions', 'R2 fixture, matched.mp3'), y, spans, 'mp3', 'loudness', {'A': 'A', 'B': 'B'})
    lv = L.levels(sf.read(os.path.join(lab.folder, 'auditions', 'R2 fixture, matched.mp3'))[0], spans, delay, 'loudness')
    check(T, '... then passes once matched', abs(lv['A'] - lv['B']) <= L.TOL, 'trim %s dB; A-B %.3f LU' % (trim, lv['A'] - lv['B']))

    x = make(lab, {'fault': 'long-over'}, on='1.2')['id']
    lab.brief_entry(patterns=dict(PAT2, phrase='C5' + ' -' * 31))
    refused(T, 'an old A that clips only on a new phrase (a note over 2 s)', lambda: lab.ab(x, '1.2'),
            '%s, on the brief as it is now, fails Clean: an over' % x, 'on phrase')
    lab.master = lambda y: y * 0.1                       # a master that keeps its true peak under 0 dBTP
    refused(T, '... nor is it played alone, even where the master hides the over', lambda: lab.alone(x),
            '%s, on the brief as it is now, fails Clean: an over' % x, 'on phrase')
    lab.brief_entry(patterns={'bar': 'C5' + ' -' * 14 + ' G5 | ' + ' -' * 16})
    refused(T, "an A/B of a pattern with a note held over a bar line, which would sound in the other side's bar, is refused",
            lambda: lab.ab('1.1', '1.2'), 'bar: a note held over a bar line')
    lab.brief_entry(patterns=PAT2)                       # the patterns that old A was made under, again
    hold = os.path.join(WORK, 'lead with a hold.py')
    open(hold, 'w').write(open(KIND).read().replace('PATTERNS = {', "PATTERNS = {'hold': 'C5' + ' -' * 31, ", 1))
    newer = L.Lab(lab.folder, hold, master=lab.master)
    out = newer.accept()
    refused(T, '... and a pattern the kind gains (%s), which no digest holds, plays it only if it passes there' % out,
            lambda: newer.alone(x), '%s, on the brief as it is now, fails Clean: an over' % x, 'on hold')


def t7():
    """7 Search"""
    T = t7.__doc__
    lab = instance('7 search')
    make(lab, BASE)
    tgt = {'width': 1.5}
    r = lab.search('1.1', 'voice', 1, tgt)
    d = dict(r['draws'])
    check(T, 'a draw off the target is scored by its error over the tolerance: width -6 dB against 1.5 dB', 3.9 < d[1] < 4.1, d[1])
    check(T, 'a repeated recipe is skipped and counted', str(d[2]).startswith("skipped: these settings are 1.1's"), d[2])
    check(T, 'the first draw that meets the target fails a check: a miss', str(d[3]).startswith('missed: Clean: an over'), d[3])
    R = record(lab)
    check(T, 'a draw that meets the target becomes a test, not a variant, with its card and A/B', r['stop'] == 'met' and 'id' not in r
          and d[4] <= 1 and tests(lab)[-1]['hash'].startswith(r['test']) and tests(lab)[-1]['set'] == {'voice': 4} and
          list(R['VARIANTS']) == ['1.1'] and 'card' in r and R['LOG'][-1][1] == 'ab', 'test %s, voice 4, score %s' % (r['test'], d[4]))
    v = lab.save(r['test'])
    R = record(lab)
    check(T, '... saved only on save: then it is 1.2', v == '1.2' and R['VARIANTS']['1.2']['set'] == {'voice': 4}, v)
    n = len(tests(lab))
    r = lab.search('1.1', 'voice', 1, tgt, budget=2)
    check(T, 'a miss at the budget (the skipped draw counted in it) makes no test', len(r['draws']) == 2 and
          r['stop'].startswith('budget spent; best voice = 1, 4.0') and len(tests(lab)) == n, r['stop'])
    kd = lab._load(lab.accepted(R))[2]
    keep, kd.MEASURES = kd.MEASURES, dict(kd.MEASURES, width=lambda y, p: float('nan'))
    try:
        r = lab.search('1.1', 'voice', 1, tgt, budget=1)
    finally:
        kd.MEASURES = keep
    R = record(lab)
    check(T, 'a measure that gives no number is a miss; a search where no draw can be scored makes no test', r['draws'] == [
        (1, 'missed: no width')] and r['stop'] == 'no draw could be scored' and len(tests(lab)) == n and list(R['VARIANTS']) == ['1.1', '1.2'],
          '%s; %s' % (r['draws'], r['stop']))
    stops = [e[2]['stop'] for e in R['LOG'] if e[1] == 'search']
    check(T, 'each search is logged with its draws and its stop', len(stops) == 3 and stops[0] == 'met' and
          stops[1].startswith('budget spent') and stops[2] == 'no draw could be scored', stops)


def t8():
    """8 Test and save"""
    T = t8.__doc__
    lab = instance('8 test and save')
    make(lab, BASE)
    r = lab.test({'sub': 0.35}, words='more sub')
    R = record(lab)
    e = tests(lab)[-1]
    check(T, 'a test writes no row and takes no number: one log entry, named by 7 characters of its hash', list(R['VARIANTS']) == ['1.1']
          and len(r['test']) == 7 and e['hash'].startswith(r['test']) and 'digests' in e and 'card' in r, r['test'])
    check(T, 'the same recipe, tested again, is the same test', lab.test({'sub': 0.35}, words='again')['test'] == r['test'])
    refused(T, "a test with a saved variant's settings is reported as that variant", lambda: lab.test({'sub': 0.3}, on='1.1'),
            "these settings are 1.1's: 1.1 again")
    lab.verdict(r['test'], 'closer')
    test_files = dict(logged(lab))
    v = lab.save(r['test'], 'Deep')
    R = record(lab)
    row = R['VARIANTS'][v]
    check(T, 'save gives the next free number and keeps the test: its hash, settings, brief entry, digests, and the title',
          v == '1.2' and row['made']['hash'] == e['hash'] and row['set'] == e['set'] and row['made']['brief'] == e['brief'] and
          row['made']['digests'] == e['digests'] and row['title'] == 'Deep', v)
    _, snd, kd = lab._load(lab.accepted(R))
    y = lab.renderer('1.2')(kd.plan(PAT['bar'], 164))
    check(T, '... so it renders sample for sample as the test that was heard', L.digest(y) == e['digests']['bar'])
    note = open(os.path.join(lab.folder, 'Nova Lab (what is where).md')).read()
    line = next(x for x in note.splitlines() if x.strip().startswith('1.2 '))
    check(T, "the tree shows the title, and the verdict given on the test", '(Deep)' in line and '/ "closer"' in line, line.strip())
    refused(T, 'the same test saved twice', lambda: lab.save(r['test']), "these settings are 1.2's")
    refused(T, 'an unknown test', lambda: lab.save('0000000'), 'no such test')
    refused(T, 'fewer than 7 characters', lambda: lab.save(r['test'][:6]), 'no such test')
    fake = {'LOG': [(0, 'test', {'hash': 'abcdef01' + 'a' * 56}), (0, 'test', {'hash': 'abcdef02' + 'b' * 56})]}
    refused(T, 'a prefix two tests share', lambda: L.Lab._test(fake, 'abcdef0'), '2 tests start so: give more characters')
    t2 = lab.test({'sub': 0.4})
    for what, title in (('blank', '  '), ('with a path separator', 'Bright/Room'), ('over 40 bytes', 'x' * 41), ('with a line break', 'a\nb'),
                        ('that reads as an Iteration name', 'Nova 2'), ('that reads as an id', '1.2'), ('with a comma', 'Deep, Nova 2'),
                        ('that holds an id', 'Nova 3.4'), ('that holds a test', 'test 5ed25b1'), ('in another case', 'nova 2'),
                        ('with a full-width digit', 'Nova \uff13'), ('with a superscript digit', 'Nova \u00b2'),
                        ('with an Arabic-Indic digit', 'Nova \u0663'), ('with full-width hex letters', 'test \uff44\uff45\uff41\uff44\uff42\uff45\uff45'),
                        ('with a Roman numeral', 'Nova \u2162'), ('with a Chinese numeral', 'Nova \u4e09'), ('that is a pattern name', 'Phrase'),
                        ('with a full-width slash', 'Bright\uff0fRoom')):
        refused(T, 'a title ' + what, lambda: lab.save(t2['test'], title), 'a title is printable text of 1 to 40 bytes')
    v2 = lab.save(t2['test'].upper())
    check(T, 'a save without a title is the id alone (and a test is named in either case)', v2 == '1.3' and
          'title' not in record(lab)['VARIANTS'][v2], v2)

    t3, t4 = lab.test({'sub': 0.45}), lab.test({'sub': 0.5})
    sound = os.path.join(lab.folder, 'sound.py')
    src = open(sound).read()
    open(sound, 'w').write(src.replace(AT, AT + "    if s['sub'] == 0.45:\n        x *= 0.5\n"))
    out = lab.accept()
    refused(T, 'a test that renders differently with code accepted since (Unchanged holds saved variants only) is not saved',
            lambda: lab.save(t3['test']), 'renders differently', 'test it again')
    check(T, '(that code was accepted: no saved variant moved)', out.startswith('accepted'), out)
    refused(T, '... nor played under its name', lambda: lab.alone(t3['test']), 'renders differently with the code accepted since it was made')
    check(T, 'a test made before that code, and rendering as before, still plays', len(lab.alone(t4['test'])) == 2)

    files = [lab.ab('1.1', '1.2') for _ in range(2)]
    check(T, 'the same A/B asked twice: the second gets new names, the first is not written over', set(files[0]).isdisjoint(files[1])
          and all(n.endswith(' 2.mp3') for n in files[1]) and all(n.startswith('Toy - Nova 1.1 then 1.2 (Deep) (') for n in files[0]),
          sorted(files[1])[0])
    left = os.path.join(lab.folder, 'auditions', lab._name(record(lab), '1.1', '1.2', tail='bar, loudness-matched') + ' 3.mp3')
    open(left, 'wb').write(b'left over')
    files = lab.ab('1.1', '1.2')
    check(T, "a file in auditions/ that the log does not hold (a crash's) is never written over: the A/B takes the next name",
          open(left, 'rb').read() == b'left over' and sorted(n[-6:] for n in files) == [' 3.mp3', ' 4.mp3'], sorted(files))
    os.remove(left)
    cut(lab, os.path.join(lab.folder, 'Nova Lab (what is where).md'))
    attempt(lambda: lab.ab('1.3', '1.2'))
    e = record(lab)['LOG'][-1]
    check(T, 'an A/B whose note is cut off after its entry is written keeps the files its entry names', e[1] == 'ab' and
          e[2]['pair'] == ('1.3', '1.2') and set(e[2]['files']) <= set(on_disk(lab)) and on_disk(lab) == logged(lab), sorted(e[2]['files']))
    lab.note()
    other = L.Lab(lab.folder, KIND)
    for what, a in (('an A/B', ('1.1', '1.3')), ('a variant played alone', ('1.3',))):
        ours, theirs = (lab.ab, other.ab) if len(a) == 2 else (lab.alone, other.alone)

        def meanwhile(path, y, ext, real=lab._write, theirs=theirs, a=a):
            del lab._write
            theirs(*a)
            return real(path, y, ext)
        lab._write = meanwhile
        refused(T, '%s asked again in another session while it was being written (a handover) is refused' % what, lambda: ours(*a),
                'stale: the record moved')
        check(T, '... and every file on disk is one the log names, with the hash it was logged with', on_disk(lab) == logged(lab),
              '%d files' % len(on_disk(lab)))
    keep = lab.master
    lab.master = lambda y: y * 10
    refused(T, 'a file played alone with an over (true peak over 0 dBTP) is refused, as an A/B file is', lambda: lab.alone('1.3'),
            'dBTP, an over')
    lab.master = keep
    check(T, '... and leaves no file the log does not hold', on_disk(lab) == logged(lab))

    def stop(path, y, ext, real=lab._write):
        del lab._write
        real(path, y, ext)
        raise KeyboardInterrupt
    lab._write = stop
    try:
        lab.alone('1.3')
    except KeyboardInterrupt:
        pass
    check(T, 'an audition interrupted while it is written leaves no file the log does not hold', on_disk(lab) == logged(lab))
    lab.lock('1.2', 'Nova 1')
    lab.ab('1.2', '1.1')
    disk, log = on_disk(lab), logged(lab)
    check(T, "after saves, a lock and a title, every audition file is where it was written, as it was written; each file on disk is "
          "one the log names", disk == log and all(test_files[n] == disk.get(n) for n in test_files) and
          any(n.startswith('Toy - Nova 1.2 (Nova 1, Deep) then 1.1 (') for n in disk), '%d files, %d from tests before their save' % (len(disk), len(test_files)))
    for n in disk:
        os.remove(os.path.join(lab.folder, 'auditions', n))
    again = lab.ab('1.2', '1.1')
    check(T, 'with the auditions folder emptied, the same A/B again takes no name the log holds', set(again).isdisjoint(log)
          and all(n.endswith(' 2.mp3') for n in again), sorted(again)[0])
    lab.brief_entry(title='NOVA')
    files = lab.ab('1.2', '1.1')
    check(T, '... nor one it holds in another case (the title now NOVA), which Windows and macOS read as the same file',
          all(n.startswith('Toy - NOVA 1.2') and n.endswith(' 3.mp3') for n in files), sorted(files)[0])


def timing():
    """Measured, not gated: Unchanged on a record of 150 variants (made-up sound)."""
    lab = instance('timing')
    lab._auto = lambda R, v: []
    make(lab, BASE)
    t = time.time()
    for k in range(149):
        make(lab, {'sub': round(0.1 + k * 0.001, 5)}, on='1.1')
    made = time.time() - t
    R = record(lab)
    t = time.time()
    fail = lab._unchanged(R, lab.accepted(R))
    return {'variants': len(R['VARIANTS']), 'made in s': round(made, 1), 'unchanged in s': round(time.time() - t, 2),
            'unchanged': fail or 'passed'}


def code_lines(path):
    """Lines holding code: no blank lines, comments or docstrings."""
    import io
    import tokenize
    src = open(path).read()
    doc = set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body and isinstance(n.body[0], ast.Expr) \
                and isinstance(n.body[0].value, ast.Constant) and isinstance(n.body[0].value.value, str):
            doc |= set(range(n.body[0].lineno, n.body[0].end_lineno + 1))
    skip = (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER)
    return len({i for t in tokenize.generate_tokens(io.StringIO(src).readline) if t.type not in skip
                for i in range(t.start[0], t.end[0] + 1)} - doc)


def report(times, started):
    esc = lambda s: s.replace('|', '\\|').replace('\n', ' ')
    names = list(dict.fromkeys(r[0] for r in RESULTS))
    out = ['# Lab dry run: results', '',
           'Run %s to %s on %s, %s, python %s. sensarium %s, read only. A made-up lead (`toy.py`), one instance per test.'
           % (started, datetime.datetime.now().astimezone().isoformat(timespec='seconds'), platform.system(), L.Lab('', KIND).machine,
              platform.python_version(), identity()), '',
           'Limits: %s; A/B match within %.1f dB (TOL). Codec delay %d samples. Size: `lab.py` is %d code lines, `lab_lead.py` %d.' % (
               ', '.join('%s %s' % kv for kv in L.LIMITS.items()), L.TOL, L.codec_delay(), code_lines(L.__file__), code_lines(lead.__file__)),
           '', '| Test | Checks | Passed |', '| --- | --- | --- |']
    out += ['| %s | %d | %d |' % (t, sum(r[0] == t for r in RESULTS), sum(r[0] == t and r[2] for r in RESULTS)) for t in names]
    for t in names:
        out += ['', '## ' + t, '', '| | Check | What fired or was found |', '| --- | --- | --- |']
        out += ['| %s | %s | %s |' % ('pass' if ok else '**FAIL**', esc(w), esc(f)) for tt, w, ok, f in RESULTS if tt == t]
    if times:
        out += ['', '## Timing (measured, not gated; a made-up sound, so it shows the Lab\'s cost, not a real sound\'s)', '']
        out += ['- %s: %s' % kv for kv in times.items()]
    open(os.path.join(WORK, 'results.md'), 'w').write('\n'.join(out) + '\n')


if __name__ == '__main__':
    started = datetime.datetime.now().astimezone().isoformat(timespec='seconds')
    for t in (t1, t2, t3, t4, t5, t6, t7, t8):
        try:
            t()
        except Exception:
            check(t.__doc__, 'ran to the end', False, traceback.format_exc()[-800:])
    times = timing() if '--no-timing' not in sys.argv else {}
    report(times, started)
    ok = all(r[2] for r in RESULTS)
    print('%d of %d checks passed' % (sum(r[2] for r in RESULTS), len(RESULTS)))
    if ok and '--work' not in sys.argv:
        shutil.rmtree(WORK, ignore_errors=True)
    else:
        print('results.md and every instance are in ' + WORK)
    sys.exit(0 if ok else 1)
