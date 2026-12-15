"""The Lab's dry run: the design's eight tests and a ninth for test and save, on made-up sounds, each in an instance of its
own in a temporary folder. Every check is kept with what it found, and `results.md` is printed there from them; it exits 1
if any check fails. The declared check runs it (`tests/test_lab.py`); alone, run it with the checkout on PYTHONPATH.
`--no-timing` leaves out the timing."""
import ast
import builtins
import datetime
import json
import os
import platform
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
from sensarium.elements import lab as L, lab_kick as kick  # noqa: E402

WORK = tempfile.mkdtemp(prefix='lab dry run ')
KIND, TOY, TRACK = kick.__file__, os.path.join(HERE, 'toy.py'), os.path.join(HERE, 'track.py')
BASE = {'pitch_hz': 50.0, 'decay': 0.05, 'level': 0.8, 'room_seed': 2, 'fault': None}
BRIEF = {'title': 'Nova', 'artist': 'Toy', 'prompt': 'a made-up kick', 'card': ['lean'], 'format': 'mp3', 'level': 'loudness',
         'tempo': 164, 'patterns': {'eighths': 'X.X. X.X. X.X. X...', 'phrase': 'X... X... X..X X... | X... X... X... X.XX'}}
HASH_1_1 = '2f90741ed88fe7f3a10fa1394518bef50b5a8b07d394ee5ff7172b38ff67723d'   # 1.1's row hash: BASE, no parent, no seed
RESULTS = []


def open(path, mode='r', **kw):
    """Text as the files it edits hold it, on every OS: UTF-8, lines ending in LF."""
    return builtins.open(path, mode, **kw) if 'b' in mode else builtins.open(path, mode, encoding='utf-8', newline='\n', **kw)
NOTES = '''## Notes

Size: `lab.py` is %d code lines, `lab_kick.py` %d.
'''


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
    """A test, then its save, as when the producer says "save": one step where r5 had make()."""
    r = lab.test(set_, **kw)
    return r if 'failed' in r else dict(r, id=lab.save(r['test'], title))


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
    make(lab, {'decay': 0.06}, words='longer')
    lab.verdict('1.2', 'better')
    note = os.path.join(lab.folder, 'Nova Lab (what is where).md')
    before = open(note, 'rb').read()
    os.remove(note)
    lab.note()
    check(T, 'the note, deleted, prints again the same from variants.py alone', open(note, 'rb').read() == before,
          '%d bytes, byte for byte' % len(before))
    n = sorted(record(lab)['VARIANTS'])
    refused(T, 'an infinite setting', lambda: lab.test({'decay': float('inf')}), 'set.decay: inf is not a setting')
    refused(T, 'a nested integer settings key', lambda: lab.test({'eq': {1: 0.5}}), 'set.eq: key 1 is not a string')
    check(T, 'the refusals wrote no row, no test and used no number', sorted(record(lab)['VARIANTS']) == n and sum(e[1] == 'test' for e in record(lab)['LOG']) == 2, n)
    text = open(lab.rec).read()
    bad = text.replace("'1.1': {'set':", "'1.1': {'set': {}, 'set':", 1)
    open(lab.rec, 'w').write(bad)
    refused(T, 'a duplicate key (which literal_eval would drop silently)', lab.revision, "a duplicate key 'set'")
    lab.restore()
    check(T, 'restored from the copy', same(lab) and bad != text)
    h = record(lab)['VARIANTS']['1.1']['made']['hash']
    check(T, "1.1's row hash equals the fixed value", h == HASH_1_1, h[:16])


def t2():
    """2 Edits and writes"""
    T = t2.__doc__
    lab = instance('2 edits and writes')
    make(lab, BASE)
    make(lab, {'decay': 0.06})
    make(lab, {'level': 0.7}, on='1.1')
    lab.lock('1.2', 'Nova 1')
    lab.verdict('1.3', 'too quiet')
    k = len(record(lab)['LOG'])
    for what, change, name in (
            ('a digest', lambda R: R['VARIANTS']['1.1']['made']['digests'].update(four='0' * 64), 'VARIANTS 1.1 differs'),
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

    rev0 = lab.revision()
    lab.verdict('1.1', 'thin')
    refused(T, 'a write built from an older revision', lambda: lab.verdict('1.2', 'late', base=rev0), 'stale: built from revision ' + rev0[:7])
    new, real, n = L.Lab(lab.folder, KIND), lab._check, len(record(lab)['VARIANTS'])
    lab._check = lambda *a: (new.verdict('1.3', 'from the new writer'), real(*a))[1]
    refused(T, 'handover: the old writer writes after the new one did, mid-build', lambda: lab.test({'decay': 0.07}),
            'stale: the record moved since revision')
    del lab._check
    R = record(lab)
    check(T, "the old writer's test is not written; the new writer's verdict is", len(R['VARIANTS']) == n and
          R['LOG'][-1][3] == 'from the new writer')

    cut(lab, lab.rec)                                                        # copy written, record not
    attempt(lambda: lab.verdict('1.2', 'kept through a cut'))
    stale = open(lab.rec, 'rb').read() != open(lab.copy, 'rb').read()
    L.Lab(lab.folder, KIND).revision()
    check(T, 'a write cut off after the copy is completed from it on the next run', stale and same(lab) and
          record(lab)['LOG'][-1][3] == 'kept through a cut')

    before = open(lab.rec, 'rb').read()
    cut(lab, lab.copy, lambda d: d[:len(d) // 2])                            # the copy half written
    attempt(lambda: lab.verdict('1.2', 'never reported'))
    half = L.parse(open(lab.copy, 'rb').read()) is None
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
    make(lab, {'decay': 0.06})
    sound = os.path.join(lab.folder, 'sound.py')
    orig, acc0 = open(sound).read(), lab.accepted(record(lab))
    trk = os.path.join(lab.folder, 'track.py')          # a track, held by its path from the Lab folder
    shutil.copyfile(TRACK, trk)
    stem0 = lab._stem(trk, 'accepted')
    at = '    x -= x.mean(0)                                   # no DC\n'
    assert at in orig

    open(sound, 'w').write(orig.replace(at, at + "    if h['cls'] == 'roll':\n        x *= 0.999\n"))
    refused(T, 'an edit that changes only rolls', lambda: lab.accept(), 'Unchanged: 1.1 differs on', 'probe', 'the accepted code stays')
    open(sound, 'w').write(orig.replace(at, at + '    x[int(0.4 * SR):] = 0.0\n'))
    slots = [(h['cut'] - h['at']) / L.SR for h in kick.plan(kick.PATTERNS['check'], 164, False)['hits']]
    refused(T, "a tail cut 400 ms after each hit (Laser Iteration 9's) shows on the probe", lambda: lab.accept(),
            'Unchanged: 1.1 differs on', 'probe')
    check(T, '... through check\'s last hit: its slot, %.2f s, is the only one over 0.4 s' % slots[-1],
          slots[-1] > 1.0 and max(slots[:-1]) < 0.4, ', '.join('%.3f' % x for x in slots))
    check(T, 'the accepted code is kept', lab.accepted(record(lab)) == acc0, acc0[:7])
    refused(T, 'nothing new is made while the code is not the accepted code', lambda: lab.test({'decay': 0.07}),
            'the code is not the accepted code')

    pitch3 = orig.replace(at, at + "    if h['pitch'] == 3.0:\n        x *= 0.5\n")
    open(sound, 'w').write(pitch3)
    check(T, 'an edit to a pitch no pattern plays passes Unchanged', lab._unchanged(record(lab), 'working') is None)
    refused(T, "... and is refused by a made-up track's stem: with no digest yet, against the accepted code's own render of it",
            lambda: lab.accept(tracks=[trk]), "the stem of track.py differs from that of code", 'the accepted code stays')
    open(sound, 'w').write(orig)
    out = lab.accept(tracks=[trk])
    e = record(lab)['LOG'][-1]
    check(T, "with the code in force, accept records the track, held by its path, and its stem's digest", out == 'recorded the stems of track.py'
          and e[2] == {'fp': acc0, 'machine': lab.machine, 'tracks': {'track.py': L.digest(stem0)}}, '%s; LOG %s' % (out, e[2]))
    open(sound, 'w').write(pitch3)
    refused(T, '... then the pitch edit is refused by the track held, unnamed', lambda: lab.accept(), "the stem of track.py differs from that of code")
    open(sound, 'w').write(orig)
    release = os.path.join(WORK, 'lab release.py')
    src, fn = open(L.__file__).read(), "sound.render(S, plan, plan['mute'] if mute is None else mute)"
    assert src.count(fn) == 1
    open(release, 'w').write(src.replace(fn, fn + " * (0.5 if any(h['pitch'] == 3.0 for h in plan['hits']) else 1.0)"))
    here, L.__file__ = L.__file__, release
    L._runtime.clear()
    try:
        refused(T, "a new lab.py (a release) that changes what a track plays, and no pattern, is refused: the accepted code runs "
                   "under the lab.py kept beside it", lambda: lab.accept(), "the stem of track.py differs from that of code")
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
    refused(T, '... so nothing new is made until it runs again', lambda: lab.test({'decay': 0.07}), 'not the accepted code')
    out = lab.accept()
    e = record(lab)['LOG'][-1]
    check(T, 'an edit that changes no sample is accepted and logged (Unchanged and the stem held run again)',
          out == 'accepted ' + fp[:7] and e[1] == 'accepted' and e[2] == {'fp': fp, 'machine': lab.machine, 'tracks': {'track.py': L.digest(stem0)}},
          '%s; LOG %s' % (out, e[2]))
    check(T, '... and the lab.py it was accepted with is kept beside it, to be put back',
          open(os.path.join(lab.folder, 'accepted', fp[:12], 'lab.py'), 'rb').read() == open(L.__file__, 'rb').read())
    open(trk, 'w').write(open(TRACK).read().replace("['pitch'] = 3.0", "['pitch'] = 5.0"))
    cur += '# and another\n'
    open(sound, 'w').write(cur)
    out = lab.accept()
    e = record(lab)['LOG'][-1]
    check(T, "a track edited since its digest: the change plays it as the accepted code does, so it is accepted and the digest "
             "recorded anew", out.startswith('accepted') and e[2]['tracks']['track.py'] != L.digest(stem0), out)
    other = os.path.join(lab.folder, 'other', 'track.py')
    os.makedirs(os.path.dirname(other))
    open(other, 'w').write(open(TRACK).read().replace("['pitch'] = 3.0", "['pitch'] = 7.0"))
    out = lab.accept(tracks=[other])
    check(T, 'a second track of the same file name is held apart, by its path', out == 'recorded the stems of track.py, other/track.py', out)
    pitch7 = cur.replace(at, at + "    if h['pitch'] == 7.0:\n        x *= 0.5\n")
    open(sound, 'w').write(pitch7)
    refused(T, '... so a change to it alone is refused', lambda: lab.accept(), "the stem of other/track.py differs from that of code")
    refused(T, 'only a track held is dropped', lambda: lab.accept(drop=[os.path.join(lab.folder, 'none.py')]), 'only a track held')
    open(sound, 'w').write(cur)
    out = lab.accept(drop=[other])
    e = record(lab)['LOG'][-1]
    open(sound, 'w').write(pitch7)
    out2 = lab.accept()
    check(T, 'a track leaves only when dropped by its path, which the log keeps; then that change is accepted',
          out == 'recorded the stems of track.py' and e[2]['dropped'] == ['other/track.py'] and out2.startswith('accepted'), '%s; %s' % (out, out2))
    cur = pitch7

    lab.brief_entry(tempo=150, patterns={'eighths': 'X.X. X.X. X.X. X.X.', 'phrase': 'X... X..X X... X... | X... X... X.X. X...'})
    r = make(lab, {'decay': 0.065})
    R = record(lab)
    check(T, 'a variant made under a new brief entry (new tempo and phrase)', 'card' in r and R['VARIANTS'][r['id']]['made']['brief'] == 2, r['id'])
    check(T, 'every earlier row still passes Unchanged, each under its own entry', lab._unchanged(R, lab.accepted(R)) is None)
    _, snd, kd = lab._load(lab.accepted(R))
    y = lab._fn(snd, lab.settings(R, '1.1'))(kd.plan(lab.brief(R)['patterns']['phrase'], 150))
    check(T, "(1.1 under the newest entry would not match its digest: its own entry is what counts)",
          L.digest(y) != R['VARIANTS']['1.1']['made']['digests']['phrase'])

    open(sound, 'w').write(orig.replace('    return y\n', "    if plan['loop']:\n        y = y * 0.999\n    return y\n"))
    check(T, 'an edit that changes only looped lines is refused while nothing is locked: every save answers on every pattern',
          lab._unchanged(record(lab), 'working') == 'Unchanged: 1.1 differs on four, eighths, phrase', lab._unchanged(record(lab), 'working'))
    lab.lock('1.2')
    c = lab.lock('1.1')
    check(T, '1.2 and 1.1 locked, 1.1 through a copy', c != '1.1' and record(lab)['VARIANTS'][c]['made'].get('copy'), c)
    check(T, '... and still after the locks, the copy\'s source too',
          lab._unchanged(record(lab), 'working') == 'Unchanged: 1.1 differs on four, eighths, phrase', lab._unchanged(record(lab), 'working'))
    lib = os.path.join(lab.folder, 'lib')
    os.makedirs(os.path.join(lib, '__pycache__'))
    open(os.path.join(lib, 'toylib.py'), 'w').write('G = 1.0\n')
    open(sound, 'w').write(cur.replace('    return y\n', '    return y * __import__("toylib").G             # imported as it renders\n'))
    out = lab.accept()
    open(os.path.join(lib, 'toylib.py'), 'w').write('G = 0.5\n')
    refused(T, "a change to the sound's lib/, made in the session that accepted the lib (%s), is seen by Unchanged" % out,
            lambda: lab.accept(), 'Unchanged: 1.1 differs on')
    R = record(lab)
    y = lab.renderer('1.1')(lab.kind().plan(lab.kind().PATTERNS['four'], 164))
    check(T, '... and meanwhile the accepted code plays its own lib/, imported as it renders, not the edited one',
          L.digest(y) == R['VARIANTS']['1.1']['made']['digests']['four'])
    open(os.path.join(lib, 'toylib.py'), 'w').write('G = 1.0\n')
    r = make(lab, {'decay': 0.066})
    s = session(lab.folder, None, "R = lab._read()[0]\nout['u'] = lab._unchanged(R, lab.accepted(R))")
    check(T, '... and once it is put back, what is saved in that session is what a new session renders', s['u'] is None and 'id' in r,
          '%s; a new session: %s' % (r.get('id'), s['u'] or 'Unchanged passed'))
    lab2 = instance('3 a second sound')
    os.makedirs(os.path.join(lab2.folder, 'lib'))
    open(os.path.join(lab2.folder, 'lib', 'toylib.py'), 'w').write('G = 0.5\n')
    s2 = os.path.join(lab2.folder, 'sound.py')
    src = open(s2).read()
    open(s2, 'w').write(src.replace('    return y\n', '    return y * __import__("toylib").G\n'))
    out = lab2.accept()
    ids = [make(lab2, BASE).get('id'), make(lab, {'decay': 0.067}).get('id'), make(lab2, {'decay': 0.06}).get('id')]
    u = [session(x.folder, None, "R = lab._read()[0]\nout['u'] = lab._unchanged(R, lab.accepted(R))")['u'] for x in (lab, lab2)]
    check(T, "two sounds, each with its own lib/ of one module name, saved in turn in one session (%s): each renders its own, as a "
             "new session does" % out, u == [None, None] and None not in ids, '%s; new sessions: %s' % (ids, u))
    keep = open(sound).read()
    for how, line in (('an import', 'import sensarium.core.master'), ('__import__', 'M = __import__("sensarium.core.master")'),
                      ('import_module', 'import importlib\nM = importlib.import_module("sensarium.core.master")'),
                      ('a name computed as it runs', 'M = __import__("sensarium" + ".core")')):
        open(sound, 'w').write(line + '\n' + keep)
        refused(T, 'code that imports from outside its lib/, the standard library and LIBS is not accepted: ' + how, lambda: lab.accept(),
                'imports %s from outside' % ('a name computed as it runs' if 'computed' in how else 'sensarium'))
    open(sound, 'w').write(keep + '# a comment\n')
    real = lab._unchanged
    def meanwhile(R, which):
        out = real(R, which)
        open(sound, 'a').write('# an edit while it is checked\n')
        return out
    lab._unchanged = meanwhile
    refused(T, 'an edit made while accept() checks the code is not accepted unchecked', lambda: lab.accept(), 'changed while it was checked')
    del lab._unchanged
    open(sound, 'w').write(keep)
    src = open(trk).read()
    open(trk, 'w').write(src.replace("['pitch'] = 5.0", "['pitch'] = 9.0"))
    out = lab.accept(tracks=[trk])
    check(T, "a track's stem recorded again with the code in force says what changed since its digest",
          out == 'recorded the stems of track.py; changed since their digest: track.py', out)
    bad = os.path.join(WORK, 'a sound that imports sensarium.py')
    open(bad, 'w').write('import sensarium.core.master\n' + open(TOY).read())
    refused(T, '... nor a new sound whose code does', lambda: L.Lab.new(os.path.join(WORK, '3 foreign'), KIND, bad, BRIEF),
            'imports sensarium from outside')
    held = lab._tracks({'LOG': [(0, 'accepted', {'fp': 'a', 'machine': 'A', 'tracks': ['persia.py']}),
                                (0, 'accepted', {'fp': 'a', 'machine': 'B', 'tracks': []})]})[0]
    check(T, "r5's held tracks, by name, outlast an r5 open() on another kind, which logged none", held == ['persia.py'], held)
    held = lab._tracks({'LOG': [(0, 'accepted', {'fp': 'a', 'machine': 'A', 'tracks': {'code/persia.py': 'd'}}),
                                (0, 'accepted', {'fp': 'a', 'machine': 'B', 'tracks': ['persia.py']})]})[0]
    check(T, '... and once tracks are held by path, a late r5 entry changes nothing', held == {'code/persia.py': 'd'}, held)
    broken = os.path.join(WORK, 'a sound that does not parse.py')
    open(broken, 'w').write(open(TOY).read() + '\ndef (\n')
    refused(T, 'a code that does not parse is refused, not a crash', lambda: L.Lab.new(os.path.join(WORK, '3 broken'), KIND, broken,
                                                                                         BRIEF), 'does not parse')
    bad = os.path.join(lab.folder, 'a track that fails.py')
    open(bad, 'w').write(open(TRACK).read() + '\nraise RuntimeError("a track that fails")\n')
    print('(a traceback from a track that fails follows)', flush=True)
    refused(T, '... and so is a track whose stem fails as it renders; nothing is written', lambda: lab.accept(tracks=[bad]),
            'a track that fails.py: its stem cannot be rendered')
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


def t4():
    """4 Machines"""
    T = t4.__doc__
    lab = instance('4 machines')
    make(lab, BASE)
    make(lab, {'decay': 0.06})
    A, B, f = lab.machine, 'Linux kind-B (named)', lab.folder
    probe = ("tryit('open', lab.open)\nR = lab._read()[0]\nout['same'] = all(lab._render_digests(R, v, lab.accepted(R), "
             "lab._digests(R, v)) == lab._digests(R, v) for v in R['VARIANTS'] if lab._digests(R, v))\n")
    s = session(f, B, probe + "tryit('make', lambda: lab.save(lab.test({'level': 0.7}, on='1.1')['test']))")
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
    at = '    x -= x.mean(0)                                   # no DC\n'
    open(sound, 'w').write('import os\n' + orig.replace(at, at + "    if os.environ.get('TOY_KIND') == 'B' and h['pitch'] == 3.0:\n        x *= 0.5\n"))
    out = lab.accept()
    s = session(f, B, "tryit('play', lambda: str(lab.renderer('1.1')))\ntryit('open', lab.open)\n"
                      "tryit('again', lambda: str(lab.renderer('1.1')))", env={'TOY_KIND': 'B'})
    check(T, "a track held from kind A, with no digest on B; a change accepted on A (%s) that moves it only on B stops work on B "
             "when B opens it: its stem against the one the code B last passed renders" % out, s['open'].startswith(
              'refused: work stops on %s until you decide: the stem of track.py differs from that of code' % B), s['open'])
    check(T, '... and nothing on B plays the accepted code, a track included, before B opens it or after it stops',
          s['play'] == s['again'] == 'refused: %s has not passed the accepted code: open() first' % B, s['play'])

    assert orig.count('    return y\n') == 1
    open(sound, 'w').write('import os\n' + orig.replace('    return y\n', "    if os.environ.get('TOY_KIND') == 'B':\n"
                                                         "        y = y * (1 + 1e-12)\n    return y\n"))
    out = lab.accept()
    check(T, 'a change accepted on kind A (no sample moves there)', out.startswith('accepted'), out)
    s = session(f, B, "tryit('open', lab.open)\ntryit('make', lambda: lab.test({'level': 0.6})['test'])", env={'TOY_KIND': 'B'})
    check(T, 'met on kind B with a planted mismatch, work stops there', s['open'].startswith(
        'refused: work stops on %s until you decide: Unchanged: 1.1 differs on' % B) and 'probe' in s['open'], s['open'])
    check(T, '... and nothing new is made on B', 'refused: %s has not passed the accepted code' % B in s['make'], s['make'])
    r = make(lab, {'level': 0.6})
    check(T, 'kind A carries on', 'card' in r, r['id'])
    open(trk, 'w').write(open(TRACK).read().replace("['pitch'] = 3.0", "['pitch'] = 5.0"))
    open(sound, 'a').write('# a comment\n')
    out = lab.accept()
    s = session(f, B, "tryit('open', lab.open)")
    check(T, 'the track edited, a change that moves nothing is accepted on A (%s), and B, with its old digest of the track, opens it'
          % out, out.startswith('accepted') and s['open'][:1] == ['Unchanged passed on ' + B], s['open'])
    open(sound, 'a').write('# another\n')
    lab.accept()
    os.rename(trk, trk + ' away')
    s = session(f, B, "tryit('open', lab.open)")
    os.rename(trk + ' away', trk)
    s2 = session(f, B, "tryit('open', lab.open)")
    check(T, 'a held track not found when kind B opens a change: work stops there, until it is back', s['open'] ==
          'refused: work stops on %s until you decide: track.py: not found; put it back, or drop it on a kind that has passed the '
          'accepted code' % B and s2['open'][:1] == ['Unchanged passed on ' + B], (s['open'], s2['open']))
    open(sound, 'w').write('import os\n' + orig.replace(at, at + "    if os.environ.get('TOY_KIND') == 'B' and s['decay'] == 0.07:\n        x *= 0.5\n"))
    lab.accept()
    t = lab.test({'decay': 0.07})['test']
    s = session(f, B, "tryit('open', lab.open)\ntryit('alone', lambda: lab.alone(%r))" % t, env={'TOY_KIND': 'B'})
    s2 = session(f, B, "tryit('alone', lambda: sorted(lab.alone(%r)))" % t)
    check(T, 'a test made on kind A, played on kind B, renders there first: refused where it differs, played where it does not',
          s['alone'] == 'refused: test %s renders differently here than on %s, where it was made: test it again' % (t, A) and
          isinstance(s2['alone'], list) and len(s2['alone']) == 3, (s['alone'], s2['alone']))
    lab = instance('4 rollback')
    make(lab, BASE)
    f, sound = lab.folder, os.path.join(lab.folder, 'sound.py')
    c1 = open(sound).read()
    session(f, B, "tryit('open', lab.open)")
    open(sound, 'w').write('import os\n' + c1.replace(at, at + "    if os.environ.get('TOY_KIND') == 'B' and s['decay'] == 0.06:\n        x *= 0.5\n"))
    lab.accept()
    make(lab, {'decay': 0.06})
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
    check(T, 'a seeded first test, silent, fails, with no number', r1 == {'test': r1['test'], 'failed': 'Valid: silent, on check'}, r1['failed'])
    check(T, 'the next raises and fails', r2['failed'] == 'render raised RuntimeError: a planted error, on check', r2['failed'])
    check(T, 'the next, over 0 dBFS, fails', r3['failed'].startswith('Clean: an over'), r3['failed'])
    R = record(lab)
    tests = [e[2] for e in R['LOG'] if e[1] == 'test']
    check(T, 'no row: each failure is one log entry, a root test', R['VARIANTS'] == {} and len(tests) == 3 and
          all('failed' in e and e['on'] is None for e in tests))
    r4 = lab.test(BASE, words='from the brief')
    R = record(lab)
    check(T, 'a passing root test is played alone, still with no number', R['LOG'][-1][1] == 'played' and
          R['LOG'][-1][2]['id'].startswith(r4['test']) and len(r4['auditions'][0]) == 3 and R['VARIANTS'] == {}, sorted(r4['auditions'][0]))
    v = lab.save(r4['test'])
    R = record(lab)
    want = L.jhash({'settings': BASE, 'parent': None, 'takes': [], 'seed': L.jhash(7)})
    check(T, 'saved, it is 1.1, a root with the seed in its hash: the failures used no number', v == '1.1' and
          'on' not in R['VARIANTS']['1.1'] and R['VARIANTS']['1.1']['made']['hash'] == want and want.startswith(r4['test']), v)
    make(lab, {'decay': 0.06})
    R = record(lab)
    check(T, "its child 1.2 resolves its settings through 1.1 alone", R['VARIANTS']['1.2'].get('on') == '1.1' and
          lab.settings(R, '1.2') == dict(BASE, decay=0.06), lab.settings(R, '1.2'))
    f = r1['test']
    refused(T, 'a failed test cannot be built on', lambda: lab.test({'decay': 0.07}, on=f), 'cannot be built on: only a saved variant')
    refused(T, '... played', lambda: lab.alone(f), 'a failed test is never played: test %s failed' % f)
    refused(T, '... compared', lambda: lab.ab(f, '1.1'), 'a failed test is never played')
    refused(T, '... saved', lambda: lab.save(f), 'failed and is never saved')
    refused(T, '... locked', lambda: lab.lock(f), 'only a saved variant can be locked')
    refused(T, '... searched on', lambda: lab.search(f, 'room_seed', 1, {'lean': 1.5}), 'cannot be searched on')
    r6 = lab.test({'fault': 'silent'}, on='1.1')
    R = record(lab)
    check(T, "a failed recipe can be tested again: it fails again, with no number", r6['failed'] == 'Valid: silent, on check' and
          list(R['VARIANTS']) == ['1.1', '1.2'], list(R['VARIANTS']))
    lab.lock('1.2', 'Nova 1')
    early = lab.test({'level': 0.6})
    lab.rule('decay 0.07 from now on', 'longer, from now on', defaults={'decay': 0.07})
    refused(T, 'a test made before a new rule is not saved as it was', lambda: lab.save(early['test']), 'test it again')
    lab.brief_entry(tempo=170)
    c = lab.lock('1.1', 'Nova 2: back to 1.1')
    R = record(lab)
    m = R['VARIANTS'][c]['made']
    check(T, 'after a rule and a brief entry, a copy that locks 1.1 keeps its settings and brief entry', c == '2.1' and
          m.get('copy') and lab.settings(R, c) == lab.settings(R, '1.1') and m['brief'] == R['VARIANTS']['1.1']['made']['brief'] == 1
          and R['TRUNK'][-1][:2] == (2, '2.1'), 'settings %s, entry %d' % (lab.settings(R, c), m['brief']))
    r7 = make(lab, {'level': 0.7})
    R = record(lab)
    check(T, '(the next new row takes the rule and the new entry)', R['VARIANTS'][r7['id']]['set'] == {'decay': 0.07, 'level': 0.7}
          and R['VARIANTS'][r7['id']]['made']['brief'] == 2, '%s: %s' % (r7['id'], R['VARIANTS'][r7['id']]['set']))
    keep = open(lab.rec, 'rb').read()
    R['VARIANTS']['2.3'] = {'on': '2.1', 'set': {'fault': 'silent'}, 'asked': (L.now(), ''),
                            'made': {'at': L.now(), 'brief': 2, 'hash': '0' * 64, 'failed': 'Valid: silent, on check'}}
    for p in (lab.copy, lab.rec):
        open(p, 'wb').write(L.dump(R))
    refused(T, 'a record from before tests, with a failed row (r5), is not opened: nothing is built on, played or locked from it',
            lambda: lab.lock('2.3'), 'the record holds failed rows')
    del R['VARIANTS']['2.3']
    R['LOG'] = [e[:2] + ({**e[2], 'tracks': []},) + e[3:] if e[1] == 'accepted' else e for e in R['LOG']]    # as r5 logged them
    R['LOG'].append((L.now(), 'accepted', {'fp': lab.accepted(R), 'machine': lab.machine, 'tracks': ['gone.py']}))
    for p in (lab.copy, lab.rec):
        open(p, 'wb').write(L.dump(R))
    sound = os.path.join(lab.folder, 'sound.py')
    code = open(sound).read()
    open(sound, 'w').write(code + '# a comment\n')
    refused(T, 'a track r5 held by name alone holds a change back', lambda: lab.accept(), 'gone.py: held by name alone (r5)')
    out = lab.accept(drop=[os.path.join(lab.folder, 'gone.py')])
    check(T, '... until it is named, or, its file gone, dropped by its file', out.startswith('accepted') and
          record(lab)['LOG'][-1][2]['dropped'] == ['gone.py'], out)
    open(sound, 'w').write(code)
    for p in (lab.copy, lab.rec):
        open(p, 'wb').write(keep)


def t6():
    """6 No bleed"""
    T = t6.__doc__
    lab = instance('6 no bleed')
    r = make(lab, BASE)
    check(T, 'the per-beat sound passes', 'card' in r)
    H = kick.plan(kick.PATTERNS['check'], 164, False)['hits']
    Q = kick.plan(kick.PATTERNS['four'], 164, True)['hits']
    for fault, what, expect in (
            ('leak-main', "a leak at a main hit's next hit", 'no bleed: hit 0 (main) differs after its cut at sample %d, left, by 0.001, on check' % H[0]['cut']),
            ('leak-roll', 'a leak at a roll', 'no bleed: hit 2 (roll) differs after its cut at sample %d, left, by 0.001, on check' % H[2]['cut']),
            ('leak-other', "a ring into another id's slot (rings on while the next hit is muted)", 'no bleed: hit 0 (main) differs after its cut at sample %d' % H[0]['cut']),
            ('leak-pre', "a leak before a hit's onset", 'no bleed: hit 1 (main) differs before its onset at sample %d, left, by 0.001, on check' % (H[1]['at'] - 1)),
            ('leak-seam', "a leak across a loop's seam", 'no bleed: hit %d (main) differs after its cut at sample %d, left, by 0.001, on four' % (len(Q) - 2, Q[-2]['cut'])),
            ('ignore-mute', 'a sound that ignores mutes', 'no bleed: hit 0 (main) differs after its cut'),
            ('loudest', 'a level set by the loudest hit', 'differs in its slot'),
            ('length', "a level set by the line's length", "Valid: two renders differ, the first a second longer: the line's length changes the sound, on check")):
        r = lab.test({'fault': fault}, on='1.1')
        check(T, what + ' fails', expect in r.get('failed', ''), r.get('failed', 'passed'))


def t7():
    """7 Auditions"""
    T = t7.__doc__
    lab = instance('7 auditions')
    make(lab, BASE)
    r = lab.test({'decay': 0.06})
    e = record(lab)['LOG'][-1]
    check(T, "a test's automatic A/B before a lock: its parent, then it, named by its hash, with no number", e[1] == 'ab' and
          e[2]['pair'][0] == '1.1' and e[2]['pair'][1].startswith(r['test']) and list(record(lab)['VARIANTS']) == ['1.1'] and
          all(n.startswith('Toy - Nova 1.1 then test %s on 1.1 (' % r['test']) for n in e[2]['files']), sorted(e[2]['files'])[0])
    zero, kd = (lambda p, m: np.zeros((p['n'], 2))), kick
    lv = {nm: L.levels(sf.read(os.path.join(lab.folder, 'auditions', 'Toy - Nova 1.1 then test %s on 1.1 (%s, loudness-matched).mp3'
                                            % (r['test'], nm)))[0], L.Lab._line(zero, zero, kd, pt, 164, nm)[1], L.codec_delay(), 'loudness')
          for nm, pt, _ in lab._patterns(lab.brief(record(lab)), kd)[1:]}
    tp = [f[2] for f in e[2]['files'].values()]
    check(T, '... loudness-matched like any A/B, each side measured on its own bars; its true peak logged, no over',
          len(lv) == 3 and all(abs(x['A'] - x['B']) <= L.TOL for x in lv.values()) and all(t <= 0 for t in tp),
          'A-B %s LU; true peak %s dBTP' % (', '.join('%.3f' % (x['A'] - x['B']) for x in lv.values()), tp))
    lab.save(r['test'])
    make(lab, {'level': 0.7}, on='1.1')
    R = record(lab)
    _, snd, kd = lab._load(lab.accepted(R))
    files = lab.ab('1.2', '1.1')
    e = record(lab)['LOG'][-1]
    names = ['Toy - Nova 1.2 then 1.1 (%s, loudness-matched).mp3' % p for p in ('four', 'eighths', 'phrase')]
    zero = lambda p, m: np.zeros((p['n'], 2))
    ends = all(max(sp['B'])[1] > max(sp['A'])[1] for sp in (L.Lab._line(zero, zero, kd, p, 164, nm)[1] for nm, p, _ in lab._patterns(lab.brief(R), kd)[1:]))
    on_disk = all(L.sha(open(os.path.join(lab.folder, 'auditions', n), 'rb').read()) == files[n][0] for n in names)
    check(T, 'an asked pair in reverse order: 1.2 then 1.1, ending on 1.1, one file per pattern, logged', sorted(files) == sorted(names)
          and e[1] == 'ab' and e[2]['pair'] == ('1.2', '1.1') and e[2]['files'] == files and ends and on_disk,
          '; '.join('%s %s' % (n[len('Toy - Nova '):], files[n][1]) for n in names))

    lab.lock('1.2', 'Nova 1')
    c = lab.lock('1.3', 'Nova 2')
    r = make(lab, {'decay': 0.055}, on='1.3', title='Bright Room')
    e = record(lab)['LOG'][-1]
    check(T, 'an automatic A/B whose two A sides are one recipe (Nova 2 is a copy of 1.3): one A/B, the other side named',
          c == '2.1' and r['id'] == '3.1' and len(r['auditions']) == 1 and e[2]['pair'][0] == '2.1' and e[2]['pair'][1].startswith(r['test'])
          and e[2]['also'] == ['1.3'] and all(n.startswith('Toy - Nova 2.1 (Nova 2) then test %s on 1.3 (' % r['test']) for n in e[2]['files']),
          sorted(e[2]['files'])[0])

    lab.brief_entry(format='both')
    files = lab.ab('3.1', '1.2')
    R = record(lab)
    check(T, 'both formats: an mp3 and a wav per pattern, logged', sorted(os.path.splitext(n)[1] for n in files) == ['.mp3'] * 3 + ['.wav'] * 3
          and R['LOG'][-1][2]['files'] == files and R['LOG'][-1][2]['brief'] == 2)
    B = lab.brief(R)
    fa, fb = lab._fn(snd, lab.settings(R, '3.1')), lab._fn(snd, lab.settings(R, '1.2'))
    name = lab._name(R, '3.1', '1.2', tail='four, loudness-matched') + '.wav'
    check(T, "a saved title and an Iteration name show in brackets beside the id, as labels", name in files and
          name.startswith('Toy - Nova 3.1 (Bright Room) then 1.2 (Nova 1) ('), name)
    (vid, db), = files[name][1].items()
    w = sf.read(os.path.join(lab.folder, 'auditions', name))[0]
    err = []
    for x, y in ((fa, fb), (fb, fa)):
        z, spans = L.Lab._line(x, y, kd, kd.PATTERNS['four'], B['tempo'], 'four')
        g = np.ones(len(z))
        for a, b in spans['A' if vid == '3.1' else 'B']:
            g[a:b] = 10 ** (db / 20)
        err.append(float(np.abs(w - z * g[:, None]).max()))
    check(T, 'the wav decodes to 3.1 then 1.2, trimmed as logged (within the logged trim\'s rounding), not the other way round',
          err[0] < 1e-3 < err[1], 'max difference %.1e as logged, %.1e reversed' % tuple(err))

    pat = {'eighths': 'X.X. X.X. X.X. X.X.', 'phrase': 'X... X..X X... X... | X... X... X.X. X...'}
    lab.brief_entry(tempo=150, level='peak', patterns=pat)
    files = lab.ab('1.2', '3.1')
    R = record(lab)
    e = R['LOG'][-1][2]
    z, spans = L.Lab._line(fa, fb, kd, kd.PATTERNS['four'], 150, 'four')
    w = sf.read(os.path.join(lab.folder, 'auditions', lab._name(R, '1.2', '3.1', tail='four, peak-matched') + '.wav'))[0]
    lv = L.levels(w, spans, 0, 'peak')
    check(T, "a change of the brief's defaults (tempo 150, peak level, new patterns): files and entry follow it", len(files) == 6 and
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

    r = make(lab, {'fault': 'long-over'}, on='1.2')
    x = r['id']
    lab.brief_entry(patterns=dict(pat, phrase='X... .... .... .... | .... .... .... .... | X... X... X... X...'))
    refused(T, 'an old A that clips only on a new phrase (a main hit\'s slot over 2 s)', lambda: lab.ab(x, '1.2'),
            'A/B %s/1.2 refused: %s, on the brief as it is now, fails Clean: an over' % (x, x), 'on phrase')


def t8():
    """8 Search"""
    T = t8.__doc__
    lab = instance('8 search')
    make(lab, BASE)
    tgt = {'lean': 1.5}
    r = lab.search('1.1', 'room_seed', 1, tgt)
    d = dict(r['draws'])
    _, snd, _ = lab._load(lab.accepted(record(lab)))
    p = kick.plan(kick.PATTERNS['four'], 164)
    y = snd.render(dict(BASE, room_seed=1), p, [])
    w = [kick._db(kick._rms(y[a:a + 2880, 0]) / kick._rms(y[a:a + 2880, 1])) for a in (5280, 8160)]
    check(T, 'two windows of equal length leaning 3 dB opposite ways miss a 1.5 dB target', abs(d[1] - 2) < 0.01 and
          abs(sum(w)) < 0.01, 'score %s; the windows lean %+.2f and %+.2f dB, so their mean is %.3f' % (d[1], w[0], w[1], sum(w) / 2))
    check(T, 'a repeated recipe is skipped and counted', str(d[2]).startswith("skipped: these settings are 1.1's"), d[2])
    check(T, 'the first draw that meets the target fails a check: a miss', str(d[3]).startswith('missed: Clean: an over'), d[3])
    R = record(lab)
    tests = lambda R: [e[2] for e in R['LOG'] if e[1] == 'test']
    check(T, 'a draw that meets the target becomes a test, not a variant, with its card and A/B', r['stop'] == 'met' and 'id' not in r
          and d[4] <= 1 and tests(R)[-1]['hash'].startswith(r['test']) and tests(R)[-1]['set'] == {'room_seed': 4} and
          list(R['VARIANTS']) == ['1.1'] and 'card' in r and R['LOG'][-1][1] == 'ab', 'test %s, room_seed 4, score %s' % (r['test'], d[4]))
    v = lab.save(r['test'])
    R = record(lab)
    check(T, '... saved only on save: then it is 1.2', v == '1.2' and R['VARIANTS']['1.2']['set'] == {'room_seed': 4}, v)
    n = len(tests(R))
    r = lab.search('1.1', 'room_seed', 1, tgt, budget=2)
    check(T, 'a miss at the budget (the skipped draw counted in it) makes no test', len(r['draws']) == 2 and
          r['stop'].startswith('budget spent; best room_seed = 1, 2.00') and len(tests(record(lab))) == n, r['stop'])
    r = lab.search('1.1', 'room_seed', 5, tgt, budget=1)
    R = record(lab)
    check(T, 'a missing measure is a miss; a search where no draw can be scored makes no test', r['draws'] == [(5, 'missed: no lean')]
          and r['stop'] == 'no draw could be scored' and len(tests(R)) == n and list(R['VARIANTS']) == ['1.1', '1.2'],
          '%s; %s' % (r['draws'], r['stop']))
    stops = [e[2]['stop'] for e in R['LOG'] if e[1] == 'search']
    check(T, 'each search is logged with its draws and its stop', len(stops) == 3 and stops[0] == 'met' and
          stops[1].startswith('budget spent') and stops[2] == 'no draw could be scored', stops)


def t9():
    """9 Test and save"""
    T = t9.__doc__
    lab = instance('9 test and save')
    make(lab, BASE)
    r = lab.test({'decay': 0.06}, words='longer')
    R = record(lab)
    e = [x[2] for x in R['LOG'] if x[1] == 'test'][-1]
    check(T, 'a test writes no row and takes no number: one log entry, named by 7 characters of its hash', list(R['VARIANTS']) == ['1.1']
          and len(r['test']) == 7 and e['hash'].startswith(r['test']) and 'digests' in e and 'card' in r, r['test'])
    check(T, 'the same recipe, tested again, is the same test', lab.test({'decay': 0.06}, words='again')['test'] == r['test'])
    refused(T, "a test with a saved variant's settings is reported as that variant", lambda: lab.test({'decay': 0.05}, on='1.1'),
            "these settings are 1.1's: 1.1 again")
    lab.verdict(r['test'], 'closer')
    test_files = dict(logged(lab))
    v = lab.save(r['test'], 'Long')
    R = record(lab)
    row = R['VARIANTS'][v]
    check(T, 'save gives the next free number and keeps the test: its hash, settings, brief entry, digests, and the title',
          v == '1.2' and row['made']['hash'] == e['hash'] and row['set'] == e['set'] and row['made']['brief'] == e['brief'] and
          row['made']['digests'] == e['digests'] and row['title'] == 'Long', v)
    _, snd, kd = lab._load(lab.accepted(R))
    y = lab.renderer('1.2')(kd.plan(kd.PATTERNS['four'], 164))
    check(T, '... so it renders sample for sample as the test that was heard', L.digest(y) == e['digests']['four'])
    note = open(os.path.join(lab.folder, 'Nova Lab (what is where).md')).read()
    line = next(x for x in note.splitlines() if x.strip().startswith('1.2 '))
    check(T, "the tree shows the title, and the verdict given on the test", '(Long)' in line and '/ "closer"' in line, line.strip())
    refused(T, 'the same test saved twice', lambda: lab.save(r['test']), "these settings are 1.2's")
    refused(T, 'an unknown test', lambda: lab.save('0000000'), 'no such test')
    refused(T, 'fewer than 7 characters', lambda: lab.save(r['test'][:6]), 'no such test')
    fake = {'LOG': [(0, 'test', {'hash': 'abcdef01' + 'a' * 56}), (0, 'test', {'hash': 'abcdef02' + 'b' * 56})]}
    refused(T, 'a prefix two tests share', lambda: L.Lab._test(fake, 'abcdef0'), '2 tests start so: give more characters')
    t2 = lab.test({'decay': 0.07})
    for what, title in (('blank', '  '), ('with a path separator', 'Bright/Room'), ('over 40 bytes', 'x' * 41), ('with a line break', 'a\nb'),
                        ('that reads as an Iteration name', 'Nova 2'), ('that reads as an id', '1.2'), ('with a comma', 'Long, Nova 2'),
                        ('that holds an id', 'Nova 3.4'), ('that holds a test', 'test 5ed25b1'), ('in another case', 'nova 2'),
                        ('with a full-width digit', 'Nova \uff13'), ('with a superscript digit', 'Nova \u00b2'),
                        ('with an Arabic-Indic digit', 'Nova \u0663'), ('with full-width hex letters', 'test \uff44\uff45\uff41\uff44\uff42\uff45\uff45'),
                        ('with a Roman numeral', 'Nova \u2162'), ('with a Chinese numeral', 'Nova \u4e09'), ('that is a pattern name', 'Phrase')):
        refused(T, 'a title ' + what, lambda: lab.save(t2['test'], title), 'a title is printable text of 1 to 40 bytes')
    v2 = lab.save(t2['test'].upper())
    check(T, 'a save without a title is the id alone (and a test is named in either case)', v2 == '1.3' and
          'title' not in record(lab)['VARIANTS'][v2], v2)

    t3, t4 = lab.test({'decay': 0.08}), lab.test({'decay': 0.09})
    sound = os.path.join(lab.folder, 'sound.py')
    orig = open(sound).read()
    at = '    x -= x.mean(0)                                   # no DC\n'
    open(sound, 'w').write(orig.replace(at, at + "    if s['decay'] == 0.08:\n        x *= 0.5\n"))
    out = lab.accept()
    refused(T, 'a test that renders differently with code accepted since (Unchanged holds saved variants only) is not saved',
            lambda: lab.save(t3['test']), 'renders differently', 'test it again')
    check(T, '(that code was accepted: no saved variant moved)', out.startswith('accepted'), out)
    refused(T, '... nor played under its name', lambda: lab.alone(t3['test']), 'renders differently with the code accepted since it was made')
    check(T, 'a test made before that code, and rendering as before, still plays', len(lab.alone(t4['test'])) == 3)

    files = [lab.ab('1.1', '1.2') for _ in range(2)]
    check(T, 'the same A/B asked twice: the second gets new names, the first is not written over', set(files[0]).isdisjoint(files[1])
          and all(n.endswith(' 2.mp3') for n in files[1]) and all(n.startswith('Toy - Nova 1.1 then 1.2 (Long) (') for n in files[0]),
          sorted(files[1])[0])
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
    theirs = {}
    def emptied(path, y, ext, real=lab._write):
        del lab._write
        for n in set(on_disk(lab)) - set(logged(lab)) if os.name != 'nt' else ():   # auditions/ emptied of this call's
            os.remove(os.path.join(lab.folder, 'auditions', n))                       # claim while it writes (Windows removes
                                                                                      # no open file) ...
        theirs.update(other.ab('1.3', '1.1'))          # ... and another session takes the same names
        return real(path, y, ext)
    lab._write = emptied
    refused(T, 'an A/B whose claimed name was emptied and taken by another session meanwhile is refused', lambda: lab.ab('1.3', '1.1'),
            'stale: the record moved')
    disk = on_disk(lab)
    check(T, "... and the other session's files stay, as it logged them; no file is not what the log gives for its name",
          set(theirs) <= set(disk) and all(logged(lab).get(n) == h for n, h in disk.items()), '%d files' % len(disk))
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
          any(n.startswith('Toy - Nova 1.2 (Nova 1, Long) then 1.1 (') for n in disk), '%d files, %d from tests before their save' % (len(disk), len(test_files)))
    for n in disk:
        os.remove(os.path.join(lab.folder, 'auditions', n))
    again = lab.ab('1.2', '1.1')
    check(T, 'with the auditions folder emptied, the same A/B again takes no name the log holds', set(again).isdisjoint(log)
          and all(n.endswith(' 2.mp3') for n in again), sorted(again)[0])


def timing():
    """Measured, not gated: Unchanged on a record of 150 variants, and no bleed on one variant (made-up sound)."""
    lab = instance('timing')
    lab._auto = lambda R, v: []
    make(lab, BASE)
    t = time.time()
    for k in range(149):
        make(lab, {'decay': round(0.0301 + k * 0.0002, 5)}, on='1.1')
    made = time.time() - t
    R = record(lab)
    t = time.time()
    fail = lab._unchanged(R, lab.accepted(R))
    unchanged = time.time() - t
    _, snd, kd = lab._load(lab.accepted(R))
    fn = lab._fn(snd, lab.settings(R, '1.1'))
    t = time.time()
    for name, p, loop in lab._patterns(lab.brief(R), kd):
        pl = kd.plan(p, 164, loop)
        assert kd.no_bleed(fn(pl), pl, fn) is None
    return {'variants': len(R['VARIANTS']), 'made in s': round(made, 1), 'unchanged in s': round(unchanged, 2),
            'unchanged': fail or 'passed', 'no bleed, one variant, 4 patterns, in s': round(time.time() - t, 3)}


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
    tests = list(dict.fromkeys(r[0] for r in RESULTS))
    L_ = ['# Lab dry run (r5, with test and save): results', '',
          'Run %s to %s on %s, %s, python %s. sensarium %s, read only. Made-up sounds (`toy.py`) in a temporary folder, one instance per test.'
          % (started, datetime.datetime.now().astimezone().isoformat(timespec='seconds'), platform.system(), L.Lab('', KIND).machine,
             platform.python_version(), identity()), '',
          'Limits: %s; A/B match within %.1f dB (TOL). Codec delay %d samples.' % (
              ', '.join('%s %s' % kv for kv in {**L.LIMITS, **kick.LIMITS}.items()), L.TOL, L.codec_delay()), '',
          '| Test | Checks | Passed |', '| --- | --- | --- |']
    L_ += ['| %s | %d | %d |' % (t, sum(r[0] == t for r in RESULTS), sum(r[0] == t and r[2] for r in RESULTS)) for t in tests]
    for t in tests:
        L_ += ['', '## ' + t, '', '| | Check | What fired or was found |', '| --- | --- | --- |']
        L_ += ['| %s | %s | %s |' % ('pass' if ok else '**FAIL**', esc(w), esc(f)) for tt, w, ok, f in RESULTS if tt == t]
    L_ += ['', '## Timing (measured, not gated; a made-up sound, so it shows the Lab\'s cost, not a real sound\'s)', '']
    L_ += ['- %s: %s' % kv for kv in times.items()]
    L_ += ['', NOTES % (code_lines(L.__file__), code_lines(kick.__file__))]
    open(os.path.join(WORK, 'results.md'), 'w').write('\n'.join(L_) + '\n')


if __name__ == '__main__':
    started = datetime.datetime.now().astimezone().isoformat(timespec='seconds')
    for t in (t1, t2, t3, t4, t5, t6, t7, t8, t9):
        try:
            t()
        except Exception:
            check(t.__doc__, 'ran to the end', False, traceback.format_exc()[-800:])
    times = timing() if '--no-timing' not in sys.argv else {}
    report(times, started)
    print('%d of %d checks passed; results.md and every instance are in %s' % (sum(r[2] for r in RESULTS), len(RESULTS), WORK))
    sys.exit(0 if all(r[2] for r in RESULTS) else 1)
