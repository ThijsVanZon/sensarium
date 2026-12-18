"""Use when a production shapes a synthesised sound: one record per sound, `variants.py`, and the tests, checks, card,
auditions, search, saves and locks of its variants. A test has no number; only the producer's save gives one. It names no
kind: the kind module brings patterns, plan and measures. A sound's code is its `sound.py` and its `lib/`, which is
all the fingerprint holds: as it renders, it reads nothing else."""
import ast
import contextlib
import datetime
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import pprint
import re
import subprocess
import sys
import tempfile
import unicodedata
import numpy as np
import soundfile as sf
from scipy import signal
from sensarium.core.master import true_peak_db, write_mp3
from sensarium.core.measure import lufs

SR = 48000
NAMES = ('BRIEF', 'VARIANTS', 'TRUNK', 'RULES', 'LOG')
LIBS = ('numpy', 'scipy', 'numba', 'llvmlite', 'soundfile', 'lameenc', 'pyloudnorm')
TOL = 0.2                                              # dB: how close an A/B's two sides must be, on what is written
LIMITS = dict(dc=1e-3, side_low_db=-20.0)              # Clean, for every sound: no DC; below 200 Hz the side this far under the mid
_runtime = []                                          # what renders besides a sound's code: this file, python, LIBS


class Refused(Exception):
    pass


def sha(b):
    return hashlib.sha256(b).hexdigest()


def jhash(x):
    """sha256 of one JSON text, version 1: keys sorted, lists, None as null, no NaN or infinity."""
    return sha(json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False, ensure_ascii=False).encode())


def digest(y):
    return sha(np.ascontiguousarray(y, '<f8').tobytes())


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def vkey(v):
    return tuple(int(x) for x in v.split('.'))


def plain(text):
    """Text that goes into file names as it is: printable, 1 to 40 bytes, no space at its ends, and, read as a person reads
    it (NFKC), none of / \\ : * ? " < > | , ( )."""
    return isinstance(text, str) and text == text.strip() and 0 < len(text.encode()) <= 40 and text.isprintable() and not (
        set(unicodedata.normalize('NFKC', text)) & set('/\\:*?"<>|,()'))


def check_brief(B):
    """What of a brief goes into file names: its artist, title and pattern names as they are, its level and format by name."""
    bad = [k for k in ('artist', 'title') if k in B and not plain(B[k])] + ['pattern %r' % k for k in B.get('patterns', {}) if not plain(k)]
    if bad:
        raise Refused('the brief\'s %s: printable text of 1 to 40 bytes, with no / \\ : * ? " < > | , ( ) and no space at its '
                      'ends: it goes into file names' % ' and '.join(bad))
    if {'check', 'probe'} & set(B.get('patterns', {})):
        raise Refused("the brief's patterns: check and probe are the kind's check and the Lab's probe; give it another name")
    for k, ok in (('level', ('loudness', 'peak')), ('format', ('mp3', 'wav', 'both'))):
        if k in B and B[k] not in ok:
            raise Refused('the brief\'s %s: one of %s' % (k, ', '.join(ok)))


def check_settings(x, at='set'):
    """Every key a string, every value finite, a list or a group; never a tuple."""
    if isinstance(x, dict):
        for k, v in x.items():
            if type(k) is not str:
                raise Refused('%s: key %r is not a string' % (at, k))
            check_settings(v, at + '.' + k)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            check_settings(v, '%s[%d]' % (at, i))
    elif not (x is None or type(x) in (bool, int, str) or type(x) is float and np.isfinite(x)):
        raise Refused('%s: %r is not a setting (finite numbers, text, lists, groups or None; a level that is off is None)' % (at, x))


def merge(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def parse(text):
    """The five structures, each once, or None. A duplicate key, found in the syntax tree, is refused."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return None
    names = [n.targets[0].id if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) else None for n in tree.body]
    if sorted(map(str, names)) != sorted(NAMES):
        return None
    for n in ast.walk(tree):
        if isinstance(n, ast.Dict):
            keys = [ast.literal_eval(k) for k in n.keys]
            if len(set(keys)) < len(keys):
                raise Refused('a duplicate key %r in the record' % next(k for k in keys if keys.count(k) > 1))
    try:
        return {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body}
    except ValueError:
        return None


def dump(R):
    """The record's text, refused before anything is written unless it reads back as R: a numpy value or an infinity would not."""
    text = ('# variants.py: written by lab.py alone; values only\n' + ''.join(
        '%s = %s\n' % (k, pprint.pformat(R[k], width=120, sort_dicts=False)) for k in NAMES)).encode()
    if parse(text) != R:
        raise Refused('a value would not read back as it is written (only finite numbers, text, lists, groups and None are kept); '
                      'nothing is written')
    return text


def extends(big, small):
    return all(all(k in big[s] and big[s][k] == v for k, v in small[s].items()) if isinstance(small[s], dict)
               else big[s][:len(small[s])] == small[s] for s in NAMES)


def difference(R, C):
    for s in NAMES:
        a, b = R[s], C[s]
        keys = list(dict.fromkeys(list(a) + list(b))) if isinstance(a, dict) else range(max(len(a), len(b)))
        for k in keys:
            if (a.get(k) != b.get(k)) if isinstance(a, dict) else (k >= len(a) or k >= len(b) or a[k] != b[k]):
                return '%s %s' % (s, k if isinstance(a, dict) else 'entry %d' % (k + 1))


def clean(y):
    """Clean: no overs, no DC, mono below 200 Hz."""
    if np.abs(y).max() > 1.0:
        return 'Clean: an over, %.3f at sample %d' % (np.abs(y).max(), int(np.abs(y).max(1).argmax()))
    if np.abs(y.mean(0)).max() > LIMITS['dc']:
        return 'Clean: DC %.2g' % np.abs(y.mean(0)).max()
    low = signal.sosfiltfilt(signal.butter(4, 200.0, 'lp', fs=SR, output='sos'), y, axis=0)
    side = 20 * np.log10(max(np.sqrt(np.mean((low[:, 0] - low[:, 1]) ** 2)) / 2, 1e-12) / max(np.sqrt(np.mean(low.mean(1) ** 2)), 1e-12))
    if side > LIMITS['side_low_db']:
        return 'Clean: side %.1f dB re mid below 200 Hz' % side


def codec_delay(_cache=[]):
    """The encoder and decoder delay of the mp3 path, in samples: an impulse through write_mp3 and back."""
    if not _cache:
        with tempfile.TemporaryDirectory() as d:
            x = np.zeros((SR, 2))
            x[SR // 4] = 0.5
            write_mp3(os.path.join(d, 'i.mp3'), x)
            y, _ = sf.read(os.path.join(d, 'i.mp3'))
        _cache.append(int(np.abs(y).sum(1).argmax()) - SR // 4)
    return _cache[0]


def _within(module, d):
    return any(p and os.path.abspath(p).startswith(os.path.join(d, ''))
               for p in [getattr(module, '__file__', None), *(getattr(module, '__path__', None) or ())])


@contextlib.contextmanager
def use(lib):
    """While a sound loads or renders: its lib/ (or None) first on sys.path and no cached bytecode read, so what runs is the
    source the fingerprint holds. A module named as one in lib/ but imported from elsewhere (a track's own) is refused, as
    either would stand in for the other. After, lib/'s modules leave sys.modules and sys.path, for no other code to find."""
    names = {n[:-3] if n.endswith('.py') else n for n in os.listdir(lib)} if lib else set()
    clash = sorted(n for n in names if n in sys.modules and not _within(sys.modules[n], lib))
    if clash:
        raise Refused('%s: imported in this process from outside the sound\'s lib/, which has its own; one would play the '
                      'other\'s code: import a production\'s copy under another name' % ', '.join(clash))
    prefix, sys.pycache_prefix = sys.pycache_prefix, os.devnull
    sys.path[:0] = [lib] if lib else []
    try:
        yield
    finally:
        sys.pycache_prefix = prefix
        if lib:
            sys.path.remove(lib)
            for m in [m for m, x in sys.modules.items() if _within(x, lib)]:
                del sys.modules[m]


def foreign(code):
    """What a code imports from outside its lib/, the standard library and LIBS, which no fingerprint holds: import
    statements, and __import__ or import_module calls (by a name written out; one computed as it runs is refused). Only a
    .py file or a folder in lib/ names a module there. A file in lib/ that Python imports but that is not .py (bytecode, an
    extension, a suffix in another case, on any OS) is refused, as what it imports cannot be read."""
    ok = set(sys.stdlib_module_names) | set(LIBS) | {p[4:].split('/')[0].removesuffix('.py') for p in code
                                                     if p.startswith('lib/') and (p.endswith('.py') or '/' in p[4:])}
    found = set()
    for p, b in code.items():
        if p.startswith('lib/') and p.lower().endswith(('.py', '.pyc', '.pyw', '.pyd', '.so')) and not p.endswith('.py'):
            raise Refused('%s: Python imports it, but what it imports cannot be read: keep its source as .py; nothing is written' % p)
        try:
            tree = ast.parse(b) if p.endswith('.py') else None
        except SyntaxError as x:
            raise Refused('%s does not parse (line %s); nothing is written' % (p, x.lineno))
        for n in ast.walk(tree) if tree else ():
            if isinstance(n, ast.Import):
                found |= {a.name.split('.')[0] for a in n.names}
            elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
                found.add(n.module.split('.')[0])
            elif isinstance(n, ast.Call) and (getattr(n.func, 'id', None) or getattr(n.func, 'attr', None)) in ('__import__', 'import_module'):
                a = n.args[0] if n.args else None
                found.add(a.value.split('.')[0] if isinstance(a, ast.Constant) and isinstance(a.value, str) else 'a name computed as it runs')
    return sorted(found - ok)


def levels(d, spans, delay, level):
    """Each side's loudness (or true peak) on its own bars of what is written, shifted by the codec's delay."""
    m = lufs if level == 'loudness' else true_peak_db
    return {s: float(m(np.concatenate([d[a + delay:b + delay] for a, b in spans[s]]))) for s in spans}


class Lab:
    pin = None                                         # in a stem's process, the code it checks (see the end of this file)
    renders = 0                                        # renders through a Lab in this process: a stem's must make one

    def __init__(self, folder, kind, machine=None, master=None):
        self.folder, self.kind_path = folder, os.path.abspath(kind)
        self.rec, self.copy = os.path.join(folder, 'variants.py'), os.path.join(folder, 'accepted', 'variants.py')
        if machine is None:
            import llvmlite.binding as ll
            machine = '%s %s' % (platform.system(), ll.get_host_cpu_name())
        self.machine, self.master, self._mods, self._probed = machine, master or (lambda y: y), {}, False

    # ------------------------------------------------------------------ files, record and its write order
    def _put(self, path, data):                       # the one place that writes; a test cuts it off
        with open(path, 'wb') as f:
            f.write(data)

    def _get(self, path):
        try:
            with open(path, 'rb') as f:
                return f.read()
        except FileNotFoundError:
            return b''

    def _read(self, repair=True):
        """The record, recovered from a cut-off write, which only a writer repairs (a track's render only reads: a second
        writer would race the first); an edit made outside lab.py is refused by name."""
        r, c = self._get(self.rec), self._get(self.copy)
        R, C = parse(r), parse(c)
        if R is None and C is None:
            raise Refused('neither the record nor its copy holds the five structures')
        if C is None:                                  # cut off before the record was touched
            repair and self._put(self.copy, r)
        elif R is None or R != C and extends(C, R):    # cut off after the copy: complete the record from it
            repair and self._put(self.rec, c)
            R, r = C, c
        elif R != C:
            raise Refused('%s differs from the accepted copy: an edit made outside lab.py; restore() puts the copy back and keeps '
                          'this record beside it' % difference(R, C))
        return R, sha(r)

    def _begin(self, base=None):
        R, rev = self._read()
        if base is not None and base != rev:
            raise Refused('stale: built from revision %s, the record is at %s; ask again from the record as it is' % (base[:7], rev[:7]))
        return R, rev

    def _commit(self, R, base):
        if sha(self._get(self.rec)) != base or sha(self._get(self.copy)) != base:
            raise Refused('stale: the record moved since revision %s; ask again from the record as it is' % base[:7])
        text = dump(R)
        self._put(self.copy, text)
        self._put(self.rec, text)
        if self._get(self.copy) != text or self._get(self.rec) != text:
            raise Refused('the write did not read back')
        self.note(R)
        return sha(text)

    def revision(self):
        return self._read()[1]

    def restore(self):
        r = self._get(self.rec)
        self._put('%s.%s' % (self.rec, sha(r)[:7]), r)
        self._put(self.rec, self._get(self.copy))

    # ------------------------------------------------------------------ code, fingerprint and acceptance
    def _dir(self, which):
        return self.folder if which == 'working' else os.path.join(self.folder, 'accepted', which[:12])

    def _code(self, which):
        d = self._dir(which)
        files = {'sound.py': self._get(os.path.join(d, 'sound.py')),
                 'kind.py': self._get(self.kind_path if which == 'working' else os.path.join(d, 'kind.py'))}
        lib = os.path.join(d, 'lib')
        for root, dirs, names in os.walk(lib):
            dirs[:] = sorted(x for x in dirs if x != '__pycache__')
            for name in sorted(names):
                files['lib/' + os.path.relpath(os.path.join(root, name), lib).replace(os.sep, '/')] = self._get(os.path.join(root, name))
        return files

    def fingerprint(self, code):
        """Of a code and what renders besides it: this lab.py, python and LIBS."""
        if not _runtime:
            _runtime.append('%s; python %s; %s' % (sha(open(__file__, 'rb').read()), platform.python_version(),
                                                   ', '.join('%s %s' % (m, importlib.metadata.version(m)) for m in LIBS)))
        h = hashlib.sha256(_runtime[0].encode())
        for p in sorted(code):
            h.update(b'\0' + p.encode() + b'\0' + code[p])
        return h.hexdigest()

    def _load(self, which):
        """(fingerprint, sound module, kind module) of an accepted code, only under the lab.py, python and libraries it was
        accepted with, so nothing, a track included, plays it otherwise."""
        f = self.fingerprint(self._code(which))
        if f != which:
            raise Refused('the accepted code %s is not what runs: lab.py, python or a library differs from when it was accepted; '
                          'put them back (its lab.py is kept beside it, from this lab.py on; python and the libraries as '
                          'sensarium pins them), or accept() the change on a kind that has opened this code' % which[:7])
        d = self._dir(which)
        lib = os.path.abspath(os.path.join(d, 'lib')) if os.path.isdir(os.path.join(d, 'lib')) else None
        if (f, d) not in self._mods:
            mods = []
            for name in ('sound', 'kind'):
                spec = importlib.util.spec_from_file_location('lab_%s_%s' % (f[:12], name), os.path.join(d, name + '.py'))
                mods.append(importlib.util.module_from_spec(spec))
                mods[-1].lab_lib = lib
                with use(lib):
                    spec.loader.exec_module(mods[-1])
            self._mods[f, d] = (f, *mods)
        return self._mods[f, d]

    @staticmethod
    def accepted(R):
        return [e[2]['fp'] for e in R['LOG'] if e[1] == 'accepted'][-1]

    def _passed(self, R):
        """Whether the code this kind passed last is the accepted code: a code accepted again after another is checked again."""
        return next((e[2]['fp'] for e in reversed(R['LOG']) if e[1] == 'accepted' and e[2]['machine'] == self.machine), None) == self.accepted(R)

    def _ready(self, R):
        if self.fingerprint(self._code('working')) != self.accepted(R):
            raise Refused('the code is not the accepted code: accept() it or put it back before anything new is made')
        if not self._passed(R):
            raise Refused('%s has not passed the accepted code: open() first' % self.machine)
        self._probe(R)
        kind = self._load(self.accepted(R))[2]
        pats = self._patterns(self.brief(R), kind)[1:]
        if not pats:
            raise Refused('no pattern after check, which the card, the search and every audition play: give the brief patterns')
        bad = [n for n, p, _ in pats if any(len(b.split()) != 16 for b in kind.bars(p))]
        if bad:
            raise Refused('%s: not whole bars of 16 slots, by which an A/B gives each hit its side' % ', '.join(bad))

    def _probe(self, R):
        """Once per instance, on a kind that has passed the accepted code: the newest saved variant renders its probe again,
        which sees a change outside the fingerprint (a system library, the CPU)."""
        v = next((v for v in reversed(R['VARIANTS']) if 'probe' in (self._digests(R, v) or {})), None)
        if not self._probed and v and self._render_digests(R, v, self.accepted(R), ['probe']) != {'probe': self._digests(R, v)['probe']}:
            raise Refused('work stops on %s until you decide: %s renders differently on its probe with the accepted code, '
                          'which this kind passed: something outside the fingerprint changed' % (self.machine, v))
        self._probed = True

    def _write_code(self, code):
        f = self.fingerprint(code)
        for p, b in {**code, 'lab.py': self._get(os.path.abspath(__file__))}.items():
            os.makedirs(os.path.dirname(os.path.join(self._dir(f), p)), exist_ok=True)
            self._put(os.path.join(self._dir(f), p), b)
        return f

    @classmethod
    def new(cls, folder, kind, sound, brief, **kw):
        """A new instance, started clean from its brief; its code is accepted as it is."""
        check_brief(brief)
        miss = [k for k in ('artist', 'title', 'tempo', 'level', 'format') if k not in brief]
        if miss:
            raise Refused('the brief has no %s, which the Lab reads; nothing is made' % ', '.join(miss))
        dump({'BRIEF': [brief], 'VARIANTS': {}, 'TRUNK': [], 'RULES': [], 'LOG': []})      # refused before anything is made
        bad = foreign({'sound.py': open(sound, 'rb').read(), 'kind.py': open(kind, 'rb').read()})
        if bad:
            raise Refused('the code imports %s from outside its lib/, the standard library and LIBS, which no fingerprint holds'
                          % ', '.join(bad))
        if os.path.exists(os.path.join(folder, 'variants.py')):
            raise Refused('%s holds a record already: a new sound is a new folder; nothing is made' % folder)
        os.makedirs(os.path.join(folder, 'accepted'))
        with open(sound, 'rb') as a, open(os.path.join(folder, 'sound.py'), 'wb') as b:
            b.write(a.read())
        lab = cls(folder, kind, **kw)
        R = {'BRIEF': [{'at': now(), **brief}], 'VARIANTS': {}, 'TRUNK': [], 'RULES': [],
             'LOG': [(now(), 'accepted', {'fp': lab._write_code(lab._code('working')), 'machine': lab.machine, 'tracks': {}})]}
        lab._put(lab.copy, dump(R))
        lab._put(lab.rec, dump(R))
        lab.note(R)
        return lab

    def open(self):
        """Recover the record. On a machine kind that has not passed the accepted code, Unchanged runs first against that
        kind's digests; then each track held renders its stem in its own process, which must equal its digest on this kind, or
        else the stem the code this kind last passed renders (as accept() does; a track not found stops work here), and is
        logged. On a kind that has passed it, the newest saved variant renders its probe again, which sees a change outside
        the fingerprint (a system library, the CPU). Then every saved variant with no digest on this kind records its own.
        Returns what it did."""
        R, rev = self._read()
        acc, done, new = self.accepted(R), [], []
        if not self._passed(R):
            (held, mine), stems = self._tracks(R), {}
            fail = self._unchanged(R, acc)
            gone = [p for p in held if not os.path.isfile(self._track(p))]
            if not fail and gone:
                fail = '%s: not found; put it back, or drop it on a kind that has passed the accepted code' % ', '.join(gone)
            if not fail:                                   # against this kind's digests, or the stems of the code it last passed
                last = next((e[2]['fp'] for e in reversed(R['LOG']) if e[1] == 'accepted' and e[2]['machine'] == self.machine), None)
                stems, fail = self._stems(R, {p: self._track(p) for p in held}, acc, last)
            if fail:
                raise Refused('work stops on %s until you decide: %s' % (self.machine, fail))
            new.append((now(), 'accepted', {'fp': acc, 'machine': self.machine, 'tracks': stems}))
            done.append('Unchanged passed on %s%s' % (self.machine, self._moved(mine, stems)))
        else:
            self._probe(R)
        for v in R['VARIANTS']:
            made = R['VARIANTS'][v]['made']
            if 'digests' in made and self._digests(R, v) is None:
                d = self._render_digests(R, v, acc, made['digests'])
                new.append((now(), 'digests', v, self.machine, d, d == made['digests']))
                done.append('%s recorded its digests on %s, %s those of %s' % (v, self.machine, 'equal to' if d == made['digests']
                                                                              else 'unlike', made['machine']))
        if new:
            R['LOG'] += new
            self._commit(R, rev)
        return done

    def _digests(self, R, v):
        made = R['VARIANTS'][v]['made']
        if made.get('machine') == self.machine:
            return made.get('digests')
        return next((e[4] for e in reversed(R['LOG']) if e[1] == 'digests' and e[2] == v and e[3] == self.machine), None)

    def _render_digests(self, R, v, which, patterns):
        return self._digest_set(R, self.settings(R, v), R['VARIANTS'][v]['made']['brief'], which, patterns)

    def _digest_set(self, R, S, k, which, patterns):
        """The digests of settings S, on brief entry k's plans, for the patterns named."""
        f, sound, kind = self._load(which)
        B = self.brief(R, k)
        fn = self._fn(sound, S)
        plans = {name: kind.plan(pat, B['tempo'], loop) for name, pat, loop in self._patterns(B, kind)}
        plans['probe'] = dict(plans['check'], n=plans['check']['n'] + SR)
        return {name: digest(fn(p)) for name, p in plans.items() if name in patterns}

    def _unchanged(self, R, which):
        """The first saved variant that renders differently with code `which` on any pattern it has a digest of, or None: so
        no code, a new release's included, is accepted that changes a save or a lock (a copy: its source holds it)."""
        for v in R['VARIANTS']:
            d = self._digests(R, v)
            got = self._render_digests(R, v, which, d) if d else {}
            bad = [p for p in (d or ()) if got.get(p) != d[p]]
            if bad:
                return 'Unchanged: %s differs on %s' % (v, ', '.join(bad))

    def accept(self, tracks=(), drop=(), base=None):
        """Accept the working code. It is written into accepted/ first, unreferenced, and what is checked is what is written:
        Unchanged against this kind's digests, then the stem of every track held and named, each rendered in its own
        process: equal to its digest on this kind, or, where it has none or differs, to the stem the accepted code renders
        under the lab.py, python and libraries it was accepted with (its lab.py is kept beside it). Only then its log entry,
        with every track held and its stem's digest on this kind; it says which stems moved. With the code in force it
        records the stems. A track held stays held until dropped."""
        R, base = self._begin(base)
        acc, code = self.accepted(R), self._code('working')
        bad = foreign(code)
        if bad:
            raise Refused('the code imports %s from outside its lib/, the standard library and LIBS, which no fingerprint holds; '
                          'the accepted code stays' % ', '.join(bad))
        f = self.fingerprint(code)
        if f == acc and not tracks and not drop:
            return 'the code is the accepted code'
        if not self._passed(R) or any(self._digests(R, v) is None for v, r in R['VARIANTS'].items() if 'digests' in r['made']):
            raise Refused('open() first: on %s every saved variant holds its digests before code is accepted or a stem recorded'
                          % self.machine)
        f == acc and self._probe(R)                    # a new code's Unchanged renders every save's probe itself
        held, mine = self._tracks(R)
        named, drops = {self._key(t): t for t in tracks}, [self._key(t) for t in drop]
        if set(drops) - set(held) or set(drops) & set(named):
            raise Refused('%s: only a track held, and not named, is dropped; the accepted code stays' % ', '.join(drops))
        paths = {**{p: self._track(p) for p in held if p not in drops}, **named}
        gone = [p for p, t in paths.items() if not os.path.isfile(t)]
        if gone:
            raise Refused('%s: not found; put it back, or drop it; the accepted code stays' % ', '.join(gone))
        if f != acc:
            self._write_code(code)
            fail = self._unchanged(R, f)
            if fail:
                raise Refused(fail + '; the accepted code stays')
        stems, fail = self._stems(R, paths, f, None if f == acc else acc)
        if fail:
            raise Refused(fail + '; the accepted code stays')
        R['LOG'].append((now(), 'accepted', {'fp': f, 'machine': self.machine, 'tracks': stems, **({'dropped': drops} if drops else {})}))
        self._commit(R, base)
        return ('recorded the stems of %s' % ', '.join(stems) if f == acc else 'accepted %s' % f[:7]) + self._moved(mine, stems)

    @staticmethod
    def _moved(mine, stems):
        moved = [p for p in stems if mine.get(p) not in (None, stems[p])]
        return '; changed since their digest: ' + ', '.join(moved) if moved else ''

    def _stems(self, R, paths, new, old):
        """Each track's stem digest with code `new`, rendered in its own process, and the first that is neither its digest on
        this kind nor, where code `old` is named, the stem `old` renders under the lab.py, python and libraries it was
        accepted with (its lab.py kept beside it)."""
        mine, stems = self._tracks(R)[1], {}
        for p, t in paths.items():
            stems[p] = digest(self._stem(t, new))
            if old is not None and mine.get(p) != stems[p] and digest(
                    self._stem(t, old, os.path.join(self._dir(old), 'lab.py'))) != stems[p]:
                return stems, 'the stem of %s differs from that of code %s' % (p, old[:7])
        return stems, None

    def _tracks(self, R):
        """The tracks held, by path from this folder, from the last acceptance, and their stem digests from the last one on
        this kind: a track dropped since has none."""
        held, mine = {}, {}
        for e in R['LOG']:
            if e[1] == 'accepted' and isinstance(e[2].get('tracks'), dict):
                held = e[2]['tracks']
                if e[2]['machine'] == self.machine:
                    mine = {p: x for p, x in held.items() if x}
        return held, mine

    def _key(self, track):
        return os.path.relpath(os.path.abspath(track), os.path.abspath(self.folder)).replace(os.sep, '/')

    def _track(self, key):
        return os.path.normpath(os.path.join(self.folder, *key.split('/')))

    def _stem(self, track, which, lab=None):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, 'stem.npy')
            if subprocess.run([sys.executable, '-B', lab or os.path.abspath(__file__), 'stem', track, self.folder, self.kind_path,
                               self.machine, which, out]).returncode:
                raise Refused('%s: its stem cannot be rendered with code %s (its error is above); nothing is written' % (track, which[:7]))
            return np.load(out)

    # ------------------------------------------------------------------ settings, brief, renders and checks
    @staticmethod
    def brief(R, k=None):
        B = {}
        for e in R['BRIEF'][:k]:
            B.update(e)
        return B

    @staticmethod
    def settings(R, v):
        sets = []
        while v:
            sets.append(R['VARIANTS'][v]['set'])
            v = R['VARIANTS'][v].get('on')
        S = {}
        for s in reversed(sets):
            S = merge(S, s)
        return S

    @staticmethod
    def _fn(sound, S):
        def render(plan, mute=()):
            with use(sound.lab_lib):
                Lab.renders += 1
                return sound.render(S, plan, mute)
        return render

    def renderer(self, v):
        """What a track plays: variant v's render function, from the accepted code (in a stem's process, the code it checks)."""
        R = self._read(repair=False)[0]
        if v not in R['VARIANTS']:
            raise Refused('%s: only a saved variant is put in a track' % v)
        return self._fn(self._load(self._which(R))[1], self.settings(R, v))

    def kind(self):
        R = self._read(repair=False)[0]
        return self._load(self._which(R))[2]

    def _which(self, R):
        """In a stem's process, the code it checks; otherwise the accepted code, only on a machine kind that has passed it (its
        Unchanged and its tracks' stems run there)."""
        which = self.pin or 'accepted'
        if which != 'accepted':
            return which
        if not self._passed(R):
            raise Refused('%s has not passed the accepted code: open() first' % self.machine)
        self._probe(R)
        return self.accepted(R)

    def _names(self, R):
        return [n for n, _, _ in self._patterns(self.brief(R), self._load(self.accepted(R))[2])] + ['probe']

    @staticmethod
    def _patterns(B, kind):
        """check, once through; then the kind's own patterns and the brief's, each looped. The first after check is the card's."""
        return [('check', kind.PATTERNS['check'], False)] + [(k, p, True) for k, p in kind.PATTERNS.items() if k != 'check'] + [
            (k, p, True) for k, p in B.get('patterns', {}).items()]

    def _check(self, fn, kind, B):
        """Valid, then Clean, on every digest pattern: (None, (digests, renders)) or (the first failure, None)."""
        digests, renders = {}, {}
        for name, pat, loop in self._patterns(B, kind):
            p = kind.plan(pat, B['tempo'], loop)
            try:
                y1 = fn(dict(p, n=p['n'] + SR)) if name == 'check' else fn(p)
                y2 = fn(p)
                fail = self._valid(y1, y2, p['n']) or clean(y2)
            except Exception as e:
                fail = 'render raised %s: %s' % (type(e).__name__, e)
            if fail:
                return '%s, on %s' % (fail, name), None
            digests[name], renders[name] = digest(y2), (p, y2)
            if name == 'check':
                digests['probe'] = digest(y1)            # check a second longer, with its tails: what Unchanged renders
        return None, (digests, renders)

    @staticmethod
    def _valid(y1, y2, n):
        for y, m in ((y2, n), (y1, len(y1))):
            if not (isinstance(y, np.ndarray) and y.dtype == np.float64 and y.ndim == 2 and y.shape[1] == 2 and m >= n):
                return 'Valid: not a stereo line of 64-bit floats'
            if not np.isfinite(y).all():
                return 'Valid: samples not finite'
        if len(y2) != n:
            return 'Valid: %d samples, not %d' % (len(y2), n)
        if not np.isfinite(lufs(y2)):
            return 'Valid: loudness not finite'
        if not np.array_equal(y1[:n], y2):
            return 'Valid: two renders differ' + (", the first a second longer: the line's length changes the sound" if len(y1) > n else '')

    # ------------------------------------------------------------------ tests, saves, locks, words
    def _repeat(self, R, S):
        k = jhash(S)
        return next((v for v in R['VARIANTS'] if jhash(self.settings(R, v)) == k), None)

    @staticmethod
    def _next(R):
        b = len(R['TRUNK']) + 1
        return '%d.%d' % (b, 1 + max([vkey(v)[1] for v in R['VARIANTS'] if vkey(v)[0] == b], default=0))

    def _prepare(self, R, on, set_, takes):
        """A recipe on parent `on`, a saved variant or None for a root: its row's settings (the rules' defaults under
        set_), its settings and its hash."""
        V = R['VARIANTS']
        if on is not None and on not in V:
            raise Refused('%s cannot be built on: only a saved variant can be a parent' % on)
        for t in takes or {}:
            if t not in V or t == on:
                raise Refused('takes %s: a source must be a saved variant and cannot be the parent' % t)
        defaults = {}
        for i, r in enumerate(R['RULES']):             # oldest first, so a newer rule's default wins; a replaced rule is out
            if r[4] and not any(x[3] == i for x in R['RULES'][i + 1:]):
                defaults = merge(defaults, r[4])
        row_set = merge(defaults, set_)
        check_settings(row_set)
        S = merge(self.settings(R, on), row_set)
        again = self._repeat(R, S)
        if again:
            raise Refused('these settings are %s\'s: %s again' % (again, again))
        seed = self.brief(R).get('seed')
        h = jhash({'settings': S, 'parent': V[on]['made']['hash'] if on else None,
                   'takes': [V[t]['made']['hash'] for t in sorted(takes or {}, key=vkey)],
                   'seed': jhash(seed) if seed and not on else None})
        return on, row_set, S, h

    @staticmethod
    def _test(R, t):
        """The test whose hash starts with t, 7 characters or more, in either case: its newest log entry, and the code
        accepted when it was made."""
        found, fp = {}, None
        for e in R['LOG']:
            if e[1] == 'accepted':
                fp = e[2]['fp']
            elif e[1] == 'test' and len(t) >= 7 and e[2]['hash'].startswith(t.lower()):
                found[e[2]['hash']] = e[2], fp
        if len(found) != 1:
            raise Refused('test %s: %s' % (t, '%d tests start so: give more characters' % len(found) if found else
                                           'no such test (a test is named by 7 or more characters of its hash)'))
        return next(iter(found.values()))

    def _side(self, R, x):
        """A saved variant by its id, or a test by its hash, to be played: (its key in the log, its settings, its brief entry, the
        patterns its digests hold, a copy's from its source)."""
        V, v = R['VARIANTS'], x
        while v in V and V[v]['made'].get('copy'):
            v = V[v]['on']
        if x in V:
            return x, self.settings(R, x), V[x]['made']['brief'], set(V[v]['made']['digests'])
        e, fp = self._test(R, x)
        if 'failed' in e:
            raise Refused('a failed test is never played: test %s failed, %s' % (e['hash'][:7], e['failed']))
        S = merge(self.settings(R, e['on']), e['set'])
        if (fp != self.accepted(R) or e['machine'] != self.machine) and self._digest_set(
                R, S, e['brief'], self.accepted(R), e['digests']) != e['digests']:
            raise Refused('test %s renders differently %s: test it again' % (e['hash'][:7], 'with the code accepted since it was made'
                          if fp != self.accepted(R) else 'here than on %s, where it was made' % e['machine']))
        return e['hash'], S, e['brief'], set(e['digests'])

    def test(self, set_=None, on=None, takes=None, words='', base=None):
        """Build and check a test: no number and no row, one log entry; then its card and its automatic A/Bs. Only save()
        numbers it."""
        R, base = self._begin(base)
        self._ready(R)
        if on is None:                                 # the newest Iteration, else the newest variant, else the brief
            on = R['TRUNK'][-1][1] if R['TRUNK'] else (list(R['VARIANTS'])[-1] if R['VARIANTS'] else None)
        on, row_set, S, h = self._prepare(R, on, set_ or {}, takes)
        _, sound, kind = self._load(self.accepted(R))
        fail, res = self._check(self._fn(sound, S), kind, self.brief(R))
        e = self._log_test(R, h, on, set_ or {}, row_set, takes, words, fail, res and res[0])
        self._commit(R, base)
        return {'test': h[:7], 'failed': fail} if fail else self._after(e, res)

    def _log_test(self, R, h, on, ask, row_set, takes, words, fail, digests):
        e = {'hash': h, 'on': on, 'ask': ask, 'set': row_set, **({'takes': dict(takes)} if takes else {}), 'asked': (now(), words),
             'brief': len(R['BRIEF']), 'machine': self.machine, **({'failed': fail} if fail else {'digests': digests})}
        R['LOG'].append((now(), 'test', e))
        return e

    def _after(self, e, res):
        """A passing test's card and its automatic A/Bs."""
        R = self._read()[0]
        out = {'test': e['hash'][:7], 'card': self.card(R, e['on'], res[1]), 'auditions': []}
        try:
            out['auditions'] = self._auto(R, e)
        except Refused as x:
            out['auditions refused'] = str(x)
        return out

    def save(self, t, title=None, base=None):
        """Save test t, on the producer's word only: the next free number on the open branch, the test's row and hash, an
        optional title (a label, never an id). Its render must still equal the test's digests: what is saved is what was heard,
        on any machine kind that renders it so."""
        R, base = self._begin(base)
        self._ready(R)
        e = self._test(R, t)[0]
        if 'failed' in e:
            raise Refused('test %s failed and is never saved: %s' % (e['hash'][:7], e['failed']))
        seen = unicodedata.normalize('NFKC', title) if isinstance(title, str) else ''      # as a person reads it
        if title is not None and not (plain(title) and not any(c.isnumeric() for c in title + seen) and not re.search(
                '[0-9a-f]{7}', seen, re.I) and seen.casefold() not in {n.casefold() for n in self._names(R)}):
            raise Refused('a title is printable text of 1 to 40 bytes, with no / \\ : * ? " < > | , ( ), no numeral, no 7 letters a test '
                          'hash could hold, not a pattern\'s name and no space at its ends: it goes into file names, where numbers are ids\' and Iterations\'')
        S, h = self._prepare(R, e['on'], e['ask'], e.get('takes'))[2:]
        if h != e['hash']:
            raise Refused('test %s is not its own recipe any more (a rule or the seed came since): test it again' % e['hash'][:7])
        if self._digest_set(R, S, e['brief'], self.accepted(R), e['digests']) != e['digests']:
            raise Refused('test %s renders differently %s: test it again' % (e['hash'][:7], 'with the accepted code than when it was heard'
                          if e['machine'] == self.machine else 'here than on %s, where it was made and heard,' % e['machine']))
        v = self._next(R)
        R['VARIANTS'][v] = {**({'on': e['on']} if e['on'] else {}), 'set': e['set'], **({'takes': e['takes']} if 'takes' in e else {}),
                            'asked': e['asked'], **({'title': title} if title else {}),
                            'made': {'at': now(), 'brief': e['brief'], 'hash': h, 'machine': self.machine, 'digests': e['digests']}}
        self._commit(R, base)
        return v

    def lock(self, v, words='', base=None):
        """Lock a saved variant as the next Iteration; from a closed branch, through a copy, in one write."""
        R, base = self._begin(base)
        V, n = R['VARIANTS'], len(R['TRUNK']) + 1
        if v not in V:
            raise Refused('%s cannot be locked: only a saved variant can be locked' % v)
        if vkey(v)[0] != n:
            src, v = v, self._next(R)
            h = jhash({'settings': self.settings(R, src), 'parent': V[src]['made']['hash'], 'takes': [], 'seed': None})
            V[v] = {'on': src, 'set': {}, 'asked': (now(), words),
                    'made': {'at': now(), 'brief': V[src]['made']['brief'], 'hash': h, 'copy': True}}
        R['TRUNK'].append((n, v, now(), words))
        self._commit(R, base)
        return v

    def verdict(self, x, words, base=None):
        """Your words on a saved variant, or on a test, kept under its hash."""
        R, base = self._begin(base)
        R['LOG'].append((now(), 'heard', x if x in R['VARIANTS'] else self._test(R, x)[0]['hash'], words))
        return self._commit(R, base)

    def rule(self, text, words, defaults=None, replaces=None, base=None):
        """A rule of record, its defaults written into every new row but a copy; `replaces`: the index of a rule it ends."""
        R, base = self._begin(base)
        if replaces is not None and replaces not in range(len(R['RULES'])):
            raise Refused('rule %r: no such rule to replace' % (replaces,))
        check_settings(defaults or {})
        R['RULES'].append((now(), text, words, replaces, defaults))
        return self._commit(R, base)

    def brief_entry(self, base=None, **changes):
        R, base = self._begin(base)
        check_brief(changes)
        if 'seed' in changes and R['VARIANTS']:
            raise Refused('the seed is fixed once 1.1 is made: a new origin is a new instance')
        R['BRIEF'].append({'at': now(), **changes})
        return self._commit(R, base)

    # ------------------------------------------------------------------ the card, auditions, search
    def card(self, R, on, renders):
        """On the first pattern after check: loudness at the same peak and the brief's card rows, against the parent `on` and the newest Iteration."""
        _, sound, kind = self._load(self.accepted(R))
        p, y = renders[self._patterns(self.brief(R), kind)[1][0]]
        nums = lambda y: {'loudness': round(float(lufs(y / np.abs(y).max())), 2),
                          **{c: round(float(kind.MEASURES[c](y, p)), 2) for c in self.brief(R).get('card', ()) if c in kind.MEASURES}}
        out = {'this': nums(y)}
        for k, o in (('parent', on), ('newest Iteration', R['TRUNK'][-1][1] if R['TRUNK'] else None)):
            out[k] = nums(self._fn(sound, self.settings(R, o))(p)) if o else 'n/a'
        return out

    def _auto(self, R, e):
        """A new test's A/Bs: alone while nothing is saved; else its parent, or the newest Iteration and then its parent."""
        on, T, t = e['on'], R['TRUNK'], e['hash']
        if not R['VARIANTS']:
            return [self.alone(t)]
        if not T:
            return [self.ab(on, t)]
        newest = T[-1][1]
        if on == newest:
            return [self.ab(newest, t)]
        if jhash(self.settings(R, newest)) == jhash(self.settings(R, on)):
            return [self.ab(newest, t, also=[on])]
        return [self.ab(newest, t), self.ab(on, t)]

    def _name(self, R, *xs, tail=''):
        """A file's name: each side's id, with its Iteration name and title in brackets, or `test <hash> on <parent>`."""
        B = self.brief(R)

        def name(x):
            if x not in R['VARIANTS']:
                e = self._test(R, x)[0]
                return 'test %s on %s' % (e['hash'][:7], e['on'] or 'the brief')
            tags = ', '.join(t for t in ['%s %d' % (B['title'], t[0]) for t in R['TRUNK'] if t[1] == x] + [R['VARIANTS'][x].get('title')] if t)
            return x + (' (%s)' % tags if tags else '')
        return '%s - %s %s (%s)' % (B['artist'], B['title'], ' then '.join(map(name, xs)), tail)

    def _formats(self, B):
        return ['mp3', 'wav'] if B['format'] == 'both' else [B['format']]

    def alone(self, x, base=None):
        """A saved variant or a test played alone, one file per pattern."""
        R, base = self._begin(base)
        self._ready(R)
        key, S, k, held = self._side(R, x)
        _, sound, kind = self._load(self.accepted(R))
        B, files, fn = self.brief(R), {}, self._fn(sound, S)
        self._now(R, fn, kind, x, k, held)
        try:
            for name, pat, loop in self._patterns(B, kind)[1:]:
                y = self.master(fn(kind.plan(pat, B['tempo'], loop)))
                for ext in self._formats(B):
                    self._audition(R, self._name(R, key, tail=name), ext, files, lambda path: self._peak(path, y, ext))
            R['LOG'].append((now(), 'played', {'id': key, 'brief': len(R['BRIEF']), 'files': files}))
            self._commit(R, base)
        except BaseException:
            self._unreported(files)
            raise
        return files

    def _now(self, R, fn, kind, x, k, held):
        """T9: a side made under other patterns or another tempo, or that a pattern its digests do not hold now plays (a kind's
        new one), plays only if it passes on the brief as it is now."""
        B, own = self.brief(R), self.brief(R, k)
        fail = ((own['tempo'], own.get('patterns')) != (B['tempo'], B.get('patterns')) or {n for n, _, _ in self._patterns(B, kind)} - held
                ) and self._check(fn, kind, B)[0]
        if fail:
            raise Refused('%s, on the brief as it is now, fails %s' % (x, fail))

    @staticmethod
    def _held(R):
        return {n: h for e in R['LOG'] if e[1] in ('played', 'ab') for n, h in e[2]['files'].items()}

    def _audition(self, R, name, ext, files, make):
        """<name>.<ext>, or <name> <k>.<ext> with the first k from 2 that names no file in auditions/ and none the log holds, in any case,
        created there (never over another file), then written by make(path), which returns what the log keeps. An audition is
        never written over, renamed or moved, so a name once given keeps its sound, even after auditions/ is emptied."""
        os.makedirs(os.path.join(self.folder, 'auditions'), exist_ok=True)
        held, k = {n.casefold() for n in self._held(R)}, 1
        while True:
            n = '%s.%s' % (name, ext) if k == 1 else '%s %d.%s' % (name, k, ext)
            try:
                if n.casefold() not in held:
                    os.close(os.open(os.path.join(self.folder, 'auditions', n), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                    break
            except FileExistsError:
                pass
            k += 1
        files[n] = None
        files[n] = make(os.path.join(self.folder, 'auditions', n))

    def _unreported(self, files):
        """After a call failed: each file it created is removed, unless the record holds it with what this call wrote."""
        try:
            held = self._held(self._read()[0])
        except Exception:                              # the record cannot say: nothing is removed
            return
        for n in files:
            if held.get(n, False) != files[n]:
                try:
                    os.remove(os.path.join(self.folder, 'auditions', n))
                except FileNotFoundError:
                    pass

    def _peak(self, path, y, ext):
        """Write; refused with an over in what is written."""
        h, tp = self._write(path, y, ext), float(true_peak_db(sf.read(path)[0]))
        if tp > 0:
            raise Refused('%s: true peak %+.2f dBTP, an over' % (os.path.basename(path), tp))
        return h

    def _write(self, path, y, ext):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        write_mp3(path, y) if ext == 'mp3' else sf.write(path, y, SR, subtype='PCM_24')
        return sha(self._get(path))

    def ab(self, a, b, also=(), base=None):
        """A, then B, ending on B, one file per pattern; each a saved variant or a test, checked first if it was made under
        other hits; matched on what is written, on each side's own bars."""
        R, base = self._begin(base)
        self._ready(R)
        _, sound, kind = self._load(self.accepted(R))
        B, files, keys, fns = self.brief(R), {}, [], []
        for x in (a, b):
            key, S, k, held = self._side(R, x)
            keys.append(key)
            fns.append(self._fn(sound, S))
            self._now(R, fns[-1], kind, x, k, held)
        try:
            for name, pat, loop in self._patterns(B, kind)[1:]:
                y, spans = self._line(fns[0], fns[1], kind, pat, B['tempo'], name)
                for ext in self._formats(B):
                    self._audition(R, self._name(R, *keys, tail='%s, %s-matched' % (name, B['level'])), ext, files,
                                   lambda path: self._matched(path, self.master(y), spans, ext, B['level'], dict(zip('AB', keys))))
            R['LOG'].append((now(), 'ab', {'pair': tuple(keys), 'also': list(also), 'brief': len(R['BRIEF']), 'level': B['level'], 'files': files}))
            self._commit(R, base)
        except BaseException:
            self._unreported(files)
            raise
        return files

    @staticmethod
    def _line(fa, fb, kind, pat, tempo, name):
        """Bar files: a bar of A, then the same bar of B, four rounds; the phrase: all of A, then all of B."""
        bars = kind.bars(pat)
        seq = [(x, 'A') for x in bars] + [(x, 'B') for x in bars] if name == 'phrase' else [
            (bars[k % len(bars)], side) for k in range(4) for side in 'AB']
        p = kind.plan(kind.join([x for x, _ in seq]), tempo, loop=False)
        at = lambda k: int(round(16 * k * 15.0 / tempo * SR))
        bars_of = [(int(round(h['t0'] * tempo / 15.0)) // 16, (int(round(h['t1'] * tempo / 15.0)) - 1) // 16) for h in p['hits']]
        side = [seq[a][1] for a, _ in bars_of]
        if any({x for _, x in seq[a:b + 1]} != {s} for (a, b), s in zip(bars_of, side)):
            raise Refused("%s: a note held over a bar line would sound in the other side's bar: start that bar on a note or a rest" % name)
        mute = lambda s: [i for i, x in enumerate(side) if x != s]
        spans = {s: [(at(k), at(k + 1)) for k, (_, x) in enumerate(seq) if x == s] for s in 'AB'}
        return fa(p, mute('A')) + fb(p, mute('B')), spans

    def _matched(self, path, y, spans, ext, level, ids):
        """Write, read back, trim the louder side down to the quieter, write again; refused unless within TOL and with no
        over in what is written: (its hash, the trim, its true peak)."""
        delay = codec_delay() if ext == 'mp3' else 0
        got = lambda z: (self._write(path, z, ext), levels(sf.read(path)[0], spans, delay, level))[1]
        lv = got(y)
        loud = max(lv, key=lv.get)
        trim = lv[loud] - min(lv.values())
        g = np.ones(len(y))
        for a, b in spans[loud]:
            g[a:b] = 10 ** (-trim / 20)
        lv = got(y * g[:, None])
        if abs(lv['A'] - lv['B']) > TOL:
            raise Refused('%s: A %.2f, B %.2f after %.2f dB off %s: not within %.1f' % (os.path.basename(path), lv['A'], lv['B'], trim, ids[loud], TOL))
        tp = float(true_peak_db(sf.read(path)[0]))
        if tp > 0:
            raise Refused('%s: true peak %+.2f dBTP, an over' % (os.path.basename(path), tp))
        return sha(self._get(path)), {ids[loud]: -round(float(trim), 2)}, round(tp, 2)

    def search(self, on, key, start, targets, budget=300, words='', base=None):
        """Draw key = start, start+1, ... on variant on, scored on the worst error over its tolerance (targets: {measure:
        tolerance}); stop at the first that meets them all, which becomes a test, saved only on your word, or at the budget."""
        R, base = self._begin(base)
        self._ready(R)
        if on not in R['VARIANTS']:
            raise Refused('%s cannot be searched on' % on)
        _, sound, kind = self._load(self.accepted(R))
        draws, best, win, B = [], None, None, self.brief(R)
        for value in range(start, start + budget):
            try:
                on_, row_set, S, h = self._prepare(R, on, {key: value}, None)
            except Refused as e:
                draws.append((value, 'skipped: %s' % e))
                continue
            fail, res = self._check(self._fn(sound, S), kind, B)
            if fail:
                draws.append((value, 'missed: ' + fail))
                continue
            p, y = res[1][self._patterns(B, kind)[1][0]]
            m = {c: float(kind.MEASURES[c](y, p)) for c in targets}
            if not all(np.isfinite(x) for x in m.values()):
                draws.append((value, 'missed: no %s' % ', '.join(c for c in m if not np.isfinite(m[c]))))
                continue
            score = round(max(abs(m[c]) / targets[c] for c in targets), 3)
            draws.append((value, score))
            best = best if best and best[1] <= score else (value, score)
            if score <= 1:
                win = self._log_test(R, h, on_, {key: value}, row_set, None, words or 'search: %s = %d' % (key, value), None, res[0])
                break
        stop = 'met' if win else ('budget spent; best %s = %d, %.3f of the tolerance' % (key, *best) if best else 'no draw could be scored')
        R['LOG'].append((now(), 'search', {'on': on, 'key': key, 'start': start, 'targets': targets, 'budget': budget,
                                           'draws': draws, 'stop': stop}))
        self._commit(R, base)
        return {'stop': stop, 'draws': draws, **(self._after(win, res) if win else {})}

    # ------------------------------------------------------------------ the note, printed from the record alone
    def note(self, R=None):
        R = R or self._read()[0]
        B, V = self.brief(R), R['VARIANTS']
        it = {t[1]: t[0] for t in R['TRUNK']}
        heard = {}
        for e in R['LOG']:
            if e[1] == 'heard':
                heard.setdefault(e[2], []).append(e[3])
        L = ['# %s Lab (what is where)' % B['title'], '', 'Printed from variants.py alone: delete it and print it again.', '', '## Brief']
        L += ['- %d, %s: %s' % (i + 1, e['at'], '; '.join('%s %r' % kv for kv in e.items() if kv[0] != 'at')) for i, e in enumerate(R['BRIEF'])]
        L += ['', '## Rules of record'] + ['- %s: %s ("%s")' % r[:3] for r in R['RULES']]
        L += ['', '## Trunk'] + ['- %s %d: %s, %s, "%s"' % (B['title'], n, v, at, w) for n, v, at, w in R['TRUNK']]
        L += ['', '## Tree']
        kids = {}
        for v, r in V.items():
            kids.setdefault(r.get('on'), []).append(v)

        def walk(v, depth):
            r = V[v]
            words = heard.get(r['made']['hash'], []) + heard.get(v, [])          # on its test, then on it
            L.append('%s%s %s%s%s%s "%s"%s' % ('    ' * depth, v, r['made']['hash'][:7], ' %s %d' % (B['title'], it[v]) if v in it else '',
                                               ' (%s)' % r['title'] if 'title' in r else '', ' copy' if r['made'].get('copy') else '',
                                               r['asked'][1], ''.join(' / "%s"' % w for w in words)))
            for c in kids.get(v, []):
                walk(c, depth + 1)
        for root in kids.get(None, []):
            walk(root, 0)
        L += ['', '## Log'] + ['- %s %s %s' % (e[0], e[1], ' '.join(map(repr, e[2:]))) for e in R['LOG']]
        self._put(os.path.join(self.folder, '%s Lab (what is where).md' % B['title']), ('\n'.join(L) + '\n').encode())


if __name__ == '__main__' and sys.argv[1] == 'stem':     # a track's stem(lab), in a process of its own
    track, folder, kind, machine, which, out = sys.argv[2:]
    sys.path[0] = os.path.dirname(os.path.abspath(track))   # the track imports as its own run does, not from this file's folder
    from sensarium.elements import lab as installed
    Lab.pin = installed.Lab.pin = which                # every Lab in it plays the code it checks, the track's own included
    spec = importlib.util.spec_from_file_location('track', track)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    y = mod.stem(Lab(folder, kind, machine))
    if not (Lab.renders or installed.Lab.renders):     # a worker's render or a cache's is never checked
        sys.exit('%s: its stem rendered nothing through a Lab in its own process' % track)
    np.save(out, y)
