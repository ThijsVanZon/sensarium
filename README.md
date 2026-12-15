# sensarium

The reusable core of a music production system in which agents write each track as Python, render it, measure it and deliver it, and a person, the producer, judges every render by ear. sensarium holds what every production reuses. The productions themselves live elsewhere, each in its own folder, and each names the sensarium release it renders with. `sensarium/core` is used by every production; `sensarium/elements` holds optional modules, one per element, each saying in its first line when to use it. A synthesised sound, such as a kick, is shaped in a Lab, `sensarium/elements/lab.py`: one folder per sound beside the productions, one record per sound, and a kind module, such as `sensarium/elements/lab_kick.py`, for what its kind plays and checks.

## Use it in a production

Get a clean checkout of a release, install the pinned libraries (Python 3.13), and put the checkout on `PYTHONPATH`:

```sh
git clone --branch <release> https://github.com/ThijsVanZon/sensarium <checkout>
python -m pip install -r <checkout>/requirements.txt
PYTHONPATH=<checkout> python mix.py
```

A production keeps its own score, voices, kick hit, mix and levels, and calls the engine for the rest:

```python
from sensarium.core import dsp as D, master
from sensarium.core.grid import Grid
from sensarium.elements.kick import Kick, duck

G = Grid(128, 97)                        # 128 BPM, 97 bars
kick = Kick(G, one_hit, P, LONG, room_seed=1)   # one_hit, P, LONG: the production's own hit and its levels
...
z, _, _ = master.finish(y, G, [(33, 41), (65, 73)], -9.0, -1.0)   # the louder of those bar spans to -9 LUFS, under -1 dB true peak
master.deliver(z, 'out/my_track')        # writes out/my_track.wav and .mp3; prints, for the notes, the sensarium commit and each file's sha256
```

On one kind of machine, the same release, the same production code and the libraries in `requirements.txt` render the same file, sample for sample. numba compiles for the CPU it runs on, so across CPU types and operating systems that is not promised. A production moves to a newer release on purpose: it names the new release, renders again, and the producer compares the two by ear.

## Work on sensarium

Read `AGENTS.md`. sensarium is a multi-repo-stack lifecycle repository: changes land as task PRs to `dev`, and releases are tagged `YY.RELEASE.PATCH`.

## License

MIT, see `LICENSE`.
