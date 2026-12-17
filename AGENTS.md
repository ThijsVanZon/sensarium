## multi-repo-stack

`multi-repo-stack.json` selects the exact shared multi-repo-stack commit and its applicability. Before dependent work, run `python -I -B <shared checkout>/mrs preflight --consumer . --pstack <pstack checkout>` and load only the files it lists. Both checkouts are clean checkouts of the selected commits, supplied with the task. Rerun preflight with `--expect <earlier --json output>` after resuming. A refusal blocks dependent work. The selection grants no push, release or provider authority.

## sensarium

sensarium is the reusable core of a music production system in which agents write the music as Python and a person, the producer, judges it by ear. Productions (tracks) do not live here. Each lives in its own folder with its own score, sounds, mix, notes and renders, and names the sensarium release it renders with.

### Using it in a production

- Set it up, and move to a newer release, as `README.md` says. `sensarium.core.master.deliver` prints the sensarium commit it ran from and the sha256 of each file, and that line goes into the production's notes next to the delivered files.
- Use all of `sensarium/core`. Read the first line of each module in `sensarium/elements`: use the ones for the elements this production has, and ignore the rest.
- Track-specific code stays in the production: its score, voices, its kick's layers, its mix and its levels.

### What may land here

- Code that another production will reuse, after the production that built it is finished. Into `core` if every production needs it, else as a module in `elements` whose first docstring line says when to use it.
- In its best form: one version instead of copies, a track's constants turned into arguments, dead code removed.
- A change to code that exists already says in its PR whether renders change. Where it should not, the PR shows a production that renders identically before and after it.
- Never audio, samples, or anything downloaded. Nothing that names a private path or person.
- Verify with the declared check: install `requirements.txt`, then run `python -I -B tests`.

### House rules for every production

- Nobody on the agent side can listen. Every report says UNHEARD, gives what was measured or reasoned, and never states how something sounds.
- Only the producer's ears decide, and only the producer locks a choice. Locks are recorded in the production's notes; a Lab sound's are in its record, `variants.py`, which is part of them.
- A synthesised sound is shaped in a Lab (`sensarium/elements/lab.py`), one folder per sound beside the productions. A render is a test until the producer saves it; only a save gives it the next free number on the open branch, `n.m`, and no number is ever reused. Branch n is the work toward Iteration n, which is locked once and never moves. A track that plays a Lab variant is named to its Lab with `accept(tracks=[...])` before its first draft; the track's file has `stem(lab)`, which returns the sound's stem, rendered through that `lab` in its own process, never from a cache. One thread writes a Lab's record at a time, and `open()` on a new machine kind is a write.
- A/Bs are level-matched and alternate A and B, ending on B: the newer one, or the one named second. A Lab sound's brief sets its audition formats.
- A delivery is a 320 kbps mp3, a 24-bit wav and the production's "what is where" note: `<artist> - <title> draft <n> (<what this draft is>).mp3` and `.wav`, and `<title> (what is where).md`, which says what was asked, which files are where, how to render them again, and what was measured.
- Download no audio, samples or plugins, and no software beyond `requirements.txt`. If something from outside would help, name it (what, where, licence, size) and ask.

### Shaping a sound with few A/Bs

Every A/B answers one question that measuring cannot.

1. Name the target as a number: a measure, a reference, a range and a target, reported before and after.
2. Measure where and when it deviates, band by time and per side, against the reference, before changing anything.
3. Change only there, with the tool that fits (a narrow EQ for a line, a broad one for a zone), and measure what else moved.
4. Score on the worst moment, at the width of the line: every zone over the whole tail and in every 60 ms window, every named line in every window, each in the narrowest band that holds it, never averaged across beats.
5. Search the source first, against a target and a budget. Fall back to a corrective only when nothing found meets the target, and say how close the best came.
6. One change, proven alone: one ask per variant, and a null test shows that the parts it should not touch are sample-identical. When one setting moves parts that should move apart, add a key that splits them, off by default.
7. Read the rules of record first. A choice the producer made is not offered again as new; when the numbers argue against a rule, say so and ask.

