---
name: go-film-brief-to-shots
description: Turn a film brief (e.g. "two characters fight on a tournament ring, 30 s") into this repo's real structures - a film.py timeline on the 144 BPM / 10-frames-a-beat grid, shot files with the Shot protocol, EVENTS for sound, a cue module - before any drawing. Use first, whenever a new film, a new shot, or a re-cut of shots is asked for in go-satori.
---

# Brief → timeline → shot files

The original is good partly because every cut, blow and syllable sits on one grid. A new film inherits that only if you build the timeline the same way. Do this before you touch characters or cameras.

## 1. Work on a film branch, keep the original intact
- `film.py` is the only timeline the tools read (`tools/render.py`, `tools/events.py`, `tools/look.py`, `tools/pops.py` all `import film`). A new film = a branch (or a separate checkout) whose `film.py` lists the new shots. Never delete the 41 original `shots/*.py`. Shots not in `film.py` are simply not rendered (`tools/film.py:27`).
- New shot ids must not collide with original ids (`a1`..`h5`). Use a new letter (`k1`, `k2`, ...) or a prefix.
- Put the film's own non-shot files under `films/<name>/` (cue sheet `cues.mjs`, notes, references).

## 2. The grid (numbers from the original, `film.py:1`, `db/__init__.py:2-7`)
- 24 fps, 144 BPM → **1 beat = 10 frames, 1 bar = 40 frames, an 8th note = 5 frames**.
- Shot lengths in the original: 40 (1 bar) or 80 (2 bars); 60 only for the last two shots (`film.py:2-9`). Starts land on the 40-frame grid. Keep shot lengths multiples of 10, preferably 40/80.
- Inside a shot, the story happens on beats: hits at 30, 40, 50, 60, 70 (`shots/g1.py:12`), evasions at 0..60 (`shots/g4.py:10`), footsteps at 0, 10, .. 70 (`shots/f4.py:11-19`), syllables at 0/20/40/60 (`shots/g7.py`). Internal camera cuts also fall on beats (d3: 36/40/50/60/70; g2: 10/20/30/40).
- Length budget: 30 s ≈ 720 frames ≈ 9 shots of 80. For a first film aim for 20-40 s (5-12 shots). Render cost measured here: about 4-6 s per frame of wall time with `--jobs 8` on a 12-core machine (d2: 443 s for 80 frames, g1: 347 s, g4: 367 s, the duel template t1: 317 s). That is roughly 6 min per 80-frame shot.

## 3. Shot grammar for a fight film (what the original does)
- Acts as letters, one mood each: A wonder, B warmth, C fear, D clash, E sadness, F wrath, G triumph, H dawn (`audio/score.json` `sections`). A short fight film needs only 3: **setup → exchange → decisive blow → aftermath**.
- Alternate the distance: wide (both fighters full figure, the place readable) → medium (a contact) → insert/close (a face, a fist, feet) → wide again. Faces read only when the head is big enough (≥ ~200 px figure height, see go-character-design).
- Write the **shot plan table** first, in `films/<name>/PLAN.md`: shot id, frames, the idea, blows on frames, and the camera setup (wide / close / low / high, azimuth°, elevation°, distance m, focal px). Use at least 3 distinct setups and at least one close shot where a face fills about a quarter of the frame height. The RING demo film (all medium-wide, side-on) passed every gate but read like a game replay; this rule closes that gap (go-fight-choreography §4).
- One idea per shot, written as the docstring with frame numbers. The original's docstrings are the model. Example: `"""g1 THE BLOW.  0 a blade of gold arrives, 1 the fist is in the stomach, 4-15 dead stillness ..., 16 everything the blow was worth ..."""` (`shots/g1.py:1-2`).
- Contrast drives the edit: stillness before the big blow (g1 holds frames 4-15), then the fastest action. A silence before a sound (`SILENCES` in `audio/cues.mjs:22`).
- Continuity devices: the original matches the circle (960, 486) r 208 across cuts (`db/moon.py:15`). For a new film pick one recurring screen anchor (the ring centre, a face position) and reuse its pixel coordinates across cuts on purpose.

## 4. Write the files
1. `film.py` (keep its assert, `film.py:13`):
```python
SHOTS = [('k1', 0, 80), ('k2', 80, 40), ('k3', 120, 80)]
START = {s: a for s, a, n in SHOTS}; LEN = {s: n for s, a, n in SHOTS}; N = 200
assert all(a + n == b for (_, a, n), (_, b, _) in zip(SHOTS, SHOTS[1:])) and SHOTS[-1][1] + SHOTS[-1][2] == N
```
2. One `shots/<id>.py` per shot with the protocol the tools read (`tools/render.py:11-17`, `tools/still.py:15-21`):
   - `class Shot:` with `id`, `n` (**must equal `film.LEN[id]`**, nothing asserts it), `finish = dict(...)` (keys of the *second* `comp.finish`, `db/comp.py:206`: bloom bloom_thr halation grain vig lift ca shoulder grade soft sat; the first definition at `db/comp.py:118` is shadowed: `weave`/`tape`/`hal_amt` raise TypeError), `EVENTS = [...]`, `setup(self)`, `frame(self, f) -> float32 (1080, 1920, 3)`.
   - `frame(f)` must be a pure function of `f`: workers render frames in any order (`tools/render.py:27` Pool.imap). Memo caches are fine, and so is history inside hero3, which recomputes `skel(f-1..f-4)` (`db/hero3.py:102-112`).
   - Start from `.agents/skills/go-fight-choreography/templates/duel_shot.py` for any shot with two fighters. With several duel shots, move the shared machinery (place, ring, camera, FX, drawing order) into one base class in `films/<name>/duel.py` and keep each `shots/<id>.py` small: its choreography plus a **literal** `EVENTS` list in the shot file itself (`tools/events.py` reads it there without importing).
3. `EVENTS` for sound: a pure literal list of `(local_frame, 'kind', dict(size=.., note='..'))`. That way `tools/events.py` reads it without importing the shot (`tools/events.py:7-17`); a computed list costs a subprocess import with a 240 s timeout. Name kinds after effects where you can (`block`, `kick`, `hit`, `whiff`, `boot_plant`, `launch`, `vanish`, `aura_flash`) so they sound by themselves (`audio/event_map.mjs:21-26`). See go-sound-and-music.
4. `films/<name>/cues.mjs` for the sound (schema in go-sound-and-music).

## 5. Check before drawing
```bash
uv run python -c "import film; print(film.SHOTS, film.N)"                     # the assert runs on import
uv run python tools/events.py                                                  # -> out/events.json ; prints the shots that have picture events
uv run python .agents/skills/go-render-and-qa/scripts/qa.py probe k1 0                 # the shot imports, setup runs, frame 0 is a real picture
```
Done when: `film.py` imports; every shot in it has a module whose `Shot.n == LEN`; `tools/events.py` lists every shot; every blow in the docstrings sits on a frame that is a multiple of 5 (beats preferred), and every one has an EVENTS row.

## Traps (each seen in this repo)
- `tools/film.py` re-renders **every** shot on each call, even though its docstring promises to skip finished ones (`tools/film.py:2` vs `:27-31`). Use `tools/render.py <id>` per shot.
- `tools/film.py --assemble` is cut for the original: `-t 118.667`, fade at 117.6 s, subtitles that crash without lyrics (`tools/film.py:36-39`, `tools/srt.py:10`). Use `.agents/skills/go-render-and-qa/scripts/assemble.py`.
- `audio/cues.mjs:8` holds a **second copy** of the original timeline. The original `audio/mix.mjs` is hard-wired to 2848 frames and the original shot ids (`audio/mix.mjs:15-29`). A new film needs `.agents/skills/go-sound-and-music/scripts/mix_short.mjs`.
- Shots import each other for continuity (`shots/a1.py:10`, `shots/h4.py:13`, `shots/g3.py:39`). A new shot copied from an original may drag in that shot's whole setup.
- `render.py --range a:b` overwrites `out/<id>.mkv` with a partial file unless you pass `--out`.
