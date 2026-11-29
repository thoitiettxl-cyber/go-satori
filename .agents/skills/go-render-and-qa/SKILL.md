---
name: go-render-and-qa
description: Render, assemble and prove the quality of a go-satori film - exact commands with measured costs, cache rules, a runtime probe that fails on silent off-model fallbacks, film QA with machine pass/fail gates against the original's measured band (style, defects, loudness, picture/sound sync), and contact sheets for side-by-side review. Use before calling any shot or film done, and whenever output looks worse than the original.
---

# Render and QA

## 1. Commands (run from the repo root; each one ran here with exit 0)
| step | command | measured on this machine (12 cores) |
|---|---|---|
| env | `uv sync` | about 10 s (numpy, opencv-python-headless, pycairo, scipy, pillow, numba, soundfile) |
| stills | `uv run python tools/still.py <id> 0 10 20 30 --sheet --out qa/<id>` | setup 1.7-38 s (numba/plates cold), 15-25 s per frame; the very first frame of a session 85-182 s (numba compile + sky panorama) |
| probe | `uv run python .agents/skills/go-render-and-qa/scripts/qa.py probe <id> [frames]` | same cost as stills; writes `qa/probe_<id>/probe_sheet.jpg`, `probe.json` |
| one shot | `uv run python tools/render.py <id> --jobs 8` → `out/<id>.mkv` | 80 frames: d2 443 s, g1 347 s, g4 367 s, g7 442 s, duel template 317 s |
| events | `uv run python tools/events.py` → `out/events.json` | 1-35 s |
| sound | `node --expose-gc .agents/skills/go-sound-and-music/scripts/mix_short.mjs --cues films/<name>/cues.mjs` | 27 s for 4 s of film (first run fills `cache/band`) |
| assemble | `uv run python .agents/skills/go-render-and-qa/scripts/assemble.py --out dist/<name>.mp4` | seconds; length follows `film.N` (+1 s tail) |
| film QA | `uv run python .agents/skills/go-render-and-qa/scripts/qa.py film --mp4 dist/<name>.mp4 --out qa/film` | about 20 s per 80-frame shot |
- Render shot by shot, in the background, logging: `nohup bash -c 'for s in k1 k2; do uv run python tools/render.py $s --jobs 8; done' > render.log 2>&1 &`. Poll the log. Do not use `tools/film.py` to render: it re-renders every shot each time (`tools/film.py:27-31`).
- Its `--assemble` is cut for the original (118.667 s, srt from the original score: `tools/film.py:36-39`).
- `tools/rough.sh` and `tools/sheet.sh` are zsh scripts with `.mm` paths. They do not run under Git Bash. `qa.py film` writes the contact sheet instead.

## 2. Caches
- `cache/` holds plates keyed by **manual version strings** (`cache/d3_v5.npz`, `cache/f4_v6.npz`, `cache/g7_*_v2.npy`, ...). A changed painting under an old key silently renders the old picture. `cache/band/*.f32` (instrument samples) has no code version in its key at all (`audio/inst_core.mjs:183`).
- Rule for your own caches: put every input that changes the picture into the file name (or a hash of it), and write atomically (`np.save(tmp); os.replace(tmp, path)`, the `shots/d6.py:56-64` pattern). When in doubt, delete `cache/<your files>`: it only costs time.
- `tools/render.py` calls `setup()` once in the parent and once in each worker (`tools/render.py:13,23`). Build caches in `setup()` so that the parent writes them before the workers start.

## 3. Pass rule (set before measuring, applied to every new film)
The reference band `.agents/skills/go-render-and-qa/reference/original_fight.json` was measured on the original's own renders of its fight/action shots d2, g1, g4, g7 (`qa.py ref d2 g1 g4 g7`), at band = [min × 0.75, max × 1.25]:
| metric (320×180) | meaning | band |
|---|---|---|
| contrast (luma std) | tonal range | 23.2 - 61.8 |
| sat (HSV S mean) | colour | 0.288 - 0.701 |
| edges (Canny density) | ink line density, the cel look | 0.070 - 0.192 |
| motion (median abs frame diff) | how alive the frames are (camera + action) | 5.76 - 40.6 |

Saturation fails first on wide, high shots where the grey ring floor fills the frame (the second cold-start test: 0.23-0.27 against a minimum of 0.288). Fix the framing first: more sky and figure, less floor, camera height under about 2.5 m at 6-8 m distance. A last resort is the grade, `finish['sat']`, which scales chroma around luma (`db/comp.py:232`). The test agent measured 1.0 → 0.217, 1.3 → 0.268, 1.5 → 0.298 on one wide frame; the original uses 0.92-1.04 (`shots/e4.py:21`, `shots/b2.py:94`), so treat anything above about 1.15 as a framing problem.
Motion is the **median** over all frames. Shots drawn on twos with a still camera score about half of the same shot on ones. The original keeps its camera moving on every frame even in calm shots, so a calm shot should drift or push the camera on ones rather than hold.
A film **passes** only if `qa.py film --mp4` prints PASS for every gate (the exit code is 0):
1. **complete**: every shot in `film.py` rendered with exactly `n` frames.
2. **no picture defects**: no frozen run with 14 or more undeclared frames (also at the cut). A hold must declare its whole range with `to=` on a picture kind (`hold silence still freeze white black stop flash impact`), because a single EVENTS frame only covers itself ±1. Also no one-frame flash, no near-black/near-white frame. Impact frames, holds and whites are allowed on frames that EVENTS declares (`impact|hit|flash|white|black|hold|silence|still|freeze|cut`, or `to=` ranges).
3. **style inside the original band**, per shot, for the 4 metrics above.
4. **loudness** -20..-12 LUFS integrated; **peak** ≤ -0.5 dBFS; **duration** = N/24 + 1 s (±1.2 s).
5. **sync ≥ 80 %**: an audio onset within ±2 frames of each sounding event (hit block kick punch impact crater plant stomp land blow clash smash slam).
6. **no fight event without a sound** (`out/mix_short_report.json` unplaced).
7. **a face reads somewhere**: some probed frame has a fighter with `head_s` ≥ 60 px per head unit (original g1 contact frames: 77-92). **shot sizes vary**: the largest figure per shot differs by at least ×2 across the film (wide vs close). Both are read from `qa/probe_<id>/probe.json`, so run the probes with their default `--out` first.
And `qa.py probe` PASS for every shot that has a fighter: no lane-head fallback (`db/h3_head.py:125-127`), no new character drawn with the bald built-in head, a finite 1080×1920 picture, EVENTS inside the shot.
The gates were tested against known-good and known-bad cases. Known-good: the duel template passes the picture, style and sound gates and the probe. Known-bad, each one fails: a flat grey shot (frozen run + style), the original d2 at frame 70 (`head_error KeyError('shout')`), a registered name without a head lane, sound delayed 6 frames (sync 0 %) and delayed 2 frames (sync 75 %).
The gates are necessary, not sufficient: the band says "looks like the original's fight shots", not "is a good film". Always finish with the human check below.

## 4. Human check (contact sheets)
- `qa/film/contact_sheet.jpg` shows 5 frames per shot (8/28/50/72/94 %). Put it next to the original's sheet: `uv run python .agents/skills/go-render-and-qa/scripts/qa.py ref d2 g1 g4 g7 --save /tmp/x.json --sheet qa/original_sheet.jpg` (it needs those `out/*.mkv`; render them once).
- Per blow: `uv run python tools/still.py <id> <h-2> <h-1> <h> <h+1> <h+3> --sheet --out qa/<id>_hit`.
- Look for: faces on model at close range, feet on the ground (contact shadow, no sliding), the fist touching on the contact frame, effects anchored to the world, a readable silhouette at the hit, and one quiet beat before the biggest blow.

## Traps
- `render.py --range a:b` without `--out` overwrites the full `out/<id>.mkv` with a partial one. The `complete` gate then fails.
- `still.py` clips to 0..1 after `finish`. `frame()` may return values above 1 (bloom), but never NaN.
- Long renders: one background script that loops and logs, polled, never a fixed long `sleep`. Stop what you started.
