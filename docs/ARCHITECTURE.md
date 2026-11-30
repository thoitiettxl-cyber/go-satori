# Architecture

Tags: file/line facts touched by this refresh were checked against main `efb4e73` on 2026-11-30. Other unlabelled evidence is the original 2026-11-29 verification unless a later date is written. `[S]` = inference, basis given. `[?]` = not verified.
Line numbers point at the line that holds the code. Many lines are very long one-liners.

## 1. Two halves, joined by files on disk

```
                 film.py  (SHOTS: id, first frame, length; N = 2800)
                    |
   PICTURE (Python) |                                   SOUND (Node, no packages)
   shots/<id>.py  class Shot  <-- chars/*  <-- db/*     audio/make_score.mjs -> audio/score.json (committed)
        |                                               audio/cues.mjs      -> audio/events_draft.json (committed)
        |-- tools/still.py   -> qa/<id>/fNNNN.jpg            |
        |-- tools/render.py  -> out/<id>.mkv                 |
        |      (called per shot by tools/film.py)            |
        '-- tools/events.py  -> out/events.json  ----------->|
                                                       audio/voice.mjs, voice_wordless.mjs -> out/stems/vox_*.wav
                                                       audio/band.mjs all                  -> out/stems/band_*.wav
                                                       audio/mix.mjs                       -> out/soundtrack.wav
        tools/srt.py (audio/score.json) -> dist/go.en.srt          |
        tools/film.py --assemble : out/*.mkv + out/soundtrack.wav + dist/go.en.srt -> dist/go.mp4
```

Evidence: `tools/render.py:37-38,45-51`, `tools/still.py:16-27`, `tools/events.py:27-44`, `tools/film.py:28-41`, `tools/srt.py:12`,
`audio/make_score.mjs:121`, `audio/cues.mjs:96`, `audio/mix.mjs:1-3,27`, `audio/voice.mjs:1`, `audio/band.mjs:2`.
Order of the full build is in `README.md` ("Build"). `out/`, `cache/`, `dist/`, `qa/` are git-ignored except `.gitkeep` (`.gitignore:2-9`).

## 2. Timeline and the Shot contract

- `film.py:2-9` is the schedule: 41 tuples `(id, first_frame, frames)`. `film.py:13` asserts the shots are contiguous and end at `N = 2800` (116.667 s at 24 fps).
- The same table is copied by hand into `audio/cues.mjs:8` (`export const SHOTS = [['a1', 0, 80], ...]`; importing `cues.mjs` writes nothing, its write is behind an entry guard, `audio/cues.mjs:96`), and the constants into `db/__init__.py:2-7` (`W, H = 1920, 1080`, `FPS = 24`, `BEAT = 10`, `BAR = 40`, `N_FRAMES = 2800`). Nothing links them. A script first run on 2026-11-29 and re-run in this refresh on 2026-11-30 confirmed `cues.SHOTS == film.SHOTS` and every `Shot.n` equals `film.LEN` (41 shots, exit 0).
- One module per shot: `shots/<id>.py` holds `class Shot`. What the tools use:

| Member | Used by | Contract |
|---|---|---|
| `id`, `n` | `tools/render.py:45` reads `n` | Written on ONE line as a class attribute, `id = 'a1'; n = 80` (`shots/a1.py:29`, `shots/h5.py:8`), so a text search must allow `;` before `n`. Importing a shot module runs no `setup()`, but cost varies: `import shots.h5` took 4 s; other shots not measured [?], and `tools/events.py:21` allows 240 s per import. `n` must equal `film.LEN[id]`; `tools/film.py:15-22` checks the frame count of `out/<id>.mkv` only at assemble time. Example `shots/a1.py:29`. |
| `setup(self)` | `tools/render.py:12-15,45`, `tools/still.py:16`, `tools/look.py:32` | builds or loads plates from `cache/`. It runs once in the parent and once in every Pool worker (`tools/render.py:15,45,50`). |
| `frame(self, f)` | `tools/render.py:37-38`, `tools/still.py:19` | `f` is the LOCAL frame `0..n-1`. Returns float RGB `(1080, 1920, 3)` (`tools/still.py:20` asserts the shape). |
| `finish` (optional dict) | `tools/render.py:37-38`, `tools/still.py:21` | kwargs for `db.comp.finish` (live definition `db/comp.py:206`). |
| `EVENTS` (class attr) | `tools/events.py:9-17` | list of `(local_frame, kind[, dict or note])` for the sound side. Read by `ast` without importing; falls back to importing the module in a subprocess (`tools/events.py:18-26`). |

- Hook/figure modules: `shots/d4_fig.py`, `e1_fig.py`, `e2_fig.py`, `h3_fig.py` are one-line re-exports of `chars/figs_lead.py`; `db/storm.py:9-12` imports `shots.<name>_fig` unless env `GO_NOFIG` is set. `shots/c4_fig.py` is different: a larger Piccolo/Gohan figure module imported directly by `shots/c4.py:21`.
- Placeholder-then-patch: some shots define a stand-in figure and replace it at the bottom of the module, e.g. `shots/c1.py:50` (placeholder) and `shots/c1.py:73` (real figure from `chars/figs_lead.py`).
- Some shots are thin wrappers over a `db` class: `shots/h5.py` delegates `setup`/`frame` to `db.letters_brush.Satori` (`shots/h5.py:2,14-15`), whose `STAMP = 50` is the seal frame (`db/letters_brush.py:253`) and `TIMES` the brush strokes (`db/letters_brush.py:251`).
- Shot-to-shot imports exist: `shots/g3.py:39` instantiates `shots.a2.Shot` and renders a2 frames 60-66 to build its bell plate.

## 3. Picture pipeline per frame

`Shot.frame(f)` composites layers from `db/` and `chars/` -> `db.comp.finish(img, f, **Shot.finish)` -> `db.comp.to8(img, f)` (uint8, dithered with `default_rng(77 + f)`, `db/comp.py:161-164`) -> ffmpeg pipe (`tools/render.py:48`: rawvideo rgb24 -> libx264 `-crf 6 -pix_fmt yuv444p`) or JPEG via `db.comp.save` (`db/comp.py:167-169`).

## 4. Modules (picture)

| Path | Role | Evidence |
|---|---|---|
| `db/paint.py`, `db/comp.py`, `db/ink.py`, `db/kit.py`, `db/cam.py` | gouache paint, compositing + film finish + easing, PyCairo cels, drawing kit, `Camera3D` | module docstrings; `db/comp.py:118,206` |
| `db/hero3.py` + `db/h3_*.py`, `db/head3.py` | posed 3-D fighters (`Fig(char, variant)`), SDF ray-march, inked drawing, smears, heads. Shots that call `Fig(`: b3 b5 c4 d1 d2 d3 d6 e4 f3 f4 g1 g2 g4 g7 g8 h1 (grep, rechecked 2026-11-30); names used: goku, vegeta, frieza, gohan, piccolo. `tools/render.py --style d2` is an opt-in replacement path: the figure keeps its pose/camera but `db/d2fig.py` draws a hand-written 2-D puppet | `db/hero3.py:47` reads `CHAR_BODY[char]` (`db/h3_pose.py:40`); `db/d2fig.py` |
| `db/style.py` | opt-in character styles: default `''` is the film as cut, `toei` is the cel-look spike, `d2` is the puppet replacement; nonempty styles keep character cache paths apart | `db/style.py` |
| `db/sheet2d.py`, `db/d2fig.py`, `chars/d2/` | hand-written 2-D cel model-sheet specs, their cutout-puppet rig, and the hero3-driven in-shot adapter | `db/sheet2d.py`, `db/d2fig.py`, `.agents/skills/go-draw-from-reference/SKILL.md` |
| `db/hands.py`, `db/handsdf.py`, `db/glove.py`, `db/hands_sleeve.py` | posable hands and gloves | |
| `db/ki*.py` (`db/ki.py` re-exports) | auras, beams, bolts, orbs, impact frames, trails | `db/ki.py` |
| `db/phys*.py` (`db/phys.py` re-exports) | rock, dust, rain, water, blast and pressure waves | |
| `db/land*.py`, `db/sky*.py`, `db/clouds.py`, `db/grass.py`, `db/moon*.py`, `db/skim.py` | places, skies, clouds, sea, the moon | |
| `db/letters*.py`, `db/sumi.py` | EGO monument, manga page, brush title (`Satori`), sumi brush simulator | `db/letters_brush.py:254`, `db/letters_3d.py:469` |
| `db/ball.py`, `db/nimbus.py`, `db/rag.py`, `db/props.py`, `db/storm.py` | four-star ball, cloud, cloth, props, rain + shot hooks | |
| `chars/` | characters: Goku lane `goku_*.py`, kid Goku `kid*.py`, Gohan `gohan*.py`, `piccolo.py`, `vegeta.py`, `frieza.py`, `friends*.py`, shared `fkit.py`, `dbface.py`, chibi storybook family `chibi_*.py`, per-shot placements `figs_lead.py` | file docstrings, e.g. `chars/figs_lead.py:1` |
| `shots/` | the 41 shots + hook files | `film.py:2-9` |
| `tools/` | render / still / events / assemble / QA (see table below) | |

`README.md` ("What is where") has the same map in short form.

## 5. Sound pipeline (`audio/`, Node only, `node:` built-ins, no npm packages)

- Score: `audio/make_score.mjs` writes `audio/score.json` (`audio/make_score.mjs:121`): 144 BPM, 70 bars, melody, chords, lyrics (JA + EN). Re-running it on 2026-11-29 produced a byte-identical file.
- Voice: `audio/voice.mjs` sings every part with a physical throat model (`audio/voice_engine.mjs`) in up to 3 worker threads (`audio/voice.mjs:86`), writes `vox_*.wav`. `audio/voice_wordless.mjs` adds laughs and shouts.
- Band: `audio/band.mjs` renders the arrangement in `audio/band_arr.mjs` with the instruments `audio/inst_*.mjs`; `all` runs one child process per stem with `--max-old-space-size=2500` (`audio/band.mjs:182`). Drum one-shots are cached in `cache/band/` with key version `VER = 'g2'` (`audio/inst_drums.mjs:3`).
- Effects: the library `audio/sfx_lib.mjs` (`def()` registry in `audio/sfx_core.mjs:7`, effects in `audio/sfx_1.mjs`..`sfx_6.mjs`) and the cue sheet `audio/cues.mjs` (`[local frame, effect, options]` per shot, `SILENCES` at `audio/cues.mjs:22`).
- Mix: `audio/mix.mjs` reads `out/events.json` if it exists (`audio/mix.mjs:27`), snaps cues to picture events (`audio/event_map.mjs`), mixes all stems and writes `out/soundtrack.wav` plus `out/mix_report.txt`.
- Lengths differ on purpose [S]: the picture is 2800 frames, the mix buffers 2848 frames (`audio/mix.mjs:15`, `audio/voice_wordless.mjs:4`) and the assemble step pads 48 cloned frames and cuts at 118.667 s (`tools/film.py:38,40`). Basis: 2848 = 2800 + 48.

## 6. External interfaces

Syntax is read from each script's header or argument parser. Which forms were actually run, with exit codes, is in `docs/DEVELOPMENT.md` and `docs/TESTING.md`; forms not listed there are [?]. `tools/sheet.sh` and `tools/rough.sh` were not run (zsh missing on the test host).

| Interface | Form | Evidence |
|---|---|---|
| `python tools/render.py <id> [--range a:b] [--jobs N] [--out path] [--style toei\|d2] [--diag DIR]` | CLI | `tools/render.py` |
| `python tools/d2_compare.py <original>.mkv <d2>.mkv --diag-a DIR --diag-b DIR --out DIR [--cuts 20,30]` | 2-D-vs-original comparison: side-by-side mp4, strip, flicker and centroid-pop JSON | `tools/d2_compare.py`, `look/goku_d2/README.md` |
| `python tools/film.py [--jobs N] [--only a,b] [--assemble] [--crf N] [--out path]`, env `FORCE` | CLI | `tools/film.py:26,35` |
| `python tools/still.py <id> f [f..] [--crop x,y[,w,h]] [--sheet] [--strip a:b:step] [--raw] [--scale s] [--out DIR] [--style toei\|d2] [--cols n]` | CLI | `tools/still.py:9-11` |
| `python tools/events.py` | CLI, writes `out/events.json` `{fps, frames, shots, events:[{shot, lf, f, t, kind, source, opts}]}` | `tools/events.py:41,44` |
| `python tools/look.py out.jpg id:f ... [--w] [--cols]` / `--film N` | contact sheet | `tools/look.py:1-2` |
| `python tools/pops.py <video>` | flash / freeze / black-frame report | `tools/pops.py:1` |
| `tools/sheet.sh`, `tools/rough.sh` | zsh + ffmpeg QA sheet and rough cut | `tools/sheet.sh:1`, `tools/rough.sh:1` |
| `python tools/char_lab.py [--char goku\|vegeta] [--style toei] [--out DIR]`, `tools/char_score.py DIR... [--char ...]`, `tools/char_sheet.py --char ...` | character look lab and comparison sheet | `tools/char_lab.py`, `tools/char_score.py`, `tools/char_sheet.py` |
| `python tools/ref_look.py <grid\|palette\|draw\|overlay\|score\|judge\|sheet\|selftest> ...` | reference-to-drawing loop for 2-D cel specs | `tools/ref_look.py:1-9` |
| `node audio/band.mjs all\|stem NAME\|mix\|check [--only] [--bars b0 b1] [--out dir]` | CLI | `audio/band.mjs:2-3` |
| `node audio/voice.mjs [--jobs N] [--only lead,double,harm,kids,choir,whisper,scream]`, env `VOUT`, `VL` | CLI | `audio/voice.mjs:1,44,86,88` |
| `node --expose-gc audio/mix.mjs [--solo sfx\|band\|vox] [--nosfx] [--out f] [--raw] [--sfx dB] [--unsafe] [--wide ...]` | CLI | `audio/mix.mjs:1` |
| `node audio/sfx_lib.mjs list \| demo [a,b] \| one NAME out.wav '{json}'` | effect audition | `audio/sfx_lib.mjs:1-4` |
| Output `dist/go.mp4` | 1920x1080, 24 fps, H.264 high, AAC 320k, soft English subtitle | `tools/film.py:3,37-40` |

## 7. Agent skills for new films

`.agents/skills/` is now part of the documented workflow for films other than the original: brief -> shots -> character design -> scene/camera -> fight choreography -> probe QA -> sound -> assemble/film QA (order and entry points: `.agents/skills/README.md`). Its helper scripts are not imported by the original film: `.agents/skills/go-sound-and-music/scripts/mix_short.mjs` is the new-film mixer, and `.agents/skills/go-render-and-qa/scripts/assemble.py` / `.agents/skills/go-render-and-qa/scripts/qa.py` are the new-film assembly and QA path. They use the uv environment (`uv sync`, then `uv run python ...`). The original build remains the `README.md` order in section 1. This refresh uses the skills as workflow evidence but does not edit or re-verify their internal line citations; code wins if they drift.
