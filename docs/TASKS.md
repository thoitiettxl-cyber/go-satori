# Recipes for recurring tasks

`$P` = `.mm/env/bin/python` (set `P=.mm/env/bin/python` once in the shell) (`docs/DEVELOPMENT.md`), run from the repo root (Windows: `P=.mm/env/Scripts/python.exe`). The new-film skill workflow uses `uv sync` + `uv run python` instead. Each recipe lists files in the order to edit and the check that proves it. Tags: `[S]` = derived from code, not exercised end to end; `[?]` = not run. File/line facts touched by this refresh were checked against main `efb4e73` on 2026-11-30.

## Make a film other than the original

Do not re-time the original as the first step. Start with `.agents/skills/README.md` and follow its order: brief -> shots -> character design -> scene/camera -> fight choreography -> probe QA -> sound -> assemble/film QA. The original mixer and assemble step are written for the original 2848-frame sound timeline and lyric track (`audio/mix.mjs:15`, `tools/film.py:37-40`); for a new film use `.agents/skills/go-sound-and-music/scripts/mix_short.mjs`, `.agents/skills/go-render-and-qa/scripts/assemble.py` and `.agents/skills/go-render-and-qa/scripts/qa.py` as the skills describe. The recipes below are for changing the original film or its engine.

## Fix how one shot looks (most common)

1. Find the shot: `film.py:2-9` gives the id and its film frames; local frame = film frame - start.
2. Edit `shots/<id>.py` (`frame()` dispatches on the local frame). If the drawing comes from a character or engine module, the shot's imports at the top of the file say which (`shots/a1.py:3-14`).
3. If the shot caches plates (`grep -n "cache/" shots/<id>.py`), bump the version in the key or delete those files. Also check other shots that render this one: `grep -ln "shots.<id>\|from shots.<id>" shots/*.py` (e.g. g3 caches bells rendered from a2 frames 60-66, `shots/g3.py:30-42`; a1 and h4 import from a2).
4. Check: `$P tools/still.py <id> <f> [...]` before and after; `--strip a:b:2` for motion. Then `$P tools/film.py --only <id>` and confirm the frame count with `ffprobe -count_packets` (`tools/film.py:15-22`).

## Change a character (look, face, hair, hands)

1. Lane files: Goku `chars/goku_*.py`, kid Goku `chars/kid*.py`, Gohan `chars/gohan*.py` + `chars/fkit.py`, Piccolo `chars/piccolo.py`, Vegeta `chars/vegeta.py`, Frieza `chars/frieza.py`, Bulma/Krillin/Roshi `chars/friends.py`, chibi versions `chars/chibi_*.py`. 3-D body and poses: `db/h3_pose.py`, `db/h3_body.py`; head dispatch `db/h3_head.py:81`.
2. Find every shot that uses it: `grep -ln "<module name>" shots/*.py chars/*.py` (there is no dependency tool; `chars/fkit.py` alone is imported by many modules [S]).
3. Check: lane QA (`$P -m chars.goku_qa sheet`, `mkdir -p qa/chibi && $P chars/chibi_test.py stick goku 9`), then `tools/still.py` on each dependent shot.

## Draw a new character, creature or prop from a reference

Follow `.agents/skills/go-draw-from-reference/SKILL.md`: reference in `refs/<subject>/` (image-gen skill or the owner's), spec `chars/d2/<subject>.py` written by hand from `tools/ref_look.py grid`, then `draw` / `score` / `judge` until the bars pass. The spec is a 2-D puppet (`db/sheet2d.py`) that `rig_pose` can drive from a `db.hero3` pose.

To try the puppet in a hero3 shot, use the opt-in path rather than changing the shot's default drawing: `db/d2fig.py` reads the hero3 pose/camera each frame, and `tools/render.py <shot> --style d2` selects it. The shot must set `self._d2fig = F` immediately before each direct `F.draw` / `G.draw` call (the hook is frame-local and ignored unless `--style d2` is active). Render both versions with `--diag`, then compare them:

```sh
$P tools/render.py <shot> --jobs 3 --out out/<shot>_original.mkv --diag qa/<shot>diag_orig
$P tools/render.py <shot> --jobs 3 --style d2 --out out/<shot>_d2.mkv --diag qa/<shot>diag_d2
$P tools/d2_compare.py out/<shot>_original.mkv out/<shot>_d2.mkv --diag-a qa/<shot>diag_orig --diag-b qa/<shot>diag_d2 --cuts <frames after cuts> --out qa/<shot>_d2compare
```

Prove the default path byte-identical with `tools/still.py` md5s before treating the experiment as safe. Worked example and current quality gates: `look/goku_d2/README.md` (g7; flicker and blind judge pass, strict part-pop gate fails at the 3/4-view mirror crossing).

## Add a new character [S]

For a new film, start with `.agents/skills/go-character-design/SKILL.md`; for a reference-drawn 2-D puppet use the recipe above. Inside the original hero3 cast there is still no generic path. Minimum, from code: an entry in `CHAR_BODY` (`db/h3_pose.py:40`) or `Fig(...)` raises `KeyError` (`db/hero3.py:47`); a costume in `VARIANT` (`db/h3_body.py:28`); a head lane branch in `db/h3_head.py:81-100` plus a `chars/<name>.py` (without it the built-in head is drawn; a draw-time lane error sets `head_error` at `db/h3_head.py:134-138`); default expression in `DEF_EXPR` (`db/h3_head.py:103`); poses in `db/h3_pose.py`. Then use it in a shot and verify with `tools/still.py`. Read `docs/GOTCHAS.md` section 5 first.

## Re-time a shot or change the script

1. `film.py:2-9`: change the length and every later start; `film.py:13` must still pass and `N` stays 2800 unless you also change the audio lengths.
2. `n` in `shots/<id>.py` (e.g. `shots/a1.py:29`), the frame dispatch and keyframe literals in that file, and its `EVENTS`.
3. Copy the new table into `audio/cues.mjs:8` and move that shot's cues and any `SILENCES` (`audio/cues.mjs:22`). Moving a shot also moves every LATER shot, so absolute film-frame timings must be shifted too: `RISES` and `SYL` (`audio/mix.mjs:20-22`), band cut frames (`audio/band.mjs:22`), voice cut windows `CUT` (`audio/voice.mjs:57`) and the scream at film frame 1660 (`audio/voice.mjs:43`), the laugh and whoop frames and `cut(...)` in `audio/voice_wordless.mjs:28-44`, and the bar-based score in `audio/make_score.mjs`. [S] grep each file for 4-digit frame numbers after the moved shot's start.
4. If the total length changes: `tools/film.py:38,40` (`stop=48`, `st=117.6`, `-t 118.667`), `tools/srt.py:10` (118.4), `audio/mix.mjs:15` and `audio/voice_wordless.mjs:4` (2848), `db/__init__.py:7`, `audio/make_score.mjs` (bars).
5. Bump or delete the shot's caches. Check: `$P -c "import film"` (assert), `$P tools/events.py`, `tools/still.py` on the changed frames, then `tools/film.py --only <id>`.

## Add a shot [S]

Row in `film.py` and `audio/cues.mjs:8`; new `shots/<id>.py` with `class Shot` (`id`, `n`, `finish`, `EVENTS`, `setup`, `frame`; copy the closest existing shot); a `CUES` entry in `audio/cues.mjs`. Check as above; `tools/film.py` picks it up because it renders every `shots/<id>.py` listed in `film.SHOTS` (`tools/film.py:29`).

## Sound: add or fix an effect

1. `def('name', {...}, fn)` in an `audio/sfx_<N>.mjs` (registry `audio/sfx_core.mjs:7`).
2. Audition: `node audio/sfx_lib.mjs one name out/x.wav '{"seed":2}'`; list: `node audio/sfx_lib.mjs list` (both ran, exit 0).
3. Place it: a cue `[local frame, 'name', {...}]` under the shot in `audio/cues.mjs`, or a `snap` to a picture event name.
4. Check: `$P tools/events.py`, `node --expose-gc audio/mix.mjs`, then read `out/mix_report.txt` / `out/cue_list.txt`.

## Sound: change melody, chords or lyrics

1. `audio/make_score.mjs` (tables near the top), then `node audio/make_score.mjs` (prints `problems N`); commit the regenerated `audio/score.json` with it.
2. `node audio/band.mjs check`; acting for a new line id goes in `audio/voice_style.mjs`.
3. Re-render: `node audio/voice.mjs --jobs 2`, `node audio/band.mjs all`, `node --expose-gc audio/mix.mjs`; subtitles come from `tools/srt.py` at assemble time.

## Add a dependency

- Python: dependency lists now exist in two places: the micromamba line in `README.md` and `pyproject.toml` / `uv.lock` for the uv route. Change both in the same commit (for the uv side use `uv add` so the lock changes too) and say why in the commit. Ask the owner first: the repo's premise is code-only (`docs/DECISIONS.md`).
- Node: the sound side is deliberately package-free (`audio/inst_core.mjs:1`). Do not add `package.json` without the owner's decision.

## Add a tool script

Put it in `tools/` AND add a `!tools/<name>` line to `.gitignore` (`.gitignore:15-29`), or it will not be committed. That is a config change: ask first.

## Release / build the film

`README.md` Build order: `tools/film.py --jobs 4` -> `tools/events.py` -> `audio/voice.mjs` + `audio/voice_wordless.mjs` -> `audio/band.mjs all` -> `audio/mix.mjs` -> `tools/film.py --assemble --crf 16` -> `dist/go.mp4`. Then `$P tools/pops.py dist/go.mp4`. There is no versioning or release process in the repo.
