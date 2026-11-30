# Gotchas

Tags: file/line facts touched by this refresh were checked against main `efb4e73` on 2026-11-30. Dated reproductions are historical (mostly 2026-11-29, Windows 11 + Git Bash, Node 24.13.0, Python 3.12.12). `[S]` = inference, basis given. `[?]` = not verified.

## 1. Git and the repo layout

- **`tools/*` is ignored except an allow-list** (`.gitignore:15-29`). A new file in `tools/` is silently untracked until it is added to the allow-list or force-added.
- Docstrings name tools that are not in the repo: `tools/h3_qa.py` and others (`db/hero3.py:30`), `tools/hands_hero.py` (`db/hands.py:1`), `tools/voice_score.py` (`audio/voice.mjs:7`), `tools/voice_diction.py` (`audio/voice_lines.mjs:1`). [S] They were probably kept out by the `tools/*` ignore rule above; ask the owner, do not recreate them from the names.
- `out/`, `cache/`, `dist/`, `qa/` are ignored except `.gitkeep` (`.gitignore:2-9`); `.mm/` (the micromamba env) is ignored (`.gitignore:1`). `.venv` from `uv sync` is not ignored at `efb4e73`; leave it untracked or ask before changing `.gitignore`.
- **`node audio/make_score.mjs` rewrites the tracked file `audio/score.json`** (`audio/make_score.mjs:121`). On 2026-11-29 the output was byte-identical, but any edit to `make_score.mjs` changes a committed file. `node audio/cues.mjs` likewise rewrites the tracked `audio/events_draft.json` (`audio/cues.mjs:96`; run 2026-11-29: exit 0, content identical). With `core.autocrlf=true` (this Windows host) `git status` still shows such a file as modified; `git diff --ignore-cr-at-eol --stat` is empty and `git checkout -- <file>` clears it. `audio/voice_fit.mjs` rewrites `audio/voice_vowels.mjs` (its header, `audio/voice_fit.mjs:1`; not run [?]).
- The history had only 2 commits when the harness was first written; at `efb4e73` it has 47 commits and merge PRs #1-#5. There is still no test/CI record of regressions to learn from.

## 2. Platform traps (the author's platform is inferred to be macOS [S: `README.md` says "pycairo has no macOS wheel"])

- Env binaries: the tools use `.mm/env/bin/python`, `ffmpeg`, `ffprobe` when they exist (also as `.exe` copies on Windows) (macOS/Linux micromamba layout, unchanged), otherwise the Python running the tool and `ffmpeg`/`ffprobe` on `PATH` (`tools/film.py:7-8`, `tools/render.py:9`, `tools/look.py:24`, `tools/pops.py:5`). On Windows, ffmpeg must therefore be on `PATH` or copied into `.mm/env/bin/` as `ffmpeg.exe`/`ffprobe.exe` together with its DLLs (both layouts tested). A Windows micromamba env (ffmpeg in `.mm/env/Library/bin`) is not detected by these path checks: put that folder on `PATH`.
- Text files hold CJK text, so Python must open them as UTF-8. `tools/events.py` and `tools/srt.py` now pass `encoding='utf-8'` (`tools/events.py:7,27-28,44`, `tools/srt.py:3,12`); before that both exited 1 on Windows with `UnicodeDecodeError` (cp1252). `tools/film.py:36` writes `out/list.txt` (absolute paths) as UTF-8 too, so a checkout path outside the Windows code page works. Any new `open()` of a text file needs `encoding='utf-8'`.
- File URLs must become paths with `fileURLToPath`, never `URL.pathname` (on Windows `.pathname` is `/C:/...`, which `fs` turns into `C:\C:\...` -> `ENOENT`). Fixed in `audio/voice.mjs:88,90`, `audio/voice_wordless.mjs:46`, `audio/voice_cut.mjs:4`; `audio/inst_core.mjs:5` and `audio/mix.mjs` already did this. `VOUT` (optional) still needs a trailing `/` because the code does `dir + 'vox_'` (`audio/voice.mjs:89`), and with `VOUT` set `out/vocal_dry.wav` is not written (`audio/voice.mjs:90`).
- `out/stems/vox_kids.wav` is not bit-identical between runs: the six kid voices are summed in the order the worker threads finish (`fold`, `audio/voice.mjs:80`). Measured difference between runs: max 8.9e-8 on a peak of 0.47 (float rounding, inaudible). Compare it by max difference, not md5; the other stems were bit-identical across runs.
- `tools/rough.sh` and `tools/sheet.sh` start with `#!/bin/zsh` and call `python3` (`tools/rough.sh:1,4`, `tools/sheet.sh:1,5`). There is no zsh on the Windows host; not run.
- Comments in `audio/sfx_dsp.mjs:1` and `audio/voice_dsp.mjs:1` say "Node 25"; `README.md` says Node 24 or newer. The audio chain ran on Node 24.13.0.

## 3. Silent failures

- **`db.comp.save` ignores the result of `cv2.imwrite`** (`db/comp.py:167-169`). If the target folder does not exist the script still exits 0 and writes nothing. Seen 2026-11-29: `python chars/chibi_test.py line` and `python -m db.ki_qa aura` exited 0 with no file until `qa/chibi/` and `qa/ki/` were created by hand. `tools/still.py:17` does create `qa/<id>/`. Always `ls` the output.
- **`db/h3_head.py` still falls back to the built-in head after a draw-time lane error**, but it is no longer silent in the terminal: it prints the traceback once per error and sets `F.head_error` (`db/h3_head.py:20-24,134-138`). Under `--style toei`, or whenever `GO_HEAD_STRICT` is set, the error is re-raised. Import/light failures use the same `loud` path but do not set `head_error` (`db/h3_head.py:72,98-99`). In the default style the picture can still go off-model if nobody reads stderr or the probe output [S: consequence of the fallback path].
- `audio/mix.mjs:27` treats a missing `out/events.json` as "no picture events"; cues then stay on their own frames. Run `tools/events.py` first.
- `tools/events.py:34-36` keeps the LAST GOOD event list of a shot whose file does not parse; the printed line `kept last good events of <id>` is the only sign.
- `chars/goku_qa.py:1` advertises a `small` mode that does not exist: `python -m chars.goku_qa small` -> `KeyError: 'small'` (run 2026-11-29).

## 4. Caches go stale (no invalidation tool)

- Plate caches are keyed by a hand-bumped version in the file name, never by a hash of code or inputs. Examples: `cache/g3_hold_v%d.npz` (`shots/g3.py:20`), `cache/c4_figs_v8.npz` (`shots/c4.py:158`), `cache/satori_page_<VER>.npz` with `VER = 'v6'` (`db/letters_brush.py:254,257`), `cache/mon_fall_<VER>.npz` (`db/letters_3d.py:469,498`), `land_sky.pano(..., ver=4)` (`db/land_sky.py:88`), drum one-shots `VER = 'g2'` (`audio/inst_drums.mjs:3`).
- **Unversioned** keys: `cache/d1_p4_%02d.npy` (`shots/d1.py:94`), `cache/g1_p1_%02d.npy` (`shots/g1.py:116`), `cache/e1_land1_%s.npy` (`shots/e1.py:20`), `cache/e4_land2_%s.npy` (`shots/e4.py:28`).
- **Cross-shot cache**: `cache/g3_bells_v*.npy` is built by rendering `shots.a2` frames 60-66 (`shots/g3.py:31,39-41`). Editing a2 does not change the g3 key.
- Rule: after changing anything a plate draws, bump the version in the key or delete that file in `cache/`. Effect measured: `tools/still.py g3 60` took 242 s with an empty cache and 11 s with it (setup 227.7 s -> 1.2 s); the two JPEGs were byte-identical.
- Style previews do not rely only on the manual bump rule: `--style toei` / `--style d2` rewrite character-cache paths through `style.key` to `<stem>.<style><ext>` (`db/style.py:35-40`; used in `shots/b5.py:75`, `shots/c4.py:158`, `shots/d6.py:93`, `shots/f1.py:30`). Do not copy those preview files over the default keys. Caches not passed through `style.key` still need the manual bump/delete rule.
- Non-atomic writes: most plate writes are plain `np.save`/`np.savez` (e.g. `db/land_sky.py:98`, `shots/d1.py:94` area). Only `shots/d6.py:63,98`, `db/sumi.py:405,646` and `db/letters_3d.py:501` write cache files to a pid temp file and `os.replace`. `tools/render.py` calls `setup()` in the parent before the Pool (`tools/render.py:45,50`), which fills setup-time caches; per-frame lazy caches (d1, g1) can still be written by two workers at once [S: from the code, no failure observed].

## 5. Why an edited film (new characters, changed script) renders far worse than the original

The engine is a set of hand-made shots, not a template. Each item is a place where the original story is written into code.

| Coupling | Evidence |
|---|---|
| Frame numbers of the story are literals inside each shot (dispatch by local frame, keyframes) | `shots/a1.py:16` (`BELL = (10, 20, 30, 40)`), `shots/a1.py:53` (`ball.ignite(f, BELL)`), `shots/a1.py:70` (keys at 42, 66, 79); `db/letters_brush.py:251,253` (`Satori` stroke `TIMES`, `STAMP = 50`) |
| Shot length is written twice: `film.py` and `Shot.n`; the audio copy of the table is a third | `film.py:2-9`, `shots/a1.py:29`, `audio/cues.mjs:8` |
| Only six bodies exist (goku, vegeta, frieza, piccolo, gohan, kid); a new character name is a `KeyError` | `db/h3_pose.py:40-46` (`CHAR_BODY`), `db/hero3.py:47` (`CHAR_BODY[char]`) |
| Head art is per original character; unknown names fall back to the built-in head with no lane error (a draw-time lane error prints and sets `head_error`) | `db/h3_head.py:81-100` (`lane`), `db/h3_head.py:103` (`DEF_EXPR` for six names), `db/h3_head.py:134-138` (draw-error fallback) |
| Character code is written per shot | `chars/figs_lead.py:1` (Frieza / Vegeta placements per shot id), `chars/goku_awake.py:1` (g3), `chars/goku_break.py:1` (f2), `chars/chibi_memory.py:1` (e3) |
| Plates are painted for the original camera and cached under fixed names (see section 4) | `shots/d1.py:94`, `shots/g1.py:116`, `shots/g3.py:20,31` |
| Seeds are fixed literals, tuned for the original pictures | `shots/g3.py:23` (`default_rng(5)`), `chars/chibi_story.py:490` (seed from the name) |
| Per-shot finishing (`finish` dict) is hand-tuned | `shots/a1.py:30`, `shots/h5.py:9` |
| Sound is composed to the original frames: cue sheet per shot id + local frame, 16 hard-coded silence windows, mix rides at literal film frames | `audio/cues.mjs:8,22`, `audio/mix.mjs:15` (`FRAMES = 2848`), `audio/band.mjs:22` (cut frames) |
| Sound effects snap to picture events by name (regex on `kind` / `note`); renamed events lose their sound | `audio/event_map.mjs:1-3,23` |

Consequence [S]: editing the timeline or cast without also editing these places, bumping caches and re-running `tools/events.py` gives misplaced motion, stale plates, generic heads and sound on the wrong frames. Basis: the table above.

## 6. Small traps

- Two `finish` functions in `db/comp.py` (`:118` and `:206`); the second one wins. A shot's `finish` dict must use the second signature (`bloom, bloom_thr, halation, grain, vig, lift, ca, shoulder, grade, soft, sat`).
- `tools/film.py:2` says shots are rendered "if missing or older than its sources", but the code renders every shot that has a module, every time (`tools/film.py:28-32`). Use `--only`.
- `tools/render.py --range a:b` writes the partial clip to `out/<id>.mkv` unless `--out` is given (`tools/render.py:46-47`); `--assemble` then refuses it (frame count check, `tools/film.py:15-22,35`).
- `tools/render.py:1` documents `--every 1`, but the parser has no such flag (`tools/render.py:42`); passing it exits 2 with `unrecognized arguments: --every 1` (run 2026-11-29).
- Header drift in `audio/`: `audio/voice.mjs:1` says the stems are 116.667 s, but the buffer is `2848 / 24` s = 118.667 s (`audio/voice.mjs:6`); `audio/cues.mjs:1` says it writes `out/cue_list.txt`, but only `audio/mix.mjs:60` writes that file.
- `tools/film.py --assemble` does not exit with ffmpeg's code (`tools/film.py:41`): if an older output file exists it prints `rc <code>` and exits 0; if none exists, `os.path.getsize` raises `FileNotFoundError` before `rc` is printed [S: from the code]; `tools/pops.py` prints `frames 0` and exits 0 when ffmpeg cannot run. Read the printed `rc` / frame count. Seen 2026-11-29 with an ffmpeg copied without its DLLs (`rc 3221225781`, DLL not found).
- `tools/film.py --assemble` exits 1 if any shot is missing or has the wrong frame count, unless env `FORCE` is set (`tools/film.py:35`). With `FORCE` and no `--out`, the incomplete cut overwrites `dist/go.mp4` (default `--out`, `tools/film.py:26`); use `--out dist/preview.mp4` for previews.
- `audio/mix.mjs` refuses stems younger than 15 s or that changed during its initial reads (`stemGuard`, `audio/mix.mjs:80,83`; the scream stem is re-read later, `audio/mix.mjs:90`). Do not render stems while a mix runs; `--unsafe` bypasses (`audio/mix.mjs:1`).
- `db/sumi.py:639` imports `.manga`, which does not exist in `db/`; the function holding it has no caller [S: grep for callers found none].
- Unused legacy copies: `audio/voice_tract_v1.mjs` (no importer found by grep), `audio/v1/` (imported only by `audio/voice_test.mjs`), `db/fig_sdf.py` (only `chars/kid.py` imports it).
- `README.md` lists `--jobs 4`; `tools/film.py` defaults to `--jobs 14` (`tools/film.py:26`) and `tools/render.py` to 5 (`tools/render.py:42`). Each job is a full Python process with its own plates [S].
- Python `hash()` of strings is randomised per process; commit `26f28f9` replaced `hash(who)` with `sum(map(ord, who))` in `chars/chibi_story.py:490` to make the walk stable. Do not use `hash()` for seeds.
