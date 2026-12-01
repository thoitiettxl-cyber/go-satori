# Testing and verification

Tags: no tag = run on 2026-11-29 in the worktree root (Windows 11, Git Bash, Python 3.12.12 in `.mm/env` built with `uv`, Node 24.13.0, ffmpeg N-121623) unless said otherwise. `[?]` = not run.
`$P` below means `.mm/env/bin/python` (set `P=.mm/env/bin/python` once in the shell) (see `docs/DEVELOPMENT.md` for how that env was built on Windows). On Windows set `P=.mm/env/Scripts/python.exe` instead; no `PYTHONUTF8` needed.

## Strategy: there are no automated tests

- No test framework, test directory, CI or coverage exists (`git ls-files`: no `test_*.py`, no `pytest`/`unittest` imports, no `.github/`). The files named `*test*` (`chars/chibi_test.py`, `audio/voice_test.mjs`) are manual render drivers, not assertions.
- Verification is visual and auditory: render stills or a shot and look; render stems and read the reports. The only built-in assertions are `film.py:13` (timeline is contiguous, ends at 2800), `tools/still.py:19` (frame shape), the frame-count check in `tools/film.py:15-22`, the NaN guards in `audio/band.mjs:172` and `audio/voice.mjs:89`, and the music checks printed by `audio/make_score.mjs` and `audio/band.mjs check`.
- Because outputs are deterministic (same JPEG md5 on two runs of `tools/still.py g3 60`), a before/after comparison of the same frame is a valid regression check.

## Checks by kind

| What you changed | Check | Run result (2026-11-29) |
|---|---|---|
| Any shot / `db/` / `chars/` drawing | `$P tools/still.py <id> <f> [f ...]` -> `qa/<id>/fNNNN.jpg`; `--sheet` or `--strip a:b:step` for motion; `--raw` skips finishing | `tools/still.py g3 60`: exit 0, 242 s cold cache, 11 s warm; `h5 --strip 20:26:2`: exit 0, 29 s; `h5 30 --raw --crop 100,100`: exit 0, 10 s |
| A whole shot | `$P tools/render.py <id> --jobs 4`, or `$P tools/film.py --only <id> --jobs 4`; then `ffprobe -count_packets` must equal `film.LEN[id]` | `tools/film.py --only h5 --jobs 4`: exit 0, 151 s, `out/h5.mkv` 60 frames 1920x1080 yuv444p |
| Goku lane (`chars/goku_*`) | `$P -m chars.goku_qa sheet` (also `hands`) -> `qa/goku/<mode>.jpg` | `sheet`: exit 0, 36 s; `hands`: exit 0, 62 s. `small`: exit 1, `KeyError` (mode listed in the docstring but missing) |
| Chibi family (`chars/chibi_*`) | `mkdir -p qa/chibi && $P chars/chibi_test.py <mode>`; modes in the `if k == ...` chain of `chars/chibi_test.py` (`line`, `walk`, `dragon`, `parade`, `stick <who> <f>`, ...) | `line`: exit 0, 5 s; `stick goku 9`: exit 0, 6 s; writes nothing unless `qa/chibi/` exists (see `docs/GOTCHAS.md` section 3) |
| Ki effects (`db/ki*`) | `mkdir -p qa/ki && $P -m db.ki_qa <mode>` (modes in `db/ki_qa.py`, e.g. `aura`) | `aura`: exit 0, 26 s; same `qa/ki/` caveat |
| `Shot.EVENTS` | `$P tools/events.py` -> `out/events.json`; it prints shots with events, draft count, event total | exit 0, 34 s: 41 shots with events, 0 draft, 694 events. Re-run after the UTF-8 fix without `PYTHONUTF8`: exit 0, identical md5 |
| Score (`audio/make_score.mjs`) | `node audio/make_score.mjs`; read the `!!` lines and `problems N`; then `git diff --stat audio/score.json` | exit 0, <1 s, `problems 5`, file byte-identical to HEAD |
| Band harmony vs score | `node audio/band.mjs check` (prints non-chord tones longer than 0.34 s) | exit 0, 1 s, "60 non-chord tones longer than 0.34 s" (a report, not a failure) |
| Effects library | `node audio/sfx_lib.mjs list` (names + level + description); `node audio/sfx_lib.mjs one NAME out.wav '{"seed":2}'` to audition | `list`: exit 0, 274 effects. `one star_ignite out/x.wav '{"seed":2}'`: exit 0, <1 s |
| Effects measurement | `node audio/sfx_measure.mjs [--csv out/sfx_measure.csv] [--only a,b]` | `--only star_ignite,glass_dark --csv out/sfx_measure.csv`: exit 0, 2 s |
| Spectrogram of a window | `mkdir -p qa/sfx && node audio/sfx_spec.mjs out/sfx_only.wav qa/sfx/x.png c4:796:900` (needs `out/sfx_only.wav` from the mix) | `... h5:2740:2800`: exit 0, 1 s, PNG written |
| Finished film | `$P tools/pops.py dist/go.mp4` (one-frame flashes, frozen runs, near-black/white frames); `$P tools/look.py out.jpg --film 24` | `pops.py`: exit 0 on the h5-only `dist/go.mp4` (108 frames, nothing flagged). `look.py qa/look.jpg h5:10 h5:40 --cols 2`: exit 0, 19 s; `look.py --film` [?] |
| GPU finishing (`db/gpu.py`) and SDF raymarch (`db/h3gpu.py`, also `python -m db.h3gpu check`) and ki level-fields (`db/kigpu.py`, `python -m db.kigpu check`)) | `$P -m db.gpu check` (op-by-op and finish parity vs the CPU path, synthetic frame) and `$P -m db.gpu bench`; fallback check: `GO_NOGPU=1` makes the dispatcher identical to the CPU path | `check` 2026-12-01 RTX 3050: exit 0, all ops max diff <= 1.2e-4, finish max 1.3e-4, to8 chain 0 px off by >1. Real frames: h5 f30 max 9.3e-5 (chain 85/6.2M px off by 1), g3 f40 max 5.9e-5 (19 px by 1) |
| GPU compositing residency (`GA` in `db/gpu.py`) and sea cast/shading (`db/seagpu.py`, `python -m db.seagpu check`) | `$P -m db.seagpu check` (cast parity vs numba reference + timing on the c4 sea state); frame parity: dump raw frames both paths and compare (script pattern in `PROGRESS.md` round 2) | 2026-12-01 RTX 3050: sea cast fp64-exact (max <= 9.3e-10, xor 0, 41.8x); c4 f30 and f45 (ring active) raw frames BIT-IDENTICAL cpu-vs-gpu; g7 f42 ship-chain SSIM 0.999994 |
| Optional `--style d2` shot comparison | render original and d2 with `--diag`, then `$P tools/d2_compare.py <original>.mkv <d2>.mkv --diag-a DIR --diag-b DIR --cuts <frames after cuts> --out DIR` | g7 run on 2026-11-30: both renders exit 0 (original 821 s, d2 756 s); compare exit 0; flicker ratio .946, strict part-pop gate failed. Details `look/goku_d2/README.md` |

## Adding a check

- Unit-style test of a pure function: there is no test folder. Keep the script outside the repo (e.g. `~/tmp/test_x.py`), use plain `assert`, and run it from the repo root with the root on the path: `PYTHONPATH=. $P ~/tmp/test_x.py`. Example run on 2026-11-29: a test of `db.comp.to8` (shape, uint8, range, same output for the same `f`, different dither for another `f`) printed `ok`, exit 0. Commit a test file only if the owner asks for a test folder.

- New shot or drawing: there is no harness to extend; render the affected frames with `tools/still.py` before and after and compare (md5 for "no change intended", eyes for intended changes). Keep the before image outside `qa/` if you will overwrite it.
- New QA mode: follow the existing pattern, a branch on `sys.argv[1]` that calls `comp.save('qa/<lane>/<name>.jpg', ...)` (`chars/chibi_test.py:15`). Create the folder first (`os.makedirs`), because `db.comp.save` does not and does not report failure (`db/comp.py:167-169`).
- New sound effect: `def('name', {...}, fn)` in an `audio/sfx_<N>.mjs` (duplicate names throw, `audio/sfx_core.mjs:7`), then `node audio/sfx_lib.mjs list` must show it.

## Skipped or flaky

- No skipped tests (there are none). Known non-deterministic source fixed in `26f28f9` (`hash()` seed). No flaky behaviour was observed in the runs above. Concurrent cache writes by Pool workers are a theoretical race ([S], `docs/GOTCHAS.md` section 4).
