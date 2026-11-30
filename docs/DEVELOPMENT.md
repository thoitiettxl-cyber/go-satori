# Development

Tags: dated command results are historical runs from 2026-11-29/30 with the exit code shown; file/layout facts touched by this refresh were checked against main `efb4e73` on 2026-11-30. `[?]` = not run, reason given.
Host of the original runs: Windows 11 x86_64, Git Bash, 12 cores, 16 GB RAM, Python 3.12.12 (uv), Node 24.13.0, ffmpeg N-121623 (`C:/ffmpeg/bin`). The author's platform is macOS [S: `README.md` Build note on pycairo and macOS wheels]. This refresh did not re-run render or audio compute.

## Requirements

- Python 3.12 with numpy, opencv, pycairo, scipy, Pillow, numba, soundfile (`README.md` Build). ffmpeg + ffprobe at `.mm/env/bin/`, or on `PATH` when that folder does not exist (`tools/film.py:7-8`, `tools/render.py:9`).
- Node 24 or newer for `audio/` (`README.md`); no npm install, there is no `package.json`.
- Disk: caches and outputs are large. Measured: `cache/g3_hold_v3.npz` 99.5 MB, `out/h5.mkv` (60 frames) 21.7 MB, each `out/stems/vox_*.wav` 45.6 MB.
- No secrets, accounts, network services or environment files are needed by the original film pipeline after setup (no `.env*` in the repo; grep for `import urllib`, `requests`, `import http` and `fetch(` in `audio chars db shots tools` finds nothing; the `socket` hits in `chars/` and `db/head3.py` are the eye-socket parameter, not networking).

## Setup

macOS / Linux, as the README says (`README.md` Build) [?] not run here (no micromamba on this host):

```bash
micromamba create -y -p .mm/env -c conda-forge python=3.12 numpy opencv pycairo scipy pillow numba ffmpeg pysoundfile
```

uv project (any OS, used by `.agents/skills/`): `uv sync` creates `.venv` from `pyproject.toml` / `uv.lock` (the same libraries; OpenCV is `opencv-python-headless` there), then run every tool as `uv run python tools/<tool>.py ...`. `.venv` is not in `.gitignore` at `efb4e73`; leave it untracked. Reported exit 0, about 10 s on a warm cache in the skill runs (2026-11-30); not re-run for this docs refresh. ffmpeg and ffprobe still prefer `.mm/env/bin` when it exists, otherwise `PATH` (`tools/film.py:7-8`). Only verified on Windows: pycairo publishes Windows wheels only, so on macOS/Linux `uv sync` builds it from source and needs the Cairo headers plus a compiler (`brew install cairo pkg-config`, or `apt install libcairo2-dev pkg-config python3-dev build-essential`) [?]. The micromamba line above avoids that.

Windows, used for the runs in these docs (writes only inside the git-ignored `.mm/`; ffmpeg and ffprobe must be on `PATH`):

```bash
uv venv --python 3.12 .mm/env
uv pip install --python .mm/env/Scripts/python.exe numpy opencv-python pycairo scipy pillow numba soundfile
P=.mm/env/Scripts/python.exe
```

Exit 0, 3 s with a warm uv cache (first download about 27 s). Versions installed: numpy 2.5.5, opencv 5.1.0, pycairo 1.29.2, scipy 1.18.1, Pillow 13.0.0, numba 0.68.1, soundfile 0.14.0. No `bin/` copies and no `PYTHONUTF8` are needed since the portability fix (2026-11-29, re-verified without them).

## Run log (all from the repo root; first runs used `.mm/env/bin/` copies + `PYTHONUTF8=1`, re-runs after the fix used `P=.mm/env/Scripts/python.exe` with neither)

| Step | Command | Result |
|---|---|---|
| One still | `$P tools/still.py g3 60` | exit 0; 242 s with empty `cache/` (setup 227.7 s), 11 s warm; writes `qa/g3/f0060.jpg`, `cache/g3_*` |
| One shot via the batch tool | `$P tools/film.py --only h5 --jobs 4` | exit 0, 151 s; `out/h5.mkv` (60 frames); `cache/satori_page_v6.npz` |
| Picture events | `$P tools/events.py` | exit 0, 34 s; `out/events.json`, 694 events. After the UTF-8 fix, without `PYTHONUTF8`: exit 0, 19 s, same md5. Before the fix it exited 1 (`UnicodeDecodeError`) |
| Score | `node audio/make_score.mjs` | exit 0, <1 s; rewrites tracked `audio/score.json` (identical bytes) |
| Voices | `node audio/voice.mjs --jobs 2` | after the fix: exit 0, 587 s, 7 `out/stems/vox_*.wav` + `out/vocal_dry.wav`; 6 stems md5-identical to the earlier `VOUT` run, `vox_kids` within 8.9e-8 (see `docs/GOTCHAS.md` section 2). Earlier: `VOUT=out/stems/ ... --jobs 3` 478 s |
| Wordless voices | `node audio/voice_wordless.mjs` | after the fix: exit 0, 43 s, md5 identical to the earlier shim run. Before: exit 1, `ENOENT ... 'C:\C:\...\vox_wordless.wav.part'` |
| Cut a stem window | `node audio/voice_cut.mjs out/vcut lead:100:300:t1` | exit 0, <1 s, `out/vcut/t1.wav` |
| Band | `node audio/band.mjs all` | exit 0, 753 s; 10 `out/stems/band_*.wav` + `out/band_mix.wav`; fills `cache/band/` |
| Mix | `node --expose-gc audio/mix.mjs` | exit 0, 309 s without the wordless stem, 379 s with it; `out/soundtrack.wav` -14.05 LUFS integrated, true peak -1.15 dBTP; also `out/sfx_only.wav`, `out/stems_sfx/`, `out/mix_report.txt`, `out/cue_list.txt` |
| Assemble | `FORCE=1 $P tools/film.py --assemble --crf 16` (then again with `--out dist/preview.mp4`, which left `dist/go.mp4` unchanged by md5; `dist/go.en.srt` is rewritten either way, `tools/srt.py:12`) | exit 0, 27 s with `FORCE=1` (only h5 was rendered, so `check` listed 40 missing shots): `dist/go.mp4` 10.8 MB = 108 video frames (h5 + 48 padded), AAC 118.666 s, 79 subtitle lines in `dist/go.en.srt`. Without `FORCE` it exits 1 while shots are missing (`tools/film.py:35`) |
| Film QA | `$P tools/pops.py dist/go.mp4` | exit 0, 1 s; `frames 108`, nothing flagged |
| Full picture | `$P tools/film.py --jobs 4` | [?] not run: 41 shots; first-run plate painting alone took 228 s for g3, so a full render was out of the time budget |

Re-runs after the portability fix, without `.mm/env/bin/`, `PYTHONUTF8` or `VOUT`: `tools/srt.py` exit 0 (same md5 of `dist/go.en.srt`); `tools/film.py --only h5 --jobs 4` exit 0, 130 s, decoded video md5 identical; `FORCE=1 ... --assemble --crf 16 --out dist/preview.mp4` exit 0, 27 s, file md5 identical to the earlier cut; `tools/pops.py` exit 0; `tools/look.py qa/look.jpg h5:10 h5:40 --cols 2` exit 0, same md5; `tools/look.py qa/look_film.jpg --film 24` exit 0, 5 s. Second layout, `.exe` copies in `.mm/env/bin/` (ffmpeg.exe, ffprobe.exe and their DLLs) with ffmpeg removed from `PATH`: `tools/pops.py`, `--assemble --out dist/preview.mp4` (same md5), `tools/render.py h5 --range 0:4 --out <tmp>` and `tools/look.py --film 24` all exit 0.

## Environment variables

| Name | Read at | Meaning |
|---|---|---|
| `FORCE` | `tools/film.py:35` | assemble even if shots are missing or short |
| `NUMBA_NUM_THREADS` | `tools/render.py:5` (default 2 per worker) | numba threads per render worker |
| `GO_NOFIG` | `db/storm.py:11` | disable the storm-loaded `shots/<id>_fig.py` hook layers (d4, e1, e2, h3); it does not remove `shots/c4_fig.py`, which `shots/c4.py:21` imports directly |
| `GO_HEAD_STRICT` | `db/h3_head.py:20-24` | re-raise head-lane errors instead of drawing the built-in fallback head (`--style toei` is strict even without it) |
| `BD_FAST` | `shots/d2.py:12`, `shots/g1.py:11` | cheap draft backdrops in d2 and g1; not the final look |
| `VOUT` | `audio/voice.mjs:88,90`, `audio/voice_cut.mjs:4` | output folder for voice stems (needs a trailing `/` in `voice.mjs`); also skips `out/vocal_dry.wav` |
| `VL` | `audio/voice.mjs:20,44,46` | comma list of score line ids to sing (others silent) |
| `SEED`, `OCT`, `EQ` | `audio/voice_lines.mjs:8` | QA line renders |
| `EQ`, `DRY` | `audio/voice_test.mjs:16` | QA phrase renders |

## Debugging

- Draw one frame without the film finish: `$P tools/still.py <id> <f> --raw`; crop at 1:1 with `--crop x,y[,w,h]`.
- Compare many frames: `$P tools/look.py qa/look.jpg h5:10 h5:40 --cols 2` (exit 0, 19 s); any `id:frame` tokens work (`tools/look.py:1`).
- A shot that will not import: `$P -c "import shots.<id>"` from the repo root shows the traceback (`import shots.h5`: exit 0, 4 s); `tools/film.py` only prints the last 600 characters of stderr (`tools/film.py:32`).
- Stale picture after a code change: delete the shot's files in `cache/` or bump the version in the key (`docs/GOTCHAS.md` section 4).
- Sound problems: read `out/mix_report.txt` and `out/cue_list.txt` written by `audio/mix.mjs`.

## Common setup failures

| Symptom | Cause | Fix |
|---|---|---|
| `FileNotFoundError` for `ffmpeg` / `ffprobe` | no `.mm/env/bin/` and not on `PATH` | put ffmpeg on `PATH` (Windows) or create the env as the README says |
| `UnicodeDecodeError: 'charmap' codec` in new Python code | `open()` of a text file without `encoding='utf-8'` | add the encoding (`docs/GOTCHAS.md` section 2) |
| QA script exits 0 but no image | `qa/<lane>/` missing, `cv2.imwrite` failure ignored | `mkdir -p qa/<lane>` |
| `micromamba: command not found` | not installed | install micromamba (README link) or use the uv route |
