# Development

Tags: no tag = run on 2026-11-29 from the worktree root with the exit code shown. `[?]` = not run, reason given.
Host of those runs: Windows 11 x86_64, Git Bash, 12 cores, 16 GB RAM, Python 3.12.12 (uv), Node 24.13.0, ffmpeg N-121623 (`C:/ffmpeg/bin`). The author's platform is macOS [S: `README.md` Build note on pycairo and macOS wheels].

## Requirements

- Python 3.12 with numpy, opencv, pycairo, scipy, Pillow, numba, soundfile (`README.md` Build). ffmpeg + ffprobe at `.mm/env/bin/` (the tools call that path, `tools/film.py:7`, `tools/render.py:8`).
- Node 24 or newer for `audio/` (`README.md`); no npm install, there is no `package.json`.
- Disk: caches and outputs are large. Measured: `cache/g3_hold_v3.npz` 99.5 MB, `out/h5.mkv` (60 frames) 21.7 MB, each `out/stems/vox_*.wav` 45.6 MB.
- No secrets, accounts, network services or environment files are needed (no `.env*` in the repo; no network code: grep for `import urllib|requests|socket|http` and `fetch(` in `audio chars db shots tools` finds nothing; the word "socket" in `chars/` means the eye socket).

## Setup

macOS / Linux, as the README says (`README.md` Build) [?] not run here (no micromamba on this host):

```bash
micromamba create -y -p .mm/env -c conda-forge python=3.12 numpy opencv pycairo scipy pillow numba ffmpeg pysoundfile
```

Windows, used for every run in these docs (writes only inside the git-ignored `.mm/`; no repo file changes):

```bash
uv venv --python 3.12 .mm/env
uv pip install --python .mm/env/Scripts/python.exe numpy opencv-python pycairo scipy pillow numba soundfile
mkdir -p .mm/env/bin
cp .mm/env/Scripts/python.exe .mm/env/bin/python.exe
cp "$(command -v ffmpeg)" "$(command -v ffprobe)" .mm/env/bin/
export PYTHONUTF8=1
```

Exit 0, 3 s with a warm uv cache (first download about 27 s). Versions installed: numpy 2.5.5, opencv 5.1.0, pycairo 1.29.2, scipy 1.18.1, Pillow 13.0.0, numba 0.68.1, soundfile 0.14.0. Windows appends `.exe`, so the tools' `.mm/env/bin/python` and `.mm/env/bin/ffmpeg` resolve.

## Run log (all from the repo root, `P=.mm/env/bin/python` (then call it as `$P`), `PYTHONUTF8=1`)

| Step | Command | Result |
|---|---|---|
| One still | `$P tools/still.py g3 60` | exit 0; 242 s with empty `cache/` (setup 227.7 s), 11 s warm; writes `qa/g3/f0060.jpg`, `cache/g3_*` |
| One shot via the batch tool | `$P tools/film.py --only h5 --jobs 4` | exit 0, 151 s; `out/h5.mkv` (60 frames); `cache/satori_page_v6.npz` |
| Picture events | `$P tools/events.py` | exit 0, 34 s; `out/events.json`, 694 events. Without `PYTHONUTF8=1`: exit 1 (`UnicodeDecodeError`, `tools/events.py:7`) |
| Score | `node audio/make_score.mjs` | exit 0, <1 s; rewrites tracked `audio/score.json` (identical bytes) |
| Voices | `VOUT=out/stems/ node audio/voice.mjs --jobs 3` | exit 0, 478 s; 7 `out/stems/vox_*.wav`. README form without `VOUT` fails on Windows (`docs/GOTCHAS.md` section 2) |
| Wordless voices | `node audio/voice_wordless.mjs` | exit 1, 47 s: `ENOENT ... 'C:\C:\Users\...\vox_wordless.wav.part'` (`audio/voice_wordless.mjs:46`, `.pathname` path). See below for the test-only shim |
| Band | `node audio/band.mjs all` | exit 0, 753 s; 10 `out/stems/band_*.wav` + `out/band_mix.wav`; fills `cache/band/` |
| Mix | `node --expose-gc audio/mix.mjs` | exit 0, 309 s without the wordless stem, 379 s with it; `out/soundtrack.wav` -14.05 LUFS integrated, true peak -1.15 dBTP; also `out/sfx_only.wav`, `out/stems_sfx/`, `out/mix_report.txt`, `out/cue_list.txt` |
| Assemble | `FORCE=1 $P tools/film.py --assemble --crf 16` (then again with `--out dist/preview.mp4`, which left `dist/go.mp4` unchanged by md5; `dist/go.en.srt` is rewritten either way, `tools/srt.py:12`) | exit 0, 27 s with `FORCE=1` (only h5 was rendered, so `check` listed 40 missing shots): `dist/go.mp4` 10.8 MB = 108 video frames (h5 + 48 padded), AAC 118.666 s, 79 subtitle lines in `dist/go.en.srt`. Without `FORCE` it exits 1 while shots are missing (`tools/film.py:34`) |
| Film QA | `$P tools/pops.py dist/go.mp4` | exit 0, 1 s; `frames 108`, nothing flagged |
| Full picture | `$P tools/film.py --jobs 4` | [?] not run: 41 shots; first-run plate painting alone took 228 s for g3, so a full render was out of the time budget |

Test-only Windows shim for `voice_wordless.mjs` (not in the repo, does not change repo code): a module loaded with `node --import <shim>.mjs` that strips the leading `/` from `/C:/...` paths passed to `fs` (file kept outside the repo; 6 lines patching `fs.writeFileSync`, `openSync`, `renameSync`, `mkdirSync`, `existsSync`, `readFileSync`, `statSync`, `unlinkSync`). With it, `node --import file:///<abs path>/winpath-shim.mjs audio/voice_wordless.mjs` exited 0 in 45 s and wrote `out/stems/vox_wordless.wav`. Only a test aid: the clean fix is in code (`fileURLToPath`), which is out of scope for a docs change.

## Environment variables

| Name | Read at | Meaning |
|---|---|---|
| `PYTHONUTF8=1` | Python itself | needed on Windows for `tools/events.py` (files are read with the locale encoding, `tools/events.py:7`) |
| `FORCE` | `tools/film.py:34` | assemble even if shots are missing or short |
| `NUMBA_NUM_THREADS` | `tools/render.py:4` (default 2 per worker) | numba threads per render worker |
| `GO_NOFIG` | `db/storm.py:11` | disable the `shots/<id>_fig.py` hook layers (frames come out without those figures) |
| `BD_FAST` | `shots/d2.py:12`, `shots/g1.py:11` | cheap draft backdrops in d2 and g1; not the final look |
| `VOUT` | `audio/voice.mjs:88,90`, `audio/voice_cut.mjs:4` | output folder for voice stems (needs a trailing `/` in `voice.mjs`); also skips `out/vocal_dry.wav` |
| `VL` | `audio/voice.mjs:20,44,46` | comma list of score line ids to sing (others silent) |
| `SEED`, `OCT`, `EQ` | `audio/voice_lines.mjs:8` | QA line renders |
| `EQ`, `DRY` | `audio/voice_test.mjs:16` | QA phrase renders |

## Debugging

- Draw one frame without the film finish: `$P tools/still.py <id> <f> --raw`; crop at 1:1 with `--crop x,y[,w,h]`.
- Compare many frames: `$P tools/look.py qa/look.jpg h5:10 h5:40 --cols 2` (exit 0, 19 s); any `id:frame` tokens work (`tools/look.py:1`).
- A shot that will not import: `$P -c "import shots.<id>"` from the repo root shows the traceback (`import shots.h5`: exit 0, 4 s); `tools/film.py` only prints the last 600 characters of stderr (`tools/film.py:31`).
- Stale picture after a code change: delete the shot's files in `cache/` or bump the version in the key (`docs/GOTCHAS.md` section 4).
- Sound problems: read `out/mix_report.txt` and `out/cue_list.txt` written by `audio/mix.mjs`.

## Common setup failures

| Symptom | Cause | Fix |
|---|---|---|
| `FileNotFoundError` for `.mm/env/bin/ffmpeg` or `python` | env not at the hard-coded path | create `.mm/env/bin/` as above |
| `UnicodeDecodeError: 'charmap' codec` in `tools/events.py` | Windows locale encoding | `export PYTHONUTF8=1` |
| `ENOENT ... C:\C:\...` from `audio/voice*.mjs` | `URL.pathname` used as a path on Windows | `VOUT=out/stems/` for `voice.mjs`; no flag exists for `voice_wordless.mjs` |
| QA script exits 0 but no image | `qa/<lane>/` missing, `cv2.imwrite` failure ignored | `mkdir -p qa/<lane>` |
| `micromamba: command not found` | not installed | install micromamba (README link) or use the uv route |
