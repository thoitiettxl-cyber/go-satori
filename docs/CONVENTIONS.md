# Conventions (observed in code, HEAD `26f28f9`)

Tags: no tag = checked by reading the cited line or by grep on 2026-11-29. `[S]` = inference. There is no linter, formatter or style config in the repo (`git ls-files` shows no `pyproject.toml`, `package.json`, `.editorconfig`, lint or test config). Match the surrounding file.

## Code shape

- Dense one-line statements joined with `;`, short local names (`f` = local frame, `s` or `self`, `im`, `cam`). Example: `tools/render.py:23`, `audio/mix.mjs:15`. Do not reformat a file you touch; keep the diff small.
- Every module starts with a docstring or `//` header that says what it is, how to run it and what it writes. Examples: `tools/render.py:1`, `tools/events.py:1-2`, `audio/mix.mjs:1-3`, `audio/cues.mjs:1-5`. Shot docstrings describe the shot frame by frame (e.g. `shots/a1.py:1-2`). Keep these headers true when behaviour changes.
- Python constants for the whole film live in `film.py` and `db/__init__.py:2-7`; images are float32 RGB 0..1 (may exceed 1 before finishing), layers are premultiplied RGBA (`db/comp.py:7` `over`). Hex colours go through `rgb('#...')` from `db/paint.py`.

## Imports

- Shots and characters import absolute from the package root: `from db import W, H, comp` and `from chars.kid import Kid` (`shots/a1.py:4,11`), so scripts must run with the repo root on `sys.path`; the tools insert it (`tools/render.py:3`, `tools/still.py:5`).
- Inside `db/` the modules import relatively, often with `*`: `from .ki_core import *` (`db/ki_aura.py:2`).
- Façade modules re-export a family: `db/ki.py`, `db/phys.py`, `db/sky.py`, `db/land.py`, `db/hero3.py`.
- Sound: ES modules (`.mjs`), only `node:` built-ins (`audio/voice.mjs:2-3`), no `package.json`. Entry scripts guard with `process.argv[1].endsWith('<name>.mjs')` (`audio/cues.mjs:96`, `audio/voice.mjs:84`).

## Randomness and determinism

- Always a seeded local generator: `np.random.default_rng(<literal or literal + frame>)` (319 occurrences in `shots/`, `chars/`, `db/` by grep; e.g. `shots/g3.py:23`, `db/comp.py:162`). No `import random`, `np.random.seed` or seeded `Math.random` in the code; `Math.random` appears only to name a temp file (`audio/inst_core.mjs:184`).
- Never seed from Python `hash()` (randomised per process): commit `26f28f9` removed `hash(who)` from `chars/chibi_story.py:490`.
- Measured: `tools/still.py g3 60` gives a byte-identical JPEG on two runs (md5 `006ddc26...`).

## Caching

- Static plates go to `cache/` as float16 `.npy`/`.npz`, loaded and cast to float32. The key carries a hand-bumped version: `shots/g3.py:20,31`, `db/letters_brush.py:254,257`, `audio/inst_drums.mjs:3`. Bump it whenever you change what the plate draws (see `docs/GOTCHAS.md` section 4).
- Safe write pattern (use it for new caches): write `<path>.<pid>.npz`, then `os.replace` (`db/sumi.py:405`, `shots/d6.py:63`). Voice stems use `.part` + `renameSync` (`audio/voice.mjs:89`); band stems are written in place (`audio/band.mjs:172`).

## Errors and logging

- Almost no error handling: failures raise and the process exits non-zero. Exceptions to know: `db/h3_head.py:63,89-90` (returns `None`), `tools/events.py:8,14-16` (keeps going on a broken shot file).
- No `logging` module. Tools `print` one summary line per unit (`tools/render.py:29`, `tools/film.py:31`, `tools/still.py:21`); shots almost never print (3 `print(` in `shots/*.py`). Audio uses `console.log` and mirrors the mix log to `out/mix_report.txt` (`audio/mix.mjs` header line 3).
- Audio data errors `throw new Error(...)` (`audio/sfx_core.mjs:7,14`).

## Naming

- Shot ids are scene letter + number, `a1` .. `h5` (`film.py:2-9`); file `shots/<id>.py`, hook `shots/<id>_fig.py`, caches `cache/<id>_<what>_v<N>.*`, QA stills `qa/<id>/fNNNN.jpg` (`tools/still.py:16,26`).
- Character modules: `chars/<char>[_part].py` (`goku_head.py`, `kid_hands.py`), family prefix `chibi_*`. QA drivers: `chars/goku_qa.py`, `chars/chibi_test.py`, `db/ki_qa.py`.
- Sound: `inst_*` instruments, `sfx_*` effects, `voice_*` singer; score line ids are the shot id plus a letter (`audio/voice_style.mjs`).

## Commits and PRs (from history; only 2 commits exist)

- Subjects are a plain English sentence, no Conventional Commit prefix: "GO: the code", "Stable seed for the storybook walk; correct shot count" (`git log`).
- Both carry the trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- One logical change per commit; `26f28f9` fixed code and the README number it affected in the same commit.
- No PR template, CI or branch rules in the repo (no `.github/`). The default branch is `main` (`gh repo view`). [?] Owner's preferred commit style for future work is not written anywhere.
