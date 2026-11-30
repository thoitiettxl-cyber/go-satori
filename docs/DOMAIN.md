# Domain terms

| Term | Meaning here | Evidence |
|---|---|---|
| shot id | scene letter + number, `a1` .. `h5`; 8 scenes, 41 shots | `film.py:2-9` |
| local frame `f` | frame inside a shot, `0 .. n-1`; film frame = `film.START[id] + f` | `tools/events.py:41` |
| beat / bar | 10 / 40 frames at 144 BPM and 24 fps; 70 bars = 2800 frames | `film.py:1`, `db/__init__.py:4-7` |
| eighth | score time unit, 5 frames = 0.2083 s | `audio/make_score.mjs:2`, `tools/srt.py:4` |
| plate | a cached static picture (background, figure pose) in `cache/` | `db/land.py:3` |
| cel | an inked drawing layer drawn with PyCairo | `db/ink.py:117` (`Cel`) |
| lane | one character's drawing code path (`h3_head.lane`, "Goku lane") | `db/h3_head.py:81`, `chars/goku_qa.py:1` |
| hook | optional `shots/<id>_fig.py` loaded by `db.storm.hook` (`c4_fig` is imported directly instead) | `db/storm.py:9-12`, `shots/c4.py:21` |
| finish | the film look applied to every frame (bloom, grain, vignette...) | `db/comp.py:206` |
| `EVENTS` | picture events a shot announces to the sound side | `tools/events.py:1-2` |
| cue | `[local frame, effect, options]` in the cue sheet | `audio/cues.mjs:1-5` |
| stem | one rendered audio part (`vox_*`, `band_*`, `sfx_*`) in `out/stems*/` | `audio/mix.mjs:2-3` |
| match circle | the recurring centre `(960, 486)` radius ~208 px shared by several shots | `shots/a1.py:53`, `db/sky.py:5` |
| 吾 / 悟 (go) | "I" / "awaken"; the title idea | `README.md` |
