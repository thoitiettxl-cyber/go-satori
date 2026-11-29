# Agent skills for making films with this engine

The source already has everything the original film needed: posed 3-D fighters inked as cels (`db/hero3.py`), places (`db/land*.py`, `db/sky*.py`), energy and impacts (`db/ki*.py`), physical debris and dust (`db/phys*.py`), 274 synthesised sound effects (`audio/sfx_*.mjs`), instruments and a singing/shouting voice (`audio/inst_*.mjs`, `audio/voice_*.mjs`).
What the repo does not carry is the knowledge of how the original uses them. The author's workbench was git-ignored (`.gitignore`: `tools/*`, `docs/`, `ref/`). Gone with it: `tools/h3_qa.py h3_strip.py h3_contact.py h3_poses.py h3_small.py h3_hero.py`, named at `db/hero3.py:30`, plus `tools/phys_qa.py`, `tools/voice_score.py` and `tools/voice_diction.py`. These skills put that knowledge back as recipes an agent can follow. They are not a locked pipeline: each one points at the real code and says what "good" means in numbers.

| skill | use it when |
|---|---|
| [`go-film-brief-to-shots`](go-film-brief-to-shots/SKILL.md) | you get a brief ("two fighters on a ring, 30 s") and must turn it into a timeline and shot files |
| [`go-character-design`](go-character-design/SKILL.md) | you add or re-dress a fighter, pick expressions/hair, or need a reference sheet |
| [`go-scene-and-camera`](go-scene-and-camera/SKILL.md) | you need a place (an arena), a camera move, light that matches, or energy/impact effects |
| [`go-fight-choreography`](go-fight-choreography/SKILL.md) | you stage blows, blocks, throws: timing, contacts, smears, hit-stop, impact frames |
| [`go-sound-and-music`](go-sound-and-music/SKILL.md) | you need the soundtrack of a new film: effects on the picture's frames, shouts, a score |
| [`go-render-and-qa`](go-render-and-qa/SKILL.md) | you render, assemble, and must prove the result is as good as the original |

Order for a new film: brief-to-shots → character-design → scene-and-camera → fight-choreography → render-and-qa (probe) → sound-and-music → render-and-qa (film). The worked example in all of them is `go-fight-choreography/templates/duel_shot.py`: one 80-frame duel on a tiled ring, rendered and passed through the same QA.

Environment (all skills): `uv sync` once, then `uv run python ...`. ffmpeg comes from `.mm/env/bin` if it exists, else from PATH (`tools/film.py:7-8`). Windows notes: `docs/DEVELOPMENT.md`. Node 24+ for sound.
