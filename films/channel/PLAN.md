# XAY KENH YOUTUBE — 16 BUOC THUC TE — film plan

Educational motion-comic fan film, 320 s, built 100% procedurally in the
go-satori engine. Design source of truth: `design.json` (this directory).
Narration source of truth: `narration.json` (keys `y1`..`y16`).

## 1. Research synthesis

Content is a 16-chapter walkthrough of building a YouTube channel, ordered the
way a real creator meets the questions:

1. **y1 intro** — why first videos stall: unanswered basic questions, not gear.
2. **y2 audience** — define one specific viewer (age, problem, when they watch).
3. **y3 channel promise** — one short sentence: what / for whom / what they get;
   narrow promises are keepable; a unique angle beats a topic.
4. **y4 title + thumbnail** — short accurate titles, keyword first; simple
   one-idea thumbnails readable on a phone; sketch both before shooting.
5. **y5 first 30 s** — the promise is tested immediately; YouTube Studio has a
   dedicated "still watching after 30 s" metric; cut long intros.
6. **y6 retention** — read the retention curve; dips = rambling, spikes = best
   or most confusing moment; don't guess, scrub the exact second.
7. **y7 production pipeline** — fixed steps with small checklists, time every
   step; process beats inspiration.
8. **y8 sustainable schedule** — per YouTube's own guidance: the best schedule
   fits creator and audience including health; 1/week for a year beats
   3/week for a month; announce changes ahead.
9. **y9 reading analytics calmly** — wait >= 1 day for CTR, 1–2 more days for
   retention; public views now include estimated TV co-viewing so they're hard
   to compare; watch time + retention in Studio are the trustworthy rulers.
10. **y10 test & fix** — up to 3 titles/thumbnails per video; the winner is the
    highest *watch time*, not CTR; start with old videos; change one variable.
11. **y11 community** — reply to nearly every early comment (small-channel
    advantage); ask one specific question; repeated comments = next videos.
12. **y12 trust & authenticity** — honest titles, disclosed sponsors, declared
    AI use for realistic content; no revenue sharing for mass-produced
    template content without original perspective; authenticity is the edge.
13. **y13 monetization 2027** — per YouTube Help: from 01/02/2027 new channels
    need 1,000 subs + 8,000 watch hours/yr or 20M Shorts views/90 days;
    smaller fan-funding milestones (e.g. memberships) open from 500 subs.
14. **y14 burnout** — set limits before needed; keep buffer videos;
    no-analytics rest days; measure craft against your own previous video.
15. **y15 30-day plan** — week 1: channel sentence + one viewer; week 2: 10
    titles → best 3; week 3: make and post video 1, time every step;
    week 4: read retention, fix exactly one thing, make video 2.
16. **y16 outro** — a channel is a chain of slightly better videos, not one
    explosion; start imperfect, stay patient.

Number claims are sourced to official YouTube Help pages (answer/12843009,
72851, 9314415, 13861714, 11913421, 1311392, 14328491). Numbers are written
out in words in the Vietnamese narration so the TTS reads them naturally
(e.g. "tám nghìn giờ").

## 2. Creative direction

- Format: white-paper motion comic. Recurring pink-haired chibi host explains;
  a small horned red companion performs the actions. Calm, non-hype tone —
  education, not a hustle video.
- Each chapter = one concrete visual metaphor (frozen view counter, retention
  curve boat ride, conveyor assembly line, burnout-vs-steady calendar rows,
  plank-by-plank trust bridge, 30-day mountain switchbacks).
- Accent palette: magenta #E0287A (problems/warnings), yellow #F5C431
  (ideas/highlights), blue #2F6FD6 (data/correct path); everything else
  greyscale ink on paper.
- Voice: calm low Vietnamese male narration, 68–75 words per chapter
  (~16–17.5 s inside a 20 s window), numbers spelled out.
- Logline and full sound/visual direction: `design.json` fields `logline`,
  `sound_direction`, `visual_system`.

## 3. Timeline

16 shots, ids `y1`..`y16`, **480 frames each @ 24 fps** (20 s per chapter):

- film.py timeline: contiguous `y1`..`y16`, each `n = 480` → `N = 7680`
  frames = **320.0 s** total, 1920x1080.
- Inside each chapter: frames 0–24 title card (ASCII title + ink stroke),
  frames 24–456 the scene, frames 456–479 hold/transition.
- Voice placed at ~+0.75 s into each 20 s window; one narration window per
  shot.
- Per-chapter internal structure, captions and visual beats: the
  `visual_brief` of each chapter in `design.json`.

## 4. Procedural-only constraints

- No image files, no footage, no fonts, no audio samples, no TTS services in
  the picture/score pipeline — picture is Python (numpy/opencv/cairo),
  score/SFX is zero-dependency Node, per the repo premise (README, AGENTS.md
  §5). Narration voice uses VieNeu-TTS via an adapted copy of
  `films/adulting/make_voice.py` (same approach as the existing adulting
  film).
- Frames must be pure functions of `f` (multiprocessing render).
- Randomness only via seeded generators.
- New prefix `y` is free per engine research; stage copied from
  `films/adulting/stage.py`; shot files are thin stubs with literal EVENTS.
- Motion discipline (learned from adulting's frozen-run defects): continuous
  camera drift, at least one always-moving element per chapter, deliberate
  holds declared as EVENTS ranges.

## 5. ASCII-title limitation

`cv2` Hershey text renders every non-ASCII character as `?`, so **all
on-screen text is ASCII-only**: titles, captions, labels are Vietnamese
without diacritics or plain English (`XAY KENH YOUTUBE`, `MOT NGUOI CU THE`,
`DUNG DOAN - MO BIEU DO`, ...), max ~4 words per label. Full diacritics
Vietnamese exists only in the spoken narration (`narration.json`).

## Status

Design, narration, shots, film.py timeline, cues, voice and mix are implemented.
Assembly uses `out/channel_soundtrack.wav` from the cue sheet plus
`out/channel_voice/voice_track.wav`; `mix_voice.sh` writes the 321-second
sidechain-mixed `out/channel_final.wav` used for the final mp4.
