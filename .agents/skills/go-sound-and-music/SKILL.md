---
name: go-sound-and-music
description: Make the soundtrack of a new go-satori film with the engine's own sound - Shot.EVENTS on the picture frames, a cue sheet in the audio/cues.mjs schema, the 274 synthesised effects (hit/kick/block weights, whoosh, landing, aura, beams), kiai shouts from the voice engine, a small in-key score on the 144 BPM beat grid - mixed by scripts/mix_short.mjs. Use whenever a film other than the original needs sound, or a shot's sound must change.
---

# Sound for a new film

The original's sound is good because every effect is snapped to the exact picture frame of its event, is tuned to the chord of the moment, sits in a room per shot, and is balanced against music that ducks for the blows. All of that is reusable as a library. **The original's mixer, band, voices and cue sheet are not.** They are written against its 2848-frame timeline and its 41 shot ids:
- `audio/mix.mjs:15` FRAMES = 2848; `:18-29` per-shot TARGET, absolute RISES, SECTIONS, SPACE built from `START.g2`.
- `audio/cues.mjs:8` its own copy of the shot table.
- `audio/voice.mjs:43` a scream at frame 1660; `audio/band.mjs:22,119-146` cuts and gates at absolute frames.

Run on a new film, these give a 118.667 s wav, silence for new ids, and dips at the old frames. Use `scripts/mix_short.mjs` instead. Tested here on the duel template: 27 s run, 19 cues, LUFS -16.4, peak -1.2 dB, sync 100 %.

## 1. Picture side: EVENTS (in each shot)
`EVENTS = [(local_frame, 'kind', dict(size=.15..2, note='...', to=end_frame)), ...]`, a pure literal (`tools/events.py:7-17`). Then:
```bash
uv run python tools/events.py          # -> out/events.json  {fps, frames, shots{id:{start,n}}, events[...]}
```
How an event becomes a sound (`audio/event_map.mjs:7,21-26`). The first rule that applies wins:
1. A cue with `snap: 'regex'` takes the frame of the nearest matching event (±`win`, default 9 frames).
2. Otherwise: `MAP['shot:kind']`.
3. Then the `SILENT` list. These kinds stay silent on purpose: `cut camera push pan fade white hold still impact_frame voice shout scream sing ambience ...`.
4. A kind that equals an effect name is rendered directly. Only `seed` and `pan` pass through on this path, so a direct `hit` is weight 2.
5. Then the `WORDS` regexes on the kind, then on kind + note. Gain = 14·log10(size).

Name kinds after effects (`block kick whiff launch boot_plant vanish aura_flash beam_fire`). Use `hit` for punches and `crater`/`land` for landings (→ `boot_plant`). Anything heavier or voiced goes in the cue sheet.

## 2. Effects you will use (verified with `node audio/sfx_lib.mjs list`, exit 0, 274 effects)
| need | effect and options (lv = film level dB) |
|---|---|
| punch | `hit {w: 0 jab, 1 cross, 2 body, 3 heavy, 4 launching, 5 meteor; who: goku|vegeta|frieza}` lv -1 (`audio/sfx_3.mjs:45-46`). `w` outside 0..5 crashes |
| kick | `kick {w, who}` lv -1 |
| block | `block {v: 0 forearm, 1 palm, 2 tail, 3 shin; who; ring}` lv -2 |
| miss / speed | `whiff` -8, `swish {dur}` -11, `launch {pan0, pan1}` +3, `vanish` / `appear` -4 |
| feet, landing | `boot_plant {v: 0 soft, 1 hard, 2 heavy}` 0, `weight_drop` +3, `step_rock` -12, `stones_fall {n}` -10, `dust_puff` -14 |
| power | `aura_flash {step 0..4}` +1, `aura_ignite {who}` +4, `aura_loop {dur}` -3, `beam_fire` +4, `beam_hold {who, dur}` 0 |
| the decisive blow | `the_blow` +6, `blast_arrive` +5 |
| air, room | `cliff_wind` -18, `crowd_breath` -12 (awe), `crowd_laugh` -9 |
- `who` other than goku/vegeta/frieza silently falls back to the Goku timbre (`audio/sfx_phys.mjs:37-43`). A new fighter needs no special value.
- Audition any effect: `node audio/sfx_lib.mjs one hit "$(cygpath -m ~/tmp/hit.wav)" '{"w":4,"who":"goku","seed":2}'` (prints `hit 1.43s`).
- **No arena crowd exists.** Register one in your cue module with the engine's own `def()` and `crowd()`. Tested; in the ref mix it placed 2 cues:
```js
import { def } from '../../audio/sfx_core.mjs'; import { crowd } from '../../audio/sfx_phys.mjs'; import { St } from '../../audio/sfx_dsp.mjs';
def('arena_crowd', { d: 'a tournament crowd round a ring', sync: .2, lv: -12, cat: 'amb', hi: 3000, fade: [.3, .5], def: { dur: 3 } },
  (o, r) => { const st = new St(o.dur + .8); crowd(st, r, { dur: o.dur, n: 28, a: 1, laugh: .12, hi: 2800, rate: 5.2, shape: u => .55 + .45 * Math.sin(Math.PI * Math.min(1, u * 1.2)) }); return st; });
```

## 3. The cue module `films/<name>/cues.mjs` (same schema as `audio/cues.mjs:1-5`; the full tested example made for the duel template shot is `templates/cues_duel.mjs`)
```js
export const KEY = 38;                                                     // midi root of the score; tonal effects tune to its triad
export const SCENES = { k1: { room: 'coast', wet: .24, tail: .5 } };       // rooms: audio/rooms.mjs (coast sky storm waste crater hall cliff ...); a typo throws
export const CUES = { k1: [                                                // [local frame, effect, options]
  [10, 'block', { v: 0, who: 'vegeta', db: 1, duck: 4, hero: 1, snap: 'block' }],
  [30, 'hit', { w: 4, who: 'goku', db: 2, duck: 6, hero: 1, snap: '^hit' }],     // the decisive blow: hero + duck so the music gives way
  [46, 'boot_plant', { v: 2, snap: 'crater' }], [46, 'weight_drop', { db: 1 }] ] };
export const KIAI = [['k1', 27, 'man', 'kiai', -15, -.2]];                  // [shot, lf, man|boy|deep, kiai|grunt|roar, dB, pan]  (voice engine: audio/voice_wordless.mjs:19 whoop)
export const MUSIC = { intensity: [[0, .35], [28, .6], [32, .9], [46, .5], [80, .9]] };   // film frame -> 0..1 drives the taiko pulse
```
Options: `db` (offset to the effect's level), `pan`, `dist` 0..1, `seed`, `dur`, `snap`, `win`, `end: 1` (the sound ends on the frame), `hero: 1`, `duck: dB`, `wet`.
Kiai is not an effect: it is the physical voice (`whoop`, `audio/voice_wordless.mjs:19`). Put it 2-3 frames **before** the blow, on the wind-up.

## 4. Mix
```bash
node --expose-gc .agents/skills/go-sound-and-music/scripts/mix_short.mjs --cues films/<name>/cues.mjs     # -> out/soundtrack.wav, out/mix_short_report.json
uv run python .agents/skills/go-render-and-qa/scripts/assemble.py --out dist/<name>.mp4
```
What it does: it reads `out/events.json` (any shot ids, any length) and joins events with cues through the engine's `join()`. Each effect is rendered with `render()` and placed at `frame/24 - sync` (`audio/mix.mjs:42` rule), with one room per shot (`getRoom` + `convolvePair`). Shouts come from `whoop()`. The score: taiko pulse on every beat (10 frames), off-beats when hot, kick + crash + trombone stab on each big hit, a cello drone on the key. The band dips before big blows and under `hero`/`duck` cues (the hitEdge idea of `audio/band.mjs:120`). Loudness is set to -16 LUFS and limited at -1.2 dB (`audio/inst_core.mjs` limiter/lufs). `--nomusic` gives effects only.
For a richer score, write instrument events `{t, dur, n, v}` for `G.brass`, `B.section`, `K.piano` and `D.*` (shapes as in `audio/band_arr.mjs`). Keep them on the same grid: `t = frame/24`, beats every 10 frames.

## Check (done when)
- `out/mix_short_report.json`: `unplaced` holds no fight event (hit/block/kick/landing); every `placed` blow sits on its picture frame.
- `qa.py film --mp4 dist/<name>.mp4` (go-render-and-qa): loudness -20..-12 LUFS, peak ≤ -0.5 dBFS, sync ≥ 80 % (an onset within ±2 frames of every sounding event). The sync gate was tested on purpose: the ref film with its sound delayed 6 frames scored 0 % (FAIL), delayed 2 frames 75 % (FAIL), in sync 100 %.
- Listen once: the decisive blow must be the loudest moment, and there must be a moment of quiet before it.

## Traps
- `node audio/mix.mjs` refuses to run if a stem was written less than 15 s ago (`audio/mix.mjs:80` stemGuard). It is also the wrong mixer for a new film anyway.
- `tools/srt.py` crashes on a score without lyric lines (`tools/srt.py:10`). `tools/film.py --assemble` runs it first, so use `assemble.py`.
- Every event whose kind matches the sync gate's list (hit block kick punch impact crater plant stomp land blow clash smash slam) needs a sound with a hard transient. A soft `boot_plant v:0/1` at -3 dB does not register as an onset. Use `v:2` plus `weight_drop`, or name a quiet footstep `step` (not gated).
- A landing heard under a long whoosh has no onset. Give it a hard transient (`weight_drop`, `boot_plant v2`). The QA sync gate caught exactly this in the ref film before the fix.
- `harmony.mjs` reads the original `score.json` at import. Pass `chord` (mix_short does, from `KEY`), or tonal effects follow the original's chord plan.
- Paths for node on Windows: give it `cygpath -m` paths. `/tmp` in Git Bash is not node's `/tmp`.
