---
name: go-fight-choreography
description: Stage fights in go-satori with the original's timing grammar - blows on the 10-frame beat, 2-3 frame wind-ups, contacts solved by IK after posing, smears only on the two frames into a hit, ones around contacts and twos elsewhere, hit-stop holds, rings, starbursts, one impact frame per big blow, follow-through. Ships a rendered, QA-passing duel template (templates/duel_shot.py). Use for any shot with punches, kicks, blocks, throws or evasions.
---

# Fight choreography

Start from `.agents/skills/go-fight-choreography/templates/duel_shot.py`: 80 frames, two fighters on a tiled ring, block → whiff → uppercut with impact frame → throw → landing → auras. Copy it to `shots/<id>.py`, set `id`, and change only its CHOREOGRAPHY block (key lists, HITS, SHAKE, expressions) and its `frame()` contacts. Every number in it carries the `path:line` of the original shot it comes from. Measured on this machine: setup 1.7 s, 15-25 s per still, `tools/render.py t1 --jobs 8` = 317 s for 80 frames, `qa.py film` PASS (see go-render-and-qa).

## 1. The grammar (all from the original's fight shots)
| beat | rule | source |
|---|---|---|
| **hit on the beat** | contact frames are multiples of 10 (8th notes = 5 frames for flurries) | `shots/g1.py:12` HITS (30,40,50,60,70); `shots/d2.py:17` PT (40,50,60); `shots/d3.py:11` every 5; `shots/g4.py:10` |
| **anticipation** | the wind-up pose 2-3 frames before contact, eased `'in'`: `(16,'punch_wind','in'), (18,'punch_hit','hold')` | `shots/d2.py:67`; `shots/g1.py:37,40` (punch_wind on 58 for the hit on 60) |
| **contact** | `hit()/grab()/clash()` **after** `F.at(g)`, inside `frame()`, on every contact frame (reach is reset each frame) | `db/hero3.py:75,191-231`; `shots/g1.py:129-136` |
| **hit-stop** | the contact drawing holds 2-3 frames: `fr = 30 if 30 <= f <= 32`; the world holds 2 frames, then is flung (`'hold'` then `'out'`) | `shots/g1.py:19,127`; d3 "each seen for two frames" |
| **ones / twos** | draw on twos `g = on(f, 2)` except within ±2 frames of a contact (ones) | `shots/d2.py:79`, `shots/g4.py:114` |
| **smear** | `F.smear(cam, f-1.4, f, limb)` only on frames h-1 and h, drawn UNDER the figure | `shots/d2.py:214-216`, `shots/g4.py:130-135` |
| **ring + starburst** | `ki.ring3` 5-7 frames from the contact point; 22-spike white starburst for 2 frames | `shots/d2.py:283-299`, `shots/g1.py:183-191` |
| **impact frame** | one frame `ki.impact(img, n, x, y, subject=L, accent=)`, then one flash frame. Use a different n (0..7) for each big blow | `shots/g1.py:155,158`, `shots/d2.py:233-234` |
| **shake** | a decaying Lissajous term per impact: 8-14 px blocks, 16-30 px hits, 34-42 px the big one, τ≈2 | `shots/g1.py:86-90`, `shots/d2.py:128-132` |
| **follow-through** | after a blow, hands/head/tail keep moving and settle, `a = exp(-k/6.5)` | `shots/g1.py:57-72` `loose()`, `tail()` |
| **stillness before the big one** | hold everything a beat or more before the decisive blow (g1 frames 4-15); silence in the sound | `shots/g1.py:1-2,127` |
| **camera** | orbit fast between beats, slow on them; tighten at the hit (2.2 m), open between (4-6 m) | `shots/g4.py:38-43`, `shots/g1.py:94-104` |

## 2. Authoring poses
- Key lists: `seq(f, [(frame, pose_or_name, ease), ...])`. The ease is **how you leave** the key: `hold lin in out io snap over spring` (`db/h3_pose.py:418-444`). Positions and angles go through `track(f, keys)`; smooth paths through `path(f, keys)`. Add breath to held poses with `idle(p, f, amt)` (`:466`).
- 91 named poses (`sorted(db.h3_pose.POSES)`, verified): fight set `guard contra stance_goku stance_vegeta crouch launch lunge punch_wind punch_hit punch_follow jab uppercut gut_punch elbow backfist palm shove kick_wind kick kick_side kick_spin knee axe_up block_high block_cross block_back duck lean_back slip hit_gut hit_head hit_up hit_spin thrown swung tumble fall stagger land land_settle slide brace_back power ...`, air set `hover hover_guard fly fly_punch fly_both fly_bank dive rise dive_punch leap tuck air_kick hang_back`.
- Change a named pose: `P('uppercut', root=(0,0,.02), pel=(-10,0,0), hR=(-.1,.5,.78))`. Keys (`db/h3_pose.py:1-12`): `root` = pelvis offset in fractions of H; `body pel wst cst nck hed` = (pitch, roll, yaw) degrees; `hL hR` = wrist target in arm lengths from the shoulder; `fL fR` = ankle target; `gL gR` = hand shape (`fist open flat ...`); `air=1` lets the feet hang. `mirror(p)` swaps sides. The g4 key list (`shots/g4.py:14-29`) shows the level of detail the original reaches.
- Heading: `-pi/2` looks +X (screen right for a camera at -Y), `+pi/2` looks -X (`db/hero3.py:4`). Place fighters about 1.2-1.5 m apart for punches. `hit()` moves the body up to .16 H toward the target and stops short beyond that, without error (`db/h3_pose.py:170-181`).
- Contact spots: `stomach solar chest back chin cheekL cheekR forehead face` plus per side `fist palm wrist elbow shoulder knee hip forearm ankle sole toe` (`db/h3_pose.py:276-296`). `hit(A, 'R', B, 'chin', part='fist', push=.03, body=.8)`: `push` = metres the fist sinks in, `body` = how far A's body follows.

## 3. Shot recipe (what the template does, in order, inside `frame(f)`)
1. `cam = self.camera(f)` (orbit + shake via cx, cy).
2. Place: `land.ground(...)` on twos, plus `arena.Ring.paint` (go-scene-and-camera), plus contact shadows.
3. `g` = drawing frame (twos / ones / hit-stop hold). `A.at(g); B.at(g)`, then the contacts for this g.
4. `L = compose([(B, kwB), (A, kwA)], cam, g)`, with per-frame expressions from the lane's list (go-character-design).
5. `under` = smears and tails; auras `A.under`; `img = over(img, under); img = over(img, L)`; then `A.over`.
6. FX: rings, starbursts, dust, grit at world points.
7. Impact frame / flash frame on the decisive blow.
8. `EVENTS` rows for every contact, whoosh, landing (go-sound-and-music).

## 4. Variety across a film
- Do not reuse the same impact n twice in a row. Alternate who attacks. Mix a block, an evasion (`duck`, `slip`, `lean_back`), a grab/throw (`grab`, `hold`, `thrown`) and a hit inside each 80 frames. g4 has 7 evasions on 7 beats and still reads, because each one is a different pose seen from a different azimuth.
- Hits need a reaction: `hit_gut` / `hit_head` / `hit_up` / `stagger` on the victim, 1-3 frames after the contact, eased `'out'`.

## Check (done when)
```bash
uv run python tools/still.py <shot> <h-2> <h-1> <h> <h+1> <h+3> --sheet --out qa/<shot>_hit     # one row per blow: wind-up, smear, contact, impact, reaction
uv run python .agents/skills/go-render-and-qa/scripts/qa.py probe <shot>
```
Good means: the fist or foot visibly touches the target on the contact frame (no gap; `hit()` was applied to that `g`); the reaction pose follows within 3 frames; the smear appears only before the contact; one impact frame per decisive blow; and every blow has an EVENTS row on the same frame.

## Traps
- A contact set in `setup()` or in the `anim` lambda is lost. Apply it in `frame()` after `.at()` (`db/hero3.py:75`).
- Jumping a pose between f-4 and f whips cloth, hair and tail, because secondary motion reads `skel(f-1..f-4)` (`db/hero3.py:102-112`). Call `.at(g)` with the held drawing frame, not f.
- `G._reach = dict(...)` (used for kicks/knees in `shots/g1.py:133`) is also reset per frame.
- Smearing on the contact frame + 1 reads as a miss. Ring rings drawn in screen px instead of `ring3` slide off the fighters when the camera orbits.
- The decisive impact frame is also the loudest moment: give it `hero: 1, duck: 6` in the cue sheet, or the music masks it.
