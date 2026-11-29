---
name: go-fight-choreography
description: Stage fights in go-satori with the original's timing grammar - blows on the 10-frame beat, 2-3 frame wind-ups, contacts solved by IK after posing, smears only on the two frames into a hit, ones around contacts and twos elsewhere, hit-stop holds, rings, starbursts, one impact frame per big blow, follow-through. Ships a rendered, QA-passing duel template (templates/duel_shot.py). Use for any shot with punches, kicks, blocks, throws or evasions.
---

# Fight choreography

Start from `.agents/skills/go-fight-choreography/templates/duel_shot.py`: 80 frames, two fighters on a tiled ring, block → whiff → uppercut with impact frame → throw → landing → auras. Copy it to `shots/<id>.py`, set `id`, and change its CHOREOGRAPHY block: the key lists, `SHAKE`, the expressions, and the **`BLOWS` table**. That one table drives the contact IK, smear, pressure ring, starburst, hit-stop and impact frame of every blow, so a retimed blow moves all of them together. `setup()` asserts that each blow has an `EVENTS` row on the same frame, which keeps the sound from going stale. Every number in it carries the `path:line` of the original shot it comes from. Measured on this machine: setup 1.7 s, 15-25 s per still, `tools/render.py t1 --jobs 8` = 317 s for 80 frames, `qa.py film` PASS (see go-render-and-qa).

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
| **evasion** | a duck or slip must also step back (0.2-0.3 m on the root track, 1-2 frames before the strike) or the kick seems to graze | template AX 19-26 |
| **camera** | orbit fast between beats, slow on them; tighten at the hit (2.2 m), open between (4-6 m) | `shots/g4.py:38-43`, `shots/g1.py:94-104` |

## 2. Authoring poses
- Key lists: `seq(f, [(frame, pose_or_name, ease), ...])`. The ease is **how you leave** the key: `hold lin in out io snap over spring` (`db/h3_pose.py:418-444`). Positions and angles go through `track(f, keys)`; smooth paths through `path(f, keys)`. Add breath to held poses with `idle(p, f, amt)` (`:466`).
- 91 named poses (`sorted(db.h3_pose.POSES)`, verified): fight set `guard contra stance_goku stance_vegeta crouch launch lunge punch_wind punch_hit punch_follow jab uppercut gut_punch elbow backfist palm shove kick_wind kick kick_side kick_spin knee axe_up block_high block_cross block_back duck lean_back slip hit_gut hit_head hit_up hit_spin thrown swung tumble fall stagger land land_settle slide brace_back power ...`, air set `hover hover_guard fly fly_punch fly_both fly_bank dive rise dive_punch leap tuck air_kick hang_back`.
- Change a named pose: `P('uppercut', root=(0,0,.02), pel=(-10,0,0), hR=(-.1,.5,.78))`. Keys (`db/h3_pose.py:1-12`): `root` = pelvis offset in fractions of H; `body pel wst cst nck hed` = (pitch, roll, yaw) degrees; `hL hR` = wrist target in arm lengths from the shoulder; `fL fR` = ankle target; `gL gR` = hand shape (`fist open flat ...`); `air=1` lets the feet hang. `mirror(p)` swaps sides. The g4 key list (`shots/g4.py:14-29`) shows the level of detail the original reaches.
- Heading: `-pi/2` looks +X (screen right for a camera at -Y), `+pi/2` looks -X (`db/hero3.py:4`). Place fighters about 1.2-1.5 m apart for punches. `hit()` moves the body up to .16 H toward the target and stops short beyond that, without error (`db/h3_pose.py:170-181`).
- Contact spots on the target: `stomach solar chest back chin cheekL cheekR forehead face` plus per side `fist palm wrist elbow shoulder knee hip forearm ankle sole toe` (`db/h3_pose.py:276-296`). `hit(A, 'R', B, 'chin', part='fist', push=.03, body=.8)`: `push` = metres the fist sinks in, `body` = how far A's body follows.
- `part=` (the hitter's hand point) accepts only the HOLD keys `wrist fist palm finger back edge cup` (`db/h3_pose.py:133`). `part='elbow'` is a KeyError. For an elbow or a backfist use `part='back'`. For kicks and knees, give the template's `BLOWS` row the limb `'fR'`/`'fL'`: it sets the ankle reach the way `shots/g1.py:133-134` does (`A._reach[fR] = dict(p=..., part='ankle', pole=UP)`). The ankle reach bends the leg but does **not** move the body, unlike `hit(..., body=)`, so put the kicker within leg reach with its x track. Measured on the template: from 1.05 m hip-to-target the ankle got within 0.23 m; from 1.30 m only within 0.44 m. Check `np.linalg.norm(kicker.skel().spot('ankle' + side) - target_point)` on the contact frame (kicker = the attacking Fig, side = 'R'/'L'). The reach places the **ankle** on the target. For a knee strike, offset the spot a shin length down, `('stomach', (0, 0, -.32))`, as g1 does (`shots/g1.py:133`). Then check the **knee**, not the ankle: `kicker.skel().spot('knee' + side)` against the real spot. The ankle can sit on the offset target while the knee misses by 0.2 m, so tune the offset and the kicker's x until the knee is within about 0.05 m. With an offset spot, the template centres the impact frame on the knee.
- **Which limb strikes** in each named pose (read from `POSES`; `mirror(p)` swaps it):
  | limb | poses |
  |---|---|
  | left hand | `jab` |
  | right hand | `punch_hit punch_follow uppercut gut_punch backfist palm shove dive_punch`, and `elbow` (right elbow) |
  | right hand, upward | `fly_punch` |
  | right leg | `kick kick_side kick_spin knee axe_up air_kick` (wind-up: `kick_wind`; `punch_wind` draws the right hand back) |
- Height difference: `hit()` can shift the hitter by at most 0.16·H (`db/h3_pose.py:170-181`). Against a much taller fighter (Piccolo 2.12 m vs Goku 1.76 m), an uppercut to the chin needs a jump: key the hitter's z with a `track()` that lifts it 0.3-0.6 m into the contact.
- `swung` is the pose of the one **being swung** (flat, prone, as in d2's tail swing), not of the thrower. A thrower uses `shove`, or `grab` followed by `punch_follow`.
- Lying down: in `lie` (and `fall` at the end) the pelvis sits about `hipz·H` above the root, so the body floats. Lower the figure's z by about `-hipz·H` (≈ -1.1 m for Piccolo, -0.9 m for Goku), or use `pivot='pelvis'` with the pelvis height you want. A cape still goes through the floor: point the cloth's down-vector backwards through `Fig._fx['down']`, or frame the cape out.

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
- **Plan the cameras before posing.** List one camera setup per shot (azimuth, elevation, distance, focal). A film uses at least 3 distinct setups: a wide (both fighters full figure, the ring readable), a close (a face fills about 1/4 of the frame height, `head_s` ≥ 60 in `qa.py probe`; the original's g1 contact frames measure 77-92), and a low or high angle (elevation ±20° or more, as in g1's `ek` keys from -68° to +12°). A film that is all side-on medium-wide reads like a game replay even when every QA gate passes.
- Do not reuse the same impact n twice in a row. Alternate who attacks. Mix a block, an evasion (`duck`, `slip`, `lean_back`), a grab/throw (`grab`, `hold`, `thrown`) and a hit inside each 80 frames. g4 has 7 evasions on 7 beats and still reads, because each one is a different pose seen from a different azimuth.
- Hits need a reaction: `hit_gut` / `hit_head` / `hit_up` / `stagger` on the victim, 1-3 frames after the contact, eased `'out'`.

## Check (done when)
```bash
uv run python tools/still.py <shot> <h-2> <h-1> <h> <h+1> <h+3> --sheet --out qa/<shot>_hit     # one row per blow: wind-up, smear, contact, impact, reaction
uv run python .agents/skills/go-render-and-qa/scripts/qa.py probe <shot>
```
Good means: the fist or foot visibly touches the target on the contact frame (no gap; `hit()` was applied to that `g`); the reaction pose follows within 3 frames; the smear appears only before the contact; one impact frame per decisive blow; and every blow has an EVENTS row on the same frame.

## Traps
- The victim must keep its pre-hit pose **on** the contact frame and react from the next frame on. A reaction pose (`hit_up`) on the contact frame leans the target out of reach, and before the fix in the template the uppercut stopped 0.43 m short.
- Effects at a contact need the **solved** fist. `F.spot('fistR', f)` re-evaluates the state without the IK and lands 0.7-1.0 m off. Use the template's memoised `contact_point(h)`.
- Two fighters that `look` at each other through `B.spot(...)` / `A.spot(...)` recurse forever: each `state()` evaluates the other's. One of them must look at a point computed from key tracks (see the comment in the template's `setup`).
- The place must be painted with the current frame's camera on every frame while the camera moves. If the plate is held on twos and the camera is not, the feet slide by one frame of camera motion. Hold the camera too, or re-paint. An earlier version of the template had this bug.
- A contact set in `setup()` or in the `anim` lambda is lost. Apply it in `frame()` after `.at()` (`db/hero3.py:75`).
- Jumping a pose between f-4 and f whips cloth, hair and tail, because secondary motion reads `skel(f-1..f-4)` (`db/hero3.py:102-112`). Call `.at(g)` with the held drawing frame, not f.
- `G._reach = dict(...)` (used for kicks/knees in `shots/g1.py:133`) is also reset per frame.
- Smearing on the contact frame + 1 reads as a miss. Ring rings drawn in screen px instead of `ring3` slide off the fighters when the camera orbits.
- The decisive impact frame is also the loudest moment: give it `hero: 1, duck: 6` in the cue sheet, or the music masks it.
