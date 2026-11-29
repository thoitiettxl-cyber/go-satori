# Reference → code drawing: toolkit and proof (2026-11-29)

The owner's problem is general: whenever a project needs a new character, prop or creature, the code draws it ugly. This folder is the proof for a reusable loop: look at a reference image (owner's or generated), redraw it by hand as a 2-D cel spec, score it, let a blind judge list defects, fix, repeat. The method is `.agents/skills/go-draw-from-reference/SKILL.md`.

## Toolkit

| Path | What it does |
|---|---|
| `db/sheet2d.py` | `Puppet`: draws a spec (parts back to front, splines with sharp corners, one base + one hard shadow + optional highlight per region, designed shadow shapes, thin inner ink, one thick outer contour with round joins). Bones make it a cutout puppet (`pose`, `fit`); `rig_pose` drives it from any `db.hero3` pose (approach C). Helpers `spiky`, `ell`. |
| `tools/ref_look.py` | `grid` (coordinates to read by eye), `palette` (flat colour families), `draw`, `overlay`, `score` (S1-S6), `judge` (blind panel + key outside the panel dir), `sheet` (proof sheet), `selftest` (S1 on positive / negative masks). |
| `chars/d2/*.py` | Specs: `fighter.py`, `creature.py`, `goku_face34.py`, `goku_stand34.py`, `goku_action.py`. Not loaded by the film. |
| `refs/<subject>/` | References (generated with the image-gen skill) and their prompts. They are looked at, never traced or pasted. |

## Results

Scores are from the final scorer (`tools/ref_look.py score`). Bars: S1 ≥ .45, S2 ≤ 12, S3 ≤ .03, S4 ≤ 25, S5 ≥ 1.6, S6 ≥ .35, S7 = chosen by a fresh blind judge (devin/claude-sonnet-5-5) over the previous version and scored ≥ 6/10. The bars were written in `ref_look.py` before the first 2-D render.

| Subject (who drew it) | Sheet | First attempt | Final | S7 judge rounds (chosen: score vs other) |
|---|---|---|---|---|
| Fighter, original, front (me) | `fighter_sheet.jpg` | v1: S1 .34 F, S2 4.8, S3 .021, S4 4, S5 2.8, S6 .40 | v3: S1 .38 F, S2 5.6, S3 .030 F (by .0001), S4 6, S5 2.2, S6 .37 | v2 over v1 4 : 3; v3 over v1 6 : 3.5 → PASS |
| Creature, original, 3/4 (a fresh sub-agent that read only the skill, 6 min) | `creature_sheet.jpg` | v1: S1 .51, S2 2.1, S3 .016, S4 23, S5 2.9, S6 .41 (6/6) | v5: S1 .54, S2 2.0, S3 .016, S4 20, S5 5.7, S6 .38 (6/6) | v4 over v1 6 : 5; v5 (thicker outer line, from the round-1 defects) over v4 6 : 5.5 → PASS |
| Goku face 3/4 (sub-agent, skill only) | `goku_face_sheet.jpg` | v1: S1 .47, 6/6 | v4: S1 .46, S2 2.7, S4 11, S5 2.9, 6/6 | 2-D v3 over 3-D toei 8 : 4; v4 (black hair) over v3 7 : 6 → PASS |
| Goku full body 3/4 (sub-agent) | `goku_stand_sheet.jpg` | v1: S1 .42 F, 5/6 | v4: S1 .42 F, 5/6 | 3-D toei over 2-D v2 6 : 5 (the 3-D route won this one); v4 over v2 5 : 4 → FAIL (score 5) |
| Goku action, fist at the lens (sub-agent) | `goku_action_sheet.jpg` | v1: S1 .37 F, 5/6 | v4: S1 .36 F, 5/6 | 2-D v3 over 3-D toei 7 : 4; v4 over v3 6 : 5 → PASS |

The same judge protocol on the 3-D route (`db/hero3` + `style.set('toei')`, `tools/char_lab.py`): phase 2 was chosen over phase 1 in 3 of 3 Goku panels, but only at 5 / 4.5 / 4.5 (mean 4.7, bar 6.0: FAIL). Its R7 silhouette IoU stays at .15 / .17 / .12 against a bar of .40. Against the 3-D phase 2 on the same views, the 2-D drawings won 2 of 3: face 8 : 4 and action 7 : 4. The 3-D route won the full body 6 : 5, where the 2-D stance is still stiff. The main finding: for close views that must look like the reference, a 2-D spec drawn from it beats tuning the 3-D renderer. The full body is a draw. The 3-D rig remains useful for posing (approach C, `rig_pose`).

## Honest limits

- S1 (silhouette) fails on the fighter and on Goku stand / action: hand-read points are good to about ±.01 of the height, and the Boundary IoU band is about 1.5 % of the diagonal, so spikes, fingers and arm gaps cost the most. Area IoU is .83-.95.
- The puppet is flat. A head turn or a body turn needs one spec per view (front, 3/4, profile) and a switch by yaw; an arm swung behind the body still draws in PARTS order. There are no in-betweens between views.
- Remaining judge defects (they are the next round's work list): fists without finger volume, few cloth folds, stiff symmetric stance (Goku stand, fighter), boots without trim, small eyes on the Goku face, the fighter's hair still reads as a ball.
- Judges are noisy (the same creature v4 scored 6 in one round and 5.5 in the next), so only the choice within a round is counted as better.
- Animation in a shot is not wired: no shot uses a spec yet, so the film (default path) is unchanged and byte-identical (7 stills g7 10/30/45, d1 36, d6 28, h5 60, c3 40 have the same md5 as origin/main on a warm plate cache; the one cold-cache difference was h5 60, max 9/255, and it went away on a re-render).
