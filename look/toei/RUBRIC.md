# Character look rubric v2 (Toei/Toriyama cel): Goku and Vegeta

Written on 2026-11-29 before any phase-2 render was scored. The pass bars below were fixed before the phase-2 renders existed; they are not changed after seeing data without a note here.
R1-R6 are unchanged from phase 1 (`look/goku_toei/RUBRIC.md`) and measured by `tools/char_score.py`. Phase 2 replaces the old R7 (thumbnail by eye) with a number and adds R8.
Inputs: `tools/char_lab.py --char goku|vegeta` writes `<view>.png`, `<view>_a.png` (alpha) and `<view>_head.json` for the views `face`, `stand`, `action`.

| # | Criterion | How it is measured | Pass |
|---|---|---|---|
| R1 | Flat tones per material | as phase 1 (classes: gi orange / blue cloth / skin; for Vegeta the classes are armour white, pad yellow, suit navy, skin) | <= 2 per material |
| R2 | No gradient | as phase 1 | <= 3 % per material |
| R3 | Designed shadow shapes, not specks | as phase 1 | <= 25 per view |
| R4 | Line taper | as phase 1 | >= 1.6 |
| R5 | Heroic proportions | `heads` of the body model | Goku 7.0-7.5, Vegeta 6.8-7.2 |
| R6 | No jaggies | as phase 1 | >= 0.35 |
| R7 | Silhouette match (boundary IoU) | Masks: the render's alpha (> 127) and the reference's figure mask (pixels away from the border colour, gaps closed, holes filled; `pick` = which figure of a turnaround). Alignment: `face` and `action` by two landmarks per image (eye-line front and chin tip; reference landmarks in `refs/<char>/marks.json`, render landmarks from `<view>_head.json`), uniform scale + translation, inside a window of x +-4.5 s, y -4.5 s .. +3 s around the eye-line point (s = eye line to chin); `stand` by bounding-box height and bottom centre, window = union of both boxes. Score = Boundary IoU (Cheng et al. 2021): IoU of the inner bands of width d = 1.5 % of the window diagonal along each contour, only where the reference canvas is valid (its own canvas edge excluded), best of +-6 % shifts. No flip, no rotation. | >= 0.40 per view |
| R8 | Blind judgement | A fresh sub-agent (model `devin/claude-sonnet-5-5`, no access to the code or this file's results) sees one panel per view: the reference and two unlabeled renders A and B (order from a seeded coin, key kept out of its view). Per panel it answers which render is closer to official Dragon Ball art, scores each 0-10 for "reads as official 1990s Toei Dragon Ball art", and lists defects. The phase-2 render is compared with the phase-1 `toei` render (Goku) and with the film as cut (Vegeta, which had no phase-1 pass). Defect lists drive the next iteration; each round uses a new sub-agent. | phase-2 chosen in >= 5 of 6 panels and its mean score >= 6.0 |

## R7 self-check (`tools/char_score.py --r7test --char goku|vegeta`) and a change made before any phase-2 score

The first R7 draft used plain area IoU with bars face 0.70 / stand 0.75 / action 0.60. Its self-check failed: the face and action references are cropped by their canvas, so the figure fills most of the window, and a plain ellipse of the reference box scored 0.82 (face) and 0.86 (action), above the bars. A check that passes its negative proves nothing, so R7 was changed to Boundary IoU before any render was scored. Self-check of the final measure (2026-11-29):

| char | view | self (positive) | mirror (negative) | ellipse (negative) |
|---|---|---|---|---|
| goku | face | 1.00 | 0.07 | 0.07 |
| goku | stand | 1.00 | 0.22 | 0.12 |
| goku | action | 1.00 | 0.05 | 0.11 |
| vegeta | face | 1.00 | 0.10 | 0.07 |
| vegeta | stand | 1.00 | 0.17 | 0.08 |
| vegeta | action | 1.00 | 0.06 | 0.10 |

(Values after one fix to the reference mask: holes are now found by a flood round the padded border, because cropped references touch their canvas edge.) Bar rule fixed from this table only (no render seen): 0.40 for every view, about twice the highest negative (0.22).

## Not covered
Expression acting and motion. Judged by eye and in R8's defect lists.

## Results, 2026-11-29 (the 3-D route; renders by the final `tools/char_lab.py` on each tree: `qa/char_lab/f_goku_before` = origin/main, `f_goku_p1` = 97e3387, `f_goku_p2` = this branch)

| Goku | face | stand | action |
|---|---|---|---|
| R1 tones | FAIL → PASS → PASS | FAIL → PASS → PASS | FAIL → PASS → FAIL (blue 3 tones) |
| R3 specks (≤25) | 34 → 21 → 27 | 47 → 29 → 27 | 60 → 53 → 44 |
| R4 taper (≥1.6) | 1.58 → 2.55 → 2.41 | 1.63 → 2.13 → 1.97 | 1.35 → 1.69 → 1.78 |
| R7 boundary IoU (≥.40) | .115 → .120 → .148 | .193 → .162 → .168 | .114 → .109 → .121 |
| R8 phase 2 vs phase 1 (sonnet-5-5, blind) | chosen 5 : 4 | chosen 5 : 4.5 | chosen 4.5 : 4 |

R8: phase 2 chosen in 3 of 3 Goku panels, mean 4.7 (bar 6.0): FAIL. Vegeta was rendered (`f_vegeta_before`, `f_vegeta_p2`) but not judged. Against the 2-D specs drawn from the same references (`look/ref2d/README.md`) the 3-D route lost the face (4 : 8) and the action (4 : 7) and won the full body (6 : 5).
