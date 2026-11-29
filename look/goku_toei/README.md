# Spike: a Toei cel look for the characters (Goku)

Branch `thoitiettxl-cyber/char-aesthetics`. The spike is opt-in and reversible. `db/style.py` is a switch whose default `''` renders the film exactly as it was cut. `style.set('toei')` (or `tools/still.py <shot> <f> --style toei`) turns the new rules on.

## Files

| Path | What it is |
|---|---|
| `compare.jpg` | One row per view. Columns: reference, before, after, and 120 px silhouettes, with the rubric scores printed on each render. |
| `film_toei_compare.jpg` | g7 10 / 30 / 45 and d1 36, as cut vs `--style toei`. |
| `film_before.jpg` | The 14 film stills used for the diagnosis. |
| `RUBRIC.md` | The rubric, how each item is measured, and the scorer self-check. |
| `score_before.json`, `score_after.json` | Rubric scores, written by `tools/char_score.py`. |
| `../../refs/goku/` | Image-model references (face 3/4, model sheet, action) and their prompts. They are references only: no pixel of them is used in a frame. |

Reproduce:

```bash
python tools/char_lab.py --char goku --out qa/char_lab/goku_before
python tools/char_lab.py --char goku --style toei --out qa/char_lab/goku_toei
python tools/char_score.py qa/char_lab/goku_before qa/char_lab/goku_toei --char goku
python tools/char_sheet.py --char goku        # reads qa/char_lab/goku_before and goku_toei by default
```

## Diagnosis, ranked by visual impact (paths are at the base commit 26f28f9)

1. **Shading is lit 3-D, not designed cel.** Skin and cloth get up to five tones: highlight, base, shadow, deep, and gloss (`db/h3_draw.py:255-260`). The shadow follows normals blurred over only ~0.5 % of the figure (`db/h3_draw.py:183`), so every SDF bump makes its own shadow island. The median filter that is meant to clean this is capped at 9 px (`:194`). Result: blotchy, lumpy cloth and muscles (`film_before.jpg`: d1 36, d2 20, g7 45). Measured: gi 3 tones, R3 specks 54 on the standing view.
2. **Hair is painted, not cel.** Each clump gets a root-to-tip gradient (`chars/goku_hair.py:298`), then a lit facet, root tongues of shade, and highlight shards (`:309-325`). It is built from 37 clumps (`:37-82`), many of them short. The silhouette reads as a dark, noisy mop (f2 10, g7 30) instead of a few big sharp spikes with one clean blue highlight each (`refs/goku/face_34.png`).
3. **Proportions and construction.** Goku is 6.9 heads tall with shoulder half-width 0.127 H, and Vegeta is 6.35 heads (`db/h3_pose.py:41-42`). The reference model sheet is 7.5 heads (`refs/goku/body_front.png`). The arms are tubes (`limb`/`armm` 1.0-1.07), the hands are small (`hand` .112), and the default `stand` grips are `relax` (`db/h3_pose.py:50`), so the hands hang limp. The pose library has no model-sheet stance (wide feet, fists, contrapposto).
4. **Face gradients.** The Goku face lane paints radial blush and a chin gradient (`chars/goku_head.py:251-253`), plus a second "deep" shadow (`:255`). The Vegeta lane has two shadow planes (`chars/vegeta.py:89-90`). Its hair is 25 thin blades of similar length (`chars/vegeta.py:30-35`), with a soft, low widow's peak (`LINE_`, `:36`). This reads as a helmet rather than a flame (d6 28).
5. **Ink.** Line colour is tinted toward the material it bounds (`db/h3_draw.py:494`). The inner and fold widths are 0.70 / 0.52 of the outline (`:136`), so the outer/inner contrast is weak (R4 1.32-1.71). Fold and deco lines are drawn at every level of detail (`:398`).
6. **Robustness.** Any exception in a head lane is swallowed, and the generic hero3 head is drawn instead (`db/h3_head.py:125-127`). During the spike this silently replaced Goku's face twice: once from a name shadowing bug, and once because a thicker neck SDF drew over the face. Neither raised an error.
7. **Not problems:** anti-aliasing is fine (Cel supersamples 2x; R6 0.37-0.39). The outline already tapers.

## Options

| Approach | Expected quality | Fit with db/ | Cost | Risk |
|---|---|---|---|---|
| A. Cel rules on the existing 3-D pipeline: one base plus one shadow, normals smoothed per mass, speck removal, near-black ink, thick-outer/thin-inner, model-sheet proportions (this spike) | Medium. It removes the "3-D lit" look, but face, hair design and pose stay as drawn. | Excellent: about 50 gated lines, no API change. | S (days) | Low. Opt-in, and the default is byte-identical. |
| B. Proper 3-D-to-toon in the Arc System Works style: hand-authored shadow bias per vertex or region, inverted-hull outlines with per-vertex width, inner lines authored as geometry | High for bodies. | Medium. The SDF has no vertices, so authoring would become a per-primitive "shadow bias" field. | L (weeks per character) | Medium. Authoring tools are needed. |
| C. Hybrid: 3-D skeleton and SDF for pose and camera, with 2-D drawn per-view layers for head, hair and hands, keyed to yaw/pitch like a turnaround | Highest for faces and hair, which carry most of the "ugly". | Good. The head lanes already work this way (`chars/goku_head.py`, `chars/vegeta.py`). This approach makes the lanes match the model sheet and covers more views. | M-L | Medium. Snapping between views needs in-betweens. |
| D. Pure 2-D bezier model sheets per view and pose (Live2D/Harmony-like rig) | Highest if drawn well. | Poor. It throws away hero3, 41 shots and the contact/IK solver. | XL | High. |
| E. Stroke renderer upgrade: variable-width outlines from centrelines (strokeoutline-style) | Small on its own. `ink.ribbon` already tapers. | Good. | S | Low. |

Sources (opened during this task):
- Motomura, GDC 2015, "GuiltyGearXrd's Art Style: The X Factor Between 2D and 3D", gdcvault.com/play/1022031. The PDF at ggxrd.com/Motomura_Junya_GuiltyGearXrd.pdf says: "Kill everything 3D… 'correct' is just not good enough". It describes no normal maps, with vertex normals, colours and UVs authored by hand.
- ASW "ggxrdtips" slides (Google Drive): manual normal editing "No dirty shadows appear", used mainly on faces, "unrealistic to use it for the whole body".
- Unity forum (Maya CGFX shader inspired by Xrd): the shaded area is defined by normals plus a vertex-colour threshold channel.
- github.com/schreibatlas/strokeoutline README: centreline to closed contour with constant or variable width.
- style.fm Tsujita column 94: Toei colour designation uses normal, shadow (影色) and highlight colours per region.

All claims about other tools were checked against these pages, not from memory. The survey sub-agent also listed Arcane, Live2D and drawing-tutorial pages. Those were read only through search digests and are marked unverified.

## Recommendation

Do **A now**, and **C next** for the faces and hair. Take B's one good idea, a per-region "shadow bias", only where A still leaves bad shapes.

Why:
- A keeps every shot, the cameras and the IK, and it costs nothing at the default. It also fixes the most visible problem, the lit 3-D shading (rank 1).
- The remaining gap to the references (`compare.jpg`) is design rather than rendering: eye shape and size, jaw width, the spike layout of the hair, fists, and stance. That design lives in the 2-D head lanes and the pose table, which is C's territory.

## Rubric, before → after (`compare.jpg`; scorer `tools/char_score.py`)

| | face | stand | action |
|---|---|---|---|
| R1 tones gi/blue/skin (≤2) | 3/2/3 FAIL → 2/1/2 PASS | 3/3/2 FAIL → 2/2/2 PASS | 2/2/3 FAIL → 2/2/2 PASS |
| R2 max gradient share (≤3 %) | 2.6 % → 1.5 % PASS | 5.2 % FAIL → 2.0 % PASS | 2.5 % → 2.4 % PASS |
| R3 specks (≤25) | 24 PASS → 28 FAIL | 54 → 52 FAIL | 31 FAIL → 17 PASS |
| R4 outer/inner line (≥1.6) | 1.71 → 2.18 | 1.68 → 2.27 | 1.32 FAIL → 1.87 PASS |
| R5 heads (7.0-7.5) | 6.9 FAIL → 7.35 PASS | | |
| R6 anti-aliasing (≥0.35) | 0.385 → 0.377 | 0.372 → 0.371 | 0.374 → 0.362 |

The specks left by R3 sit next to fold lines and at the shadow slivers of the trouser folds (`qa/char_lab/after/stand_specks.jpg`). They come from authored fold decals and line halos, not from the light pass. Fixing them is a per-garment authoring job (option B's bias field, or fewer fold decals).

## Regression

The default path was checked against the original code. These stills are byte-identical between the base commit (a `git archive` of 26f28f9 sharing the plate cache) and this branch: g7 10 / 30 / 45, d1 36 and d6 28 (md5). An earlier d6 28 differed by at most 10/255 on 17 px. That still was rendered on a cold cache (691 s setup), and the difference went away on a cached re-render of both trees.

## Full rollout (estimate)

1. Make the head lane fail loudly. Re-raise in `db/h3_head.render`, or log `F.head_error` in `tools/still.py`. 0.5 day.
2. Add `style.BODY` entries for Vegeta (7.0 heads, armour shoulders), Gohan and Piccolo (from a generated model sheet each), then a check in `tools/char_lab.py` per character. 1-2 days.
3. Apply cel rules in every head lane: drop blush, gradients and second shadows under `toei` in vegeta, gohan, piccolo, frieza and fkit. Redesign Vegeta's hair as 5-7 tall flame spikes with a sharp M hairline. 3-5 days.
4. Rework the Goku and Vegeta faces against the turnaround: larger angular eyes, a thick upper lid, jaw width, and a thicker neck drawn by the lane rather than the SDF. 1 week.
5. Add model-sheet poses (`sheet_stand`: wide feet, fists, contrapposto), and in shots use `fist` grips wherever hands hang. 2-3 days.
6. Shot by shot: render each of the 41 shots at three frames with `--style toei`, review, then flip the default. Shot-level `body=` overrides (for example g7 `GB_`) still win and must be re-checked. 1 week.

Risks: shot compositions were tuned to the old proportions (contacts, `reach` targets, framing), so taller figures can clip frames or miss contacts. The colour scripts (`pal` mul/shmul) were tuned with five tones and may look flat. Re-rendering the whole film costs hours of CPU.
