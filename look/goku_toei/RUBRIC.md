# Character look rubric (Toei/Toriyama cel), measured by `tools/char_score.py`

Fixed before the scored before/after renders. Earlier spike iterations (shading, hair, line weight) were judged by eye only; R4 and R6 thresholds come from the synthetic self-check. R4 was first written as >= 2.0. It was lowered to 1.6 after the self-check showed that the measure under-reads thin lines (a drawn 3:1 pair measures 1.77). This change was made after one scoring run had been seen. Under the original 2.0 line, the after scores are face 2.18 PASS, stand 2.27 PASS, action 1.87 FAIL, and every before view FAILs.
Inputs: `tools/char_lab.py` writes `<view>.png` (RGB, figure on a flat paper card) and `<view>_a.png` (the figure's alpha) for the views `face`, `stand`, `action`.

| # | Criterion | How it is measured | Pass |
|---|---|---|---|
| R1 | Flat tones per material | Inside the figure, pixels are classed by colour as gi orange / blue cloth / skin. Interior pixels only: eroded 2 px, ink and its 2 px halo removed. Colours are merged greedily within RGB distance 10. Tones = clusters that hold >= 3 % of the class. | <= 2 per material (base + one shadow) |
| R2 | No gradient | The share of interior class pixels that fall in clusters < 3 % (soft ramps, blush, glows, speckle). | <= 3 % per material |
| R3 | Designed shadow shapes, not specks | Connected regions of one tone inside a material, 6 px <= area < 0.05 % of the figure area. Counted on all three classes together. | <= 25 per view |
| R4 | Line taper: thick outside, thin inside | Ink = near-black, low-saturation pixels, minus hair (dark blobs with distance-transform max > 7 px, dilated 3 px). Width = 2 x area / perimeter of the stroke set (a long L x w stroke gives w). Outer = ink within 10 px of the figure edge; inner = ink more than 14 px inside. Ratio = outer width / inner width. | >= 1.6 (on the synthetic check, a drawn 9 px outline over a 3 px inner line measures 1.77, and equal 3 px lines measure 1.02) |
| R5 | Heroic proportions | `H / head height` of the body model (`CHAR_BODY[...]['heads']`, overridden by `db/style.BODY` under `toei`). | 7.0 - 7.5 |
| R6 | No jaggies | The share of the figure's boundary pixels with partial alpha (0.04 < a < 0.96). | >= 0.35 (synthetic check: an anti-aliased disc measures 0.46, the same disc without anti-aliasing measures 0.00) |
| R7 | Thumbnail read (by eye) | A black silhouette of each view at 120 px tall goes on the contact sheet. Not scored by number. | the pose and the hair read |

Scorer self-check (`tools/char_score.py --selftest`, synthetic discs): a flat two-tone disc gives R1 = 2 tones. The same disc with a linear gradient gives 9 tones (R1 FAIL), so R1 catches gradients. R2 catches fine noise that R1 merges away.

Not covered: face likeness, expression, pose acting. These are judged by eye against the reference sheet in `refs/goku/`.
