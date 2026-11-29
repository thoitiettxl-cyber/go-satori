---
name: go-character-design
description: Add, re-dress or cast a fighter for a go-satori film the way the engine does it - hero3 Fig bodies (proportions, outfit materials, variants), head lanes and their exact expression names, hair states, palettes matched to the place - with a reference sheet from image-gen and a probe that fails on silent off-model fallbacks. Use whenever a shot needs a character that is not already posed in an original shot, or a new expression/outfit.
---

# Characters: cast, re-dress, add, keep on model

In the original every fighter is a `db.hero3.Fig`: a posed 3-D body inked as a cel from any camera, with a "head lane" that draws the face. A character goes off model in a new film through three silent fallbacks, not through bad art:
1. **Wrong expression name.** The lane raises KeyError, `db/h3_head.py:125-127` swallows it, and the figure gets the generic built-in head. The original has this bug itself: Goku `expr='shout'` at `shots/d2.py:204`. The Goku lane has no `shout`, so frame 70 renders the built-in head. Measured: `qa.py probe d2 70` → `head_error KeyError('shout')`.
2. **A new name with no head lane.** The figure gets the built-in head, which is bald for unknown names (`db/h3_head.py:72-91`, `own()` :182). No error at all.
3. **Figure too small.** Below `lane_min = 15` px per head unit (`db/hero3.py:49`), about 200 px of figure height, the lane is skipped by design and the built-in head is used.

`.agents/skills/go-render-and-qa/scripts/qa.py probe <shot>` **fails** on 1 and 2. Case 3 is by design (a distant figure gets the small head), so the probe does not fail it. It reports `head_s` (px per head unit) for every fighter, and the film gate requires at least one shot with `head_s` ≥ 60, where the lane face is guaranteed. Read `head_s` < 15 on a figure that should show a face as a framing error. Run the probe on every shot that has a fighter.

## 1. Cast from what exists (cheapest, most on-model)
`Fig(char, variant='clean', spec=None, seed=0, scale=1.0, body=None)` (`db/hero3.py:45`). Verified tables (`uv run python -c "from db import h3_pose, h3_body; ..."`, exit 0):
- chars: `frieza gohan goku kid piccolo vegeta` (`db/h3_pose.py:40-47`). Heights m: goku 1.76, vegeta 1.64, frieza 1.60, piccolo 2.12, gohan 1.14, kid 1.10.
- variants (`db/h3_body.py:28-32`): goku `bare clean ssj ssjclean torn ui waist` · vegeta `clean nogear shattered ssj ssjshattered` · frieza `clean` · piccolo `clean nocape torn` · gohan `clean nohat` · kid `bare clean`. A typo'd variant silently means `clean` (`db/hero3.py:46`).
- **expression names per lane** (anything else = silent fallback):
  - goku (`chars/goku_head.py:107`): `blank calm determined fear grief griefhid grin grit laugh rage roar scream scream_a scream_b scream_d serene serious shock shut smile smirk ui`. There is **no `shout`**: use `scream_b` or `roar`.
  - vegeta (`chars/vegeta.py:21`): `away ego fire huff move pain peace pride scorn shock shout smile`
  - frieza (`chars/frieza.py:20`): `closed contempt cruel disbelief empty fear polite rage serene surprise`
  - piccolo (`chars/piccolo.py:28`): `drenched gentle neutral oneeye shield shout shut startled stern` · gohan (`chars/gohan.py:31`): `determined gentle laugh neutral shout shut smile terror wonder worry`
  - kid / built-in head: any string (MOOD map, never fails).
- hair: `expr=dict(expr=..., hair='ssj'|'ui'|'base'|'s1'..'s5')` on goku (`chars/goku.py:9`, `chars/goku_hair.py:163-175`). `ssj` brings gold hair and teal eyes by itself. **The Vegeta lane ignores `hair`** (`db/h3_head.py:82` whitelist), so `Fig('vegeta','ssj')` keeps black lane hair in close shots.

## 2. Re-dress an existing body (a new-looking fighter, zero engine edits)
Verified render (white gi, black belt, red wristbands on a taller Goku body; `head_error None`, 748 px tall):
```python
WH = dict(gi=('#ffffff','#ece9e3','#b3b6c8','#74779c'), belt=('#3a3a40','#1d1d22','#0e0e12','#050507'),
          band=('#e0524a','#b2302c','#6e1a1c','#3a0c10'), under=('#3a3a40','#26262c','#141418','#08080a'))   # MATS 4-tuples (light, base, shadow, deep), db/h3_body.py:9
A = Fig('goku', 'clean', spec=dict(disc=None), body=dict(H=1.84, heads=7.2, sw=.124), seed=11)          # disc=None: no 悟 on the chest
L = A.draw(cam, f, pal=dict(PAL_OF_THE_PLACE, mats=WH), expr=dict(expr='determined'))                   # recolour per draw (db/h3_draw.py:109)
```
- `spec=` layers over `SPEC[char]` (`db/h3_body.py:66`), `body=` over `CHAR_BODY[char]` (`db/hero3.py:47`), `pal['mats']` recolours materials for that draw only.
- Trap found by running: `spec=dict(under=None)` on a `top='gi'` body **crashes** (`AttributeError ... startswith` in `db/h3_draw.py:257`; the sleeves read `sp['under']` at `db/h3_body.py:262`). Recolour `under` through `mats` instead.
- `spec['shoe']` must be one of `goku vegeta frieza piccolo kid` (literal dicts at `db/h3_body.py:650,671,673`, `db/h3_smear.py:30`); anything else is a KeyError.
- Body keys are fractions of H (`db/h3_pose.py:38`). Adults keep `muscle >= .3` (below that the child gi construction switches on, `db/h3_body.py:212`). Adult `heads` runs 6.2-7.7, kids 3.6-4.1. Do not make a child by lowering `H` alone.
- Hair colour is not a material. It is the lane's light palette (`chars/goku_light.py:11` BLACK). Black, gold (`ssj`) and silver (`ui`) work. Any other colour needs a lane light dict or your own `head_fn` (unverified path, so probe it first).

## 3. Add a new named fighter (own proportions + a real face)
Register at runtime from the shot file. Do not edit the engine tables: the dicts are imported by reference (`db/hero3.py:39-40`). Verified with a hero3 **Krillin** (six dots, `shout`, 805 px, no error):
```python
from db import h3_pose, h3_body
from chars.friends import Krillin                                     # FRIENDS-kit heads: Krillin, Bulma, Roshi (chars/friends.py:72,119,162)
h3_pose.CHAR_BODY['krillin'] = dict(H=1.53, heads=5.6, sw=.128, limb=1.02, chest=1.04)
h3_body.SPEC['krillin'] = dict(h3_body.SPEC['goku'], hair='krillin', disc='亀')
def krillin_head(cel, H, info): return Krillin.head(cel, H, info)    # >= 3 positional params -> fn(cel, H, info) (db/h3_head.py:116)
krillin_head.parts = True                                             # called for 'back' then 'front' (db/h3_head.py:117-120)
K = Fig('krillin', seed=13); L = K.draw(cam, f, head_fn=krillin_head, expr=dict(expr='shout'))   # Krillin names (chars/friends.py:111 KE): neutral grin firm hope shout
```
- A callable `head_fn` **re-raises** errors (`db/h3_head.py:126`). That is the loud mode you want. `head_fn='lane'` still swallows.
- A truly new face: copy the FRIENDS pattern (`chars/friends.py:104-149`: a design dict, an expression dict, `FHead.of` + `Face(...)`, then `base() features() contour()`). That is about 100 lines per character. Budget a probe sheet at three sizes.

## 4. Reference first (allowed by the owner), then draw in code
For the general skill of looking at a reference image and redrawing it well in code (faces, hair, folds, a new creature or prop), use `.agents/skills/go-draw-from-reference/SKILL.md` (merged in PR #2). This section covers only the model-sheet step for a hero3 fighter.
If you do not know how a character or outfit should look, generate a model sheet and match it **in code**. Never paste or trace the bitmap into frames.
```bash
uv run --no-project python C:/Users/Administrator/.agents/skills/image-gen/gen-image.py "Character model sheet, 1990s Dragon Ball Z TV anime cel style: <who>, <hair>, <outfit with colours>. Turnaround front, three-quarter, side, back, full body, fighting stance, flat colours with one shadow tone, clean black ink outlines, plain light grey background, colour swatches row at the bottom." --out <abs>/films/<name>/refs/<char>_sheet.png
```
That command ran here in about 60 s and printed `{"ok": true, ...}`. Save the prompt next to the PNG (`<char>_sheet.prompt.txt`), `read` the PNG, then pick the MATS hex values from its swatches. Exit 3 means the cloud session is unavailable: report it and do not create a new session.

## 5. Light the figure like the place (this is most of "on model")
`F.draw(..., light=, pal=, rim=, key=)`. `light` is the direction **to** the light in camera space (x right, y up, z toward us) (`db/hero3.py:4-25`).
| place (`land.ground` look) | figure kw used by the original |
|---|---|
| `first` (dawn table, g7/g8) | `pal=dict(base='dawn', mul=(.80,.70,.84), shmul=(.46,.38,.62), litmul=(1.0,.86,.84), add='#080514', ink='#140c1c')`, `light=(.65,.6,.35)`, `rim=dict(dir=(.75,.60,-.25), col='#ffe6e0', thr=.46, amt=.8)` (`shots/g7.py:14-16,123`) |
| `night` (d2/d3) | `pal=dict(base='night', mul='#a99fd6', litmul='#f4ecff', shmul='#4c418c')`, violet rim `dict(dir=(.7,.5,-.5), col='#d9b4ff', thr=.46, amt=a)` (`shots/d3.py:13-14`) |
| `storm` (g1/f4) | warm hero `dict(base='gold', mul='#ffe6ae', shmul='#b87a48')`, cold foe `dict(base='storm', mul='#bcc7c2', shmul='#4d5c60')` (`shots/g1.py:137`) |
| space (g4) | lights from `sky.space(...)` `Lg['light'/'rim'/'earth']` (`shots/g4.py:115-116`) |
Two figures in one frame: `compose([(A, kwA), (B, kwB)], cam, g)` gives per-pixel occlusion (`db/hero3.py:231`).

## 6. Sizes and cost
- Figure height px ≈ `focal * H / distance`. The body LOD switches at 130 / 320 px (`db/h3_body.py:68`). The lane face needs ≳ 200 px (adults). A fighter far away: `ki_stage.safe(F, cam, f, ...)` retries without a head instead of crashing (`db/ki_stage.py:9`). Or draw it big and shrink it (`shots/d6.py:36` `tiny`).
- A draw costs about 0.5-1.2 s per figure (`db/hero3.py:31`). Measured here: two figures composed in 11.7-12.3 s cold, about 4-6 s/frame of shot wall time with `--jobs 8`.

## Check (done when)
```bash
uv run python .agents/skills/go-render-and-qa/scripts/qa.py probe <shot>          # PASS = no head fallback, no unknown-lane head, finite picture
```
Then view `qa/probe_<shot>/probe_sheet.jpg` next to the reference sheet: same silhouette, same colour blocks, the face reads at the film's real camera distances.

## Traps
- `pal` presets are names (`day dawn lamp night moon dark fire beam gold rain storm space ki grey`). A `Pal` object built once caches its materials (`db/h3_draw.py:111,115`), so changing MATS later has no effect.
- `Fig.anim` resets `reach` every frame (`db/hero3.py:75`). Contacts are set in `frame()` (go-fight-choreography).
- Left/right in poses are the character's own sides (`db/h3_pose.py:2`).
- `chars/figs_lead.py` and `chars/*_hands.py` are per-shot drawings tied to original shot ids. They are not a character library.
