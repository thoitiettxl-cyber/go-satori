---
name: go-draw-from-reference
description: Redraw a character, creature or prop in code from a reference image (given by the owner or generated with the image-gen skill) so it looks like professional 2-D cel art, then prove it with scores and a blind judge. Use when a new project/shot needs a subject the engine has never drawn, or when the owner says the code-drawn version is ugly ("vẽ xấu", "vẽ lại cho đẹp theo ảnh mẫu").
---

# go-draw-from-reference

The loop: **reference → read it (grid, palette) → write a 2-D cel spec by hand → render → score (S1-S6) → blind judge (S7) → fix the judge's defects → repeat until the bars pass.** Animated use: the same spec is a cutout puppet whose bones follow any `db.hero3` pose (approach C: the 3-D rig places, the 2-D drawing keeps the model-sheet shapes).

Everything runs from the repo root. `P=.mm/env/bin/python`, and on Windows `export PYTHONUTF8=1`. All commands below were run on 2026-11-29 and exit 0.

## Rules (the project premise, README.md)

- The reference is a **model sheet to look at**, never part of the film: no pixel of it is pasted, traced or auto-vectorised into a frame. Keep it in `refs/<subject>/` (JPEG, ≤1400 px long side, ≤~300 KB) with its prompt in `refs/<subject>/prompts.txt`.
- Shapes are written by hand: you read coordinates off the grid by eye and type them (a few to ~30 points per part). Measurement tools (palette, masks, scores) may read the reference; the drawing code may not.
- The film's default path must stay byte-identical. A new spec is a new file under `chars/d2/`; nothing in `film.py` or `shots/` loads it until a shot opts in.
- No image files, fonts, models or packages are added to the film (AGENTS.md section 5). Commit refs only as references.

## Step 0. Get a reference

Owner image: copy it to `refs/<subject>/<view>.jpg`. Otherwise generate one (≈30-90 s; see `C:/Users/Administrator/.agents/skills/image-gen/SKILL.md`):

```bash
python C:/Users/Administrator/.agents/skills/image-gen/gen-image.py "Character model sheet, single full-body front view of <subject, costume, colours, pose>. Clean flat 2-D anime cel style: one base colour plus one hard shadow colour per region, clean confident black ink outline thicker on the outside, no gradients, no texture. Plain white background, whole figure visible head to toe, centred, no text." --out C:/Users/Administrator/tmp/<subject>.png
$P -c "import cv2;im=cv2.imread('C:/Users/Administrator/tmp/<subject>.png');h,w=im.shape[:2];k=min(1,1400/max(h,w));cv2.imwrite('refs/<subject>/front.jpg',cv2.resize(im,(int(w*k),int(h*k)),interpolation=cv2.INTER_AREA),[cv2.IMWRITE_JPEG_QUALITY,90])"
```

Prompt rules that matter: ONE figure (the silhouette score needs a single mask), plain white background, whole figure inside the canvas, flat cel colours, the view you will draw (front / 3-4 / profile). Ask for an "ORIGINAL" design when the subject must not copy a franchise.

## Step 1. Read the reference

```bash
$P tools/ref_look.py grid refs/<subject>/front.jpg --out qa/ref_look/<subject>       # grid.jpg + figure box; units = image HEIGHT (y 0..1 down, x 0..w/h)
$P tools/ref_look.py palette refs/<subject>/front.jpg --out qa/ref_look/<subject>    # palette.json: flat families, share, shadow guess
$P tools/ref_look.py selftest refs/<subject>/front.jpg                              # S1 self / mirror / ellipse: the bar (.45) must sit above the ellipse
```

Look at `grid.jpg` (≤1000 px). For small parts (head, hands) crop it larger before reading points, e.g. a ~0.3-wide crop around the head. Compute units from the crop: x = x0 + px / (crop px per unit). Write down per part: outline points, corner points (tips), shadow shapes, highlight slivers, inner lines.

## Step 2. Write the spec `chars/d2/<subject>.py`

Format and drawing rules are in the `db/sheet2d.py` docstring; copy `chars/d2/fighter.py` as the worked example. Essentials:

- `REF`, `PAL = region -> (base, shadow[, highlight])` (take hexes from palette.json, push shadows a bit cooler/darker), `LIGHT` (direction the light comes from), `FEET`, `HEIGHT`.
- `BONES = name -> (parent, joint)`: pelvis root, chest, head, upper/fore arm, hand, thigh, shin, foot (a creature: body, head, tail segments, wings...).
- `PARTS` back to front. Per part: `p` outline, `k` corners (`'all'` = polygon, a list = sharp tips with smooth curves between), `sh` auto shadow depth, `shp` designed shadow shapes (`shk='all'` for hard polygons), `hi` highlight slivers, `lines` inner strokes (`lw` width, `lk='all'` keeps zigzag tips), `ink=0` to skip the part's own outline.
- Helpers: `mx(P, c)` mirror about a centre line (measure the centre PER PAIR: legs and arms are rarely symmetric about the same x), `db.sheet2d.spiky(c, tips, depth, lean)` for hair, flames, fur, leaves.
- The whole silhouette gets one thick outer contour (round joins, heavier on the shadow side); part outlines are thin. Do not ink parts that should merge (bangs on hair: `ink=0` + a `lines` stroke along the tips).
- `POSES` (name -> {bone: (deg[, scale])}) and `HERO3 = {bone: hero3 joint}` if it will be animated (joints: pelvis chest neck head shL elL wrL hpL knL anL and R; on a front view the character's right is the viewer's left).

## Step 3. Render, score, overlay

```bash
$P tools/ref_look.py draw chars/d2/<subject>.py --out qa/ref_look/<subject> --name v1     # v1 = the FIRST attempt: keep it for the proof
$P tools/ref_look.py score refs/<subject>/front.jpg qa/ref_look/<subject>/v1.png
$P tools/ref_look.py overlay refs/<subject>/front.jpg qa/ref_look/<subject>/v1.png        # faded reference + render silhouette (red) + render ink (blue)
```

Bars (fixed before the first render; do not move them after seeing data without writing down why):

| # | What | Pass |
|---|---|---|
| S1 | silhouette Boundary IoU vs the reference (aligned by height and bottom centre, best of ±4 % shifts) | ≥ 0.45 |
| S2 | palette distance: share-weighted mean ΔE (Lab) from each reference family to the nearest render family | ≤ 12 |
| S3 | gradient share: non-ink figure pixels outside flat colours (≥1 % each) | ≤ 0.03 |
| S4 | specks: tiny islands of a flat colour | ≤ 25 |
| S5 | outer / inner line width | ≥ 1.6 |
| S6 | anti-aliased edge share | ≥ 0.35 |
| S7 | blind judge (below): chosen over the previous version AND its score | ≥ 6 / 10 |

S1-S6 are guards (they catch wrong shapes, colours, gradients, crumbs, flat ink, jaggies); "đẹp" is decided by S7. Self-check of S1 on refs/fighter/front.jpg: self 0.94, ellipse 0.05 (mirror 0.58 because a front view is nearly symmetric, so a mirror is not a negative there).

## Step 4. Blind judge (S7)

```bash
$P tools/ref_look.py judge refs/<subject>/front.jpg qa/ref_look/<subject>/v1.png qa/ref_look/<subject>/v2.png --out C:/Users/Administrator/tmp/r8/<subject>1 --seed 11
```

It writes `panel.jpg` (reference | 1 | 2, order from the seeded coin) and the key to `~/tmp/ref_judge_keys/` (outside the panel dir). Then call a FRESH sub-agent each round with the `subagent` tool, role general (the review role crashed on start here), `provider devin`, `model claude-sonnet-5-5`, `cwd` = the panel dir, and this task:

> You are a blind art judge. Use the read tool on ONLY the image <panel path> (read it once). Do not open, list or search any other file, do not run commands. It has three columns: 'reference' (a professional 2-D anime cel character sheet) and two renders labelled 1 and 2 that a program drew to imitate the reference. Answer in English, in this exact format:
> CHOICE: <1 or 2> (which render is closer to the reference / reads more like professional 2-D anime cel art)
> SCORE1: <0-10>  SCORE2: <0-10>  (10 = indistinguishable in quality from the reference style)
> DEFECTS (for the better render, ranked by visual impact, each: body part, what is wrong vs the reference, how it should look; be concrete about shapes, proportions, line weight, shading shapes, colours):
> 1. ... (at least 10)
> Keep it under 400 words.

Only after the answer, open the key file to map 1/2 to files. Without a sub-agent (no tool), the owner can judge the same panel.

## Step 5. Iterate

Fix the top 3-6 defects, render `v2`, `v3` ..., re-score, re-judge the new version against the previous best (new sub-agent each round). Stop when S2-S6 pass and S7 passes; report S1 honestly if it is still under the bar. Typical first-round defects and their fix in the spec:

| Defect | Fix |
|---|---|
| hair is a round spiky ball / helmet | read every tip AND valley off the grid (explicit list, corners at tips only), fewer deeper locks, dark under-layer part, thin highlight slivers (not big triangles), shadow wedges `shp` |
| eyes generic / sleepy | heavy upper lid as a filled dark shape, iris touching the lid, white highlight via `hi` on the iris part, brows drawn AFTER the bangs |
| hands are mitten blobs | smaller fist outline, 3 knuckle `lines` and a thumb stroke |
| arms are tubes | bulge points at deltoid / biceps / forearm, taper to the wrist, inner-side `shp` shadow |
| cloth is a flat block | designed fold shadows as hard polygons (`shk='all'`) radiating from belt / knees, a few crease `lines` |
| outline grey / uniform | near-black INK (default), one thick outer contour; keep part outlines thin |

## Step 6. Poses and animation (approach C)

```bash
$P tools/ref_look.py draw chars/d2/<subject>.py --out qa/ref_look/<subject> --name pose_guard --posename guard     # spec POSES
$P tools/ref_look.py draw chars/d2/<subject>.py --out qa/ref_look/<subject> --name rig_kick --hero3 goku:kick_side  # any db.hero3 POSES entry drives the puppet
```

In code: `Puppet.load(path).draw(h=px, at=(x, y), pose=...)` returns a premultiplied RGBA layer for `db.comp`; `db.sheet2d.rig_pose(spec, fig, cam, f)` gives the pose from a posed hero3 figure and camera.

## Step 7. Proof sheet

```bash
$P tools/ref_look.py sheet refs/<subject>/front.jpg "first=qa/ref_look/<subject>/v1.png" "final=qa/ref_look/<subject>/v3.png" --out look/ref2d/<subject>_sheet.jpg
```

Commit the spec, the reference (+ prompts.txt) and the sheet (`git add -f` if a path is ignored). Report: reference | first | final with S1-S7, the judge's remaining defects, what you could not run.

## Traps

- Dark cloth counted as ink: `ref_look` treats V < 0.18 as ink; near-black regions darker than that score as line, not colour.
- A part drawn later covers earlier lines and parts: brows under bangs vanish; arms drawn after the torso hide the shoulder joint (draw arms first).
- Mirror centre: measure it per pair (`mx(P, c)`); a wrong centre shifts a leg and drops S1/area IoU at once (fighter v3: 0.30 → 0.37 after fixing it).
- The puppet is flat: a pose that swings an arm behind the body still draws it in its PARTS order, and a 3-D turn of the head needs another view's spec. Draw one spec per view (front, 3/4, profile) and switch by yaw.
- `tools/` is git-ignored except an allow-list: a new tool needs a `!tools/<name>` line in `.gitignore`.
- Never pipe an empty here-doc into Python (`python - <<EOF` with no body); write scripts to `~/tmp` and run them.
- Images in your context: read crops ≤1000 px (`grid.jpg`, crops of it, `overlay`), never the full-size reference repeatedly; leave visual comparison to the judge.
