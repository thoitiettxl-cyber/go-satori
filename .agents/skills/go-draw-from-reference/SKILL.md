---
name: go-draw-from-reference
description: Redraw a character, creature or prop in code from a reference image (given by the owner or generated with the image-gen skill) so it looks like professional 2-D cel art, then prove it with scores and a blind judge. Use when a new project/shot needs a subject the engine has never drawn, or when the owner says the code-drawn version is ugly ("vẽ xấu", "vẽ lại cho đẹp theo ảnh mẫu").
---

# go-draw-from-reference

The loop: **reference → read it (grid, palette) → write a 2-D cel spec by hand → render → score (S1-S6) → blind judge (S7) → fix the judge's defects → repeat until the bars pass.** Animated use: the same spec is a cutout puppet whose bones follow any `db.hero3` pose (approach C: the 3-D rig places, the 2-D drawing keeps the model-sheet shapes).

Everything runs from the repo root. `P=.mm/env/bin/python` (a Windows uv env may also have `.mm/env/Scripts/python.exe`; either works), and on Windows `export PYTHONUTF8=1`. All commands below were run on 2026-11-29 and exit 0. `front.jpg` stands for your reference's file name (e.g. `view34.jpg`); the 3/4 worked example is `chars/d2/creature.py`.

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

Look at `grid.jpg`: the reference scaled so its LONG side is 1000 px at most; **unit = grid px / grid height px** (1 px = 0.001 unit for a tall reference ≥1000 px; a wide one, e.g. 1000x667, gives 1/667). Lines every 0.05, labels every 0.1. For small parts (head, hands) crop it larger before reading points, e.g. a ~0.3-wide crop around the head: x = x0 + px / (1000 × zoom), y = y0 + py / (1000 × zoom), where x0, y0 are the crop's top-left in units and zoom = crop display px / grid px. Check one known grid line in the crop to confirm the factor. Write down per part: outline points, corner points (tips), shadow shapes, highlight slivers, inner lines.

## Step 2. Write the spec `chars/d2/<subject>.py`

Format and drawing rules are in the `db/sheet2d.py` docstring; copy `chars/d2/fighter.py` as the worked example. Essentials:

- `REF`, `PAL = region -> (base, shadow[, highlight])` (take hexes from palette.json, push shadows a bit cooler/darker), `LIGHT` (direction the light comes from), `FEET`, `HEIGHT`.
- `BONES = name -> (parent, joint)`: pelvis root, chest, head, upper/fore arm, hand, thigh, shin, foot (a creature: body, head, tail segments, wings...).
- `PARTS` back to front. Per part: `p` outline, `k` corners (`'all'` = polygon, a list = sharp tips with smooth curves between), `sh` auto shadow depth, `shp` designed shadow shapes (`shk='all'` for hard polygons), `hi` highlight slivers, `lines` inner strokes (`lw` width, `lk='all'` keeps zigzag tips), `ink=0` to skip the part's own outline.
- Helpers: `mx(P, c)` mirror about a centre line (measure the centre PER PAIR: legs and arms are rarely symmetric about the same x), `db.sheet2d.spiky(c, tips, depth, lean)` for hair, flames, fur, leaves, `db.sheet2d.ell(c, rx, ry, rot)` for eyes, pupils, spots, toes.
- Creatures: wings = a bone part (thick, `k` corners at the knuckles and tips) drawn AFTER separate membrane parts (cream, scalloped edge, `k` at the rib tips); a thigh or haunch is its own rounded part drawn over the body so no seam crosses the belly; skip part outlines (`ink=0`) between two fills that should read as one mass (green/cream seams) and add a short `lines` stroke only where the reference has one.
- Line weight: the defaults are OUT .0046 / INNER .0019 of the figure height. Chunky mascot / chibi styles want `OUT = .008` or so in the spec (creature judge round 2: the default read as thin).
- The whole silhouette gets one thick outer contour (round joins, heavier on the shadow side); part outlines are thin. Do not ink parts that should merge (bangs on hair: `ink=0` + a `lines` stroke along the tips).
- Several views of one character: specs are plain modules, so a view may import shared parts from another (`from chars.d2.goku_face34 import EYE`) and move them with its own transform.
- `POSES` (name -> {bone: (deg[, scale])}) and `HERO3 = {bone: hero3 joint}` if it will be animated (joints: pelvis chest neck head shL elL wrL hpL knL anL and R; on a front view the character's right is the viewer's left).

## Step 3. Render, score, overlay

```bash
$P tools/ref_look.py draw chars/d2/<subject>.py --out qa/ref_look/<subject> --name v1     # v1 = the FIRST attempt: keep it for the proof
$P tools/ref_look.py score refs/<subject>/front.jpg qa/ref_look/<subject>/v1.png
$P tools/ref_look.py overlay refs/<subject>/front.jpg qa/ref_look/<subject>/v1.png        # faded reference + render silhouette (red) + render ink (blue)
```

`draw` writes `<name>.png` (paper card, 1080 px tall, the reference's aspect) and `<name>_a.png` (alpha). To look at a render, crop/downscale it to ≤1000 px first (e.g. `$P -c "import cv2;im=cv2.imread('qa/ref_look/<s>/v1.png');cv2.imwrite('C:/Users/Administrator/tmp/v1s.jpg',cv2.resize(im,None,fx=.6,fy=.6))"`) or use `overlay`, which is already ≤1000 px.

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

A reference cropped by its canvas (head-and-shoulders, a fist at the lens) has its figure box = the whole image: S1 then mostly measures the free edges and sits lower (Goku action .36-.37 for drawings the judge scored 6-7); read it as a guard, not a goal, there.

S1-S6 are guards (they catch wrong shapes, colours, gradients, crumbs, flat ink, jaggies); "đẹp" is decided by S7. Self-check of S1 on refs/fighter/front.jpg: self 0.94, ellipse 0.05 (mirror 0.58 because a front view is nearly symmetric, so a mirror is not a negative there).

## Step 4. Blind judge (S7)

```bash
$P tools/ref_look.py judge refs/<subject>/front.jpg qa/ref_look/<subject>/v1.png qa/ref_look/<subject>/v2.png --out C:/Users/Administrator/tmp/r8/<subject>1 --seed 11
```

It writes `panel.jpg` (reference | 1 | 2, order from the seeded coin) and the key to `~/tmp/ref_judge_keys/` (outside the panel dir). Then call a FRESH sub-agent each round with the `subagent` tool, role general (the review role crashed on start here), `provider devin`, `model claude-sonnet-5-5` when that standalone model is exposed (otherwise use the host's mandated fallback and record the substitution), `cwd` = the panel dir, and this task:

> You are a blind art judge. Use the read tool on ONLY the image <panel path> (read it once). Do not open, list or search any other file, do not run commands. It has three columns: 'reference' (a professional 2-D anime cel character sheet) and two renders labelled 1 and 2 that a program drew to imitate the reference. Answer in English, in this exact format:
> CHOICE: <1 or 2> (which render is closer to the reference / reads more like professional 2-D anime cel art)
> SCORE1: <0-10>  SCORE2: <0-10>  (10 = indistinguishable in quality from the reference style)
> DEFECTS (for the better render, ranked by visual impact, each: body part, what is wrong vs the reference, how it should look; be concrete about shapes, proportions, line weight, shading shapes, colours):
> 1. ... (at least 10)
> Keep it under 400 words.

Only after the answer, open the key file to map 1/2 to files. Judges are noisy (the same v4 scored 6 in one round and 5.5 in the next): compare within a round, and count a version as better only when it is CHOSEN.

No sub-agent available (you are one, or the tool is missing): do not judge your own panel as S7. Stop when S1-S6 pass and two consecutive versions fix the defects you can see on the overlay, report S7 as "not run", and leave `panel.jpg` + the key for the parent or the owner.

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

Pose angles are degrees about the bone's joint, relative to the parent, **positive = clockwise on screen** (y is down): an arm hanging on the viewer's left swings outward and up with +, the viewer's-right arm with -. A second number scales the bone (foreshortening).

```bash
$P tools/ref_look.py draw chars/d2/<subject>.py --out qa/ref_look/<subject> --name pose_guard --posename guard     # spec POSES
$P tools/ref_look.py draw chars/d2/<subject>.py --out qa/ref_look/<subject> --name rig_kick --hero3 goku:kick_side  # any db.hero3 POSES entry drives the puppet
```

In code: `Puppet.load(path).draw(h=px, at=(x, y), pose=...)` returns a premultiplied RGBA layer for `db.comp`; `db.sheet2d.rig_pose(spec, fig, cam, f)` gives the pose from a posed hero3 figure and camera.

### Putting the puppet in a real shot (g7 worked example)

Use `db/d2fig.py`, not a hand-written comp step. It maps spec bones through `HERO3`, reads the hero3 pose in camera space every frame, picks a spec view by yaw, mirrors by reflect-target/fit/flip-back (do **not** swap anatomical joint labels), places the pelvis on the projected pelvis, scales by projected figure height, lifts the shadow colours with `paint.lift`, and writes optional per-part centroids into `F.d2_info` for measurement.

```bash
$P tools/render.py <shot> --jobs 3 --out out/<shot>_original.mkv --diag qa/<shot>diag_orig
$P tools/render.py <shot> --jobs 3 --style d2 --out out/<shot>_d2.mkv --diag qa/<shot>diag_d2
$P tools/d2_compare.py out/<shot>_original.mkv out/<shot>_d2.mkv --diag-a qa/<shot>diag_orig --diag-b qa/<shot>diag_d2 --cuts <first frame after each cut> --out qa/<shot>_d2compare
```

`--style d2` is opt-in; default frames must be md5-identical to the same frames rendered from the base commit. `--diag` writes atomic per-frame JSON + a small alpha NPZ from each render worker. `tools/d2_compare.py` writes a labelled side-by-side mp4, a contact strip, temporal flicker in the union of character masks, and per-part centroid pops. Exclude deliberate cuts (`--cuts 20,30,40,60` for g7); do not call a cut a pop.

Worked result: `chars/d2/goku_bare34.py` in shot g7, with the measurement log in `look/goku_d2/README.md`. g7 needed only the 3/4 view because measured yaw stayed within ±55 degrees. Its first strict pop gate failed at the mirror crossing (frames 5-7): a mirrored 3/4 face is not a front-view inbetween. The next correct iteration is a real front/opposite 3/4 spec plus a designed transition, not metric loosening.

## Step 7. Proof sheet

```bash
$P tools/ref_look.py sheet refs/<subject>/front.jpg "first=qa/ref_look/<subject>/v1.png" "final=qa/ref_look/<subject>/v3.png" --out look/ref2d/<subject>_sheet.jpg
```

Commit the spec, the reference (+ prompts.txt) and the sheet (`git add -f` if a path is ignored). Report: reference | first | final with S1-S7, the judge's remaining defects, what you could not run.

## Traps

- Black hair counted as ink: `palette` puts V < 0.18 into `ink_share` (0.38 on the Goku face) and its families then show only the grey edge pixels; give black regions a base near the printed `ink_hex` (Goku v4: grey hair → near-black won the judge 7 : 6).
- Dark cloth counted as ink: `ref_look` treats V < 0.18 as ink; near-black regions darker than that score as line, not colour.
- A part drawn later covers earlier lines and parts: brows under bangs vanish; arms drawn after the torso hide the shoulder joint (draw arms first).
- Mirror centre: measure it per pair (`mx(P, c)`); a wrong centre shifts a leg and drops S1/area IoU at once (fighter v3: 0.30 → 0.37 after fixing it).
- The puppet is flat: a pose that swings an arm behind the body still draws it in its PARTS order, and a 3-D turn of the head needs another view's spec. Draw one spec per view (front, 3/4, profile) and switch by yaw; when a shot crosses facing-zero, a mirrored 3/4 drawing still pops unless a front/transition view exists.
- Mirroring a shot puppet: reflect the target skeleton, fit, then flip the rendered puppet back. Do not swap L/R target labels; reflect/fit/flip is the round trip that keeps anatomical joints continuous. Keep part names anatomical (a 3/4 reference's screen-left foot may be anatomical right) or the pop metric becomes meaningless.
- Spec `HEIGHT` is full figure height including hair. Do not add a toe-to-crown `HEIGHT_3D` override unless the rig is deliberately meant to exclude hair; it makes the shot puppet too small.
- `tools/` is git-ignored except an allow-list: a new tool needs a `!tools/<name>` line in `.gitignore`.
- Never pipe an empty here-doc into Python (`python - <<EOF` with no body); write scripts to `~/tmp` and run them.
- Images in your context: read crops ≤1000 px (`grid.jpg`, crops of it, `overlay`), never the full-size reference repeatedly; leave visual comparison to the judge.
