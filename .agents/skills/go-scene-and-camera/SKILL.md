---
name: go-scene-and-camera
description: Build the place, the camera and the energy effects of a go-satori shot the way the original does - land/sky places with valid looks, a tiled tournament ring (scripts/arena.py), Camera3D conventions, orbit/push/shake moves with the original's numbers, auras, beams, rings, dust, debris and the finish grade. Use when a shot needs a background or arena, a camera move, light that matches, or ki/impact effects.
---

# Place, camera, effects

The original's fight shots look like one world because **one `Camera3D` per frame drives the place, the fighters and the effects** (`db/cam.py`). The place is painted from real geometry with it (`db/land*.py`). Figures are posed in metres and drawn from it (`db/hero3.py`). Rings, dust and debris live in the same metres (`db/ki_hit.py ring3`, `db/phys*.py`). A pasted 2-D background, or effects drawn in screen pixels that do not follow the camera, is what makes a variant look cheap.

## 1. Conventions (`db/cam.py:1-40`)
- World: **+X right, +Y forward (into the picture), +Z up, metres**. Screen px origin top-left, y down. 1920×1080.
- `Camera3D(eye, target, focal=1500., w=W, h=H, cx=None, cy=None, roll=0.)`. `focal` is in **pixels**: 900 space, 1000-1500 normal, 1640-1900 tight, 2180-2900 long lens (g1, f4). `cam.project(P) -> (px, z)`: check `z > .3` yourself before using px. `cam.clip_seg(a, b)` gives a near-plane-safe segment. `cam.scale(P)` gives px per metre.
- **Shake = move the principal point**, not the eye: `Camera3D(e, t, foc, cx=W/2+s[0], cy=H/2+s[1])` (`shots/g1.py:96-104`, `shots/d2.py:144`). The world stays rigid.

## 2. Places that exist (pick one, do not paint a flat backdrop)
| call | what | notes |
|---|---|---|
| `land.ground(cam, t, time, moon=None, fires=(), rings=(), crater=())` (`db/land.py:324`) | the heroes' table: a flat round mesa top at z ≈ 33.92 m around (0, -22), coast and sea behind | **the arena of the original** (d1, d2, g1, f4, g7, g8). Standing height: `land.ground_z(x, y)` |
| `land.coast(cam, t, time, ...)` (`db/land.py:148`) | corridor between mesas over the night sea | flight / chase |
| `land.waste(cam, t, time, trench=, crater=)` (`db/land.py:335`) | flat land to the horizon | open desert |
| `sky.space(az, f, pitch, roll, focal)` → `(img, L)` (`shots/g4.py:113`) | orbit, Earth below | fight in space; feed `L['light']` to the figures |
| `sky.Ring().frame(cam, f, k=, gold=)` | storm ceiling with a hole | pass as `sky=` to `land.ground` (g1) |
- `time` must have a sky: `night storm rain first` work without `sky=` (`db/land_sky.py:69` SKIES + night). `land.ground(cam, 0., 'dawn')` **raises KeyError 'dawn'** (seen here); `gold`, `dawn`, `lake` need `sky=`.
- Measured: `land.ground` takes 6.5 s (night) to 40-60 s (`first`, cold sky panorama) on the first call of each process, then about 1 s per frame. While the camera moves, render it on **every** frame with that frame's camera, as d2 and g1 do: a plate held on twos under a moving camera makes the feet slide. Cache it only for a camera that holds still (the plate idiom of `shots/f4.py:28-31`). Cache files go under `cache/` with **your own version string** and an atomic write (`np.save(tmp); os.replace(tmp, p)`, as `shots/d6.py:56-64` does). Any change to the plate's inputs must change the file name.

## 3. A tournament ring (no such builder in the engine; this one is tested)
`.agents/skills/go-scene-and-camera/scripts/arena.py`: a square stone-tile ring with a raised lip, painted per pixel in true perspective. It uses the method of `shots/d2.py:261-273` rocktop, works with the camera inside the ring square, and has contact shadows:
```python
sys.path.insert(0, os.path.join(ROOT, '.agents', 'skills', 'go-scene-and-camera', 'scripts')); import arena
R = arena.Ring(centre=(0., -22.), half=6., top=land.ground_z(0, -22.) + .45, pal='first')   # pal: first night storm rain or a dict
img = R.paint(land.ground(cam, t, 'first', moon=None).img, cam)       # place first, then the ring
img = R.shadow(img, cam, x, y, amt=.42 * (1 - height / 1.2))           # before the figures
F.place(x, y, R.top, heading)                                          # fighters stand on R.top
```
Seen in `.agents/skills/go-fight-choreography/templates/duel_shot.py`, which renders and passes QA.

## 4. Camera moves with the original's numbers
- **Orbit the fighters' midpoint**, the film's workhorse: `e = mid + (sin a·d, -cos a·d, ez)`. a = azimuth, d = 2.5-6 m, ez = -0.4..+1.8 m. Move the azimuth **fast between beats and slow on them**, so the action reads from the side (`shots/g4.py:38-43` AZ table, one full turn in 80 f; `shots/g1.py:22,94-104`).
- Distance tells the hit: tight 2.15-2.3 m at the contact, 4-6 m between hits (g1 `d` keys).
- Roll ±.02-.20 rad for energy: `roll = .10*sin(f*.085+.5)` (g4), `.20*sin((f-20)*.17)` (g1).
- Shake: a sum of decaying Lissajous, one term per impact. `a += [sin(k*2.7+t0), cos(k*2.2+t0)] * amp * exp(-k/2.2)` (`shots/g1.py:86-90`). Amplitudes: blocks/grazes 8-14 px, hits 16-30 px, the biggest blow 34-42 px, τ ≈ 2 frames. The 2-D alternative is `ki_stage.shaken(img, *kick(f, [(frame, size)], amp, decay))` (`db/ki_stage.py:30-41`).
- A high, far camera (9-10 m away, 4 m up) shows mostly floor and reads empty. Wides that worked in the tests: 6-8 m away, eye 0.9-2.4 m above the ring, focal 1500.
- Framing: two fighters full figure in a wide; the contact point near the frame centre at the hit; fighters ≥ 200 px tall whenever a face must read (go-character-design). Keep a figure clear of the frame edge unless it exits on purpose (`qa.py probe` reports `touches_edge`).

## 5. Effects (pure functions of f, premultiplied RGBA layers; `img = ki.put(img, layer)`, light `img = ki.add(img, light)`)
- Aura: `A = ki.aura(F.last(), f, 'gold'|'blue'|'violet'|'silver', power, seed, height=.42, face=ki_stage.face(F))`, then `img = A.under(img)`, then the figure, then `img = A.over(img)` (`db/ki_aura.py:98`, `shots/g1.py:151-152`). `ki.envelope(f, on, off, flares)` drives power over time.
- Pressure ring at a contact: `ki.ring3(cam, p, axis, rad, thick, kind, seed, depth=.05)` for 5-7 frames, `rad = s*(.14 + 1.8*(1-(1-k/5)**2))` (`shots/d2.py:283-299`). Plus a white 22-spike starburst for 2 frames (`shots/d2.py:292`).
- Impact frame: `ki.impact(img, n, x, y, subject=L, accent=)` with n = 0..7, a different n per big hit (`db/ki_hit.py:93`; g1 uses 3 and 2, d2 1, d5 5). It lasts one frame and is followed by one flash frame (`shots/d2.py:234`).
- Beams: `ki.Axis3(cam, A, B, R0)`, `ki.beam(ax, f, kind, head=...)`, `ki.ignite(...)`, `ki.helix` (`db/ki_beam.py:29,133,375,161`). Thin volleys: `ki.volley(...)` (`shots/f4.py:88`, `shots/g4.py:110`). numpy-2 note: `shots/d5.py:61-70` re-implements `Axis3.__init__`, so probe a still before you use `Axis3`.
- Vanish / after-image: `ki.vanish(layer, k, ...)` k = 0..3 over 4 frames; `ki.inkwash(layer, age, ...)` (`shots/g4.py:121-125,142`).
- Dust: rows from `phys_dust.dust_ring(t, (x, y), r0, v0, minor, n, m, seed, life, drag, floor, rise)` rendered with `phys_dust.lobes_layer(cam, rows, pal, light, ss=1.25)`. Use a palette that matches the place: `dawn` for `first`, `night`, `storm`, `grey` for rain (`db/phys_core.py:185`). `gold` is a fire palette and looks like yellow nuggets on a dawn ring (seen here). Split rows by depth to sandwich a figure (`shots/f4.py:78`).
- Debris: `phys_rock.grit(cel, cam, t, origin, n, speed, up, size, col, col2, seed, floor=)` (`db/phys_rock.py:438`), `phys_kit.Crater / PillarBurst / BootPlant`.
- Speed: `F.smear(cam, f-1.4, f, limb)` under the figure; `tails(layer, (dx, dy), n)` dry-brush speed tails; `stretch(layer, p, dir, k)` for a one-frame blade (`db/h3_smear.py`, `shots/d2.py:259`).

## 6. Finish (grade)
`Shot.finish = dict(...)` is passed to the **second** `comp.finish` (`db/comp.py:206`). Original fight values: `bloom .26-.30, vig .14-.20, bloom_thr .80-.86, halation '#ffe6b0'` (warm) or `'#d8c8ff'` (violet), `soft .07-.14`. Most shots use `dict(bloom=.28, vig=.18)`.

## Check (done when)
```bash
uv run python tools/still.py <shot> 0 10 20 30 --sheet --out qa/<shot>_look        # 4 frames: place, ring, figures, an effect
uv run python .agents/skills/go-render-and-qa/scripts/qa.py probe <shot>
```
Good means: the ring or place follows the camera (no sliding between frames), the fighters' feet sit on the surface with a contact shadow, the dust colour belongs to the place, and the effects sit at world points that move with the fighters.

## Traps
- `land.ground` with a look that has no sky → KeyError (above).
- Ring/plate painted with one camera and figures drawn with another → they slide. Re-paint the place when the camera moves (on twos is fine) or keep the camera fixed for a cached plate.
- `ki_stage.shaken` zooms to hide borders; a shake above 40 px visibly zooms by about 4 % (`db/ki_stage.py:30`).
- `Camera3D.project` clamps z to NEAR. Points behind the camera give garbage px.
- `cache/` files keyed by a manual `v5`/`v6` string (`shots/d3.py:38`, `shots/f4.py:31`, ...) silently serve the old picture after you change the code. Bump the key, or delete the file: `cache/` is safe to clear, only slower.
