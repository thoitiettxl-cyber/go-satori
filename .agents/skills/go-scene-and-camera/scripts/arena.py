"""A square tournament ring (stone tiles, a raised lip) painted in true perspective onto any picture, for any Camera3D.
Same method as shots/d2.py rocktop(): per-pixel ray / plane intersection, tile ids from the world position, ink lines thin with distance.

    import sys; sys.path.insert(0, '.agents/skills/go-scene-and-camera/scripts'); import arena
    R = arena.Ring(centre=(0., -22.), half=6.0, top=land.ground_z(0, -22.) + .45)      # metres; +X right, +Y away, +Z up (db/cam.py)
    img = R.paint(img, cam)                       # after the place (land.ground ...), before the figures
    z = R.top                                     # stand the fighters on it:  F.place(x, y, R.top, heading)
    R.inside(x, y) -> bool                        # keep feet on the ring (QA: .agents/skills/go-render-and-qa/scripts/qa.py checks figures stay in frame)
Colours come in a palette dict so the ring takes the light of the place: Ring(..., pal=Ring.PAL['first'])  (keys: lit, mid, dark, line, lip, side)."""
import math, numpy as np, cv2
from db import W, H
from db.paint import rgb, f32
from db.ink import Cel
from db.comp import over


def _hash(i, j, s):
    v = np.sin(i * 12.9898 + j * 78.233 + s * 37.719) * 43758.5453
    return v - np.floor(v)


class Ring:
    PAL = dict(first=dict(lit='#c9a7a4', mid='#9b7f8f', dark='#5f4a68', line='#2a1a30', lip='#e9c9c0', side='#4a3550'),
               night=dict(lit='#8f86c8', mid='#6c63a6', dark='#3d3670', line='#120d2a', lip='#d8c6ff', side='#2a2350'),
               storm=dict(lit='#8e9474', mid='#6a7058', dark='#3a4036', line='#0c120f', lip='#e0d49a', side='#273028'),
               rain=dict(lit='#a3a6a4', mid='#858988', dark='#5a5e5e', line='#25292b', lip='#d8dad6', side='#45494a'))

    def __init__(s, centre=(0., -22.), half=6.0, top=34.45, height=.45, tile=1.2, seed=3, pal='first'):
        s.c = np.array(centre, float); s.half = float(half); s.top = float(top); s.h = float(height); s.tile = float(tile); s.seed = seed
        s.pal = Ring.PAL[pal] if isinstance(pal, str) else pal

    def inside(s, x, y, margin=.4): return abs(x - s.c[0]) < s.half - margin and abs(y - s.c[1]) < s.half - margin

    def corners(s, z):
        c, h = s.c, s.half; return np.array([[c[0] - h, c[1] - h, z], [c[0] + h, c[1] - h, z], [c[0] + h, c[1] + h, z], [c[0] - h, c[1] + h, z]])

    def paint(s, img, cam):
        img = img.copy(); P = s.pal
        # 1. the four sides that face the camera (drawn first, the top covers their upper edge)
        top, bot = s.corners(s.top), s.corners(s.top - s.h); cel = Cel(ss=1)
        for i in range(4):
            a, b = i, (i + 1) % 4; mid = (top[a] + top[b]) / 2; n = mid[:2] - s.c; n = np.r_[n / (np.linalg.norm(n) + 1e-9), 0]
            if (cam.eye - mid) @ n <= 0: continue                                    # back-facing side
            quad = np.array([top[a], top[b], bot[b], bot[a]]); q, z = cam.project(quad)
            if (z < .3).any(): continue
            cel.fill(q, P['side']); cel.line(np.array([q[2], q[3]]), 2.0, P['line'], taper=(0, 0))
        img = over(img, cel.rgba())
        # 2. the top: every pixel inside the projected square, intersected with the plane z = top
        q, z = cam.project(top); vis = z > .3
        if vis.all():                                                               # whole top in front of the camera: work in its box only
            x0, y0 = np.maximum(0, np.floor(q.min(0)).astype(int)); x1, y1 = np.minimum([W, H], np.ceil(q.max(0)).astype(int))
        else: x0, y0, x1, y1 = 0, 0, W, H                                           # camera above/inside the ring square: test every pixel
        if x1 - x0 < 4 or y1 - y0 < 4: return img
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(f32)
        d = np.stack([(xx - cam.cx) / cam.f, (yy - cam.cy) / cam.f, np.ones_like(xx)], -1) @ cam.R.astype(f32)
        t = (s.top - cam.eye[2]) / np.where(np.abs(d[..., 2]) < 1e-5, -1e-5, d[..., 2])
        X = cam.eye[0] + d[..., 0] * t - s.c[0]; Y = cam.eye[1] + d[..., 1] * t - s.c[1]
        inside = (t > 0) & (np.abs(X) <= s.half) & (np.abs(Y) <= s.half)
        u, v = (X + s.half) / s.tile, (Y + s.half) / s.tile; iu, iv = np.floor(u), np.floor(v); fu, fv = u - iu, v - iv
        r = _hash(iu, iv, s.seed)[..., None]; tone = rgb(P['mid']) * (1 - r) + rgb(P['lit']) * r
        r2 = _hash(iu + 7, iv - 3, s.seed + 1)[..., None]; tone = np.where(r2 > .86, tone * .86 + rgb(P['dark']) * .14, tone)
        wear = .5 + .5 * np.sin(X * 1.7 + np.sin(Y * 1.3) * 2.) * np.sin(Y * 2.1 + np.sin(X * .9) * 1.6)                  # broad mottling: worn stone, not CG
        tone = tone * (.90 + .14 * wear[..., None]) * (.94 + .08 * _hash(np.floor(X * 9), np.floor(Y * 9), s.seed + 2)[..., None])
        tone = tone * (1. - .22 * np.clip(fu - .55, 0, 1)[..., None] - .18 * np.clip(.45 - fv, 0, 1)[..., None])            # each tile slightly dished: a darker edge
        dist = np.clip((t * np.linalg.norm(d, axis=-1) - 4.) / 30., 0, 1)[..., None]; tone = tone * (1 - .35 * dist) + rgb(P['dark']) * .35 * dist   # recede into the place's air
        ds = cam.f / np.maximum(t * np.abs(d[..., 2]) + t, .5)                       # ~px per metre at that pixel
        lw = np.clip(1.4 / np.maximum(ds * s.tile, 1), .006, .08)                    # mortar width in tile units (thin with distance)
        edge = np.minimum(np.minimum(fu, 1 - fu), np.minimum(fv, 1 - fv))
        col = np.where((edge < lw)[..., None], rgb(P['line']) * .9 + tone * .1, tone)
        rim = (s.half - np.maximum(np.abs(X), np.abs(Y))) < .22                      # a pale worn lip all round
        col = np.where(rim[..., None], rgb(P['lip']), col)
        a = inside.astype(f32)[..., None]; a = cv2.GaussianBlur(a, (0, 0), .7) if a.shape[0] > 3 and a.shape[1] > 3 else a
        if a.ndim == 2: a = a[..., None]
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a) + col.astype(f32) * a
        # 3. ink on the outer edge of the top
        cel = Cel(ss=1)
        for i in range(4):
            e = cam.clip_seg(top[i], top[(i + 1) % 4])                              # near-plane safe (db/cam.py:42)
            if e is not None: cel.line(np.asarray(e), 2.6, P['line'], taper=(.05, .05), seed=i)
        return over(img, cel.rgba())

    def shadow(s, img, cam, x, y, r=.42, amt=.42, col=None):
        """soft contact shadow of a fighter standing at (x, y) on the ring top: an ellipse in the plane, darker in the middle.
        Call it after paint() and before the figures; skip it (or lower amt) when the fighter is in the air (amt *= 1 - height)."""
        t = np.linspace(0, 2 * math.pi, 40); P3 = np.c_[x + r * np.cos(t), y + r * .8 * np.sin(t), np.full(40, s.top + .005)]; q, z = cam.project(P3)
        if (z < .3).any() or amt <= 0: return img
        m = np.zeros((H, W), np.float32); cv2.fillPoly(m, [np.round(q * 4).astype(np.int32)], 1., cv2.LINE_AA, 2)
        bl = max(2., float(np.ptp(q[:, 1])) * .35); m = cv2.GaussianBlur(m, (0, 0), bl)[..., None]
        c = rgb(col or s.pal['side']); return img * (1 - m * amt) + c * m * amt

