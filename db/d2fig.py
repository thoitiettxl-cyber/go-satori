"""style 'd2': a db.hero3 figure drawn as its 2-D model-sheet puppet (db/sheet2d.py), posed by its own 3-D skeleton every frame.

    from db import style; style.set('d2')        # or: tools/still.py g7 10 --style d2,  tools/render.py g7 --style d2 --out out/g7_d2.mkv

Fig.draw() still runs the 3-D figure first (so F.info, palms, masks, contacts and shadows are unchanged), then, if VIEWS has specs for
(char, variant), replaces the layer it returns:
  view     the spec whose YAW (the model sheet's view, degrees: 0 = facing the camera, +90 = profile facing screen right, -90 = left) is
           nearest to the figure's yaw seen from the camera; a spec facing the other way is mirrored.  Switching is a pure function of the
           frame (no hysteresis: frames render in parallel), so it happens on the frame where the yaw crosses the midpoint.
  pose     Puppet.fit on the projected joints (spec HERO3 map), bone lengths from the 3-D ones (foreshortening, clamped .35..1.15)
  place    scale = the 3-D figure's height in px at its pelvis (the same number hero3 uses for its line widths), the spec's pelvis joint on
           the projected pelvis: size and position stay locked to the 3-D figure, so contacts and framing keep working
  order    arm / leg groups whose wrist / ankle is nearer the camera than the chest are drawn in front of the torso, the others behind
  colour   the shot's palette: base x pal.mul, shadow x pal.shmul, highlight x pal.litmul; ink = pal.ink; key light = the shot's light
           projected to the screen.  Rim lights, wind, damage and expressions of the 3-D lane are NOT carried over (one drawing per view).
Fallback: no spec for the figure -> the 3-D layer, unchanged.
"""
import math
import numpy as np
from . import W, H

VIEWS = dict(goku=dict(bare=[('chars/d2/goku_bare34.py', 40.)]))
_P = {}


def puppet(path):
    from .sheet2d import Puppet
    if path not in _P: _P[path] = Puppet.load(path)
    return _P[path]


def yaw(sk, cam):
    """figure yaw seen from the camera, degrees: 0 = chest toward the lens, +90 = facing screen right, +-180 = back"""
    f = cam.R @ sk.Rc[:, 1]; return math.degrees(math.atan2(f[0], -f[2]))


def pick(views, y):
    """(path, mirror) of the spec nearest to yaw y; a spec drawn facing right also serves a figure facing left, mirrored"""
    best = None
    for p, v in views:
        for m in (False, True):
            d = abs(((y - (-v if m else v)) + 180) % 360 - 180)
            if best is None or d < best[0] - 1e-6: best = (d, p, m)
    return best[1], best[2]


def layer(F, cam, f, pal, light):
    """the 2-D layer for figure F (already drawn in 3-D for this frame), or None when it has no spec"""
    views = VIEWS.get(F.char, {}).get(F.variant)
    if not views: return None
    from .sheet2d import hero3_points
    sk = F.sk; y = yaw(sk, cam); path, mirror = pick(views, y); pp = puppet(path); S = pp.S
    pts = hero3_points(F, cam, f)
    pel = np.asarray(pts['pelvis'], float); hpx = float(cam.scale(sk.pel)) * sk.H                       # px height of the figure at its pelvis
    if mirror:                                                              # a reflection swaps anatomy: feed the right-facing spec its own L/R back
        pts = {k: (2 * pel[0] - x, yy) for k, (x, yy) in pts.items()}
        for a in ('sh', 'el', 'wr', 'hp', 'kn', 'an'):
            if a + 'L' in pts and a + 'R' in pts: pts[a + 'L'], pts[a + 'R'] = pts[a + 'R'], pts[a + 'L']
    k_px = hpx / S.HEIGHT_3D if hasattr(S, 'HEIGHT_3D') else hpx / pp.height                            # px per spec unit
    m = {b: pts[j] for b, j in S.HERO3.items() if j in pts}; pose = pp.fit(m, scale=True, unit=k_px)
    pr = np.asarray(S.BONES['pelvis'][1], float); at = pel - (pr - pp.feet) * k_px                     # the spec's pelvis joint on the projected pelvis
    z = lambda v: float(cam.cam(np.asarray(v, float))[2]); zc = z(sk.chest)
    lift, sink = [], []
    for q in 'LR':
        (lift if z(sk.wr[q]) < zc - .02 * sk.H else sink).append('arm' + q)
        (lift if z(sk.an[q]) < zc - .02 * sk.H else sink).append('leg' + q)
    if mirror: lift = [g[:-1] + {'L': 'R', 'R': 'L'}[g[-1]] for g in lift]; sink = [g[:-1] + {'L': 'R', 'R': 'L'}[g[-1]] for g in sink]
    l3 = np.asarray(light, float); ls = np.array([l3[0], -l3[1]])                       # hero3 light is camera-space x right / y up; the puppet's screen y is down
    ls = ls if np.linalg.norm(ls) > 1e-3 else None
    if ls is not None and mirror: ls = ls * (-1, 1)
    tint = (pal.mul, pal.shmul, pal.litmul) if pal is not None else None; ink = getattr(pal, 'ink', None)
    ink = '#%02x%02x%02x' % tuple(int(np.clip(c, 0, 1) * 255 + .5) for c in ink[:3]) if ink is not None and not isinstance(ink, str) else ink
    L = pp.draw(h=k_px * pp.height, at=at, pose=pose, w=cam.w, hh=cam.h, tint=tint, light=ls, lift=lift, sink=sink, flip=mirror, ink=ink)
    X = pp.xforms(pose); o = at - pp.feet * k_px; pc = {}
    for p in pp.parts:                                                              # polygon centroids: the motion-pop metric can follow a part, not only a joint
        A_, t_ = X[p['b']]; Q = pp._shape(p['p'], p.get('k'), A_, t_, k_px, o)
        if mirror: Q[:, 0] = 2 * at[0] - Q[:, 0]
        pc[p['n']] = [float(Q[:, 0].mean()), float(Q[:, 1].mean())]
    F.d2_info = dict(spec=path, mirror=mirror, yaw=round(y, 1), lift=lift, parts=pc); return L
