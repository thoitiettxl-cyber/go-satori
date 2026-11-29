"""2-D cel puppet drawn from a model-sheet spec (tools/ref_look.py, .agents/skills/go-draw-from-reference/SKILL.md).

    from db.sheet2d import Puppet; pp = Puppet.load('chars/d2/fighter.py')
    L = pp.draw(h=900, at=(960, 1000), pose=dict(uarmR=(-40,), head=(8,)))       # premultiplied float RGBA (H, W, 4), the figure's feet at `at`

Spec module (plain Python, coordinates in units of the reference image HEIGHT: x 0..w/h, y 0..1, y down; read them off `ref_look.py grid`):
  REF    path of the reference (lab and scoring only; never loaded by the film)
  PAL    region -> (base, shadow[, highlight]) hex colours: one flat base + one hard shadow (+ one flat highlight) per region
  LIGHT  (x, y) direction the key light comes FROM (screen, y down); auto shadows fall on the opposite side
  BONES  name -> (parent or None, joint (x, y)): the cutout rig; a part follows its bone (rotation about the joint, FK down the tree)
  PARTS  back-to-front list of dict(
           n name, b bone, c PAL region, p closed outline [(x, y), ...], k corner indices (sharp tips; 'all' = polygon),
           sh auto shadow depth (fraction of the figure height, default .02; 0 = none), shp [extra shadow shapes], hi [highlight shapes],
           lines [open inner strokes], lw their width in inner widths (1.1; ~2.5 for a heavy upper eyelid), lk 'all' = lines are polylines (zigzags keep their tips), ink 1 = draw the part's own outline at the inner width (0 = no outline, e.g. a fill that merges))
  FEET   (x, y) ground point of the rest pose (where `at` is placed); HEIGHT figure height in the same units (for line widths)
  OUT, INNER, INK  optional: outer / inner line width as a fraction of the figure height (defaults below; chunky mascot styles want OUT ~.008), ink colour
Pose: bone -> (degrees,) or (degrees, scale): rotation about the joint relative to the parent, positive = clockwise on screen (y is down:
  an arm hanging on the viewer's left swings outward and up with +, the one on the viewer's right with -); scale < 1 shortens the bone (foreshortening).
Puppet.fit(points) turns target 2-D joint positions (e.g. a projected db.hero3 skeleton, see `hero3_points`) into such a pose: approach C,
the 3-D rig places and turns the parts, the 2-D drawing keeps the model sheet's shapes.
Ink: one thick outer contour around the whole silhouette (OUT x height px), thin inner lines (INNER x height px), ratio >= 2; near-black INK.
"""
import math, importlib.util, os
import numpy as np, cv2, cairo
from .ink import Cel, spl
from .paint import rgb
from . import W, H

INK = '#0b090d'; OUT = .0046; INNER = .0019


def _load(path):
    sp = importlib.util.spec_from_file_location('d2_' + os.path.splitext(os.path.basename(path))[0], path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


def _rot(a):
    c, s = math.cos(a), math.sin(a); return np.array([[c, -s], [s, c]])


class Puppet:
    def __init__(self, spec):
        self.S = spec; self.bones = spec.BONES; self.parts = spec.PARTS; self.pal = spec.PAL
        self.light = np.asarray(getattr(spec, 'LIGHT', (-.6, -.8)), float); self.light /= np.linalg.norm(self.light) + 1e-9
        self.feet = np.asarray(getattr(spec, 'FEET', (.5, 1.)), float); self.height = float(getattr(spec, 'HEIGHT', 1.))
        kids = {}
        for n, (par, j) in self.bones.items(): kids.setdefault(par, []).append(n)
        self.kids = kids

    @classmethod
    def load(cls, path): return cls(_load(path))

    # ---------------------------------------------------------------- rig
    def xforms(self, pose=None):
        """bone -> (2x2 A, t): world = A @ rest + t, FK from the roots.  A bone's scale (foreshortening) squashes only its own parts along the
        bone (joint -> first child joint); its children keep their size and hang from the moved child joint (no compounding down the limb)"""
        pose = pose or {}; out = {}

        def go(n, A, t):
            par, j = self.bones[n]; j = np.asarray(j, float); q = pose.get(n, (0.,)); a = math.radians(q[0]); s = q[1] if len(q) > 1 else 1.
            jw = A @ j + t; R = A @ _rot(a); kids = self.kids.get(n, []); S = np.eye(2)
            if s != 1. and kids:
                u = np.asarray(self.bones[kids[0]][1], float) - j; u /= np.linalg.norm(u) + 1e-9; S = np.eye(2) + (s - 1.) * np.outer(u, u)
            A2 = R @ S; t2 = jw - A2 @ j; out[n] = (A2, t2)
            for c in kids:
                jc = np.asarray(self.bones[c][1], float); go(c, R, A2 @ jc + t2 - R @ jc)
        for r in self.kids.get(None, []): go(r, np.eye(2), np.zeros(2))
        return out

    def fit(self, pts, scale=False, unit=1., smin=.35, smax=1.15):
        """pose from target joint positions pts {bone: (x, y)} (as many bones as known): each bone turns so that its first child with a
        target lies on the line joint -> child target; scale=True also sets the bone's length to the target length / unit (target units per
        rest unit, e.g. px per spec unit), clamped to [smin, smax] (foreshortening)"""
        pose = {}; acc = {None: 0.}; order = []

        def walk(n):
            order.append(n)
            for c in self.kids.get(n, []): walk(c)
        for r in self.kids.get(None, []): walk(r)
        for n in order:
            par, j = self.bones[n]; kids = [c for c in self.kids.get(n, []) if c in pts]
            if n not in pts or not kids: pose[n] = (0.,); acc[n] = acc[par]; continue
            c = kids[0]; r0 = np.asarray(self.bones[c][1], float) - np.asarray(j, float); r1 = np.asarray(pts[c], float) - np.asarray(pts[n], float)
            a = math.degrees(math.atan2(r1[1], r1[0]) - math.atan2(r0[1], r0[0])) - acc[par]; a = (a + 180) % 360 - 180
            pose[n] = (a, float(np.clip(np.linalg.norm(r1) / unit / max(1e-6, np.linalg.norm(r0)), smin, smax))) if scale else (a,); acc[n] = acc[par] + a
        return pose

    # ---------------------------------------------------------------- drawing
    def _shape(self, P, k, A, t, k_px, o):
        P = np.asarray(P, float); corners = range(len(P)) if k == 'all' else (k or ())
        Q = spl(P, closed=True, corners=corners, n=8) if k != 'all' else P
        return (Q @ A.T + t) * k_px + o

    def _open(self, P, A, t, k_px, o, poly=False):
        P = np.asarray(P, float); return ((P if poly else spl(P, closed=False, n=8)) @ A.T + t) * k_px + o

    def order(self, lift=(), sink=()):
        """PARTS in draw order: parts whose group g is in lift move just after the last part of group 'torso' (an arm that crosses in front of
        the body), groups in sink move just before the first 'torso' part (an arm behind it)"""
        P = list(self.parts); g = lambda p: p.get('g')
        if not (lift or sink) or not any(g(p) == 'torso' for p in P): return P
        up = [p for p in P if g(p) in lift]; dn = [p for p in P if g(p) in sink]; rest = [p for p in P if g(p) not in lift and g(p) not in sink]
        i0 = min(i for i, p in enumerate(rest) if g(p) == 'torso'); i1 = max(i for i, p in enumerate(rest) if g(p) == 'torso') + 1
        return rest[:i0] + dn + rest[i0:i1] + up + rest[i1:]

    def bbox(self, h=900, at=(W / 2, H * .92), pose=None, flip=False):
        """screen box (x0, y0, x1, y1) of all part outlines, before ink"""
        k_px = h / self.height; X = self.xforms(pose); o = np.asarray(at, float) - self.feet * k_px
        Q = np.vstack([self._shape(p['p'], p.get('k'), *X[p['b']], k_px, o) for p in self.parts])
        if flip: Q[:, 0] = 2 * at[0] - Q[:, 0]
        return float(Q[:, 0].min()), float(Q[:, 1].min()), float(Q[:, 0].max()), float(Q[:, 1].max())

    def draw(self, h=900, at=(W / 2, H * .92), pose=None, w=W, hh=H, ink=None, out=None, inner=None, tint=None, light=None, lift=(), sink=(), flip=False):
        """premultiplied float RGBA of the canvas (hh, w, 4); h = figure height in px; at = screen position of FEET.
        tint = (mul, shmul, litmul) rgb 0..1 multipliers for base / shadow / highlight (a shot's colour script); light = screen direction the
        key light comes from (default the spec's LIGHT); lift / sink = part groups drawn in front of / behind the torso; flip = mirror about at[0]"""
        ink = ink or getattr(self.S, 'INK', INK); out = out or getattr(self.S, 'OUT', OUT); inner = inner or getattr(self.S, 'INNER', INNER)                 # the spec may set its own line widths
        k_px = h / self.height; X = self.xforms(pose); o = np.asarray(at, float) - self.feet * k_px
        cel = Cel(w, hh, 0, 0, ss=2); wi = max(.8, inner * h); wo = max(1.6, out * h)
        L = self.light if light is None else np.asarray(light, float) / (np.linalg.norm(light) + 1e-9)
        fx = (lambda Q: np.c_[2 * at[0] - Q[:, 0], Q[:, 1]]) if flip else (lambda Q: Q)
        tc = (lambda c, k: c) if tint is None else (lambda c, k: tuple(float(v) for v in np.clip(np.asarray(rgb(c))[:3] * np.asarray(tint[k])[:3], 0, 1)))
        for i, p in enumerate(self.order(lift, sink)):
            A, t = X[p['b']]; col = [tc(c, k) for k, c in enumerate(self.pal[p['c']])]; S = fx(self._shape(p['p'], p.get('k'), A, t, k_px, o))
            cel.fill(S, col[0])
            d = p.get('sh', .02)
            if d:                                                                        # lit = the part shifted toward the light, inside the part; the rest is the shadow
                cel.clip(S); cel.fill(S, col[1]); cel.fill(S + L * d * h, col[0]); cel.unclip()
            for q in p.get('shp', []): cel.shade(fx(self._shape(q, 'all' if p.get('shk') == 'all' else (), A, t, k_px, o)), col[1], within=S)
            for q in p.get('hi', []):
                if len(col) > 2: cel.shade(fx(self._shape(q, 'all', A, t, k_px, o)), col[2], within=S)
            if p.get('ink', 1): cel.line(np.vstack([S, S[:1]]), wi, ink, taper=(.02, .02), press=.30, seed=self.parts.index(p), tremor=.15, closed=True)          # seeds follow the part, not its draw slot: no boiling when the order changes
            for j, q in enumerate(p.get('lines', [])):
                cel.line(fx(self._open(q, A, t, k_px, o, p.get('lk') == 'all')), wi * p.get('lw', 1.1), ink, taper=(.35, .35), press=.3, seed=97 * self.parts.index(p) + j, tremor=.15)
        img = cel.rgba(); m = (img[..., 3] > .5).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for j, c in enumerate(cs):                                                       # one thick outer contour round the silhouette (round joins: no spurs at sharp tips),
            c = c[:, 0, :].astype(float)                                                 # drawn twice, the second copy pushed away from the light: thick on the shadow side, thinner toward the light
            if len(c) < 12: continue
            c = c[::2]
            for d in (0., .30):
                cel._path([c - L * d * wo]); cel._src(ink, 1.); cel.ctx.set_line_width(wo * .80); cel.ctx.set_line_join(cairo.LINE_JOIN_ROUND); cel.ctx.stroke()
        return cel.rgba()


def ell(c, rx, ry=None, rot=0., n=16):
    """ellipse outline (eyes, pupils, spots, toes, bellies): centre c, radii rx, ry, rotation in degrees (screen, clockwise)"""
    ry = rx if ry is None else ry; a = np.linspace(0, 2 * math.pi, n, endpoint=False); r = math.radians(rot)
    x, y = rx * np.cos(a), ry * np.sin(a); return [(c[0] + x_ * math.cos(r) - y_ * math.sin(r), c[1] + x_ * math.sin(r) + y_ * math.cos(r)) for x_, y_ in zip(x, y)]


def spiky(c, tips, depth=.42, lean=0., wide=.5):
    """hair / flame / fur outline from spike tips (clockwise): between two tips a valley pulled toward the centre c by `depth`;
    lean shifts each valley along the tip-to-tip chord (+ = toward the next tip: sweeping strands), wide = valley position 0..1 between the tips"""
    c = np.asarray(c, float); T = [np.asarray(q, float) for q in tips]; out = []
    for i, a in enumerate(T):
        b = T[(i + 1) % len(T)]; m = a + (b - a) * min(.95, max(.05, wide + lean)); out += [tuple(a), tuple(m + (c - m) * depth)]
    return out


def rig_pose(spec, fig, cam, f=0, scale=False):
    """approach C: the pose of a db.hero3 figure (any POSES entry, any camera) as a puppet pose, through spec.HERO3 = {bone: hero3 joint}
    (joints: pelvis chest neck head shL elL wrL hpL knL anL and R); returns (pose, points)"""
    if not hasattr(spec, 'HERO3'): raise ValueError('spec %s has no HERO3 = {bone: hero3 joint} map, so a hero3 pose cannot drive it' % getattr(spec, '__name__', spec))
    pts = hero3_points(fig, cam, f); m = {b: pts[j] for b, j in spec.HERO3.items() if j in pts}; return Puppet(spec).fit(m, scale), m


def hero3_points(fig, cam, f=0, joints=None):
    """screen joints of a posed db.hero3 figure, for Puppet.fit after mapping to the spec's bone names: {name: (x, y) px}"""
    sk = fig.skel(f); pr = lambda v: tuple(float(c) for c in cam.project(np.asarray(v, float))[0][:2])
    d = dict(pelvis=sk.pel, chest=sk.chest, neck=sk.neck, head=sk.head)
    for q in 'LR': d.update({'sh' + q: sk.sh[q], 'el' + q: sk.el[q], 'wr' + q: sk.wr[q], 'hp' + q: sk.hip[q], 'kn' + q: sk.kn[q], 'an' + q: sk.an[q]})
    return {k: pr(v) for k, v in d.items() if joints is None or k in joints}
