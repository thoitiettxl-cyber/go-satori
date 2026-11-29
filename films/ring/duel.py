"""films/ring/duel.py  data-driven duel shot for the RING film: the grammar of go-fight-choreography/templates/duel_shot.py with the choreography as a config dict.
A shot file (shots/k*.py) is `class Shot(Duel): cfg = dict(...)`.  Keys: see CFG below.  Pure function of f (workers render in any order)."""
import os, sys, math, numpy as np, cv2
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, '.agents', 'skills', 'go-scene-and-camera', 'scripts'))
from db import W, H as HH, comp, land, ki
from db.cam import Camera3D
from db.ink import Cel
from db.paint import rgb, f32
from db.hero3 import *
from db.ki_stage import face
from db import phys_dust as PD
from db.phys_rock import grit
import arena

R_, L_ = -math.pi / 2, math.pi / 2
UP = np.array([0, 0, 1.]); X_ = np.array([1., 0, 0])
S = lambda u: float(np.clip(u, 0, 1)) ** 2 * (3 - 2 * float(np.clip(u, 0, 1)))
LOOK = 'first'; DUST = 'dawn'; C0 = np.array([0., -22.])
WARM = dict(base='dawn', mul='#f4d8cc', shmul='#7c5a80', litmul='#fff0e4')
KW = dict(light=(.65, .6, .35), pal=WARM, rim=[dict(dir=(.75, .60, -.25), col='#ffe6e0', thr=.46, amt=.8)], key=.10)
step = lambda f, keys: [n for t, n in keys if f >= t][-1]

class Duel:
    n = 80; finish = dict(bloom=.28, vig=.18, halation='#ffe6b0')
    cfg = {}
    # cfg keys: AK BK (pose keys) AX BX BZ AZ (x tracks, B z arc, A z arc) HIT [(f0,f1,'A'|'B',side,spot,part,push,body)] STOP [(f0,f1)] ONES [(f0,f1)]
    # SMEAR {frame:(who,limb)} (drawn on h-1 and h) RINGS [(t0,who,part,axis,s,kind)] IMPACT {f:(n,who,side,accent)} DUSTS [(t0,x,v0,n)] GRIT [(t0,x)] TAILS [(f0,f1,(dx,dy))]
    # AURA f0 | None ; SHAKE [(f,px)] ; CAM dict(az=,d=,ez=,focal=,roll=,mid=(dz keys),dx=) ; EA EB expression step lists ; LIFT_B z-lift tracks ; EVENTS
    def setup(self):
        cv2.setNumThreads(2); c = self.cfg
        self.zg = float(land.ground_z(*C0)); self.ring = arena.Ring(centre=C0, half=6., top=self.zg + .45, pal=LOOK); self.z0 = self.ring.top
        A = self.A = Fig('goku', 'clean', seed=1); B = self.B = Fig('vegeta', 'clean', seed=2)
        AZ = c.get('AZ', [(0, 0., 'hold')]); BZ = c.get('BZ', [(0, 0., 'hold')])
        A.anim(lambda f: dict(pose=idle(self.loose(seq(f, c['AK']), f, 'A'), f, .6), x=float(track(f, c['AX'])), y=C0[1], z=self.z0 + float(track(f, AZ)), heading=R_, look=self.B.spot('face', f) if f > 2 else None))
        B.anim(lambda f: dict(pose=idle(self.loose(seq(f, c['BK']), f, 'B'), f, .6, seed=1), x=float(track(f, c['BX'])), y=C0[1] + .05, z=self.z0 + float(track(f, BZ)), heading=L_))
        self._p = {}

    def loose(self, p, f, who):
        t0 = self.cfg.get('LOOSE', {}).get(who)
        if t0 is None or f < t0: return p
        k = f - t0; a = math.exp(-k / 6.5); p = dict(p)
        if 'hed' in p: p['hed'] = tuple(np.add(p['hed'], (14 * a * math.sin(k * .9), 0, 6 * a * math.cos(k * .7))))
        return p

    def shake(self, f):
        a = np.zeros(2)
        for t0, amp in self.cfg.get('SHAKE', []):
            if f >= t0: k = f - t0; a += np.array([math.sin(k * 2.7 + t0), math.cos(k * 2.2 + t0)]) * amp * math.exp(-k / 2.0)
        return a

    def camera(self, f):
        c = self.cfg; K = c['CAM']; ax, bx = float(track(f, c['AX'])), float(track(f, c['BX']))
        mid = np.array([(ax + bx) / 2. + float(track(f, K['dx'])) if 'dx' in K else (ax + bx) / 2., C0[1], self.z0 + float(track(f, K['mz'])) if 'mz' in K else self.z0 + 1.0])
        az = math.radians(float(track(f, K['az']))); d = float(track(f, K['d'])); ez = float(track(f, K['ez'])); foc = float(track(f, K['focal'])) if 'focal' in K else 1500.
        e = mid + np.array([math.sin(az) * d, -math.cos(az) * d, ez]); s = self.shake(f)
        return Camera3D(e, mid, foc, W, HH, cx=W / 2 + s[0], cy=HH / 2 + s[1], roll=K.get('roll', .05) * math.sin(f * .09) + K.get('roll0', 0.))

    def back(self, f, cam):
        if f not in self._p: self._p.clear(); self._p[f] = self.ring.paint(land.ground(cam, f / 24., LOOK, moon=None).img.astype(f32), cam)
        return self._p[f].copy()

    def frame(self, f):
        c = self.cfg; cam = self.camera(f); img = self.back(f, cam)
        hs = [h[0] for h in c.get('HIT', [])]
        near = any(h - 2 <= f <= h + 2 for h in hs) or any(a <= f <= b for a, b in c.get('ONES', []))
        g = f if near else on(f, 2)
        for a, b in c.get('STOP', []):
            if a <= f <= b: g = a
        A, B = self.A, self.B; A.at(g); B.at(g); FG = dict(A=A, B=B)
        for f0, f1, who, side, spot, part, push, body in c.get('HIT', []):
            if f0 <= g <= f1: hit(FG[who], side, FG['B' if who == 'A' else 'A'], spot, part=part, push=push, body=body)
        AZ = c.get('AZ', [(0, 0., 'hold')]); BZ = c.get('BZ', [(0, 0., 'hold')])
        for F, xk, zk in ((A, c['AX'], AZ), (B, c['BX'], BZ)):
            hz = float(track(g, zk)); img = self.ring.shadow(img, cam, float(track(g, xk)), C0[1], amt=.42 * max(0., 1 - hz / 1.2))
        L = compose([(B, dict(KW, expr=dict(expr=step(f, c['EB'])))), (A, dict(KW, expr=dict(expr=step(f, c['EA']))))], cam, g)
        under = np.zeros_like(L)
        for h, (who, limb) in c.get('SMEAR', {}).items():
            if f in (h - 1, h): F = FG[who]; q = F.smear(cam, f - 1.4, f, limb, pal=WARM, seed=h + f); under = under * (1 - q[..., 3:4]) + q
        for f0, f1, d in c.get('TAILS', []):
            if f0 <= f <= f1: T = tails(B.last(), d, n=50, seed=f); under = under * (1 - T[..., 3:4]) + T
        t_au = c.get('AURA')
        if t_au is not None and f >= t_au:
            for F, kind, sd in ((A, 'gold', 2), (B, 'blue', 3)):
                Au = ki.aura(F.last(), f, kind, .25 + .5 * S((f - t_au) / 6.), seed=sd, height=.40, face=face(F)); img = Au.under(img) if Au.back is not None else img
        img = comp.over(img, under); img = comp.over(img, L)
        img = self.fx(img, cam, f, FG)
        for fi, (n, who, side, acc) in c.get('IMPACT', {}).items():
            if f == fi: p = FG[who].info['fists'][side]; img = ki.impact(img, n, float(p[0]), float(p[1]), subject=L, accent=acc)
            if f == fi + 1: img = img * .45 + rgb('#fff4e6') * .55; img = comp.over(img, L * .9)
        return np.clip(img, 0, 4).astype(f32)

    def fx(self, img, cam, f, FG):
        c = self.cfg
        for t0, who, part, ax, s, kind in c.get('RINGS', []):
            k = f - t0; ax = np.array(ax, float)
            if 0 <= k < 6:
                p = FG[who].spot('fist' + part, t0); rad = s * (.14 + 1.8 * (1 - (1 - k / 5.) ** 2)); r = ki.ring3(cam, p, ax / np.linalg.norm(ax), rad, s * .08 * (1 - k / 6.) ** 1.2 + .01, kind, seed=t0, depth=.05)
                if r is not None: img = ki.put(img, r)
                if k < 2:
                    q = cam.project(p[None])[0][0]; ce = Cel(); a = np.linspace(0, 2 * math.pi, 23)[:-1]; rr = np.where(np.arange(22) % 2, 26, np.random.default_rng(t0).uniform(90, 240, 22)) * (s if k == 0 else .5 * s)
                    ce.fill(np.c_[q[0] + rr * np.cos(a + .2 * k), q[1] + rr * np.sin(a + .2 * k)], '#fffdf0', alpha=1. if k == 0 else .55); img = comp.over(img, ce.rgba())
        rows = []
        for t0, x, v0, n in c.get('DUSTS', []):
            u = (f - t0) / 24.
            if 0 <= u < .7: rows += PD.dust_ring(max(u, .02), (x, C0[1]), r0=.2, v0=v0, minor=.10, n=n, m=3, seed=t0, life=.6, drag=3.0, floor=self.z0 - .05, rise=.2)
        if rows: img = comp.over(img, PD.lobes_layer(cam, [np.array(q, float) for q in rows], DUST, light=(.4, -.7, .5), ss=1.25))
        for t0, x in c.get('GRIT', []):
            if t0 <= f < t0 + 10:
                ce = Cel(); grit(ce, cam, (f - t0) / 24., np.array([x, C0[1], self.z0 + .1]), 90, (3., 12.), .6, (.01, .03), col='#b48c84', col2='#2a1a30', seed=7, floor=self.z0); img = comp.over(img, ce.rgba())
        return img
