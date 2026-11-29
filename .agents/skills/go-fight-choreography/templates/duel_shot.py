"""TEMPLATE  duel on a tournament ring (80 f = 2 bars).  Copy to shots/<id>.py, rename `id`, then change the CHOREOGRAPHY block only.
0 guard, both breathe; 8 A dashes in (boot plant), 10 punch caught on B's forearm (block, ring); 20 B's roundhouse, A ducks under it (whiff);
30 A's uppercut lands: impact frame 30, hit-stop 30-32, B is flung back 33-45, lands 46 (dust); 50-79 B gets up to guard, A waits, both auras rise on 70.

Every number below is taken from a shot of the original film (path:line in the comments) - change the story, keep the grammar:
  hits on a beat (multiples of 10, shots/g1.py:12 HITS), wind-up 2-3 frames before (shots/d2.py:67), contact held 3 drawings (g1.py:127),
  smears only on h-1 and h (d2.py:214), drawings on twos except around contacts (d2.py:79), shake = sum of decaying Lissajous (g1.py:86),
  rings 5-7 frames (g1.py:183), one impact frame per big hit (g1.py:155), loose limbs after a blow (g1.py:57)."""
import os, sys, math, numpy as np, cv2
from db import W, H as HH, comp, kit, land, ki
from db.cam import Camera3D
from db.ink import Cel
from db.paint import rgb, f32
from db.hero3 import *                                         # Fig compose hit clash grab seq track on idle mirror P tails ...
from db.ki_stage import safe, face, shaken, kick
from db import phys_dust as PD
from db.phys_rock import grit
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.agents', 'skills', 'go-scene-and-camera', 'scripts'))
import arena

R_, L_ = -math.pi / 2, math.pi / 2                             # heading: -pi/2 looks +X (screen right for a camera at -Y), db/hero3.py:4
UP = np.array([0, 0, 1.]); X_ = np.array([1., 0, 0])
S = lambda u: float(np.clip(u, 0, 1)) ** 2 * (3 - 2 * float(np.clip(u, 0, 1)))
LOOK = 'first'                                                 # land.ground needs a look with a sky: night storm rain first (db/land_sky.py:69)
DUST = 'dawn'                                                  # phys palettes: night fire grey gold dawn day mono (db/phys.py)
C0 = np.array([0., -22.])                                      # the flat of the heroes' table (db/land.py:324)

# ================================================================== CHOREOGRAPHY (story lives here)
# ONE table drives every blow: contact IK, smear, pressure ring + starburst, hit-stop, impact frame.  Retime a blow here (and its EVENTS row:
# setup() asserts that every blow has an EVENTS row on the same frame, so a stale sound cannot slip through).  Keep blows on beats (multiples of 10).
# (a foot reach bends the leg but does not move the body: keep the kicker within ~1 m hip-to-target with its x track)
# frame: (attacker, limb 'R'|'L' (fist) or 'fR'|'fL' (foot: the ANKLE goes to the target), target, target spot or None for a miss
#        (a spot may be (name, (dx, dy, dz)) to offset it in metres: a knee strike = ('stomach', (0, 0, -.32)), the ankle a shin below, g1.py:133), push, body, smear (who, limb), ring (axis, size, kind) or None, hit-stop frames, impact n or None)
BLOWS = {10: ('A', 'R', 'B', 'forearmL', .01, .5, ('A', 'armR'), ('x', .8, 'base'), 0, None),
         20: ('B', 'R', 'A', None, 0., 0., ('B', 'legR'), None, 0, None),
         30: ('A', 'R', 'B', 'chin', .03, .8, ('A', 'armR'), ('up', 1.3, 'gold'), 2, 3)}
HITS = BLOWS                                                     # (old name)
AK = [(0, 'guard', 'io'), (6, 'guard', 'in'), (8, 'lunge', 'out'), (9, 'punch_wind', 'in'), (10, 'punch_hit', 'hold'), (13, 'punch_follow', 'io'),
      (17, 'guard', 'io'), (19, 'duck', 'in'), (21, 'duck', 'hold'), (24, 'crouch', 'io'), (27, 'punch_wind', 'in'), (30, 'uppercut', 'hold'),
      (33, 'uppercut', 'out'), (40, 'guard', 'io'), (70, 'power', 'io'), (79, 'power', 'hold')]
# the victim keeps its pre-hit pose ON the contact frame and reacts from the next one: a reaction pose on the contact frame leans the target
# out of reach (hit() moves the attacker at most .16 H, db/h3_pose.py:170-181) and the fist stops short
BK = [(0, 'stance_vegeta', 'io'), (8, 'guard', 'in'), (10, 'block_high', 'hold'), (13, 'block_high', 'io'), (16, 'kick_wind', 'in'), (20, 'kick', 'hold'),
      (23, 'kick', 'io'), (26, 'guard', 'io'), (30, 'guard', 'hold'), (31, 'hit_up', 'hold'), (33, 'hit_up', 'out'), (38, 'thrown', 'io'), (45, 'tumble', 'in'), (46, 'land', 'hold'),
      (52, 'land', 'io'), (60, 'stagger', 'io'), (66, 'guard', 'io'), (70, 'power', 'io'), (79, 'power', 'hold')]
AX = [(0, -1.45, 'io'), (6, -1.45, 'in'), (9, -.62, 'out'), (16, -.62, 'io'), (19, -.66, 'out'), (21, -.88, 'io'), (26, -.55, 'io'), (30, -.50, 'hold'), (40, -.70, 'io'), (79, -.80, 'io')]
BX = [(0, .95, 'io'), (10, .62, 'hold'), (13, .70, 'io'), (26, .62, 'io'), (30, .55, 'hold'), (33, .70, 'out'), (46, 3.10, 'hold'), (52, 3.0, 'io'), (79, 2.7, 'io')]
BZ = [(0, 0., 'hold'), (32, 0., 'in'), (38, .85, 'out'), (46, 0., 'hold')]                   # the arc of the throw (metres above the ring)
SHAKE = [(8, 6), (10, 14), (20, 9), (30, 34), (46, 18), (70, 8)]                         # (frame, px): blocks 8-14, hits 16-30, the big one 34-42 (g1.py:86, d2.py:128)
EXPR_A = lambda f: 'determined' if f < 28 else 'scream_b' if f < 33 else 'grit' if f < 68 else 'rage'       # goku lane names only (chars/goku_head.py:107)
EXPR_B = lambda f: 'pride' if f < 28 else 'shock' if f < 50 else 'pain' if f < 64 else 'fire'               # vegeta lane names only (chars/vegeta.py:21)


class Shot:
    id = 't1'; n = 80
    finish = dict(bloom=.28, vig=.18, halation='#ffe6b0')       # second comp.finish only (db/comp.py:206)
    EVENTS = [(0, 'ambience', dict(note='arena wind, crowd far')), (8, 'boot_plant', dict(size=.6, note='A dashes in')), (10, 'block', dict(size=1.0, note='punch caught on a forearm, pressure ring')),
              (20, 'whiff', dict(size=.8, note='roundhouse over the ducked head')), (30, 'hit', dict(size=1.6, note='uppercut: impact frame, hit-stop')), (33, 'whoosh', dict(size=.8, note='B flung back')),
              (46, 'crater', dict(size=1.0, note='B lands, dust ring')), (70, 'aura_flash', dict(size=.9, note='both auras rise'))]

    def setup(self):
        cv2.setNumThreads(2)
        self.zg = float(land.ground_z(*C0)); self.ring = arena.Ring(centre=C0, half=6., top=self.zg + .45, pal=LOOK); self.z0 = self.ring.top
        A = self.A = Fig('goku', 'clean', seed=1); B = self.B = Fig('vegeta', 'clean', seed=2)
        # look: A looks at B's face (B.spot evaluates B's state).  Never let B ALSO look at A.spot(...): each state() calls the other's -> RecursionError.
        # For the second fighter look at a point computed from A's key tracks instead (x=track(f, AX), z=ring top + 1.6).
        A.anim(lambda f: dict(pose=idle(seq(f, AK), f, .6), x=float(track(f, AX)), y=C0[1], z=self.z0, heading=R_, look=self.B.spot('face', f) if f > 2 else None))
        B.anim(lambda f: dict(pose=idle(self.loose(seq(f, BK), f), f, .6, seed=1), x=float(track(f, BX)), y=C0[1] + .05, z=self.z0 + float(track(f, BZ)), heading=L_))
        self._p = {}; self._cp = {}
        ev = {int(e[0]) for e in self.EVENTS}
        for h in BLOWS: assert h in ev, f'blow on frame {h} has no EVENTS row on the same frame: retime EVENTS with BLOWS'

    def fig(self, k): return self.A if k == 'A' else self.B

    def drawing(self, f):
        """the drawing frame: ones within 2 frames of a blow, the hit-stop holds the contact drawing, twos elsewhere (d2.py:79, g1.py:127)"""
        for h, b in BLOWS.items():
            if h <= f <= h + b[8]: return h
        return f if any(h - 2 <= f <= h + 2 for h in BLOWS) or 44 <= f <= 48 else on(f, 2)

    def contact(self, g):
        """apply the contact IK of the blow drawn at g (call AFTER A.at(g); B.at(g): reach resets every frame, db/hero3.py:75)"""
        for h, (a, hand, t, spot, push, body, *_r) in BLOWS.items():
            if not spot or not h <= g <= h + 2: continue
            A, B = self.fig(a), self.fig(t)
            p = B.spot(spot[0]) + np.asarray(spot[1], float) if isinstance(spot, tuple) else B.spot(spot)
            if hand in ('fL', 'fR'):                                                       # foot on target: the ankle reach of shots/g1.py:133-134
                d = p - A.skel().pel; d = d / (np.linalg.norm(d) + 1e-9); A._reach = dict(A._reach); A._reach[hand] = dict(p=p + d * push, part='ankle', pole=UP)
            else: hit(A, hand, B, p, part='fist', push=push, body=body)

    def contact_point(self, h):
        """world position of the solved fist at blow h, memoised.  F.spot(name, f) would re-evaluate the state WITHOUT the IK (0.7-1.0 m off)"""
        if h not in self._cp:
            self.A.at(h); self.B.at(h); self.contact(h); a, hand = BLOWS[h][0], BLOWS[h][1]
            self._cp[h] = self.fig(a).skel().spot(('ankle' + hand[1]) if hand[0] == 'f' else ('fist' + hand)).copy()
        return self._cp[h]

    def loose(self, p, f):
        """follow-through after the blow: hands and head keep moving and settle (shots/g1.py:57-62, a = exp(-k/6.5))"""
        if f < 30: return p
        k = f - 30; a = math.exp(-k / 6.5); p = dict(p)
        if 'hed' in p: p['hed'] = tuple(np.add(p['hed'], (14 * a * math.sin(k * .9), 0, 6 * a * math.cos(k * .7))))
        return p

    # ------------------------------------------------------------------ camera: orbit the midpoint, swift between beats, slow on them (g4.py:38, g1.py:94)
    def shake(self, f):
        a = np.zeros(2)
        for t0, amp in SHAKE:
            if f >= t0: k = f - t0; a += np.array([math.sin(k * 2.7 + t0), math.cos(k * 2.2 + t0)]) * amp * math.exp(-k / 2.0)
        return a

    def camera(self, f):
        mid = np.array([(track(f, AX) + track(f, BX)) / 2., C0[1], self.z0 + 1.0])
        az = math.radians(float(track(f, [(0, -14., 'io'), (9, -8., 'io'), (12, 6., 'io'), (20, 10., 'io'), (29, 24., 'io'), (31, 26., 'io'), (46, 4., 'io'), (79, -6., 'io')])))
        d = float(track(f, [(0, 5.0, 'io'), (10, 3.9, 'io'), (30, 3.0, 'io'), (46, 5.2, 'io'), (79, 5.6, 'io')])); ez = float(track(f, [(0, .25, 'io'), (30, -.35, 'io'), (46, .2, 'io'), (79, .35, 'io')]))
        e = mid + np.array([math.sin(az) * d, -math.cos(az) * d, ez]); s = self.shake(f)
        return Camera3D(e, mid, 1500., W, HH, cx=W / 2 + s[0], cy=HH / 2 + s[1], roll=.05 * math.sin(f * .09))

    # ------------------------------------------------------------------ picture
    def back(self, f, cam):
        # the place is painted with THIS frame's camera, every frame (~1 s): figures may hold on twos, the world under a moving camera may not,
        # or the feet slide against the ground by one frame of camera motion (shots/d2.py:172-176 and g1.py back() re-render per frame too).
        # Only a camera that holds still may reuse a cached plate (the f4.py:28-31 idiom).
        if f not in self._p: self._p.clear(); self._p[f] = self.ring.paint(land.ground(cam, f / 24., LOOK, moon=None).img.astype(f32), cam)
        return self._p[f].copy()

    def frame(self, f):
        cam = self.camera(f); img = self.back(f, cam)
        for h in BLOWS:                                                                    # solve contact points first (they pose the figures)
            if 0 <= f - h < 6: self.contact_point(h)
        g = self.drawing(f); A, B = self.A, self.B; A.at(g); B.at(g); self.contact(g)
        warm = dict(base='dawn', mul='#f4d8cc', shmul='#7c5a80', litmul='#fff0e4')         # figure light matched to the place (g7.py:14 DAWN for look 'first')
        kw = dict(light=(.65, .6, .35), pal=warm, rim=[dict(dir=(.75, .60, -.25), col='#ffe6e0', thr=.46, amt=.8)], key=.10)
        for F, xk, hz in ((A, AX, 0.), (B, BX, float(track(g, BZ)))):                    # contact shadows (fade with height)
            img = self.ring.shadow(img, cam, float(track(g, xk)), C0[1], amt=.42 * max(0., 1 - hz / 1.2))
        L = compose([(B, dict(kw, expr=dict(expr=EXPR_B(f)))), (A, dict(kw, expr=dict(expr=EXPR_A(f))))], cam, g)
        # smear UNDER the figures, only on h-1 and h (d2.py:214)
        under = np.zeros_like(L)
        for h, b in BLOWS.items():
            F, limb = self.fig(b[6][0]), b[6][1]
            if f in (h - 1, h): q = F.smear(cam, f - 1.4, f, limb, pal=warm, seed=h + f); under = under * (1 - q[..., 3:4]) + q
        if 33 <= f <= 40: T = tails(B.last(), (260, -40), n=50, seed=f); under = under * (1 - T[..., 3:4]) + T
        if f >= 70:                                                                        # auras: under the figure, wisps over (g1.py:151)
            for F, kind, sd in ((A, 'gold', 2), (B, 'blue', 3)):
                Au = ki.aura(F.last(), f, kind, .25 + .5 * S((f - 70) / 6.), seed=sd, height=.40, face=face(F)); img = Au.under(img) if Au.back is not None else img
        img = comp.over(img, under); img = comp.over(img, L)
        img = self.fx(img, cam, f, L)
        for h, b in BLOWS.items():
            if b[9] is not None and f == h:                                                # foot blow with an offset spot = a knee strike: centre on the knee
                q = self.fig(b[0]).info['knees' if isinstance(b[3], tuple) else 'feet'][b[1][1]] if b[1][0] == 'f' else self.fig(b[0]).info['fists'][b[1]]
                img = ki.impact(img, b[9], float(q[0]), float(q[1]), subject=L, accent='#ffb01e')   # 1 frame (g1.py:155)
        if any(b[9] is not None and f == h + 1 for h, b in BLOWS.items()): img = img * .45 + rgb('#fff4e6') * .55; img = comp.over(img, L * .9)                                                 # flash frame (d2.py:234)
        return np.clip(img, 0, 4).astype(f32)

    def fx(self, img, cam, f, L):
        # pressure rings at contacts: 5-7 frames, rad = s*(.14 + 1.8*(1-(1-k/5)^2))  (d2.py:283-299)
        for t0, b in BLOWS.items():
            if b[7] is None: continue
            k = f - t0; ax = X_ if b[7][0] == 'x' else UP * .7 + X_ * .3; s, kind = b[7][1], b[7][2]
            if 0 <= k < 6:
                p = self.contact_point(t0); rad = s * (.14 + 1.8 * (1 - (1 - k / 5.) ** 2)); r = ki.ring3(cam, p, ax / np.linalg.norm(ax), rad, s * .08 * (1 - k / 6.) ** 1.2 + .01, kind, seed=t0, depth=.05)
                if r is not None: img = ki.put(img, r)
                if k < 2:                                                                  # white starburst on the contact, 2 frames (d2.py:292)
                    q = cam.project(p[None])[0][0]; c = Cel(); a = np.linspace(0, 2 * math.pi, 23)[:-1]; rr = np.where(np.arange(22) % 2, 26, np.random.default_rng(t0).uniform(90, 240, 22)) * (s if k == 0 else .5 * s)
                    c.fill(np.c_[q[0] + rr * np.cos(a + .2 * k), q[1] + rr * np.sin(a + .2 * k)], '#fffdf0', alpha=1. if k == 0 else .55); img = comp.over(img, c.rgba())
        # dust: dash (8) and landing (46)  (f4.py:74, d2.py:304)
        rows = []
        for t0, x, v0, n in ((8, -1.0, 3.6, 15), (46, 3.1, 6.5, 22)):
            u = (f - t0) / 24.
            if 0 <= u < .7: rows += PD.dust_ring(max(u, .02), (x, C0[1]), r0=.2, v0=v0, minor=.10, n=n, m=3, seed=t0, life=.6, drag=3.0, floor=self.z0 - .05, rise=.2)
        if rows: img = comp.over(img, PD.lobes_layer(cam, [np.array(q, float) for q in rows], DUST, light=(.4, -.7, .5), ss=1.25))
        if 46 <= f < 56:
            c = Cel(); grit(c, cam, (f - 46) / 24., np.array([3.1, C0[1], self.z0 + .1]), 90, (3., 12.), .6, (.01, .03), col='#b48c84', col2='#2a1a30', seed=7, floor=self.z0); img = comp.over(img, c.rgba())
        dx, dy = 0., 0.                                                                    # (camera shake is in camera(); kick() is the 2-D alternative, ki_stage.py:35)
        return img
