"""python tools/char_lab.py [--char goku|vegeta] [--style toei] [--out qa/char_lab/goku_before] [--only stand,face,action]
One character alone on a flat card, three model-sheet views matched to refs/<char>/ (3/4 face close-up facing left, full body 3/4 in the model-sheet stance,
a punch at the lens with the fist foreshortened), so the look can be judged and scored without any scene around it.
Writes <out>/<view>.png, <view>_a.png (alpha), <view>_head.json (head centre x, y, s + landmarks eye/chin in px) and <out>/sheet.png.
The lab poses are written here (not taken from POSES) so the same script also runs on older trees for before/after renders."""
import sys, os, argparse, math, time, json
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, cv2
cv2.setNumThreads(4)
from db import W, H, comp
from db.cam import Camera3D
from db import hero3
from db.hero3 import Fig, P

BG = np.array([.93, .91, .86], np.float32)                        # warm paper card, like a model sheet
LIGHT = (-.55, .70, .45)
# model-sheet stance: feet wider than the hips, loose fists, weight on one leg (contrapposto: pelvis and shoulders tilt against each other)
SHEET = P(root=(.012, 0, -.006), pel=(2, 4, -4), wst=(0, -3, 3), cst=(-5, -3, 5), nck=(7, 1, -3), hed=(-3, 2, -4), cL=(1.5, 0), cR=(1.5, 0), hL=(.30, .06, -.90), hR=(.32, .02, -.90),
          eL=(.7, -1, 0), eR=(.7, -1, 0), wL=(0, 8, 0), wR=(0, 8, 0), gL='fist', gR='fist', fL=(.118, .02, .045), fR=(.098, -.03, .045), tL=(24, 0, 0), tR=(18, 0, 0), kL=(.3, 1, 0), kR=(.3, 1, 0))
# the punch at the lens: right fist straight at the camera, left arm pulled back, body leaning in
LENS = P(lead='root', root=(-.02, .10, -.12), pel=(14, -4, 26), wst=(10, -4, 12), cst=(12, -6, 14), nck=(-10, 4, -20), hed=(-12, 4, -16), cR=(5, 8), cL=(2, -3), hR=(-.16, 1.0, .10), hL=(.56, -.40, -.06),
         eR=(1, 0, -.4), eL=(.5, -1, .3), wR=(-80, -4, 0), gL='fist', gR='fist', fL=(.11, .26, .045), fR=(.06, -.34, .08), kL=(.15, 1, 0), kR=(-.1, 1, -.3), tL=(6, 0, 0), tR=(26, -38, 38))
FACEUP = dict(nck=(-2, 1, -3), hed=(-9, 2, -4))
EXPR = dict(goku=('smirk', 'smirk', 'scream'), vegeta=('pride', 'pride', 'shout'))


def card(L):
    img = np.empty((H, W, 3), np.float32); img[:] = BG
    return img * (1 - L[..., 3:4]) + L[..., :3]


def views(char):
    """(name, figure, camera, draw kwargs): the same three views before and after"""
    ef, es, ea = EXPR[char]; out = []
    F = Fig(char).pose(SHEET).place(0, 0, 0, heading=math.pi * .80); hz = F.skel().H                                # full body, 3/4 toward the lens
    out.append(('stand', F, Camera3D((0, -3.05 * hz / 1.76, 1.05 * hz / 1.76), (0, 0, .90 * hz / 1.76), focal=1500.), dict(expr=dict(expr=es))))
    F = Fig(char).pose(P(SHEET, **FACEUP)).place(0, 0, 0, heading=math.pi * .78)                                    # head and shoulders, 3/4, facing the viewer's left, chin up (the neck shows, as in face_34)
    h = F.skel().head; up = .14 * hz / 1.76 if char == 'vegeta' else 0.                                            # Vegeta's flame is taller: frame it whole
    out.append(('face', F, Camera3D(h + np.array([0, -.84 - up * 1.6, up]), h + np.array([0, 0, up]), focal=1500.), dict(expr=dict(expr=ef))))
    F = Fig(char).pose(LENS).place(0, 0, 0, heading=math.pi * 1.06); sk = F.skel()                                     # the fist at the lens
    fist = sk.spot('fistR'); hd = sk.head; k = hz / 1.76; d = (fist - hd) / np.linalg.norm(fist - hd); side = np.cross(d, [0, 0, 1.]); side /= np.linalg.norm(side); upv = np.cross(side, d)
    eye = fist + d * .34 * k - side * .24 * k + upv * .15 * k                                                       # on the head->fist axis, a little above it: the fist sits low-left in front of the shoulder (refs/goku/action_punch.png)
    out.append(('action', F, Camera3D(eye, fist * .45 + hd * .55, focal=1450.), dict(expr=dict(expr=ea))))
    return out


def marks(F, cam):
    """screen landmarks of the head: eye-line front and chin tip (for R7 alignment)"""
    sk = F.skel(); u = sk.u; pr = lambda v: [float(c) for c in cam.project(v)[0][:2]]
    return dict(eye=pr(sk.head + sk.Rh @ np.array([0, .75, 0.]) * u), chin=pr(sk.spot('chin')))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--char', default='goku'); ap.add_argument('--style', default=None); ap.add_argument('--out', default=None); ap.add_argument('--only', default='')
    a = ap.parse_args(); a.out = a.out or f'qa/char_lab/{a.char}_{a.style or "before"}'; os.makedirs(a.out, exist_ok=True)
    if a.style: from db import style; style.set(a.style)          # lazy: the film as cut (origin/main) has no db/style.py
    ims = []
    for name, F, cam, kw in views(a.char):
        if a.only and name not in a.only.split(','): continue
        t = time.time(); L = F.draw(cam, 0, light=LIGHT, pal='day', **kw); im = comp.to8(np.clip(card(L), 0, 1), 0)
        cv2.imwrite(f'{a.out}/{name}.png', im[..., ::-1]); cv2.imwrite(f'{a.out}/{name}_a.png', np.clip(L[..., 3] * 255 + .5, 0, 255).astype(np.uint8)); hi = F.info.get('head') or {}
        json.dump(dict(char=a.char, x=hi.get('x'), y=hi.get('y'), s=hi.get('s'), heads=F.body.get('heads'), err=getattr(F, 'head_error', None), **marks(F, cam)), open(f'{a.out}/{name}_head.json', 'w'))
        print(name, '%.1fs' % (time.time() - t)); ims.append(cv2.resize(im[..., ::-1], (960, 540), interpolation=cv2.INTER_AREA))
    if len(ims) == 3:
        cv2.imwrite(f'{a.out}/sheet.png', np.vstack([np.hstack(ims[:2]), np.hstack([ims[2], np.zeros_like(ims[2])])])); print(f'{a.out}/sheet.png')


if __name__ == '__main__': main()
