"""python tools/char_lab.py [--style toei] [--out qa/char_lab/before] [--only stand,face,action]
Goku alone on a flat card, three model-sheet views (3/4 face close-up, full body standing 3/4, a punch toward the lens),
so the look of the character can be judged and scored without any scene around it.  Writes <out>/<view>.png and <out>/sheet.png."""
import sys, os, argparse, math, time, json
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, cv2
cv2.setNumThreads(4)
from db import W, H, comp
from db.cam import Camera3D
from db import hero3, style
from db.hero3 import Fig, P

BG = np.array([.93, .91, .86], np.float32)                        # warm paper card, like a model sheet
LIGHT = (-.55, .70, .45)


def card(L):
    img = np.empty((H, W, 3), np.float32); img[:] = BG
    return img * (1 - L[..., 3:4]) + L[..., :3]


def views():
    """(name, figure, camera, draw kwargs): the same three views before and after"""
    out = []
    F = Fig('goku').pose('stand').place(0, 0, 0, heading=math.pi * .80)                      # full body, 3/4 toward the lens
    out.append(('stand', F, Camera3D((0, -3.05, 1.05), (0, 0, .90), focal=1500.), dict(expr=dict(expr='smirk'))))
    F = Fig('goku').pose('stand').place(0, 0, 0, heading=math.pi * .78)                      # head and shoulders, 3/4
    h = F.skel().head; out.append(('face', F, Camera3D(h + np.array([0, -1.05, .02]), h + np.array([0, 0, -.06]), focal=1500.), dict(expr=dict(expr='smirk'))))
    F = Fig('goku').pose('fly_punch').fly((0, 0, 1.2), (0, -1, -.05))                        # flying at the lens, fist first
    out.append(('action', F, Camera3D((.30, -2.3, 1.30), (0, 0, 1.2), focal=1250.), dict(expr=dict(expr='scream'))))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--style', default=None); ap.add_argument('--out', default='qa/char_lab/before'); ap.add_argument('--only', default='')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.style: style.set(a.style)
    ims = []
    for name, F, cam, kw in views():
        if a.only and name not in a.only.split(','): continue
        t = time.time(); L = F.draw(cam, 0, light=LIGHT, pal='day', **kw); im = comp.to8(np.clip(card(L), 0, 1), 0)
        cv2.imwrite(f'{a.out}/{name}.png', im[..., ::-1]); cv2.imwrite(f'{a.out}/{name}_a.png', np.clip(L[..., 3] * 255 + .5, 0, 255).astype(np.uint8)); hi = F.info.get('head') or {}; json.dump(dict(x=hi.get('x'), y=hi.get('y'), s=hi.get('s')), open(f'{a.out}/{name}_head.json', 'w')); print(name, '%.1fs' % (time.time() - t)); ims.append(cv2.resize(im[..., ::-1], (960, 540), interpolation=cv2.INTER_AREA))
    if len(ims) == 3:
        cv2.imwrite(f'{a.out}/sheet.png', np.vstack([np.hstack(ims[:2]), np.hstack([ims[2], np.zeros_like(ims[2])])])); print(f'{a.out}/sheet.png')


if __name__ == '__main__': main()
