"""python tools/char_score.py qa/char_lab/before [qa/char_lab/after ...] [--heads 6.9 7.35]
Scores char_lab renders against qa/char_lab/RUBRIC.md (R1-R4, R6 per view; R5 from --heads).  Prints a table, writes <dir>/score.json."""
import sys, os, json, argparse
import numpy as np, cv2

CLASSES = ('gi', 'blue', 'skin')


def classes(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV_FULL).astype(np.float32); h, s, v = hsv[..., 0] * 360 / 256, hsv[..., 1] / 255, hsv[..., 2] / 255
    gi = (h >= 8) & (h <= 34) & (s >= .62) & (v >= .35)
    skin = (h >= 4) & (h <= 40) & (s >= .12) & (s < .62) & (v >= .45)
    blue = (h >= 200) & (h <= 240) & (s >= .35) & (v >= .2)
    ink = (v < .30) & (s < .65)
    return dict(gi=gi, blue=blue, skin=skin), ink


def clusters(px, tol=10.):
    """greedy merge of colours: most frequent first, absorb all within tol -> list of (centre, count)"""
    if not len(px): return [], np.zeros(0, int)
    u, inv, cnt = np.unique(px, axis=0, return_inverse=True, return_counts=True); inv = inv.ravel(); order = np.argsort(-cnt); lab = -np.ones(len(u), int); out = []
    for i in order:
        if lab[i] >= 0: continue
        d = np.linalg.norm(u.astype(np.float32) - u[i].astype(np.float32), axis=1); m = (d <= tol) & (lab < 0); lab[m] = len(out); out.append((u[i], int(cnt[m].sum())))
    return out, lab[inv]


def widths(mask):
    """mean stroke width of a set of thin strokes: 2 * area / perimeter (a long L x w stroke -> w)"""
    m = mask.astype(np.uint8)
    if m.sum() < 10: return 0.
    cs, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); P = sum(cv2.arcLength(c, True) for c in cs)
    return 2. * float(m.sum()) / max(P, 1.)


def score_view(rgb, a, head=None, dbg=None):
    fig = a > 240; area = int(fig.sum()); cl, ink = classes(rgb); res = {}
    near_ink = cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; specks = 0; amax = .0005 * area
    for k in CLASSES:
        m = cl[k] & fig & ~near_ink; m = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        px = rgb[m]; cs, lab = clusters(px); n = len(px)
        if n < 200: res[k] = dict(tones=None, grad=None, n=n); continue
        big = [i for i, (c, q) in enumerate(cs) if q >= .03 * n]; grad = 1 - sum(cs[i][1] for i in big) / n
        res[k] = dict(tones=len(big), grad=round(float(grad), 4), n=int(n), cols=['#%02x%02x%02x' % tuple(int(v) for v in cs[i][0]) for i in big])
        full = np.zeros(m.shape, np.int32); full[m] = lab + 1
        for i in range(len(cs)):
            mm = (full == i + 1).astype(np.uint8)
            if mm.sum() < 6: continue
            nn, lb, st, _ = cv2.connectedComponentsWithStats(mm, 8); ar = st[1:, cv2.CC_STAT_AREA]; sm = (ar >= 6) & (ar < amax); specks += int(sm.sum())
            if dbg is not None and sm.any(): dbg |= np.isin(lb, np.nonzero(sm)[0] + 1)
    # lines
    ink_f = ink & (a > 30); n_, lab_, st, _ = cv2.connectedComponentsWithStats(ink_f.astype(np.uint8), 8); d = cv2.distanceTransform(ink_f.astype(np.uint8), cv2.DIST_L2, 5)
    mxd = np.zeros(n_); np.maximum.at(mxd, lab_.ravel(), d.ravel()); hair = np.isin(lab_, np.nonzero(mxd > 7)[0][1:] if n_ > 1 else []) & ink_f
    hair = cv2.dilate(hair.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0; lines = ink_f & ~hair
    da = cv2.distanceTransform((a > 127).astype(np.uint8), cv2.DIST_L2, 5)
    body = np.ones(a.shape, bool)
    if head and head.get('s'):                                              # R4 is the body's linework: the head lane has its own pen
        yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]; body = (xx - head['x']) ** 2 + (yy - head['y']) ** 2 > (2.7 * head['s']) ** 2
    mo = widths(lines & body & (da <= 10)); mi = widths(lines & body & (da > 14))
    edge = cv2.morphologyEx((a > 127).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0; aa = float(((a > 10) & (a < 245) & edge).sum() / max(1, edge.sum()))
    return dict(mat=res, specks=specks, w_outer=round(mo, 2), w_inner=round(mi, 2), taper=round(mo / mi, 2) if mi > 0 else None, aa=round(aa, 3), area=area)


def selftest():
    """known-positive / known-negative discs: flat 2-tone + 9 px outline over a 3 px inner line, vs a gradient with equal 3 px lines, vs no anti-aliasing"""
    def make(flat):
        img = np.full((800, 800, 3), 235, np.uint8); a = np.zeros((800, 800), np.uint8); cv2.circle(a, (400, 400), 300, 255, -1, cv2.LINE_AA)
        yy, xx = np.mgrid[:800, :800]; inside = (xx - 400) ** 2 + (yy - 400) ** 2 < 300 ** 2
        if flat: img[inside] = (245, 125, 32); img[inside & (xx > 480)] = (190, 80, 30)
        else: t = np.clip((xx - 100) / 600., 0, 1)[..., None]; g = (np.array([250, 150, 50]) * (1 - t) + np.array([170, 60, 20]) * t).astype(np.uint8); img[inside] = g[inside]
        cv2.circle(img, (400, 400), 298, (20, 18, 25), 9 if flat else 3, cv2.LINE_AA); cv2.line(img, (300, 300), (450, 420), (20, 18, 25), 3, cv2.LINE_AA); return img, a
    for flat in (True, False):
        r = score_view(*make(flat)); print('flat' if flat else 'gradient', 'R1 tones', r['mat']['gi']['tones'], 'R2', r['mat']['gi']['grad'], 'R3', r['specks'], 'R4', r['taper'], 'R6', r['aa'])
    img, a = make(True); a2 = np.zeros_like(a); cv2.circle(a2, (400, 400), 300, 255, -1, cv2.LINE_8); print('no anti-aliasing R6', score_view(img, a2)['aa'])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('dirs', nargs='*'); ap.add_argument('--heads', nargs='*', type=float, default=[]); ap.add_argument('--selftest', action='store_true'); a = ap.parse_args()
    if a.selftest: return selftest()
    for j, dr in enumerate(a.dirs):
        out = {}
        for v in ('face', 'stand', 'action'):
            p = f'{dr}/{v}.png'
            if not os.path.exists(p): continue
            rgb = cv2.imread(p)[..., ::-1].copy(); al = cv2.imread(f'{dr}/{v}_a.png', 0); hp = f'{dr}/{v}_head.json'; dbg = np.zeros(al.shape, bool)
            out[v] = score_view(rgb, al, json.load(open(hp)) if os.path.exists(hp) else None, dbg)
            q = rgb[..., ::-1].copy() // 2 + 60; q[cv2.dilate(dbg.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0] = (0, 0, 255); cv2.imwrite(f'{dr}/{v}_specks.jpg', q)
        if j < len(a.heads): out['heads'] = a.heads[j]
        json.dump(out, open(f'{dr}/score.json', 'w'), indent=1)
        print('==', dr, '' if 'heads' not in out else f"R5 heads={out['heads']} {'PASS' if 7.0 <= out['heads'] <= 7.5 else 'FAIL'}")
        for v, r in out.items():
            if v == 'heads': continue
            m = r['mat']; t = ' '.join(f"{k}:{m[k]['tones']}t/{m[k]['grad']}" for k in CLASSES if m[k]['tones'] is not None)
            ok1 = all(m[k]['tones'] <= 2 for k in CLASSES if m[k]['tones'] is not None); ok2 = all(m[k]['grad'] <= .03 for k in CLASSES if m[k]['grad'] is not None)
            print(f"{v:7s} R1 {'PASS' if ok1 else 'FAIL'} R2 {'PASS' if ok2 else 'FAIL'} [{t}]  R3 specks={r['specks']} {'PASS' if r['specks'] <= 25 else 'FAIL'}  R4 taper={r['taper']} ({r['w_outer']}/{r['w_inner']}) {'PASS' if (r['taper'] or 0) >= 1.6 else 'FAIL'}  R6 aa={r['aa']} {'PASS' if r['aa'] >= .35 else 'FAIL'}")


if __name__ == '__main__': main()
