"""python tools/char_score.py qa/char_lab/goku_before [qa/char_lab/goku_toei ...] [--char goku] [--heads 6.9 7.35] [--selftest] [--r7test]
Scores char_lab renders against look/toei/RUBRIC.md (R1-R4, R6, R7 per view; R5 from --heads or <view>_head.json).  Prints a table, writes <dir>/score.json.
R7 = silhouette IoU with refs/<char>/ (REFS below; landmarks in refs/<char>/marks.json)."""
import sys, os, json, argparse, math
import numpy as np, cv2

CLASSES = ('gi', 'blue', 'skin', 'white', 'gold')


def classes(rgb, char='goku'):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV_FULL).astype(np.float32); h, s, v = hsv[..., 0] * 360 / 256, hsv[..., 1] / 255, hsv[..., 2] / 255
    gi = (h >= 8) & (h <= 34) & (s >= .62) & (v >= .35)
    skin = (h >= 4) & (h <= 40) & (s >= .12) & (s < .62) & (v >= .45)
    blue = (h >= 200) & (h <= 240) & (s >= .35) & (v >= .2)
    white = (s < .14) & (v >= .62); gold = (h > (26 if char == 'vegeta' else 36)) & (h <= 60) & (s >= .40) & (v >= .45)
    if char == 'vegeta': gi = gi & ~gold                                     # Vegeta wears no gi: an orange-ish pixel is armour shadow (#9c6626, hue ~32)              # Vegeta's armour, gloves, boots / pads and boot tips
    ink = (v < .30) & (s < .65)
    return dict(gi=gi, blue=blue, skin=skin, white=white, gold=gold), ink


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


def score_view(rgb, a, head=None, dbg=None, char='goku'):
    fig = a > 240; area = int(fig.sum()); cl, ink = classes(rgb, char); res = {}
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
    ink_f = ink & (a > 30); k11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))          # hair and other solid black = what survives an opening wider than any stroke (13 px)
    hair = cv2.dilate(cv2.morphologyEx(ink_f.astype(np.uint8), cv2.MORPH_OPEN, k11), np.ones((7, 7), np.uint8)) > 0; lines = ink_f & ~hair
    da = cv2.distanceTransform((a > 127).astype(np.uint8), cv2.DIST_L2, 5)
    body = np.ones(a.shape, bool)
    if head and head.get('s'):                                              # R4 is the body's linework: the head lane has its own pen
        yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]; body = (xx - head['x']) ** 2 + (yy - head['y']) ** 2 > (2.7 * head['s']) ** 2
    mo = widths(lines & body & (da <= 10)); mi = widths(lines & body & (da > 14))
    edge = cv2.morphologyEx((a > 127).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0; aa = float(((a > 10) & (a < 245) & edge).sum() / max(1, edge.sum()))
    return dict(mat=res, specks=specks, w_outer=round(mo, 2), w_inner=round(mi, 2), taper=round(mo / mi, 2) if mi > 0 else None, aa=round(aa, 3), area=area)


# ------------------------------------------------------------------ R7 silhouette IoU against the reference
REFS = dict(goku=dict(face=('face_34.png', None), stand=('turnaround.jpg', 1), action=('action_punch.png', None)),
            vegeta=dict(face=('face_34.jpg', None), stand=('turnaround.jpg', 1), action=('action_punch.jpg', None)))
R7BAR = dict(face=.40, stand=.40, action=.40)
R5BAR = dict(goku=(7.0, 7.5), vegeta=(6.8, 7.2))                       # look/toei/RUBRIC.md R5


def ref_mask(img, pick=None):
    """figure mask of a reference on a plain light background: pixels away from the border colour, small gaps closed, holes filled; pick = index of the figure from the left"""
    bd = np.concatenate([img[:4].reshape(-1, 3), img[-4:].reshape(-1, 3), img[:, :4].reshape(-1, 3), img[:, -4:].reshape(-1, 3)]); bg = np.median(bd, 0)
    m = (np.abs(img.astype(np.float32) - bg).max(-1) > 28).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8); keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > .05 * st[1:, cv2.CC_STAT_AREA].max()]
    if pick is not None: keep = [sorted(keep, key=lambda i: st[i, cv2.CC_STAT_LEFT] + st[i, cv2.CC_STAT_WIDTH] / 2)[pick]]
    m = np.isin(lab, keep).astype(np.uint8); h = np.pad(m, 1); f = np.zeros((h.shape[0] + 2, h.shape[1] + 2), np.uint8); cv2.floodFill(h, f, (0, 0), 1)
    return (m | (1 - h[1:-1, 1:-1])) > 0                                                                          # holes = what a flood round the padded border did not reach


def _band(m, d):
    """pixels of mask m within d px of its contour (inside part only), as in Boundary IoU (Cheng et al. 2021)"""
    m8 = m.astype(np.uint8); return m & ~(cv2.erode(m8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))) > 0)


def _shift(m, dx, dy):
    """m moved by (dx, dy) px, the uncovered strip False (np.roll would wrap the far edge round)"""
    o = np.zeros_like(m); h, w = m.shape
    o[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)] = m[max(0, -dy):h + min(0, -dy), max(0, -dx):w + min(0, -dx)]; return o


def _best(R, V, M, win, sh, d):
    """best boundary IoU of render mask M with ref mask R (valid where V, minus a d band at V's own edge) inside win, over shifts of R up to sh = (dx, dy)"""
    x0, y0, x1, y1 = win; best = (0., 0, 0); bm = _band(M[y0:y1, x0:x1], d); st = lambda n: sorted(set([0] + list(range(-n, n + 1, max(1, n // 6)))))
    for dy in st(sh[1]):
        for dx in st(sh[0]):
            r = _shift(R, dx, dy)[y0:y1, x0:x1]; v = _shift(V, dx, dy)[y0:y1, x0:x1]; v = cv2.erode(v.astype(np.uint8), np.ones((2 * d + 1, 2 * d + 1), np.uint8)) > 0
            br = _band(r, d); i = (br & bm & v).sum(); u = ((br | bm) & v).sum()
            if u and i / u > best[0]: best = (float(i / u), dx, dy)
    return best


def r7(M, view, refimg, pick=None, rmk=None, mk=None):
    """IoU of render mask M (bool, render px) with the reference figure: face/action by eye+chin landmarks, stand by bounding box (look/toei/RUBRIC.md R7)"""
    R0 = ref_mask(refimg, pick); h, w = M.shape
    if view == 'stand':
        ys, xs = np.nonzero(R0); yr, xr = np.nonzero(M); k = (yr.max() - yr.min()) / max(1, ys.max() - ys.min())
        A_ = np.float32([[k, 0, (xr.min() + xr.max()) / 2 - k * (xs.min() + xs.max()) / 2], [0, k, yr.max() - k * ys.max()]])
    else:
        e0, c0, e1, c1 = (np.float32(v) for v in (rmk['eye'], rmk['chin'], mk['eye'], mk['chin'])); k = np.linalg.norm(c1 - e1) / np.linalg.norm(c0 - e0); A_ = np.float32([[k, 0, e1[0] - k * e0[0]], [0, k, e1[1] - k * e0[1]]])
    R = cv2.warpAffine(R0.astype(np.uint8), A_, (w, h), flags=cv2.INTER_NEAREST) > 0; V = cv2.warpAffine(np.ones(R0.shape, np.uint8), A_, (w, h), flags=cv2.INTER_NEAREST) > 0
    if view == 'stand':
        ys, xs = np.nonzero(R | M); win = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    else:
        s_ = float(np.linalg.norm(np.float32(mk['chin']) - np.float32(mk['eye']))); ex, ey = mk['eye']; win = (int(max(0, ex - 4.5 * s_)), int(max(0, ey - 4.5 * s_)), int(min(w, ex + 4.5 * s_)), int(min(h, ey + 3 * s_)))
    sh = (int(.06 * (win[2] - win[0])), int(.06 * (win[3] - win[1]))); d = max(3, int(.015 * math.hypot(win[2] - win[0], win[3] - win[1]))); iou, dx, dy = _best(R, V, M, win, sh, d); return round(iou, 3), (R, V, win, dx, dy)


def r7_sheet(M, R, V, win, dx, dy):
    """overlay: render only red, reference only blue, both grey"""
    R = _shift(R, dx, dy); x0, y0, x1, y1 = win; o = np.full(M.shape + (3,), 255, np.uint8); o[R & ~M] = (220, 120, 40); o[M & ~R] = (40, 40, 220); o[M & R] = (120, 120, 120); o[~_shift(V, dx, dy)] //= 2
    return o[y0:y1, x0:x1]


def r7test(char='goku'):
    """known positive (reference against itself), known negatives (its mirror image; an ellipse in its box)"""
    mk = json.load(open(f'refs/{char}/marks.json'))
    for v, (fn, pick) in REFS[char].items():
        img = cv2.imread(f'refs/{char}/{fn}')
        if img is None: print(v, 'no reference', fn); continue
        R = ref_mask(img, pick); m = mk.get(fn); w = R.shape[1]; fl = None if m is None else dict(eye=[w - 1 - m['eye'][0], m['eye'][1]], chin=[w - 1 - m['chin'][0], m['chin'][1]])
        ys, xs = np.nonzero(R); E = np.zeros(R.shape, np.uint8); cv2.ellipse(E, (int(xs.min() + xs.max()) // 2, int(ys.min() + ys.max()) // 2), (int(xs.max() - xs.min()) // 2, int(ys.max() - ys.min()) // 2), 0, 0, 360, 1, -1)
        print(f"{v:7s} self {r7(R, v, img, pick, m, m)[0]}  mirror {r7(R[:, ::-1].copy(), v, img, pick, m, fl)[0]}  ellipse {r7(E > 0, v, img, pick, m, m)[0]}  bar {R7BAR[v]}")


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
    ap = argparse.ArgumentParser(); ap.add_argument('dirs', nargs='*'); ap.add_argument('--heads', nargs='*', type=float, default=[]); ap.add_argument('--selftest', action='store_true'); ap.add_argument('--r7test', action='store_true'); ap.add_argument('--char', default=None); a = ap.parse_args()
    if a.selftest: return selftest()
    if a.r7test: return r7test(a.char or 'goku')
    for j, dr in enumerate(a.dirs):
        out = {}
        for v in ('face', 'stand', 'action'):
            p = f'{dr}/{v}.png'
            if not os.path.exists(p): continue
            rgb = cv2.imread(p)[..., ::-1].copy(); al = cv2.imread(f'{dr}/{v}_a.png', 0); hp = f'{dr}/{v}_head.json'; dbg = np.zeros(al.shape, bool)
            hj = json.load(open(hp)) if os.path.exists(hp) else None; char = a.char or (hj or {}).get('char') or os.path.basename(dr.rstrip('/')).split('_')[0]          # the lab writes char into <view>_head.json
            out[v] = score_view(rgb, al, hj, dbg, char); out['char'] = char
            if char in REFS and hj and 'eye' in hj:
                fn, pick = REFS[char][v]; ri = cv2.imread(f'refs/{char}/{fn}'); mks = json.load(open(f'refs/{char}/marks.json')) if os.path.exists(f'refs/{char}/marks.json') else {}
                if ri is not None: out[v]['r7'], ov = r7(al > 127, v, ri, pick, mks.get(fn), hj); cv2.imwrite(f'{dr}/{v}_r7.jpg', r7_sheet(al > 127, *ov))
            if hj and hj.get('heads') and 'heads' not in out: out['heads'] = hj['heads']
            q = rgb[..., ::-1].copy() // 2 + 60; q[cv2.dilate(dbg.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0] = (0, 0, 255); cv2.imwrite(f'{dr}/{v}_specks.jpg', q)
        if j < len(a.heads): out['heads'] = a.heads[j]
        json.dump(out, open(f'{dr}/score.json', 'w'), indent=1)
        lo, hi = R5BAR.get(out.get('char'), R5BAR['goku'])
        print('==', dr, '' if 'heads' not in out else f"R5 heads={out['heads']} {'PASS' if lo <= out['heads'] <= hi else 'FAIL'} ({lo}-{hi})")
        for v, r in out.items():
            if v in ('heads', 'char'): continue
            m = r['mat']; t = ' '.join(f"{k}:{m[k]['tones']}t/{m[k]['grad']}" for k in CLASSES if m[k]['tones'] is not None)
            ok1 = all(m[k]['tones'] <= 2 for k in CLASSES if m[k]['tones'] is not None); ok2 = all(m[k]['grad'] <= .03 for k in CLASSES if m[k]['grad'] is not None)
            q7 = r.get('r7'); r7s = '' if q7 is None else f"  R7 iou={q7} {'PASS' if q7 >= R7BAR[v] else 'FAIL'}"
            print(f"{v:7s} R1 {'PASS' if ok1 else 'FAIL'} R2 {'PASS' if ok2 else 'FAIL'} [{t}]  R3 specks={r['specks']} {'PASS' if r['specks'] <= 25 else 'FAIL'}  R4 taper={r['taper']} ({r['w_outer']}/{r['w_inner']}) {'PASS' if (r['taper'] or 0) >= 1.6 else 'FAIL'}  R6 aa={r['aa']} {'PASS' if r['aa'] >= .35 else 'FAIL'}{r7s}")


if __name__ == '__main__': main()
