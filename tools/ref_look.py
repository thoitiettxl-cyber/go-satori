"""python tools/ref_look.py <cmd> ...   reference -> code drawing loop (.agents/skills/go-draw-from-reference/SKILL.md)
  grid    <ref> [--out d]                        d/grid.jpg: the reference with a coordinate grid (units of image height, lines every .05) to read points off; prints the figure box
  palette <ref> [--out d]                        d/palette.json + d/palette.jpg: flat colour families of the figure (base / shadow guesses), share of the figure
  draw    <spec.py> [--out d] [--pose JSON | --posename p | --hero3 char:POSE] [--name n]   renders a db.sheet2d spec on a paper card at the reference's size: d/<n>.png, d/<n>_a.png
  overlay <ref> <render.png> [--out f]           the reference faded, the render's silhouette edge in red and its ink in blue (for moving points)
  score   <ref> <render.png> [--alpha a.png] [--json f]   S1-S6 (see BARS), prints one line per criterion, exit 0 always
  judge   <ref> <A.png> <B.png> --out d [--seed n]  blind panel d/panel.jpg (reference | 1 | 2, order from a seeded coin); the key goes to ~/tmp/ref_judge_keys/ (outside d)
  sheet   <ref> <label=render.png> ... --out f   proof sheet: reference | one column per render, scores printed under each
  selftest <ref>                                 S1 on the reference itself (positive) and on its mirror / an ellipse (negatives): the bar must sit above the negatives
Masks: a render's mask is <render>_a.png if present, else pixels away from the card colour; a reference's mask is tools/char_score.ref_mask."""
import sys, os, json, argparse, math, hashlib
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'tools'))
import numpy as np, cv2
from char_score import clusters, widths, ref_mask, _band, _best

BARS = dict(S1=('silhouette boundary IoU', '>=', .45), S2=('palette distance dE', '<=', 12.), S3=('gradient share', '<=', .03), S4=('specks', '<=', 25), S5=('outer/inner line', '>=', 1.6), S6=('anti-aliasing', '>=', .35))
CARD = (237, 232, 219)


def imread(p):
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    if im is None: sys.exit('cannot read ' + p)
    return im[..., ::-1].copy()


def rmask(path, rgb):
    a = os.path.splitext(path)[0] + '_a.png'
    if os.path.exists(a): return cv2.imread(a, 0)
    return (ref_mask(rgb) * 255).astype(np.uint8)


def lab(px): return cv2.cvtColor(px.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32) * [100 / 255, 1, 1] - [0, 128, 128]


def ink_of(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV_FULL).astype(np.float32); return (hsv[..., 2] < 255 * .18) & (hsv[..., 1] < 255 * .65)


def families(rgb, m, k=14):
    """flat colour families of a figure: k-means in Lab on non-ink pixels, clusters closer than dE 9 merged; -> [(hex, share, lab)]"""
    px = rgb[m & ~ink_of(rgb)]
    if len(px) < 50: return []                                                      # an all-ink silhouette: no colour families (palette still reports ink_share / ink_hex)
    if len(px) > 120000: px = px[np.random.default_rng(7).choice(len(px), 120000, replace=False)]
    L = lab(px); crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, .5); cv2.setRNGSeed(7)
    _, lb, C = cv2.kmeans(L.astype(np.float32), k, None, crit, 3, cv2.KMEANS_PP_CENTERS); lb = lb.ravel(); share = np.bincount(lb, minlength=k) / len(lb)
    order = np.argsort(-share); out = []
    for i in order:
        for o in out:
            if np.linalg.norm(o[2] - C[i]) < 9: o[1] += share[i]; break
        else: out.append([i, share[i], C[i]])
    res = []
    for i, s, c in out:
        mp = px[lb == i]; med = np.median(mp, 0) if len(mp) else [0, 0, 0]; res.append(('#%02x%02x%02x' % tuple(int(v) for v in med), float(s), c))
    return [r for r in res if r[1] >= .005]


def figure(path):
    rgb = imread(path); return rgb, rmask(path, rgb) > 127


# ---------------------------------------------------------------- commands
def cmd_grid(a):
    rgb = imread(a.ref); h, w = rgb.shape[:2]; m = ref_mask(rgb); ys, xs = np.nonzero(m); k = min(1., 1000 / max(h, w))
    im = cv2.resize(rgb[..., ::-1], (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA); im = (im * .75 + 255 * .25).astype(np.uint8); hk = im.shape[0]
    for i in range(0, int(w / h / .05) + 2):
        x = int(i * .05 * hk); cv2.line(im, (x, 0), (x, hk), (0, 160, 255) if i % 2 == 0 else (0, 200, 120), 1)
        if i % 2 == 0: cv2.putText(im, '%.1f' % (i * .05), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, .38, (0, 0, 200), 1)
    for i in range(0, 21):
        y = int(i * .05 * hk); cv2.line(im, (0, y), (im.shape[1], y), (0, 160, 255) if i % 2 == 0 else (0, 200, 120), 1)
        if i % 2 == 0: cv2.putText(im, '%.1f' % (i * .05), (2, y - 2 if y > 14 else y + 12), cv2.FONT_HERSHEY_SIMPLEX, .38, (0, 0, 200), 1)
    os.makedirs(a.out, exist_ok=True); f = os.path.join(a.out, 'grid.jpg'); cv2.imwrite(f, im, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f, 'figure box (x0 y0 x1 y1, units of image height): %.3f %.3f %.3f %.3f' % (xs.min() / h, ys.min() / h, xs.max() / h, ys.max() / h), 'aspect w/h %.3f' % (w / h))


def cmd_palette(a):
    rgb, m = figure(a.ref); F = families(rgb, m); out = []
    for hx, s, c in F:
        sh = [g[0] for g in F if g[0] != hx and 6 < c[0] - g[2][0] < 40 and np.linalg.norm(g[2][1:] - c[1:]) < 28]
        out.append(dict(hex=hx, share=round(s, 4), L=round(float(c[0]), 1), shadow_guess=sh[:1]))
    ik = ink_of(rgb) & m; out.append(dict(ink_share=round(float(ik.sum() / m.sum()), 4), ink_hex='#%02x%02x%02x' % tuple(int(v) for v in np.median(rgb[ik], 0)) if ik.any() else None,
                                         note='near-black regions (black hair, dark cloth darker than V .18) are counted as ink, not as a family: if ink_share is well above ~0.10, give those regions a base near ink_hex'))
    os.makedirs(a.out, exist_ok=True); json.dump(out, open(os.path.join(a.out, 'palette.json'), 'w'), indent=1)
    sw = np.zeros((40, 40 * max(1, len(F)), 3), np.uint8)
    for i, (hx, s, c) in enumerate(F): sw[:, i * 40:(i + 1) * 40] = [int(hx[j:j + 2], 16) for j in (5, 3, 1)]
    cv2.imwrite(os.path.join(a.out, 'palette.jpg'), sw)
    for o in out: print(json.dumps(o))


def cmd_draw(a):
    from db.sheet2d import Puppet
    from db import comp
    pp = Puppet.load(a.spec); ref = getattr(pp.S, 'REF', None); hh = 1080
    w = int(round(cv2.imread(os.path.join(ROOT, ref)).shape[1] / cv2.imread(os.path.join(ROOT, ref)).shape[0] * hh)) if ref else 1080
    pose = json.loads(a.pose) if a.pose else getattr(pp.S, 'POSES', {}).get(a.posename, None)
    if a.hero3:                                                                     # --hero3 goku:guard -> the db.hero3 figure's pose, seen from the front, drives the puppet
        from db.hero3 import Fig, P as HP
        from db.cam import Camera3D
        from db.sheet2d import rig_pose
        ch, _, pn = a.hero3.partition(':'); F = Fig(ch).pose(HP(pn) if pn else HP()).place(0, 0, 0, heading=math.pi); hz = F.skel().H
        try: pose, _ = rig_pose(pp.S, F, Camera3D((0, -4.2 * hz / 1.76, .95 * hz / 1.76), (0, 0, .95 * hz / 1.76), focal=1500.))
        except ValueError as ex: sys.exit(str(ex))
    at = pp.feet * hh
    if pose:                                                                        # a pose may leave the reference's canvas (a kick, raised arms): grow the card to fit, keep the scale
        x0, y0, x1, y1 = pp.bbox(h=pp.height * hh, at=at, pose=pose); m = .03 * hh; dx = max(0., m - x0); dy = max(0., m - y0)
        at = at + (dx, dy); w = int(math.ceil(max(w, x1 + dx + m))); hh = int(math.ceil(max(hh, y1 + dy + m)))
    L = pp.draw(h=pp.height * 1080, at=at, pose=pose, w=w, hh=hh)
    img = np.empty(L.shape[:2] + (3,), np.float32); img[:] = np.array(CARD, np.float32) / 255; img = img * (1 - L[..., 3:4]) + L[..., :3]
    os.makedirs(a.out, exist_ok=True); n = a.name or os.path.splitext(os.path.basename(a.spec))[0]
    cv2.imwrite(os.path.join(a.out, n + '.png'), comp.to8(np.clip(img, 0, 1), 0)[..., ::-1]); cv2.imwrite(os.path.join(a.out, n + '_a.png'), np.clip(L[..., 3] * 255 + .5, 0, 255).astype(np.uint8))
    print(os.path.join(a.out, n + '.png'))


def _align(R0, M):
    """warp the reference mask R0 onto the render canvas by figure height and bottom centre -> (R, V valid)"""
    h, w = M.shape; ys, xs = np.nonzero(R0); yr, xr = np.nonzero(M); k = (yr.max() - yr.min()) / max(1, ys.max() - ys.min())
    A_ = np.float32([[k, 0, (xr.min() + xr.max()) / 2 - k * (xs.min() + xs.max()) / 2], [0, k, yr.max() - k * ys.max()]])
    R = cv2.warpAffine(R0.astype(np.uint8), A_, (w, h), flags=cv2.INTER_NEAREST) > 0; V = cv2.warpAffine(np.ones(R0.shape, np.uint8), A_, (w, h), flags=cv2.INTER_NEAREST) > 0
    return R, V, A_


def s1(R0, M):
    k = min(1., 720. / M.shape[0])
    if k < 1: M = cv2.resize(M.astype(np.uint8), (int(M.shape[1] * k), int(M.shape[0] * k)), interpolation=cv2.INTER_NEAREST) > 0           # speed: judge the outline at 720 px
    R, V, _ = _align(R0, M); ys, xs = np.nonzero(R | M); win = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    sh = (int(.04 * (win[2] - win[0])), int(.04 * (win[3] - win[1]))); d = max(3, int(.015 * math.hypot(win[2] - win[0], win[3] - win[1])))
    iou, dx, dy = _best(R, V, M, win, sh, d); area = float((R & M).sum() / max(1, (R | M).sum())); return round(iou, 3), round(area, 3)


def score(refp, rp, alpha=None):
    rr, R0 = figure(refp); rgb = imread(rp); a = cv2.imread(alpha, 0) if alpha else rmask(rp, rgb); M = a > 127
    out = {}; out['S1'], out['area_iou'] = s1(R0, M)
    F = families(rr, R0); G = families(rgb, M)
    out['S2'] = round(float(sum(s * min(np.linalg.norm(c - g[2]) for g in G) for _, s, c in F) / max(1e-6, sum(s for _, s, _ in F))), 2) if F and G else None
    fig = a > 240; ink = ink_of(rgb); near = cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; m = cv2.erode((fig & ~near).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    px = rgb[m]; cs, lb = clusters(px); n = max(1, len(px)); big = [i for i, (c, q) in enumerate(cs) if q >= .01 * n]; out['S3'] = round(1 - sum(cs[i][1] for i in big) / n, 4); out['flat_colours'] = len(big)
    full = np.zeros(m.shape, np.int32); full[m] = lb + 1; amax = .0005 * fig.sum(); sp = 0
    for i in big:
        mm = (full == i + 1).astype(np.uint8); nn, l_, st, _ = cv2.connectedComponentsWithStats(mm, 8); ar = st[1:, cv2.CC_STAT_AREA]; sp += int(((ar >= 6) & (ar < amax)).sum())
    out['S4'] = sp
    ink_f = ink & (a > 30); solid = cv2.dilate(cv2.morphologyEx(ink_f.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))), np.ones((7, 7), np.uint8)) > 0; lines = ink_f & ~solid
    da = cv2.distanceTransform((a > 127).astype(np.uint8), cv2.DIST_L2, 5); mo = widths(lines & (da <= 10)); mi = widths(lines & (da > 14)); out['S5'] = round(mo / mi, 2) if mi > 0 else None
    edge = cv2.morphologyEx((a > 127).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0; out['S6'] = round(float(((a > 10) & (a < 245) & edge).sum() / max(1, edge.sum())), 3)
    out['pass'] = {k: (v is not None and (v >= b if op == '>=' else v <= b)) for k, (_, op, b) in BARS.items() for v in [out[k]]}; return out


def fmt(o): return ' '.join('%s %s %s' % (k, o[k], 'PASS' if o['pass'][k] else 'FAIL') for k in BARS) + '  (area IoU %s, %d flat colours)' % (o['area_iou'], o['flat_colours'])


def cmd_score(a):
    o = score(a.ref, a.render, a.alpha); print(fmt(o))
    if a.json: json.dump(o, open(a.json, 'w'), indent=1)


def crop(rgb, m, hh=700, pad=.04):
    ys, xs = np.nonzero(m); h, w = m.shape; p = int(pad * max(ys.max() - ys.min(), xs.max() - xs.min()))
    c = rgb[max(0, ys.min() - p):ys.max() + p, max(0, xs.min() - p):xs.max() + p]; return cv2.resize(c, (max(1, int(c.shape[1] * hh / c.shape[0])), hh), interpolation=cv2.INTER_AREA)


def label(im, t, y=None):
    im = im.copy(); cv2.putText(im, t, (8, y or 26), cv2.FONT_HERSHEY_SIMPLEX, .7, (20, 20, 20), 2); return im


def hstack(ims, gap=10):
    hh = max(i.shape[0] for i in ims); out = []
    for i in ims: out += [np.pad(i, ((0, hh - i.shape[0]), (0, 0), (0, 0)), constant_values=255), np.full((hh, gap, 3), 255, np.uint8)]
    return np.hstack(out[:-1])


def cmd_judge(a):
    rr, R0 = figure(a.ref); A_, MA = figure(a.a); B_, MB = figure(a.b); flip = bool(np.random.default_rng(a.seed).integers(2))
    one, two = ((B_, MB), (A_, MA)) if flip else ((A_, MA), (B_, MB))
    P = hstack([label(crop(rr, R0), 'reference'), label(crop(*one), '1'), label(crop(*two), '2')])
    if P.shape[1] > 1500: P = cv2.resize(P, (1500, int(P.shape[0] * 1500 / P.shape[1])), interpolation=cv2.INTER_AREA)
    os.makedirs(a.out, exist_ok=True); cv2.imwrite(os.path.join(a.out, 'panel.jpg'), P[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
    kd = os.path.join(os.path.expanduser('~'), 'tmp', 'ref_judge_keys'); os.makedirs(kd, exist_ok=True); kf = os.path.join(kd, hashlib.md5(os.path.abspath(a.out).encode()).hexdigest()[:10] + '.json')
    json.dump({'1': a.b if flip else a.a, '2': a.a if flip else a.b}, open(kf, 'w')); print(os.path.join(a.out, 'panel.jpg'), 'key:', kf)


def cmd_overlay(a):
    rr, R0 = figure(a.ref); rgb, M = figure(a.render); R, V, A_ = _align(R0, M); h, w = M.shape
    ref = cv2.warpAffine(rr, A_, (w, h), borderValue=(255, 255, 255)); o = (ref * .45 + 255 * .55).astype(np.uint8)
    e = cv2.morphologyEx(M.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0; o[e] = (230, 30, 30); o[ink_of(rgb) & M & ~e] = (40, 60, 230)
    ys, xs = np.nonzero(M | R); o = o[max(0, ys.min() - 10):ys.max() + 10, max(0, xs.min() - 10):xs.max() + 10]; k = min(1., 1000 / max(o.shape[:2]))
    o = cv2.resize(o, (int(o.shape[1] * k), int(o.shape[0] * k)), interpolation=cv2.INTER_AREA); f = a.out or os.path.splitext(a.render)[0] + '_overlay.jpg'; cv2.imwrite(f, o[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85]); print(f)


def cmd_sheet(a):
    rr, R0 = figure(a.ref); cols = [label(crop(rr, R0, 640), 'reference')]
    for c in a.cols:
        n, _, p = c.partition('='); rgb, M = figure(p); o = score(a.ref, p); im = label(crop(rgb, M, 640), n)
        im = np.pad(im, ((0, 70), (0, 0), (0, 0)), constant_values=255)
        for j, t in enumerate(['S1 %.2f  S2 %s  S3 %.3f' % (o['S1'], o['S2'], o['S3']), 'S4 %d  S5 %s  S6 %.2f' % (o['S4'], o['S5'], o['S6']), '%d/6 pass' % sum(o['pass'].values())]):
            cv2.putText(im, t, (8, 662 + 22 * j), cv2.FONT_HERSHEY_SIMPLEX, .55, (20, 20, 20), 1)
        cols.append(im)
    S = hstack(cols)
    if S.shape[1] > 2400: S = cv2.resize(S, (2400, int(S.shape[0] * 2400 / S.shape[1])), interpolation=cv2.INTER_AREA)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); cv2.imwrite(a.out, S[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88]); print(a.out)


def cmd_selftest(a):
    rr, R0 = figure(a.ref); ys, xs = np.nonzero(R0); E = np.zeros(R0.shape, np.uint8)
    cv2.ellipse(E, (int(xs.mean()), int((ys.min() + ys.max()) / 2)), (int((xs.max() - xs.min()) / 2), int((ys.max() - ys.min()) / 2)), 0, 0, 360, 1, -1)
    print('S1 self %.3f  mirror %.3f  ellipse %.3f  (bar %.2f)' % (s1(R0, R0)[0], s1(R0, R0[:, ::-1])[0], s1(R0, E > 0)[0], BARS['S1'][2]))


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('grid'); p.add_argument('ref'); p.add_argument('--out', default='qa/ref_look')
    p = sp.add_parser('palette'); p.add_argument('ref'); p.add_argument('--out', default='qa/ref_look')
    p = sp.add_parser('draw'); p.add_argument('spec'); p.add_argument('--out', default='qa/ref_look'); p.add_argument('--pose', default=None); p.add_argument('--posename', default=None); p.add_argument('--hero3', default=None); p.add_argument('--name', default=None)
    p = sp.add_parser('overlay'); p.add_argument('ref'); p.add_argument('render'); p.add_argument('--out', default=None)
    p = sp.add_parser('score'); p.add_argument('ref'); p.add_argument('render'); p.add_argument('--alpha', default=None); p.add_argument('--json', default=None)
    p = sp.add_parser('judge'); p.add_argument('ref'); p.add_argument('a'); p.add_argument('b'); p.add_argument('--out', required=True); p.add_argument('--seed', type=int, default=1)
    p = sp.add_parser('sheet'); p.add_argument('ref'); p.add_argument('cols', nargs='+'); p.add_argument('--out', required=True)
    p = sp.add_parser('selftest'); p.add_argument('ref')
    a = ap.parse_args(); globals()['cmd_' + a.cmd](a)


if __name__ == '__main__': main()
