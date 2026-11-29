"""python tools/char_sheet.py [--before qa/char_lab/before] [--after qa/char_lab/after] [--refs refs/goku] [--out qa/char_lab/compare.png]
Before/after contact sheet: one row per view (face, stand, action): reference | before | after | silhouettes at 120 px (R7), with the rubric scores printed under each render."""
import os, json, argparse
import numpy as np, cv2

CELL = 600
REF = dict(face='face_34.png', stand='body_front.png', action='action_punch.png')


def fit(im, w=CELL, h=CELL, bg=(235, 232, 225)):
    s = min(w / im.shape[1], h / im.shape[0]); r = cv2.resize(im, (max(1, int(im.shape[1] * s)), max(1, int(im.shape[0] * s))), interpolation=cv2.INTER_AREA)
    out = np.full((h, w, 3), bg, np.uint8); y, x = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2; out[y:y + r.shape[0], x:x + r.shape[1]] = r; return out


def crop(d, v):
    im = cv2.imread(f'{d}/{v}.png'); a = cv2.imread(f'{d}/{v}_a.png', 0); ys, xs = np.nonzero(a > 10); p = 30
    y0, y1, x0, x1 = max(0, ys.min() - p), min(a.shape[0], ys.max() + p), max(0, xs.min() - p), min(a.shape[1], xs.max() + p)
    return im[y0:y1, x0:x1], a[y0:y1, x0:x1]


def sil(a, h=120):
    s = h / a.shape[0]; m = cv2.resize(a, (max(1, int(a.shape[1] * s)), h), interpolation=cv2.INTER_AREA); return np.dstack([255 - m] * 3)


def label(im, lines, y0=CELL - 12):
    for i, t in enumerate(reversed(lines)): cv2.putText(im, t, (8, y0 - 22 * i), 0, .55, (40, 20, 20), 1, cv2.LINE_AA)
    return im


def summary(sc, v, heads):
    r = sc.get(v)
    if not r: return []
    m = r['mat']; t = ' '.join(f"{k}:{m[k]['tones']}" for k in ('gi', 'blue', 'skin') if m[k]['tones'] is not None)
    return [f"R1 tones {t}  R2 max grad {max(m[k]['grad'] for k in m if m[k]['grad'] is not None):.3f}", f"R3 specks {r['specks']}  R4 taper {r['taper']}  R6 aa {r['aa']}  R5 heads {heads}"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--before', default='qa/char_lab/before'); ap.add_argument('--after', default='qa/char_lab/after'); ap.add_argument('--refs', default='refs/goku'); ap.add_argument('--out', default='qa/char_lab/compare.png')
    a = ap.parse_args(); sb = json.load(open(f'{a.before}/score.json')); sa = json.load(open(f'{a.after}/score.json')); rows = []
    head = np.full((40, CELL * 3 + 260, 3), 255, np.uint8)
    for i, t in enumerate(('reference (image model, NOT in the film)', 'before (film as cut)', "after (style.set('toei'))", 'R7 silhouettes')): cv2.putText(head, t, (10 + CELL * i, 28), 0, .7, (0, 0, 0), 2, cv2.LINE_AA)
    rows.append(head)
    for v in ('face', 'stand', 'action'):
        ref = cv2.imread(f'{a.refs}/{REF[v]}'); ref = fit(ref) if ref is not None else np.zeros((CELL, CELL, 3), np.uint8)
        (ib, ab), (ia, aa) = crop(a.before, v), crop(a.after, v)
        cb = label(fit(ib), summary(sb, v, sb.get('heads'))); ca = label(fit(ia), summary(sa, v, sa.get('heads')))
        s1, s2 = sil(ab), sil(aa); col = np.full((CELL, 260, 3), 255, np.uint8)
        for k, s in enumerate((s1, s2)):
            s = s[:, :250]; y = 60 + k * 250; col[y:y + s.shape[0], 5:5 + s.shape[1]] = s; cv2.putText(col, ('before', 'after')[k], (5, y - 8), 0, .55, (0, 0, 0), 1, cv2.LINE_AA)
        rows.append(np.hstack([ref, cb, ca, col]))
    assert cv2.imwrite(a.out, np.vstack(rows)), a.out; print(a.out)


if __name__ == '__main__': main()
