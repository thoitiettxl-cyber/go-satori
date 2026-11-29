"""python tools/char_sheet.py --char goku [--cols "before (film as cut)=qa/char_lab/goku_before" "phase 2 toei=qa/char_lab/goku_toei"] [--out qa/char_lab/goku_compare.jpg]
Contact sheet: one row per view (face, stand, action): reference | one column per render dir (rubric scores printed under each) | 120 px silhouettes of every column.
References and their figure pick come from tools/char_score.REFS."""
import os, sys, json, argparse, glob
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from char_score import REFS, ref_mask, R7BAR

CELL = 600


def fit(im, w=CELL, h=CELL, bg=(235, 232, 225)):
    s = min(w / im.shape[1], h / im.shape[0]); r = cv2.resize(im, (max(1, int(im.shape[1] * s)), max(1, int(im.shape[0] * s))), interpolation=cv2.INTER_AREA)
    out = np.full((h, w, 3), bg, np.uint8); y, x = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2; out[y:y + r.shape[0], x:x + r.shape[1]] = r; return out


def crop(d, v):
    im = cv2.imread(f'{d}/{v}.png'); a = cv2.imread(f'{d}/{v}_a.png', 0); ys, xs = np.nonzero(a > 10); p = 30
    y0, y1, x0, x1 = max(0, ys.min() - p), min(a.shape[0], ys.max() + p), max(0, xs.min() - p), min(a.shape[1], xs.max() + p)
    return im[y0:y1, x0:x1], a[y0:y1, x0:x1]


def ref_crop(char, v):
    fn, pick = REFS[char][v]; im = cv2.imread(f'refs/{char}/{fn}')
    if pick is None: return im
    m = ref_mask(im, pick); ys, xs = np.nonzero(m); p = 20; return im[max(0, ys.min() - p):ys.max() + p, max(0, xs.min() - p):xs.max() + p]


def sil(a, h=120):
    s = h / a.shape[0]; m = cv2.resize(a, (max(1, int(a.shape[1] * s)), h), interpolation=cv2.INTER_AREA); return np.dstack([255 - m] * 3)


def label(im, lines, y0=CELL - 12):
    for i, t in enumerate(reversed(lines)):
        cv2.putText(im, t, (8, y0 - 22 * i), 0, .55, (255, 255, 255), 4, cv2.LINE_AA); cv2.putText(im, t, (8, y0 - 22 * i), 0, .55, (40, 20, 20), 1, cv2.LINE_AA)
    return im


def summary(sc, v):
    r = sc.get(v)
    if not r: return []
    m = r['mat']; t = ' '.join(f"{k}:{m[k]['tones']}" for k in m if m[k]['tones'] is not None); g = max([m[k]['grad'] for k in m if m[k]['grad'] is not None] or [0])
    q7 = r.get('r7'); return [f"R1 tones {t}  R2 grad {g:.3f}", f"R3 specks {r['specks']}  R4 {r['taper']}  R6 {r['aa']}  R5 heads {sc.get('heads')}", '' if q7 is None else f"R7 boundary IoU {q7} (bar {R7BAR[v]})"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--char', default='goku'); ap.add_argument('--cols', nargs='*', default=None); ap.add_argument('--out', default=None)
    a = ap.parse_args(); cols = [c.split('=', 1) for c in (a.cols or [f'before (film as cut)=qa/char_lab/{a.char}_before', f"after (style.set('toei'))=qa/char_lab/{a.char}_toei"])]
    out = a.out or f'qa/char_lab/{a.char}_compare.jpg'; sc = [json.load(open(f'{d}/score.json')) if os.path.exists(f'{d}/score.json') else {} for _, d in cols]
    sw = 130 * len(cols) + 10; head = np.full((40, CELL * (1 + len(cols)) + sw, 3), 255, np.uint8)
    for i, t in enumerate(['reference (image model, NOT in the film)'] + [c[0] for c in cols] + ['silhouettes']): cv2.putText(head, t, (10 + CELL * i, 28), 0, .7, (0, 0, 0), 2, cv2.LINE_AA)
    rows = [head]
    for v in ('face', 'stand', 'action'):
        cells = [fit(ref_crop(a.char, v))]; sil_col = np.full((CELL, sw, 3), 255, np.uint8)
        for k, ((name, d), s) in enumerate(zip(cols, sc)):
            im, al = crop(d, v); cells.append(label(fit(im), summary(s, v))); q = sil(al)[:, :125]; y = 60; sil_col[y:y + q.shape[0], 5 + 130 * k:5 + 130 * k + q.shape[1]] = q
        rows.append(np.hstack(cells + [sil_col]))
    assert cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88]), out; print(out)


if __name__ == '__main__': main()
