"""Procedural Trump film kit: flat cel shapes, inked outlines, animated graphic props.
Everything is drawn in code at 1920x1080; no bitmap inputs."""
import math, os
import numpy as np, cv2
from db import W, H
from db.paint import rgb, f32, grid, fbm, smooth

XX, YY = grid()
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FONT2 = cv2.FONT_HERSHEY_DUPLEX


def C(h):
    v = rgb(h)
    return tuple(float(x) for x in v)


def C8(h):
    v = rgb(h)
    return tuple(int(round(255 * x)) for x in v)


def rgba_layer():
    return np.zeros((H, W, 4), np.uint8)


def gradient(top='#090914', bottom='#2b1020', seed=0, noise=.0):
    a = np.asarray(rgb(top), f32); b = np.asarray(rgb(bottom), f32)
    t = (YY / (H - 1.))[..., None]
    im = a * (1 - t) + b * t
    if noise:
        n = fbm(H, W, (80, 24), seed=seed)
        im = im * (1 + noise * n[..., None])
    return np.clip(im * 255, 0, 255).astype(np.uint8)


def finish_frame(im, f, flash=0.0, shake=0.0, zoom=0.0):
    """uint8 RGB -> float RGB with a small moving camera and additive light texture."""
    if zoom or shake:
        z = 1 + zoom * f / 80.
        dx = shake * math.sin(f * .37) + 3 * math.sin(f * .11)
        dy = shake * math.cos(f * .31) + 2 * math.cos(f * .13)
        M = np.float32([[z, 0, (1 - z) * W / 2 + dx], [0, z, (1 - z) * H / 2 + dy]])
        im = cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    out = im.astype(f32) / 255.
    out = np.clip((out - .42) * 1.15 + .42, 0, 1.25)
    n = fbm(H, W, (110, 32), seed=19)
    out *= (1 + .022 * n[..., None])
    if flash > 0:
        out = out + (np.ones_like(out) - out) * min(1, flash)
    return np.clip(out, 0, 1.3).astype(f32)


def poly(im, pts, fill, line='#07050a', lw=4, alpha=1.0):
    p = np.asarray(pts, np.int32).reshape((-1, 1, 2))
    if alpha < 1:
        q = im.copy(); cv2.fillPoly(q, [p], C8(fill), cv2.LINE_AA)
        cv2.addWeighted(q, alpha, im, 1 - alpha, 0, im)
    else:
        cv2.fillPoly(im, [p], C8(fill), cv2.LINE_AA)
    if lw:
        cv2.polylines(im, [p], True, C8(line), lw, cv2.LINE_AA)


def ellipse(im, x, y, rx, ry, fill, line='#07050a', lw=4, angle=0, alpha=1.0):
    if alpha < 1:
        q = im.copy(); cv2.ellipse(q, (int(x), int(y)), (int(rx), int(ry)), angle, 0, 360, C8(fill), -1, cv2.LINE_AA)
        cv2.addWeighted(q, alpha, im, 1 - alpha, 0, im)
    else:
        cv2.ellipse(im, (int(x), int(y)), (int(rx), int(ry)), angle, 0, 360, C8(fill), -1, cv2.LINE_AA)
    if lw:
        cv2.ellipse(im, (int(x), int(y)), (int(rx), int(ry)), angle, 0, 360, C8(line), lw, cv2.LINE_AA)


def line(im, x0, y0, x1, y1, col, lw=4):
    cv2.line(im, (int(x0), int(y0)), (int(x1), int(y1)), C8(col), lw, cv2.LINE_AA)


def text(im, s, x, y, scale=1.0, col='#fff4dc', lw=2, center=False, font=_FONT, alpha=1.0):
    font = _FONT if font is None else font
    (tw, th), base = cv2.getTextSize(s, font, scale, max(1, int(lw + 1)))
    xx = int(x - tw / 2) if center else int(x)
    yy = int(y)
    target = im
    if alpha < 1:
        target = im.copy()
    cv2.putText(target, s, (xx, yy), font, scale, C8('#080508'), int(lw + 5), cv2.LINE_AA)
    cv2.putText(target, s, (xx, yy), font, scale, C8(col), int(lw), cv2.LINE_AA)
    if alpha < 1:
        cv2.addWeighted(target, alpha, im, 1 - alpha, 0, im)


def caption(im, s, sub=None):
    poly(im, [(150, 940), (1770, 940), (1770, 1060), (150, 1060)], '#07070c', '#07070c', 0, .70)
    text(im, s, 960, 995, .82, '#fff1cf', 2, True, _FONT2)
    if sub: text(im, sub, 960, 1035, .48, '#b9b6c8', 1, True, _FONT)


def card_text(im, lines, color='#f4c451'):
    if isinstance(lines, str): lines = [lines]
    y = 470 - 42 * (len(lines) - 1)
    for q in lines:
        text(im, q, 960, y, 1.25, color, 3, True, _FONT2); y += 82


def rays(im, cx, cy, r0, r1, n, col, alpha=.22, phase=0):
    for i in range(n):
        a = phase + i * 2 * math.pi / n
        w = .018 + .018 * (i % 3 == 0)
        p = [(cx + r0 * math.cos(a - w), cy + r0 * math.sin(a - w)), (cx + r0 * math.cos(a + w), cy + r0 * math.sin(a + w)),
             (cx + r1 * math.cos(a + w * 2), cy + r1 * math.sin(a + w * 2)), (cx + r1 * math.cos(a - w * 2), cy + r1 * math.sin(a - w * 2))]
        poly(im, p, col, col, 0, alpha)


def crowd(im, ybase=860, n=42, seed=0, hot=1.0, f=0):
    r = np.random.default_rng(seed)
    for i in range(n):
        x = 40 + i * (1840 / max(1, n - 1)) + r.normal(0, 18)
        y = ybase + r.normal(0, 26) + 5 * math.sin(f * .18 + i)
        sc = .65 + .55 * r.random()
        col = ['#5d0b18', '#a91828', '#14295e', '#d8b25a', '#111118'][i % 5]
        ellipse(im, x, y - 55 * sc, 18 * sc, 23 * sc, '#c78962' if i % 4 else '#e0a068', '#07050a', 2)
        poly(im, [(x - 28 * sc, y + 45 * sc), (x - 22 * sc, y - 25 * sc), (x + 22 * sc, y - 25 * sc), (x + 28 * sc, y + 45 * sc)], col, '#07050a', 2)
        if i % 5 == 0:
            line(im, x - 15 * sc, y - 12 * sc, x - 52 * sc, y - 70 * sc - 12 * hot * math.sin(f * .3 + i), col, int(7 * sc))
        if i % 7 == 0:
            poly(im, [(x - 45, y - 120), (x + 45, y - 120), (x + 45, y - 82), (x - 45, y - 82)], '#f5e8c8', '#07050a', 2)
            line(im, x - 30, y - 102, x + 30, y - 102, '#a91828', 4)


def hair_shape(cx, cy, s):
    return [(cx - 66 * s, cy - 38 * s), (cx - 30 * s, cy - 82 * s), (cx + 40 * s, cy - 82 * s), (cx + 67 * s, cy - 48 * s),
            (cx + 58 * s, cy - 21 * s), (cx + 26 * s, cy - 34 * s), (cx - 8 * s, cy - 22 * s), (cx - 42 * s, cy - 32 * s)]


def face_features(im, cx, cy, s, expr='smirk'):
    skin = '#d99a68'; shadow = '#a96548'; pale = '#f0c49a'
    ellipse(im, cx, cy, 54 * s, 68 * s, skin, '#160b0a', max(2, int(4 * s)))
    ellipse(im, cx - 23 * s, cy - 8 * s, 13 * s, 9 * s, pale, pale, 0)
    ellipse(im, cx + 23 * s, cy - 8 * s, 13 * s, 9 * s, pale, pale, 0)
    brow = -11 if expr in ('rage', 'serious') else -5
    line(im, cx - 34 * s, cy - 19 * s, cx - 12 * s, cy + brow * s, '#24100c', max(2, int(4 * s)))
    line(im, cx + 12 * s, cy + brow * s, cx + 34 * s, cy - 19 * s, '#24100c', max(2, int(4 * s)))
    line(im, cx - 28 * s, cy - 5 * s, cx - 13 * s, cy - 5 * s, '#080608', max(1, int(3 * s)))
    line(im, cx + 13 * s, cy - 5 * s, cx + 28 * s, cy - 5 * s, '#080608', max(1, int(3 * s)))
    ellipse(im, cx - 20 * s, cy - 4 * s, 3.5 * s, 2.5 * s, '#101018', '#101018', 0)
    ellipse(im, cx + 20 * s, cy - 4 * s, 3.5 * s, 2.5 * s, '#101018', '#101018', 0)
    line(im, cx, cy - 2 * s, cx - 5 * s, cy + 22 * s, shadow, max(1, int(3 * s)))
    if expr in ('shout', 'roar'):
        ellipse(im, cx, cy + 38 * s, 17 * s, 15 * s, '#4a1214', '#160b0a', max(2, int(3 * s)))
    elif expr == 'pout':
        ellipse(im, cx, cy + 35 * s, 14 * s, 6 * s, '#7d2830', '#160b0a', max(1, int(3 * s)))
    elif expr == 'serious':
        line(im, cx - 15 * s, cy + 35 * s, cx + 15 * s, cy + 35 * s, '#4a1214', max(2, int(4 * s)))
    else:
        cv2.ellipse(im, (int(cx), int(cy + 24 * s)), (int(22 * s), int(15 * s)), 0, 22, 158, C8('#5a1b20'), max(2, int(4 * s)), cv2.LINE_AA)
    poly(im, hair_shape(cx, cy, s), '#e6b64d', '#160b0a', max(2, int(4 * s)))
    for k in range(4):
        line(im, cx - 48 * s + k * 24 * s, cy - 45 * s, cx - 18 * s + k * 24 * s, cy - 61 * s, '#fff0a4', max(1, int(2 * s)))


def trump_full(im, x, y, s=1.0, pose='point', expr='smirk', flip=False, alpha=1.0):
    """2-D cel caricature; y is foot line, figure height about 265*s."""
    if alpha < 1:
        q = im.copy(); trump_full(q, x, y, s, pose, expr, flip, 1.0); cv2.addWeighted(q, alpha, im, 1 - alpha, 0, im); return
    sig = -1 if flip else 1
    ellipse(im, x, y + 5 * s, 72 * s, 15 * s, '#050508', '#050508', 0, alpha=.55)
    coat = '#11131c'; coat2 = '#242838'; shirt = '#f4efe8'; tie = '#b80f22'; skin = '#d99a68'
    # legs and shoes
    poly(im, [(x - 34 * s, y), (x - 12 * s, y), (x - 8 * s, y - 78 * s), (x - 26 * s, y - 78 * s)], '#171923', '#07050a', int(3 * s))
    poly(im, [(x + 10 * s, y), (x + 34 * s, y), (x + 25 * s, y - 78 * s), (x + 8 * s, y - 78 * s)], '#171923', '#07050a', int(3 * s))
    ellipse(im, x - 30 * s, y - 2 * s, 28 * s, 8 * s, '#07070a', '#07070a', 0)
    ellipse(im, x + 28 * s, y - 2 * s, 28 * s, 8 * s, '#07070a', '#07070a', 0)
    # torso/coat
    poly(im, [(x - 55 * s, y - 76 * s), (x - 42 * s, y - 190 * s), (x + 42 * s, y - 190 * s), (x + 57 * s, y - 76 * s), (x + 25 * s, y - 62 * s), (x - 25 * s, y - 62 * s)], coat, '#07050a', int(4 * s))
    poly(im, [(x - 22 * s, y - 187 * s), (x + 22 * s, y - 187 * s), (x + 15 * s, y - 92 * s), (x - 15 * s, y - 92 * s)], shirt, '#07050a', int(2 * s))
    poly(im, [(x - 6 * s, y - 184 * s), (x + 7 * s, y - 184 * s), (x + 11 * s, y - 105 * s), (x, y - 86 * s), (x - 11 * s, y - 105 * s)], tie, '#07050a', int(2 * s))
    # arms
    shL = (x - 40 * s, y - 170 * s); shR = (x + 40 * s, y - 170 * s)
    if pose == 'point':
        hr = (x + sig * 120 * s, y - 178 * s); elr = (x + sig * 72 * s, y - 158 * s)
    elif pose == 'accord':
        hr = (x + 82 * s, y - 150 * s); elr = (x + 65 * s, y - 140 * s)
    elif pose == 'fist':
        hr = (x + 55 * s, y - 200 * s); elr = (x + 58 * s, y - 165 * s)
    else:
        hr = (x + 60 * s, y - 80 * s); elr = (x + 50 * s, y - 130 * s)
    hl = (x - 60 * s, y - 80 * s); ell = (x - 52 * s, y - 130 * s)
    for sh, el, ha in [(shL, ell, hl), (shR, elr, hr)]:
        line(im, sh[0], sh[1], el[0], el[1], coat2, int(20 * s))
        line(im, el[0], el[1], ha[0], ha[1], coat2, int(17 * s))
        ellipse(im, ha[0], ha[1], 13 * s, 11 * s, skin, '#07050a', int(2 * s))
    if pose == 'point':
        line(im, hr[0], hr[1], hr[0] + sig * 28 * s, hr[1] - 4 * s, skin, int(6 * s))
    if pose == 'accord':
        for k in range(4): line(im, hr[0] - 12 * s + k * 8 * s, hr[1] - 5 * s, hr[0] - 10 * s + k * 8 * s, hr[1] - 26 * s, skin, int(3 * s))
    # neck/head
    poly(im, [(x - 17 * s, y - 195 * s), (x + 17 * s, y - 195 * s), (x + 15 * s, y - 170 * s), (x - 15 * s, y - 170 * s)], skin, '#07050a', int(2 * s))
    face_features(im, x, y - 225 * s, .82 * s, expr)


def trump_close(im, cx=960, cy=560, s=3.2, expr='smirk', f=0):
    # shoulders behind a large face
    poly(im, [(cx - 330 * s / 3.2, cy + 360 * s / 3.2), (cx - 170 * s / 3.2, cy + 105 * s / 3.2), (cx + 170 * s / 3.2, cy + 105 * s / 3.2), (cx + 330 * s / 3.2, cy + 360 * s / 3.2)], '#11131c', '#07050a', 6)
    poly(im, [(cx - 32, cy + 115), (cx + 32, cy + 115), (cx + 24, cy + 300), (cx, cy + 340), (cx - 24, cy + 300)], '#b80f22', '#07050a', 3)
    face_features(im, cx, cy + 5 * math.sin(f * .11), s, expr)


def hand_insert(im, x=980, y=570, s=3.0, gesture='accord', f=0):
    skin = '#d99a68'; linec = '#160b0a'
    ellipse(im, x, y, 48 * s / 2, 62 * s / 2, skin, linec, 5)
    if gesture == 'point':
        line(im, x + 20 * s / 2, y - 15 * s / 2, x + 112 * s / 2, y - 48 * s / 2, skin, int(14 * s / 2))
        line(im, x + 20 * s / 2, y - 15 * s / 2, x + 112 * s / 2, y - 48 * s / 2, linec, int(2 * s / 2))
    else:
        for k in range(4):
            xx = x - 34 * s / 2 + k * 20 * s / 2
            yy = y - 42 * s / 2 - 8 * math.sin(f * .22 + k)
            line(im, xx, y - 20 * s / 2, xx + 5 * math.sin(f * .2 + k), yy, skin, int(10 * s / 2))
            line(im, xx, y - 20 * s / 2, xx + 5 * math.sin(f * .2 + k), yy, linec, max(1, int(1.5 * s / 2)))
    ellipse(im, x - 10, y + 78, 70, 20, '#11131c', '#07050a', 4)


def chip(im, cx, cy, s, f=0):
    glow = .5 + .5 * math.sin(f * .18)
    ellipse(im, cx, cy, 190 * s, 120 * s, '#06130c', '#06130c', 0, alpha=.35 + .25 * glow)
    poly(im, [(cx - 145 * s, cy - 80 * s), (cx + 145 * s, cy - 80 * s), (cx + 145 * s, cy + 80 * s), (cx - 145 * s, cy + 80 * s)], '#10251b', '#6eff9a', 5)
    for k in range(9):
        x = cx - 120 * s + k * 30 * s
        line(im, x, cy - 80 * s, x, cy - 116 * s, '#6eff9a', 3)
        line(im, x, cy + 80 * s, x, cy + 116 * s, '#6eff9a', 3)
    text(im, 'AI', cx, cy + 28 * s, 2.0 * s, '#94ffbd', 4, True)


def graph(im, x0, y0, w, h, f, up=True, col='#78ff9a'):
    pts = []
    for i in range(16):
        x = x0 + w * i / 15
        u = i / 15
        yy = y0 + h * (1 - u if up else u) + 24 * math.sin(i * 1.7 + f * .05)
        pts.append((x, yy))
    for a, b in zip(pts[:-1], pts[1:]): line(im, a[0], a[1], b[0], b[1], col, 6)
    ellipse(im, pts[-1][0], pts[-1][1], 10, 10, col, col, 0)


def seal(im, cx=960, cy=540, r=135, f=0):
    ellipse(im, cx, cy, r, r, '#102a63', '#d8b25a', 8)
    ellipse(im, cx, cy, r * .72, r * .72, '#f0e2b0', '#102a63', 5)
    text(im, '45/47', cx, cy + 13, 1.1, '#102a63', 3, True)
    for i in range(16):
        a = i * math.pi / 8 + f * .002
        line(im, cx + math.cos(a) * r * .82, cy + math.sin(a) * r * .82, cx + math.cos(a) * r * .94, cy + math.sin(a) * r * .94, '#d8b25a', 3)


def headline(im, x, y, s, txt, angle=0, hot='#e8e0d4'):
    # small rotating paper rectangle
    pts0 = np.array([[-140, -55], [140, -55], [140, 55], [-140, 55]], float) * s
    ca, sa = math.cos(angle), math.sin(angle)
    pts = [(x + p[0] * ca - p[1] * sa, y + p[0] * sa + p[1] * ca) for p in pts0]
    poly(im, pts, hot, '#07050a', 3)
    text(im, txt, x, y + 7 * s, .42 * s, '#151018', 1, True, _FONT)


def scene_base(kind, f):
    themes = {
        'gold': ('#090608', '#392008'), 'dark': ('#04050b', '#141322'), 'red': ('#120409', '#5b101d'),
        'blue': ('#050817', '#132c60'), 'green': ('#04110a', '#0d3d23'), 'desert': ('#2b1008', '#d88438'),
        'field': ('#061507', '#175a2d'), 'snow': ('#0a1020', '#48556f'), 'paper': ('#e7dcc8', '#b7a98d')}
    th = 'gold' if kind in ('escalator', 'brand', 'quote', 'curtain', 'mirror', 'final') else 'green' if kind in ('golf', 'nvidia', 'deal') else 'red' if kind in ('crowd', 'headlines', 'base') else 'blue' if kind in ('summit', 'midterms', 'successors', 'market') else 'desert' if kind in ('iran', 'border') else 'field' if kind == 'striker' else 'snow' if kind in ('profile', 'veteran') else 'dark'
    seed = 1000 + sum((i + 1) * ord(c) for i, c in enumerate(kind)) % 60000
    return gradient(*themes.get(th, themes['dark']), seed=seed, noise=.04)


def draw_scene(kind, f):
    im = scene_base(kind, f)
    u = f / 79.
    # scene-specific picture
    if kind == 'escalator':
        rays(im, 960, 430, 80, 1200, 18, '#f4c451', .12, f * .006)
        for k in range(9):
            y = 145 + k * 82 - f * 2.2
            poly(im, [(620 - k * 18, y), (1300 + k * 18, y), (1335 + k * 18, y + 34), (585 - k * 18, y + 34)], '#4c3214', '#c89432', 2, .75)
        trump_full(im, 960, 770 + 25 * math.sin(f * .08), 1.25, 'neutral', 'serious')
        caption(im, 'They said the show was over.')
    elif kind == 'brand':
        rays(im, 960, 520, 100, 1100, 24, '#f4c451', .14, -f * .005)
        for i, ch in enumerate('TRUMP'):
            x = 620 + i * 170 + 10 * math.sin(f * .08 + i)
            text(im, ch, x, 515 + 8 * math.sin(f * .15 + i), 4.0, '#f4c451', 7, True, _FONT2)
        seal(im, 960, 700, 95, f)
        caption(im, 'It was never over. It was intermission.')
    elif kind == 'golf':
        ellipse(im, 960, 1110, 1250, 430, '#1e7a39', '#071507', 0)
        for x in range(0, W, 100): line(im, x, 760, x + 80, 1080, '#2b9348', 2)
        trump_full(im, 730 + 12 * math.sin(f * .06), 850, 1.15, 'neutral', 'smirk')
        line(im, 815, 650, 1060 + 120 * u, 485 - 90 * math.sin(math.pi * u), '#f4f0dc', 5)
        ellipse(im, 1060 + 120 * u, 485 - 90 * math.sin(math.pi * u), 10, 10, '#fff7dc', '#07050a', 2)
        graph(im, 1180, 630, 560, 230, f, True, '#f4c451')
        caption(im, 'The golf course becomes the press room.')
    elif kind == 'close':
        rays(im, 960, 500, 160, 1000, 20, '#f4c451', .08, f * .003)
        trump_close(im, 960, 560, 3.0, 'smirk', f)
        caption(im, 'Tremendous pressure. I like it.')
    elif kind == 'summit':
        rays(im, 960, 570, 180, 1100, 30, '#89a9ff', .10, f * .002)
        for i in range(12):
            x = 160 + i * 145
            poly(im, [(x, 165), (x + 70, 165), (x + 70, 280), (x, 280)], ['#a91828', '#102a63', '#e8e0d4'][i % 3], '#07050a', 2, .75)
        ellipse(im, 560, 520, 130, 170, '#1b2245', '#89a9ff', 5, alpha=.85)
        ellipse(im, 1360, 520, 130, 170, '#341b45', '#89a9ff', 5, alpha=.85)
        trump_full(im, 960, 875, 1.22, 'accord', 'serious')
        caption(im, 'Three nuclear powers. One stage.')
    elif kind == 'deal':
        poly(im, [(240, 650), (1680, 650), (1500, 960), (420, 960)], '#3a2114', '#c89432', 5)
        for k in range(8): line(im, 430 + k * 135, 670, 500 + k * 100, 940, '#c89432', 2)
        chip(im, 1020 + 180 * u, 705, .78, f)
        hand_insert(im, 780 + 130 * u, 700, 2.0, 'point', f)
        caption(im, 'Everybody wants a deal. Some people just do not know it yet.')
    elif kind == 'quote':
        im = gradient('#020203', '#11100c', 3, .02)
        card_text(im, ['“We are respected.”', 'THE WHITE HOUSE  ·  NOV. 20, 2026'])
        rays(im, 960, 500, 130, 900, 16, '#f4c451', .08, f * .004)
    elif kind == 'nvidia':
        chip(im, 960, 500, 1.65, f)
        graph(im, 320, 780, 1280, 150, f, True, '#78ff9a')
        trump_full(im, 1420, 920, .92, 'fist', 'smirk')
        caption(im, 'I made the deal. That is what I do.')
    elif kind == 'midterms':
        for i in range(11):
            x = 230 + i * 145
            h = 210 + 80 * math.sin(i)
            blue = min(1, u * (i + 2) / 8)
            poly(im, [(x, 700), (x + 105, 700), (x + 105, 700 - h * blue), (x, 700 - h * blue)], '#1b55a8', '#07050a', 3)
            poly(im, [(x, 700), (x + 105, 700), (x + 105, 700 - h * (1 - blue) * .65), (x, 700 - h * (1 - blue) * .65)], '#9b1628', '#07050a', 2, .65)
        trump_full(im, 960, 940, 1.05, 'neutral', 'serious', alpha=.9)
        caption(im, 'The voters take away his Congress.')
    elif kind == 'base':
        crowd(im, 850, 52, 5, 1.2, f)
        trump_full(im, 960, 810, 1.05, 'fist', 'shout')
        caption(im, 'The crowd roars. The cracks show.')
    elif kind == 'headlines':
        for i in range(10):
            x = 250 + (i * 173 + f * 13) % 1500
            y = 160 + (i * 97) % 600 + 15 * math.sin(f * .13 + i)
            headline(im, x, y, .8 + .2 * (i % 3), ['FAKE', 'POLLS', 'WAR', 'CHIPS', 'TARIFFS'][i % 5], -.18 + .04 * i)
        trump_full(im, 960, 910, 1.12, 'accord', 'rage')
        caption(im, 'Fake. So fake.')
    elif kind == 'profile':
        for i in range(80):
            x = (i * 173 + 31) % W; y = (i * 97 + f * (2 + i % 3)) % H
            ellipse(im, x, y, 2 + i % 4, 2 + i % 4, '#e8f0ff', '#e8f0ff', 0, alpha=.55)
        trump_close(im, 690, 600, 2.5, 'serious', f)
        text(im, '36%', 1360, 500, 3.0, '#9db6e8', 6, True)
        text(im, 'approval', 1360, 565, .9, '#c8d5f0', 2, True)
        caption(im, 'I do not do apologies. I do comebacks.')
    elif kind == 'iran':
        ellipse(im, 1430, 285, 180, 180, '#f4c451', '#f4c451', 0, alpha=.7)
        poly(im, [(0, 780), (400, 690), (900, 735), (1350, 660), (1920, 750), (1920, 1080), (0, 1080)], '#5b2713', '#1a0805', 0)
        for i in range(4):
            x = 1180 + i * 130 + 12 * math.sin(f * .05 + i)
            poly(im, [(x, 600), (x + 80, 600), (x + 105, 620), (x - 25, 620)], '#161a22', '#07050a', 2)
        trump_full(im, 620, 880, 1.05, 'neutral', 'serious')
        caption(im, 'The Iran war hangs over every decision.')
    elif kind == 'split':
        ellipse(im, 530, 500, 210, 260, '#182a58', '#89a9ff', 5, alpha=.88)
        ellipse(im, 1390, 500, 210, 260, '#431d34', '#ff9a8a', 5, alpha=.88)
        line(im, 960, 130, 960, 930, '#e8e0d4', 5)
        trump_full(im, 960, 900, 1.08, 'smirk' if f % 40 < 20 else 'point', 'smirk')
        caption(im, 'I get along with everybody. Until I do not.')
    elif kind == 'border':
        for i in range(6):
            x = 250 + i * 260
            poly(im, [(x, 0), (x + 90, 0), (x + 55, 1080), (x - 35, 1080)], '#29344b', '#89a9ff', 2, .65)
        poly(im, [(0, 720), (420, 620), (900, 700), (1300, 610), (1920, 690), (1920, 1080), (0, 1080)], '#35190f', '#120705', 0)
        line(im, 210, 665, 1760, 620, '#e8e0d4', 7)
        trump_full(im, 960, 895, 1.1, 'point', 'serious')
        caption(im, 'The cartels are running it. Everybody knows it.')
    elif kind == 'veteran':
        ellipse(im, 960, 590, 120, 170, '#0a0a0e', '#5c6580', 5)
        poly(im, [(830, 1000), (870, 730), (1050, 730), (1090, 1000)], '#09090c', '#5c6580', 5)
        line(im, 900, 760, 790, 890, '#09090c', 24)
        text(im, '“No more wars”', 960, 370, 1.6, '#e8f0ff', 3, True)
        caption(im, 'I don’t know who you’re speaking for.', 'a veteran comment cuts through the noise')
    elif kind == 'curtain':
        for i in range(9):
            x = i * 240 - 40 + 20 * math.sin(f * .07 + i)
            poly(im, [(x, 0), (x + 190, 0), (x + 150, 1080), (x - 40, 1080)], '#76101d', '#2b050a', 3, .94)
        trump_full(im, 960, 875, 1.15, 'accord', 'smirk')
        caption(im, 'But look at the crowd. Nobody has crowds like this.')
    elif kind == 'hands':
        rays(im, 960, 540, 170, 1000, 20, '#f4c451', .10, f * .006)
        hand_insert(im, 960, 560, 3.7, 'accord' if f < 40 else 'point', f)
        caption(im, 'The hands conduct the room.')
    elif kind == 'mirror':
        line(im, 960, 90, 960, 990, '#e8e0d4', 6)
        trump_full(im, 690, 890, 1.15, 'point', 'serious')
        trump_full(im, 1230, 890, 1.15, 'point', 'smirk', flip=True, alpha=.66)
        caption(im, 'They copy me. Badly.')
    elif kind == 'joke':
        crowd(im, 900, 46, 11, 1.3, f)
        trump_close(im, 960, 520, 2.15, 'smirk', f)
        caption(im, 'You. Terrible question. Great answer though.')
    elif kind == 'successors':
        trump_full(im, 960, 890, 1.18, 'neutral', 'serious')
        trump_full(im, 510, 900, .82, 'neutral', 'serious', alpha=.55)
        trump_full(im, 1410, 900, .82, 'neutral', 'serious', flip=True, alpha=.55)
        text(im, '2028', 960, 230, 2.2, '#9db6e8', 4, True)
        caption(im, 'The party starts imagining the next era.')
    elif kind == 'market':
        im = gradient('#020204', '#07101d', 8, .03)
        text(im, 'TRUMP 2028', 960, 410, 2.2, '#f4c451', 4, True)
        text(im, '1.1%', 960, 570, 4.2, '#78ff9a', 8, True)
        graph(im, 420, 690, 1080, 170, f, False, '#ff526d')
        caption(im, 'The market prices the end. He prices the next act.')
    elif kind == 'striker':
        ellipse(im, 960, 1090, 1120, 370, '#1e7a39', '#071507', 0)
        for x in range(120, 1900, 220): line(im, x, 710, x - 60, 1080, '#e8f0d8', 3)
        trump_full(im, 880 + 90 * math.sin(math.pi * u), 845, 1.1, 'fist', 'rage')
        ellipse(im, 1180 + 180 * u, 770 - 120 * math.sin(math.pi * u), 34, 34, '#f4efe8', '#07050a', 4)
        caption(im, 'Losing seats does not mean playing goalkeeper.')
    elif kind == 'final':
        rays(im, 960, 560, 150, 1120, 24, '#f4c451', .18, f * .004)
        trump_close(im, 960, 570, 3.3, 'smirk', f)
        if f > 55:
            for i in range(18):
                x = 80 + i * 105
                line(im, x, 0, x + 45 * math.sin(f * .2 + i), H, '#f4c451', 2)
        caption(im, 'You can’t cancel the show. I am the show.', 'Animated dramatization - not real footage')
    else:
        rays(im, 960, 540, 120, 1000, 18, '#f4c451', .1, f * .004)
        trump_full(im, 960, 890, 1.1, 'point', 'smirk')
        caption(im, kind.upper())
    # small dramatization tag in the opening and closing shot families
    if kind in ('escalator', 'final'):
        text(im, 'ANIMATED DRAMATIZATION', 960, 54, .55, '#c8bd9a', 1, True, _FONT)
    return im


# map the 24 plan shots to scene kinds and caption/dialogue grammar
SCENE = {
    't1': 'escalator', 't2': 'brand', 't3': 'golf', 't4': 'close', 't5': 'summit', 't6': 'deal', 't7': 'quote', 't8': 'nvidia',
    't9': 'midterms', 't10': 'base', 't11': 'headlines', 't12': 'profile', 't13': 'iran', 't14': 'split', 't15': 'border', 't16': 'veteran',
    't17': 'curtain', 't18': 'hands', 't19': 'mirror', 't20': 'joke', 't21': 'successors', 't22': 'market', 't23': 'striker', 't24': 'final'}


def render_shot(sid, f):
    kind = SCENE[sid]
    im = draw_scene(kind, f)
    flash = 0.0
    if f in (0, 1) and sid in ('t1', 't5', 't8', 't13', 't17', 't24'):
        flash = .20 if f == 0 else .08
    shake = {'headlines': 2.2, 'base': 1.8, 'joke': 1.5, 'striker': 1.7}.get(kind, .45)
    zoom = {'close': .0018, 'final': .0025, 'brand': .0012, 'nvidia': .0015, 'market': .001}.get(kind, .00055)
    return finish_frame(im, f, flash=flash, shake=shake, zoom=zoom)
