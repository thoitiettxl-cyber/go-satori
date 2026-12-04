"""vertical shot renderers — 9:16 re-compositions of the AI-circular kinds.

Every renderer reuses the legacy pb primitives (nodes, arrows, pipes, panels,
cast, font) but lays them out inside the vertical lanes of
vertical/layout.py.  Nothing here is a crop or a reframe of the 16:9 master:
the composition itself is re-authored for 1080x1920 — the loop triangle is
re-arranged around a central shell, the document card is re-proportioned,
the office conversation is re-staged, the black card is re-centered.

Hard editorial rules enforced by construction:
  - the hook overlay only ever draws in the HOOK lane on frames [0,60) of
    ai001 — never over captions (CAPTION lane), attribution, BÍP (BÍP lane)
    or the loop diagram (DIAGRAM zone starts at y=430, below the hook band);
  - captions/footnotes wrap to <=2 lines inside x 160-920, baselines
    y<=1656, vertically disjoint from the BÍP lane (y>=1690);
  - black card wording is verbatim and auto-shrinks to fit, never reworded.
"""
import hashlib
import math

import numpy as np

from vertical import layout
from vertical import vspace  # noqa: F401  (design-space patch must run first)

from pb import font
from pb.ink import C, ellipse, rrect, clamp01, ease_out

# legacy primitives — imported after vspace has patched the design space
from aicirc.render import (_node, _arrow, _poly_arrow, _dashed_arrow, _pipe,
                           _edge_label, _gpu_rack, EQUITY, COMMIT, DEBT, COMPUTE,
                           GOLD, PAPER)
from tctq.render import _fit_text_size, _fit_wrapped_text
from vertical.vtext import vwrap_text
from db.render import _robot
from pb.shots import shots_prod as SP
from pb.shots.shots_office import draw_linh, draw_boss
from pb import scenes, props


def _vwall_floor(cv, horizon, wall=None, floor=None):
    """vertical-correct room shell: the legacy wall_floor hardcodes y=1080 as
    the floor bottom, which paints nothing below y=1080 in a 1920-tall canvas
    (the probe's black floor).  Same painting, correct extents."""
    from pb.scenes import EP
    cv.shape(np.array([(0, 0), (1080, 0), (1080, horizon), (0, horizon)], float),
             wall or EP['wall'], lw=0)
    cv.shape(np.array([(0, horizon), (1080, horizon), (1080, 1920), (0, 1920)], float),
             floor or EP['floor'], lw=0)
    cv.pen([(0, horizon), (1080, horizon)], 1.6, EP['floor_dk'])


def _vsimple_bg(cv, col):
    """flat bg + slightly darker floor band, vertical edition."""
    cv.img[:] = col
    cv.shape(np.array([(0, 1690), (1080, 1690), (1080, 1920), (0, 1920)], float),
             (col[0] * 0.8, col[1] * 0.8, col[2] * 0.8), lw=0)


def _title(cv, text):
    if text:
        font.draw_text(cv, text, layout.TITLE['center'], layout.TITLE['y'],
                       _fit_text_size(text, layout.TITLE['size'], layout.TITLE['max_w']),
                       C((0.86, 0.88, 0.90)), style='print', align='c')


def _caption(cv, text, col=None):
    """bottom evidentiary line, wrapped to <=2 lines inside the caption lane."""
    if not text:
        return
    cap = layout.CAPTION
    size, lines = vwrap_text(text, cap['size'], cap['max_w'],
                             max_lines=cap['max_lines'], min_size=cap['min_size'])
    for i, line in enumerate(lines[:2]):
        font.draw_text(cv, line, cap['center'], cap['baselines'][i], size,
                       C(col or cap['col']), style='print', align='c')


def _bip(cv, sh, lf, mood='deadpan', seed=41, x=None, y=None, sc=None):
    b = layout.BIP
    _robot(cv, sh, lf, x if x is not None else b['x'], y if y is not None else b['y'],
           sc=sc if sc is not None else b['sc'], seed=seed, mood=mood)


def _hook_overlay(cv, sh, lf):
    """first-screen overlay, frames [0,60) of global frame range only.

    Draws exclusively inside the HOOK lane (y 240-410).  Hard on/off at the
    locked window — the format uses hard cuts, no fades."""
    gf = sh['start'] + lf
    if sh['id'] != layout.SELECTION['shot_ids'][0]:
        return
    hook = layout.HOOK
    if not (hook['window_frames'][0] <= gf < hook['window_frames'][1]):
        return
    lines = hook['lines']
    size = hook['size']
    n = len(lines)
    lh = size * hook['pitch']
    y_mid = (hook['y0'] + hook['y1']) / 2
    # translucent dark panel behind the hook for legibility, inside the lane
    pw = max(font.measure(ln, size) for ln in lines) + hook['panel_w_pad']
    ph = lh * n + hook['panel_pad']
    cv.shape(rrect(hook['center'] - pw / 2, y_mid - ph / 2, pw, ph, 16),
             (0.03, 0.04, 0.06), lw=2.0, op=hook['panel_op'])
    y0 = y_mid - (lh * n) / 2 + size * 1.12
    for i, ln in enumerate(lines):
        font.draw_text(cv, ln, hook['center'], y0 + i * lh, size,
                       C(hook['stroke_col']), style='bold', align='c')


# ---------------------------------------------------------------------------
# circular loop — the chapter-1 master diagram, re-arranged for 9:16

def vcircular_loop(cv, sh, lf):
    """SPV shell center, NVIDIA top, LENDERS/xAI bottom corners.

    The 16:9 original spreads nodes left/right; the vertical composition
    rotates the triangle so the loop reads top-down: equity/payment flow
    vertically between NVIDIA and the shell, debt enters lower-left, GPU and
    lease connect lower-right.  Edge lanes are offset pairs so opposing flows
    never share a line."""
    v = sh.get('visual', {})
    _vsimple_bg(cv, v.get('bg', (0.055, 0.075, 0.105)))
    mode = v.get('mode', 'intro')
    prog = ease_out(clamp01((lf - 3) / 55.0))
    L = layout.LOOP
    cx, cy = L['shell']['cx'], L['shell']['cy']

    # central transparent shell/machine housing
    cv.shape(ellipse(cx, cy, L['shell']['rx'], L['shell']['ry']), (0.11, 0.17, 0.22), lw=4.0, op=0.86)
    cv.shape(ellipse(cx, cy, L['shell']['inner_rx'], L['shell']['inner_ry']), (0.07, 0.10, 0.13), lw=2.0, op=0.72)
    if mode != 'question':
        font.draw_text(cv, 'SPV', cx, cy - 18, 50, C((0.86, 0.91, 0.94)), style='bold', align='c')
    font.draw_text(cv, 'SPECIAL-PURPOSE SHELL', cx, cy + 26, 17, C((0.62, 0.72, 0.76)),
                   style='print', align='c')
    _gpu_rack(cv, cx, cy + L['gpu_rack']['dy'], sc=L['gpu_rack']['sc'], glow=prog)

    nd = L['nodes']
    nx, ny = nd['nvidia']['x'], nd['nvidia']['y']
    lx, ly = nd['lenders']['x'], nd['lenders']['y']
    xx, xy = nd['xai']['x'], nd['xai']['y']
    nw, nh = L['node_w'], L['node_h']
    _node(cv, nx, ny, 'NVIDIA', EQUITY, w=nw, h=nh, sub='CHIP SUPPLIER / INVESTOR')
    _node(cv, lx, ly, 'LENDERS', DEBT, w=nw, h=nh, sub='DEBT CAPITAL')
    _node(cv, xx, xy, 'xAI', COMPUTE, w=nw, h=nh, sub='COMPUTE TENANT')

    # flow segments illuminate progressively, same semantics as the original
    steps = [prog * 4 - i for i in range(4)]
    eqop = 0.25 + 0.75 * clamp01(steps[0])
    dop = 0.25 + 0.75 * clamp01(steps[1])
    gop = 0.25 + 0.75 * clamp01(steps[2])
    lop = 0.25 + 0.75 * clamp01(steps[3])
    nhalf = nh / 2
    # EQUITY: NVIDIA underside -> shell crown, drifting right lane downward
    _poly_arrow(cv, [(nx + 32, ny + nhalf), (588, 630), (592, 750), (cx + 42, cy - L['shell']['ry'] + 6)],
                EQUITY, w=12, op=eqop)
    _edge_label(cv, 'EQUITY', 668, 618, EQUITY, size=L['label_size'])
    # DEBT: LENDERS top -> shell lower-left (thick red pipe)
    _pipe(cv, [(lx + 45, ly - nhalf), (330, 1245), (398, 1150), (cx - 128, cy + 108)], w=22, op=dop)
    _edge_label(cv, 'DEBT', 318, 1195, DEBT, size=L['label_size'])
    # GPU PURCHASE: shell right rim -> xAI top, outer right lane
    _poly_arrow(cv, [(cx + L['shell']['rx'] - 6, cy + 10), (838, 1080), (920, 1210), (xx + 12, xy - nhalf - 2)],
                COMPUTE, w=10, op=gop)
    _edge_label(cv, 'GPU PURCHASE', 948, 1150, COMPUTE, size=L['label_size'] - 1)
    # LEASE: xAI upper-left -> shell lower-right, dashed inner lane
    _dashed_arrow(cv, xx - 62, xy - nhalf - 4, cx + 128, cy + 112, COMMIT, w=9, op=lop)
    _edge_label(cv, 'LEASE / 5 YEARS', 706, 1282, COMMIT, size=L['label_size'] - 1)
    # PAYMENT FOR GPU: shell crown-left -> NVIDIA underside, closing the money loop
    _poly_arrow(cv, [(cx - 42, cy - L['shell']['ry'] + 6), (484, 748), (478, 628), (nx - 34, ny + nhalf + 2)],
                COMMIT, w=7, op=0.55 * gop)
    _edge_label(cv, 'PAYMENT FOR GPU', 357, 592, COMMIT, size=L['label_size'] - 2)

    if mode in ('freeze', 'risk', 'question'):
        cv.shape(ellipse(cx, cy, L['ring']['rx'], L['ring']['ry']),
                 GOLD if mode != 'risk' else DEBT,
                 lw=5.0, op=0.18 + 0.15 * math.sin(lf * 0.08))
    if mode == 'question':
        font.draw_text(cv, '?', cx, cy - 14, 100, C((0.92, 0.92, 0.88)), style='bold', align='c')
    _title(cv, v.get('title'))
    _caption(cv, v.get('caption'))
    _hook_overlay(cv, sh, lf)
    _bip(cv, sh, lf, mood='shock' if mode in ('freeze', 'risk') else 'deadpan', seed=42)


def _vdataviz(cv, chart, x, y, w, h, accent):
    """minimal scoped extension inside vdocument_card: flat-2D data-viz motifs.
    This is not a new renderer and not a realistic-document path: the same
    locked `document_card` kind reads an optional declarative `chart` payload
    and draws simple geometric bars/markers inside the existing card sheet.
    """
    if not chart:
        return
    kind = chart.get('kind')
    ink = (0.20, 0.19, 0.17)
    mute = (0.55, 0.53, 0.46)
    x0, x1 = x + 104, x + w - 104
    zy = y + h * layout.DOC.get('chart_dy', 0.68)
    if kind == 'rate_marker':
        lo, hi = 3.0, 8.0
        cv.pen([(x0, zy), (x1, zy)], 7, mute)
        frac = (float(chart.get('value', 7.2)) - lo) / (hi - lo)
        mx = x0 + max(0.0, min(1.0, frac)) * (x1 - x0)
        cv.disc(mx, zy, 20, accent, lw=2.0)
        font.draw_text(cv, chart.get('label', 'RATE'), (x0 + x1) / 2, zy - 48,
                       28, C(ink), style='print', align='c')
        font.draw_text(cv, '3%', x0, zy + 46, 20, C(mute), style='print', align='c')
        font.draw_text(cv, '8%', x1, zy + 46, 20, C(mute), style='print', align='c')
    elif kind == 'compare_bars':
        left = float(chart.get('left', 33))
        right = float(chart.get('right', 36))
        scale = (x1 - x0) / max(left, right, 1.0) * 0.92
        rows = [(chart.get('left_label', 'NEW'), left, accent, zy - 40),
                (chart.get('right_label', 'EXISTING'), right, (0.55, 0.28, 0.18), zy + 82)]
        for lab, val, col, yy in rows:
            font.draw_text(cv, lab, x0, yy - 12, 23, C(ink), style='print', align='l')
            cv.shape(rrect(x0, yy + 8, val * scale, 42, 8), col, lw=1.8, op=0.92)
    elif kind == 'price_gap':
        newp = float(chart.get('new_price', 393.3))
        oldp = float(chart.get('old_price', 432.9))
        base = zy + 130
        # Keep the bars below both the subtitle zone and the price-value label:
        # tall bars otherwise rise back into the explanatory text/values.
        scale = 150.0 / max(newp, oldp)
        for cx, val, lab, col in ((x0 + 170, newp, 'NEW', accent),
                                  (x1 - 170, oldp, 'EXISTING', (0.55, 0.28, 0.18))):
            bh = val * scale
            cv.shape(rrect(cx - 80, base - bh, 160, bh, 8), col, lw=2.0, op=0.90)
            font.draw_text(cv, lab, cx, base + 44, 24, C(ink), style='print', align='c')
        font.draw_text(cv, chart.get('label', ''), (x0 + x1) / 2, zy - 64,
                       22, C(ink), style='print', align='c')
    elif kind == 'teaser_timeline':
        vals = [float(chart.get('year1', 4.25)), float(chart.get('year2', 5.25)),
                float(chart.get('year3', 6.25))]
        labels = ['YEAR 1', 'YEAR 2', 'YEAR 3+']
        cv.pen([(x0, zy + 55), (x1, zy + 55)], 5, mute)
        for i, (val, lab) in enumerate(zip(vals, labels)):
            xx = x0 + i * (x1 - x0) / 2
            col = accent if i < 2 else (0.78, 0.16, 0.12)
            cv.disc(xx, zy + 55, 18, col, lw=2.0)
            font.draw_text(cv, f'{val:.2f}%', xx, zy + 8, 27, C(col), style='bold', align='c')
            font.draw_text(cv, lab, xx, zy + 108, 20, C(ink), style='print', align='c')
        if chart.get('apr'):
            font.draw_text(cv, chart['apr'], (x0 + x1) / 2, zy - 48, 24,
                           C((0.78, 0.16, 0.12)), style='print', align='c')


# ---------------------------------------------------------------------------
# document card — re-proportioned tall paper card

def vdocument_card(cv, sh, lf):
    """abstract source/filing document card — attribution survives visually.

    The 16:9 card is a wide sheet; the vertical sheet is tall and narrow with
    the same reading order (seal, title, big, subtitle) and the footnote in
    the shared caption lane below the card."""
    v = sh.get('visual', {})
    _vsimple_bg(cv, v.get('bg', (0.11, 0.105, 0.10)))
    k = ease_out(clamp01((lf - 4) / 34.0))
    D = layout.DOC
    x, y, w, h = D['x'], D['y'], D['w'], D['h']
    cv.shape(rrect(x, y, w, h, 8), PAPER, lw=2.5, op=k)
    cv.disc(x + D['seal_dx'], y + D['seal_dy'], 43, GOLD, lw=2.0, op=k)
    title = v.get('title', 'SOURCE DOCUMENT')
    ts = _fit_text_size(title, 36, w - 250)
    font.draw_text(cv, title, x + 165, y + 107, ts, C((0.15, 0.13, 0.11)), style='print', align='l')
    lines = v.get('doc_lines') or []
    yy = y + 168
    for line in lines[:5]:
        ss, wrapped = _fit_wrapped_text(line, 24, w - 150, max_lines=2, min_size=17)
        for part in wrapped:
            font.draw_text(cv, part, x + w / 2, yy, ss, C((0.24, 0.22, 0.18)), style='print', align='c')
            yy += 30
        yy += 7
    if v.get('big'):
        bsz = _fit_text_size(v['big'], D['big_size'], w - 120)
        font.draw_text(cv, v['big'], x + w / 2, y + h * D['big_dy'], bsz, C(v.get('accent', (0.8, 0.12, 0.1))),
                       style='bold', align='c')
    if v.get('subtitle'):
        sz, slines = _fit_wrapped_text(v['subtitle'], D['sub_size'], w - 120, max_lines=4, min_size=16)
        sy = y + h * D['sub_dy']
        for i, line in enumerate(slines):
            font.draw_text(cv, line, x + w / 2, sy + i * 34, sz,
                           C((0.24, 0.22, 0.18)), style='print', align='c')
    _vdataviz(cv, v.get('chart'), x, y, w, h, v.get('accent', (0.8, 0.12, 0.1)))
    _caption(cv, v.get('footnote'), col=(0.70, 0.68, 0.60))
    _bip(cv, sh, lf, seed=61)


# ---------------------------------------------------------------------------
# conv_db — office conversation re-staged for 9:16

def voffice_bg(cv, sh):
    """vertical office: wall/floor, window right, sign left, desks compressed."""
    cache = sh.setdefault('_cache', {})
    if 'vbg' not in cache:
        from pb.ink import Canvas
        tmp = Canvas(scale=cv.s)
        C0 = layout.CONV
        _vwall_floor(tmp, C0['horizon'])
        w = C0['window']
        scenes.window(tmp, w['x'], w['y'], w['w'], w['h'], eve=False, frames=3)
        scenes.chart_frame(tmp, 130, 150, 130, 92, up=True)
        scenes.chart_frame(tmp, 300, 176, 96, 70, up=False)
        scenes.clock(tmp, 500, 150, 24)
        scenes.sign(tmp, C0['sign']['x'], C0['sign']['y'], sh.get('poster') or 'TIN TỨC')
        scenes.plant(tmp, C0['plant_x'], C0['horizon'] + 4, 1.2)
        scenes.desk(tmp, 300, C0['horizon'] - 130, w=220, monitor=True, mug=True, papers=False)
        scenes.desk(tmp, 600, C0['horizon'] - 130, w=220, monitor=True, mug=False, papers=True)
        cache['vbg'] = tmp.img.copy()
    cv.img[:] = cache['vbg']


def vconv_db(cv, sh, lf):
    """the wide conv re-staged vertically: speakers face off mid-frame, large,
    BÍP foreground center-low, laptop on the desk line.  Same cast, same
    voice-envelope mouths, same ticker — framing recomposed, not cropped."""
    v = sh.get('visual', {})
    voffice_bg(cv, sh)
    talk_boss = SP.talking_to(sh, lf, 'A')
    talk_linh = SP.talking_to(sh, lf, 'B')
    talk_bip = SP.talking_to(sh, lf, 'BÍP')
    lvl = SP.env_mouth_level(sh, lf)
    mood_boss = 'explain' if talk_boss else (sh.get('mood_boss') or 'neutral')
    mood_linh = 'curious' if talk_linh else (sh.get('mood_linh') or 'neutral')
    C0 = layout.CONV
    draw_linh(cv, C0['linh']['x'], C0['linh']['y'], sc=C0['linh']['sc'], lf=lf,
              talking=talk_linh, mood=mood_linh, seed=1, level=lvl if talk_linh else None)
    draw_boss(cv, C0['boss']['x'], C0['boss']['y'], sc=C0['boss']['sc'], lf=lf,
              talking=talk_boss, mood=mood_boss, seed=2, level=lvl if talk_boss else None)
    props.laptop(cv, C0['laptop']['x'], C0['laptop']['y'], sc=C0['laptop']['sc'])
    SP.draw_robot(cv, C0['bip']['x'], C0['bip']['y'], sc=C0['bip']['sc'], lf=lf, seed=5,
                  pose='stand', ticker=sh.get('ticker'), talk=talk_bip,
                  env_level=lvl if talk_bip else None)
    # housing opens on conv_db (unlike the aicirc pilot, whose first shot was
    # circular_loop), so the hook overlay must be composited here as well.
    # It remains hard-gated to frames [0,60) of the first selected shot.
    _hook_overlay(cv, sh, lf)


# ---------------------------------------------------------------------------
# black handwritten card — verbatim text, re-centered vertically

def vcard(cv, sh, lf):
    """black-card render with text-fit auto-shrink; wording never changes."""
    from pb.shots import shots_cards
    vis = sh['params'].get('visual', {})
    lines = vis.get('lines', [''])
    size = vis.get('size') or layout.CARD['size']
    cv.shape(np.array([(0, 0), (1080, 0), (1080, 1920), (0, 1920)], float), (0.015, 0.015, 0.02), lw=0)
    prog = shots_cards.write_prog(sh, lf)
    seed = int(hashlib.sha256(sh['id'].encode('utf-8')).hexdigest()[:8], 16) % 999
    # verbatim arrangement shared with the layout scan (vertical/vtext.py):
    # single line, else sentence-boundary break, else balanced space wrap.
    from vertical.vtext import fit_card
    flat = []
    for ln in lines:
        size2, parts = fit_card(ln, size, layout.CARD['max_w'], layout.CARD['min_size'])
        flat.append((size2, parts))
    nlines = sum(len(w) for _, w in flat)
    line_hs = [s2 * 1.45 for s2, w in flat for _ in w]
    total_h = sum(line_hs) - 0.45 * (line_hs[-1] / 1.45 if line_hs else size)
    y = (1920 - total_h) / 2 + (line_hs[0] / 1.45 if line_hs else size)
    col = (0.94, 0.93, 0.89)
    n = len(flat)
    for i, (size2, wrapped) in enumerate(flat):
        lp = clamp01(prog * n - i) if prog < 1.0 else 1.0
        if lp <= 0:
            continue
        for j, part in enumerate(wrapped):
            font.draw_text(cv, part, layout.CARD['center'], y, size2, col,
                           align='c', prog=lp, seed=seed + i * 7 + j * 13)
            y += size2 * 1.45


VERTICAL_RENDERERS = {
    'circular_loop': vcircular_loop,
    'document_card': vdocument_card,
    'conv_db': vconv_db,
}
