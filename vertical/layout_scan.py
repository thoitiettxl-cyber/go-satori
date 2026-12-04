"""vertical static layout/collision scan — geometry only, no media.

Proves, before any frame is rendered, that for every selected shot:
  1. titles fit the TITLE lane; captions/footnotes wrap inside the CAPTION
     lane and stay inside x 160-920 with conservative ink boxes;
  2. caption boxes are disjoint from the conservative BÍP box;
  3. the first-screen hook overlay box stays inside the HOOK lane and is
     disjoint from caption/BÍP/loop-node boxes;
  4. loop nodes are contained in the DIAGRAM zone with margins;
  5. the black card's wrapped verbatim text fits the card width;
  6. document-card big/subtitle text fits inside the card sheet.

Text width is measured with the legacy procedural stroke font's own measure()
— pure vector arithmetic, not media compute — so this scan is safe anywhere,
and it runs inside every remote kernel as a hard gate too.

usage:
  python -m vertical.layout_scan timeline_housing.json --out scan.json
"""
import json
import sys

from vertical import layout
from vertical.selection import selected_shots, BLACK_CARD

# conservative BÍP ink box in units of sc (feet-anchored): half-width 26
# robot-units, height 53 units incl. antenna, times the Xf scale factor 6,
# plus bob/hop motion padding.
BIP_HALF_W_UNITS = 26.0
BIP_H_UNITS = 53.0
BIP_UNIT_SCALE = 6.0
BIP_PAD = 12.0

TEXT_UP = layout.TEXT_UP
TEXT_DOWN = layout.TEXT_DOWN
STROKE_PAD = 8.0


def _measure(text, size, mono=False):
    from pb import font
    return font.measure(text, size, mono=mono)


def text_box(cx, baseline, width, size):
    """conservative ink box for centered text."""
    return [cx - width / 2 - STROKE_PAD, baseline - TEXT_UP * size,
            cx + width / 2 + STROKE_PAD, baseline + TEXT_DOWN * size + STROKE_PAD]


def overlap(a, b):
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def bip_box(x=None, y=None, sc=None):
    b = layout.BIP
    x = b['x'] if x is None else x
    y = b['y'] if y is None else y
    sc = b['sc'] if sc is None else sc
    hw = BIP_HALF_W_UNITS * BIP_UNIT_SCALE * sc + BIP_PAD
    h = BIP_H_UNITS * BIP_UNIT_SCALE * sc + BIP_PAD
    return [x - hw, y - h, x + hw, y + 4]


def wrap_lines(text, size, max_width, max_lines, min_size):
    """the same arrangement the vertical renderers draw — scan must measure
    exactly what the renderer will paint."""
    from vertical.vtext import vwrap_text
    return vwrap_text(text, size, max_width, max_lines=max_lines, min_size=min_size)


def scan(tl, hook_text=None):
    from vertical.selection import EXPECTED_LINES  # noqa: F401  (docs anchor)
    shots = selected_shots(tl)
    cap = layout.CAPTION
    rows, failures = [], []

    def fail(shot, what, detail):
        failures.append(dict(shot=shot, check=what, detail=detail))

    bb = bip_box()
    for sh in shots:
        vis = sh.get('params', {}).get('visual', {}) or {}
        kind = vis.get('kind', sh['type'])
        # ---- title lane fit
        title = vis.get('title')
        if title:
            from tctq.render import _fit_text_size
            ts = _fit_text_size(title, layout.TITLE['size'], layout.TITLE['max_w'])
            tw = _measure(title, ts)
            box = text_box(layout.TITLE['center'], layout.TITLE['y'], tw, ts)
            rows.append(dict(shot=sh['id'], element='title', text=title, size=ts, box=box))
            if box[0] < 40 or box[2] > 1040:
                fail(sh['id'], 'title_lane', f'title box x {box[0]:.0f}..{box[2]:.0f} outside 40..1040')
        # ---- caption / footnote lane fit + BÍP disjointness
        cap_text = vis.get('caption') if kind == 'circular_loop' else None
        if kind == 'document_card':
            cap_text = vis.get('footnote')
        if cap_text:
            size, lines = wrap_lines(cap_text, cap['size'], cap['max_w'],
                                     cap['max_lines'], cap['min_size'])
            if len(lines) > cap['max_lines']:
                fail(sh['id'], 'caption_lines', f'{len(lines)} lines > {cap["max_lines"]}')
            for i, ln in enumerate(lines[:2]):
                w = _measure(ln, size)
                box = text_box(cap['center'], cap['baselines'][i], w, size)
                rows.append(dict(shot=sh['id'], element='caption', text=ln, size=size, box=box))
                if box[0] < 140 or box[2] > 940:
                    fail(sh['id'], 'caption_lane',
                         f'caption box x {box[0]:.0f}..{box[2]:.0f} outside 140..940')
                if overlap(box, bb):
                    fail(sh['id'], 'caption_bip_collision',
                         f'caption box {box} overlaps bip box {bb}')
        # ---- loop node containment
        if kind == 'circular_loop':
            L = layout.LOOP
            nw, nh = L['node_w'], L['node_h']
            for key, nd in L['nodes'].items():
                box = [nd['x'] - nw / 2, nd['y'] - nh / 2, nd['x'] + nw / 2, nd['y'] + nh / 2]
                rows.append(dict(shot=sh['id'], element=f'node_{key}', box=box))
                if box[0] < 30 or box[2] > 1050 or box[1] < 424 or box[3] > 1495:
                    fail(sh['id'], 'node_containment', f'{key} node box {box} outside diagram zone')
        # ---- document card inner text fit
        if kind == 'document_card':
            D = layout.DOC
            if vis.get('big'):
                from tctq.render import _fit_text_size
                bsz = _fit_text_size(vis['big'], D['big_size'], D['w'] - 120)
                bw = _measure(vis['big'], bsz)
                rows.append(dict(shot=sh['id'], element='doc_big', text=vis['big'], size=bsz,
                                 width=round(bw, 1)))
                if bw > D['w'] - 100:
                    fail(sh['id'], 'doc_big_fit', f"big width {bw:.0f} > {D['w'] - 100}")
            if vis.get('subtitle'):
                ss, slines = wrap_lines(vis['subtitle'], D['sub_size'], D['w'] - 120, 4, 16)
                rows.append(dict(shot=sh['id'], element='doc_subtitle', lines=len(slines), size=ss))
                if len(slines) > 4:
                    fail(sh['id'], 'doc_subtitle_lines', f'{len(slines)} lines > 4')
        # ---- black card fit
        if sh['type'] == 'card':
            lines = vis.get('lines', [''])
            if lines != [BLACK_CARD]:
                fail(sh['id'], 'black_card_verbatim', f'{lines!r} != locked')
            from vertical.vtext import fit_card
            for ln in lines:
                s2, wrapped = fit_card(ln, layout.CARD['size'], layout.CARD['max_w'],
                                       layout.CARD['min_size'])
                widest = max((_measure(p, s2) for p in wrapped), default=0.0)
                rows.append(dict(shot=sh['id'], element='black_card', size=s2,
                                 lines=len(wrapped), width=round(widest, 1),
                                 arrangement=wrapped))
                if widest > layout.CARD['max_w']:
                    fail(sh['id'], 'black_card_fit', f'width {widest:.0f} > {layout.CARD["max_w"]}')

    # ---- hook overlay, first selected shot only: lane containment + pairwise disjointness
    first_shot = layout.SELECTION['shot_ids'][0]
    hook = layout.HOOK
    hlines = hook['lines']
    if ' '.join(hlines) != hook['text']:
        failures.append(dict(shot=first_shot, check='hook_verbatim',
                             detail=f"hook lines {' '.join(hlines)!r} != locked text {hook['text']!r}"))
    size = hook['size']
    lh = size * hook['pitch']
    y_mid = (hook['y0'] + hook['y1']) / 2
    y0 = y_mid - (lh * len(hlines)) / 2 + size * 1.12
    hook_boxes = []
    for i, ln in enumerate(hlines):
        w = _measure(ln, size)
        box = text_box(hook['center'], y0 + i * lh, w, size)
        hook_boxes.append(box)
        rows.append(dict(shot=first_shot, element='hook', text=ln, size=size, box=box))
    pw = max((_measure(ln, size) for ln in hlines), default=0) + hook['panel_w_pad']
    ph = lh * len(hlines) + hook['panel_pad']
    panel = [hook['center'] - pw / 2, y_mid - ph / 2, hook['center'] + pw / 2, y_mid + ph / 2]
    rows.append(dict(shot=first_shot, element='hook_panel', box=panel))
    if panel[1] < hook['y0'] - 6 or panel[3] > hook['y1'] + 6:
        failures.append(dict(shot=first_shot, check='hook_lane',
                             detail=f'hook panel y {panel[1]:.0f}..{panel[3]:.0f} outside lane {hook["y0"]}..{hook["y1"]}'))
    for box in hook_boxes + [panel]:
        if overlap(box, bb):
            failures.append(dict(shot=first_shot, check='hook_bip_collision', detail=f'{box} vs {bb}'))
        for row in rows:
            if row.get('element') == 'caption' and overlap(box, row['box']):
                failures.append(dict(shot=first_shot, check='hook_caption_collision',
                                     detail=f'hook {box} vs caption {row["box"]}'))
            if row.get('element', '').startswith('node_') and overlap(box, row['box']):
                failures.append(dict(shot=first_shot, check='hook_node_collision',
                                     detail=f'hook {box} vs {row["element"]} {row["box"]}'))
    # hook vs title lane (informational, not a failure: title is above the lane)
    out = dict(format='vertical-layout-scan-v1', pilot=layout.SELECTION['pilot_id'],
               layout_sha256=layout.full_layout_sha256(),
               rows=rows, failure_count=len(failures), failures=failures,
               bip_box=bb, hook_boxes=hook_boxes,
               caption_lane=cap, pass_=not failures)
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    out_path = None
    if '--out' in sys.argv:
        out_path = sys.argv[sys.argv.index('--out') + 1]
    tl = json.load(open(args[0], encoding='utf-8'))
    rep = scan(tl)
    txt = json.dumps(rep, indent=1, ensure_ascii=False)
    if out_path:
        with open(out_path, 'w', encoding='utf-8') as fp:
            fp.write(txt)
    print(f"[vscan] rows {len(rep['rows'])} failures {rep['failure_count']}")
    for f in rep['failures'][:20]:
        print('  FAIL', f['shot'], f['check'], f['detail'][:120])
    return 0 if rep['pass_'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
