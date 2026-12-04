"""vertical probe — representative frame evidence for the 9:16 pilot.

Remote-only.  For every selected shot renders the mid frame and the end
frame (write-on/progressive completeness proof), plus the hook-critical
frames of ai001: f30 (hook visible), f61 (hook gone, first post-hook frame)
and f2 (first hit).  Writes per-frame PNGs, a contact sheet PNG, and
probe_summary.json with per-frame mean/blank/edge metrics.

env:
  VTL_PROBE_OUT   output dir (default /tmp/pbroot/out/vprobe)
  VTL_SCALE       render scale (default 0.5 for probe speed; final is 1.0)
"""
import json
import os
import time

import numpy as np
from PIL import Image

from vertical import layout
from vertical.selection import selected_shots
from vertical import vspace  # noqa: F401
from vertical.render import render_frame

from pb import timeline as T

OUT = os.environ.get('VTL_PROBE_OUT', '/tmp/pbroot/out/vprobe')
SCALE = float(os.environ.get('VTL_SCALE', '0.5'))
BLANK_MEAN = 6.0
EDGE_DELTA = 18.0
EDGE_INTERIOR_MAX = 24.0


def visual_kind(sh):
    return sh.get('params', {}).get('visual', {}).get('kind', sh['type'])


def edge_metrics(arr):
    # arr is uint8 0-255 (cv.finish output)
    gray = arr.astype(np.float32).mean(axis=2)
    border = max(3, int(gray.shape[1] * 0.01))
    edge_vals = np.concatenate([
        gray[:, :border].ravel(), gray[:, -border:].ravel(),
        gray[:border, :].ravel(), gray[-border:, :].ravel(),
    ])
    interior = gray[border:-border, border:-border]
    edge_mean = float(edge_vals.mean())
    interior_mean = float(interior.mean())
    hit = bool(interior_mean > EDGE_INTERIOR_MAX and interior_mean - edge_mean > EDGE_DELTA)
    return dict(edge=round(edge_mean, 2), interior=round(interior_mean, 2),
                delta=round(interior_mean - edge_mean, 2), hit=hit)


def probe_frames(sh):
    """frame list for one shot: mid + end always; hook evidence on first shot."""
    out = []
    mid = sh['start'] + max(1, min(sh['len'] // 2, 40))
    end = sh['start'] + sh['len'] - 1
    if sh['id'] == layout.SELECTION['shot_ids'][0]:
        out.append(('hook_on', sh['start'] + 30))
        out.append(('hook_off', sh['start'] + 61))
    out.append(('mid', mid))
    out.append(('end', end))
    return out


def run_probe(tl_path):
    T.load(tl_path)
    tl = json.load(open(tl_path, encoding='utf-8'))
    os.makedirs(OUT, exist_ok=True)
    shots = selected_shots(tl)
    rows, fails, blanks, unexpected_blanks, black_edges = [], [], [], [], []
    times = []
    pngs = []
    for sh in shots:
        kind = visual_kind(sh)
        for phase, f in probe_frames(sh):
            t0 = time.time()
            arr = render_frame(f, scale=SCALE)
            dt = time.time() - t0
            times.append(dt)
            mean = float(arr.astype(np.float32).mean())
            em = edge_metrics(arr)
            name = f"{sh['id']}_{kind}_{phase}_f{f}.png"
            Image.fromarray(arr).save(os.path.join(OUT, name))
            pngs.append(name)
            row = dict(shot=sh['id'], kind=kind, phase=phase, frame=f,
                       timestamp_s=round(f / tl['fps'], 3), file=name,
                       mean=round(mean, 2), edge=em, seconds=round(dt, 3))
            rows.append(row)
            if mean < BLANK_MEAN and sh['type'] != 'card':
                unexpected_blanks.append([sh['id'], round(mean, 2)])
            if mean < BLANK_MEAN:
                blanks.append([sh['id'], round(mean, 2)])
            if em['hit']:
                black_edges.append(row)
    # contact sheet: grid of all frames, labeled by file order
    thumb_w = 270
    imgs = []
    for name in pngs:
        im = Image.open(os.path.join(OUT, name))
        r = thumb_w / im.width
        imgs.append((name, im.resize((thumb_w, int(im.height * r)), Image.LANCZOS)))
    cols = 4
    label_h = 18
    rows_n = (len(imgs) + cols - 1) // cols
    th = (imgs[0][1].height + label_h) if imgs else 480
    sheet = Image.new('RGB', (cols * thumb_w, rows_n * th), (12, 12, 14))
    from PIL import ImageDraw
    dr = ImageDraw.Draw(sheet)
    for i, (name, im) in enumerate(imgs):
        x0, y0 = (i % cols) * thumb_w, (i // cols) * th
        dr.text((x0 + 4, y0 + 3), name.replace('.png', ''), fill=(255, 220, 120))
        sheet.paste(im, (x0, y0 + label_h))
    sheet.save(os.path.join(OUT, 'contact_sheet.png'))
    summary = dict(
        format='vertical-probe-summary-v1', pilot=layout.SELECTION['pilot_id'],
        scale=SCALE, shots=len(shots), frames=len(rows),
        failures=fails, blanks=blanks, unexpected_blanks=unexpected_blanks,
        black_edges=black_edges,
        render_seconds=dict(total=round(sum(times), 2),
                            mean_frame=round(sum(times) / max(1, len(times)), 3),
                            max_frame=round(max(times), 3) if times else 0),
        rows=rows,
    )
    with open(os.path.join(OUT, 'probe_summary.json'), 'w', encoding='utf-8') as fp:
        json.dump(summary, fp, indent=1, ensure_ascii=False)
    print(f'[vprobe] {len(rows)} frames in {sum(times):.1f}s -> {OUT}', flush=True)
    return summary


if __name__ == '__main__':
    import sys
    run_probe(sys.argv[1] if len(sys.argv) > 1 else os.environ.get('PBH_TL'))
