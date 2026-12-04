"""vertical frame renderer dispatch + shard render driver (remote-only use).

Mirrors pb/shots/render_aicirc.py structurally, but:
  - the design space is 1080x1920 (vertical/vspace.py patch);
  - camera moves come from vertical/layout.py CAMS (the owned vertical
    contract), not from the 16:9 source params;
  - only the locked selection kinds exist: circular_loop, document_card,
    conv_db, card.  Any other kind is a hard error — there is no silent
    fallback to the horizontal renderers, because a horizontal composition
    in a vertical canvas is exactly the crop-path failure this pilot exists
    to avoid.

usage (remote):
  python -c "import sys; sys.path.insert(0,'/tmp/pbroot'); \
    from vertical.render import render_range; \
    render_range(0, 1176, 1.0, '/kaggle/working/chunk.mp4', tl_path='...')"
"""
import os
import subprocess

import numpy as np

from vertical import layout
from vertical import vspace  # noqa: F401  (patch first — see vertical/vspace.py)
from vertical.renderers import VERTICAL_RENDERERS, vcard

from pb import timeline as T
from pb.ink import Canvas, clamp01


def render_frame(global_frame, scale=1.0):
    sh0 = T.shot_at(global_frame)
    lf = int(global_frame - sh0['start'])
    params = sh0.get('params', {})
    sh = dict(sh0)
    # share the per-shot cache dict with the timeline object: the shallow copy
    # is rebuilt every frame, and without this a static office/paper background
    # would be repainted on every single frame.
    sh['_cache'] = sh0.setdefault('_cache', {})
    sh['params'] = params or {'visual': sh0.get('visual', {})}
    sh['visual'] = params.get('visual', sh0.get('visual', {}))
    sh['ticker'] = params.get('ticker', sh0.get('ticker'))
    kind = sh['visual'].get('kind', 'conv_db')

    cv = Canvas(scale=scale, frame=global_frame)
    if sh['type'] == 'card':
        vcard(cv, sh, lf)
    else:
        fn = VERTICAL_RENDERERS.get(kind)
        if fn is None:
            raise RuntimeError(
                f'vertical renderer missing for kind {kind!r} shot {sh["id"]}: '
                'no silent horizontal fallback in the vertical pipeline')
        fn(cv, sh, lf)
    cam = layout.CAMS.get(sh['id'])
    if cam:
        z0, z1, cx, cy = cam
        k = clamp01(lf / max(1, sh['len'] - 1))
        z = z0 + (z1 - z0) * k
        if abs(z - 1.0) > 0.003:
            cv.cam2d(cx, cy, z)
    return cv.finish()


def ffmpeg_cmd(out_path, w, h, fps, crf, preset):
    return ['ffmpeg', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
            '-s', f'{w}x{h}', '-r', str(fps), '-i', '-',
            '-an', '-c:v', 'libx264', '-crf', str(crf), '-preset', preset,
            '-pix_fmt', 'yuv420p', out_path]


def render_range(start, end, scale, out_path, tl_path=None, crf=16, preset='medium',
                 progress_every=90):
    """render frames [start, end) of the loaded timeline into out_path (video-only mp4)."""
    tl_path = tl_path or os.environ.get('PBH_TL') or '/tmp/pbroot/housing/build/timeline_housing.json'
    T.load(tl_path)
    w, h = int(round(1080 * scale)), int(round(1920 * scale))
    w += w % 2
    h += h % 2
    proc = subprocess.Popen(ffmpeg_cmd(out_path, w, h, T.FPS, crf, preset), stdin=subprocess.PIPE)
    t0 = None
    import time as _t
    for f in range(start, end):
        arr = render_frame(f, scale=scale)
        if arr.shape[1] != w or arr.shape[0] != h:
            raise RuntimeError(f'frame shape {arr.shape} != {h}x{w}')
        proc.stdin.write(np.ascontiguousarray(arr).tobytes())
        if t0 is None:
            t0 = _t.time()
        elif (f - start) % progress_every == 0:
            dt = _t.time() - t0
            n = f - start
            print(f'[vrender] {f} ({n}/{end - start}) {dt / max(1, n) * 1000:.0f} ms/frame',
                  flush=True)
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f'ffmpeg encode rc {rc}')
    return out_path
