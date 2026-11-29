"""python tools/d2_compare.py out/g7.mkv out/g7_d2.mkv --diag-a qa/g7diag_orig --diag-b qa/g7diag_d2 --out qa/g7_d2compare
Compare an original shot render with its --style d2 render: side-by-side mp4, contact strip, temporal flicker and part-pop metrics.
Pass bars (fixed before the g7 render): flicker mean <= 1.25x original; part centroid jumps inside continuous hero3 segments stay under
max(30 px, 1.35x the matching hero3 joint jump) with a 120 px hard cap, and head/torso parts under 45 px."""
import sys, os, json, argparse, subprocess, math
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, cv2
FF = os.path.join(ROOT, '.mm/env/bin/ffmpeg'); FF = FF if os.path.exists(FF) or os.path.exists(FF + '.exe') else 'ffmpeg'


def frames(path):
    cap = cv2.VideoCapture(path)
    while True:
        ok, im = cap.read()
        if not ok: break
        yield im[..., ::-1].astype(np.float32)
    cap.release()


def masks(dr):
    out = {}
    if dr and os.path.isdir(dr):
        for fn in os.listdir(dr):
            if fn.endswith('.npz'):
                q = np.load(os.path.join(dr, fn)); out[int(fn[1:5])] = q['a'].astype(np.float32)
    return out


def facts(dr):
    out = {}
    if dr and os.path.isdir(dr):
        for fn in os.listdir(dr):
            if fn.endswith('.json'): out[int(fn[1:5])] = json.load(open(os.path.join(dr, fn)))
    return out


def upscale(m, shape):
    return cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR) > .12


def flicker(ap, bp, ma, mb):
    """mean abs consecutive-frame difference inside the union of the character masks, per video; frames without a hero3 figure are skipped"""
    out = {}
    for name, path, ms in (('original', ap, ma), ('d2', bp, mb)):
        it = frames(path); prev = next(it); f = 0; vals = []
        while True:
            cur = next(it, None)
            if cur is None: break
            f += 1
            if f in ms and f - 1 in ms:
                u = upscale(ms[f], cur.shape) | upscale(ms[f - 1], cur.shape); u = cv2.dilate(u.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                if u.sum() > 100: vals.append((f, float(np.abs(cur - prev).mean(2)[u].mean())))
            prev = cur
        out[name] = dict(mean=round(float(np.mean([v for _, v in vals])), 3), p95=round(float(np.percentile([v for _, v in vals], 95)), 3), n=len(vals), worst=sorted(vals, key=lambda q: -q[1])[:5])
    out['ratio'] = round(out['d2']['mean'] / max(1e-9, out['original']['mean']), 3); out['pass'] = out['ratio'] <= 1.25
    return out


JOINT = dict(head=('head',), hair=('head',), neck=('chest',), torso=('chest',), nip=('chest',), uarm=('elbows',), farm=('wrists',), band=('wrists',), fist=('wrists',),
             pantthigh=('knees',), pantshin=('knees',), boot=('feet',), sole=('feet',), trim=('feet',), pants=('pelvis',), belt=('pelvis',), tails=('pelvis',), knot=('pelvis'))


def jpos(d, kind, side, fallback):
    j = d.get('joints', {}); q = j.get(kind)
    if isinstance(q, dict): return q.get(side) or q.get({'L': 'R', 'R': 'L'}.get(side, side))
    return q or fallback


def pops(fa, fb, cuts=()):
    """max frame-to-frame centroid jump per drawn part.  A jump is measured only when both frames have the figure (cuts therefore vanish)."""
    rows = []
    for p in sorted({p for d in fb.values() for p in d.get('parts', {})}):
        vals = []
        for f in sorted(fb):
            if f + 1 in cuts: continue                                            # deliberate camera/insert cuts are not motion pops
            if f + 1 not in fb or p not in fb[f].get('parts', {}) or p not in fb[f + 1].get('parts', {}): continue
            a, b = fb[f]['parts'][p], fb[f + 1]['parts'][p]; vals.append((f + 1, float(math.hypot(b[0] - a[0], b[1] - a[1]))))
        if not vals: continue
        pre = next((k for k in JOINT if p.startswith(k)), 'torso'); kind = JOINT[pre][0]
        side = 'R' if p.endswith('R') else 'L' if p.endswith('L') else 'L'; jv = []
        for f, v in vals:
            if f in fa and f - 1 in fa:
                a, b = jpos(fa[f - 1], kind, side, None), jpos(fa[f], kind, side, None)
                if a and b: jv.append(float(math.hypot(b[0] - a[0], b[1] - a[1])))
        mx, at = max((v, f) for f, v in vals); jm = max(jv) if jv else 0.; torso = pre in ('head', 'hair', 'neck', 'torso', 'nip')
        bar = min(120., max(30., 1.35 * jm)); ok = mx <= bar and (not torso or mx <= 45.)
        rows.append(dict(part=p, max=round(mx, 1), frame=at, joint_max=round(jm, 1), ratio=round(mx / max(jm, 1e-6), 2), bar=round(bar, 1), torso=torso, ok=bool(ok)))
    bad = [r for r in rows if not r['ok']]
    return dict(parts=rows, worst=sorted(rows, key=lambda r: -r['max'])[:10], pass_=not bad, fail=len(bad))


def sidebyside(ap, bp, out):
    os.makedirs(out, exist_ok=True); mp4 = os.path.join(out, 'side_by_side.mp4')
    q = [FF, '-y', '-v', 'error', '-i', ap, '-i', bp, '-filter_complex', '[0:v]drawtext=text=3D:x=24:y=24:fontsize=48:fontcolor=yellow:box=1:boxcolor=black@0.45[a];[1:v]drawtext=text=2D:x=24:y=24:fontsize=48:fontcolor=yellow:box=1:boxcolor=black@0.45[b];[a][b]hstack=inputs=2', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '16', '-pix_fmt', 'yuv420p', mp4]
    subprocess.check_call(q); return mp4


def strip(bp, out, step=6, cols=4):
    ims = []
    for f, im in enumerate(frames(bp)):
        if f % step: continue
        s = cv2.resize(im.astype(np.uint8), (480, 270), interpolation=cv2.INTER_AREA); cv2.putText(s, str(f), (8, 258), 0, .8, (255, 255, 0), 2); ims.append(s)
    rows = [np.hstack((ims[i:i + cols] + [np.zeros_like(ims[0])] * cols)[:cols]) for i in range(0, len(ims), cols)]
    os.makedirs(out, exist_ok=True); p = os.path.join(out, 'contact_strip.jpg'); cv2.imwrite(p, np.vstack(rows)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90]); return p


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('original'); ap.add_argument('d2'); ap.add_argument('--diag-a', default=''); ap.add_argument('--diag-b', default=''); ap.add_argument('--out', required=True); ap.add_argument('--step', type=int, default=6); ap.add_argument('--cuts', default='')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    ma, mb, fa, fb = masks(a.diag_a), masks(a.diag_b), facts(a.diag_a), facts(a.diag_b)
    cuts = {int(x) for x in a.cuts.split(',') if x.strip()}
    res = dict(flicker=flicker(a.original, a.d2, ma, mb), pops=pops(fa, fb, cuts))
    res['pass'] = bool(res['flicker']['pass'] and res['pops']['pass_'])
    sb, st = sidebyside(a.original, a.d2, a.out), strip(a.d2, a.out, a.step)
    res['outputs'] = dict(side_by_side=os.path.abspath(sb), strip=os.path.abspath(st)); json.dump(res, open(os.path.join(a.out, 'metrics.json'), 'w'), indent=1)
    print(json.dumps(dict(pass_=res['pass'], flicker=res['flicker'], worst=res['pops']['worst'][:5], outputs=res['outputs']), indent=1))


if __name__ == '__main__': main()
