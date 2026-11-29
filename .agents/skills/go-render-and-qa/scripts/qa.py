"""QA gates for any film made with this repo.  Pass rules live in .agents/skills/go-render-and-qa/SKILL.md (set before measuring); this script only measures.

  uv run python .agents/skills/go-render-and-qa/scripts/qa.py probe <shot> [frames ...] [--out qa/probe_<shot>]
      runs Shot.frame() on sample frames (default: 0, every beat, every EVENTS frame) and checks every hero3 Fig the shot owns:
      silent head fallback (Fig.head_error, db/h3_head.py:125-127), figure height in px (lane head needs >= ~200 px, db/hero3.py:49 lane_min),
      clipping at the frame edge, overlap of two fighters, finite pixels; writes a contact sheet + probe.json
  uv run python .agents/skills/go-render-and-qa/scripts/qa.py film [--mp4 dist/film.mp4] [--ref .agents/skills/go-render-and-qa/reference/original_fight.json] [--out qa/film]
      reads out/<id>.mkv of every shot in film.py: style metrics per shot vs the original's band, frozen runs, one-frame flashes,
      near-black/white frames, frame counts; with --mp4 also loudness, true peak, duration and picture/sound sync (onsets on EVENTS frames)
      writes contact_sheet.jpg (5 frames per shot), film.json, prints PASS/FAIL per gate; exit code 1 on any FAIL
  uv run python .agents/skills/go-render-and-qa/scripts/qa.py ref <shot> [<shot> ...] --save .agents/skills/go-render-and-qa/reference/<name>.json
      measures already rendered out/<shot>.mkv of the ORIGINAL to make a reference band (how the band in the repo was made)"""
import sys, os, json, math, argparse, importlib, subprocess, re
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..')); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, cv2
BIN = lambda n: next((p for p in ('.mm/env/bin/' + n, '.mm/env/bin/' + n + '.exe') if os.path.exists(p)), n)      # same rule as tools/film.py: the conda env if present, else PATH
FF, FP = BIN('ffmpeg'), BIN('ffprobe')
SW, SH = 320, 180                                                             # analysis size (metrics are scale-normalised)
SOUNDING = re.compile(r'hit|block|kick|punch|impact|crater|plant|stomp|land|blow|clash|smash|slam')          # air sounds (whiff, whoosh) have soft onsets: not gated


def frames_of(path, w=SW, h=SH):
    raw = subprocess.run([FF, '-v', 'error', '-i', path, '-vf', f'scale={w}:{h}:flags=area', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def metrics(fr):
    """style numbers of one shot (uint8 RGB frames): what the eye reads as 'the look' of the original"""
    g = fr.mean(-1).astype(np.float32); hsv = np.stack([cv2.cvtColor(x, cv2.COLOR_RGB2HSV) for x in fr]).astype(np.float32)
    ed = np.mean([cv2.Canny(x.astype(np.uint8), 60, 140).mean() / 255. for x in g])                  # ink-line density
    d = np.abs(np.diff(g, axis=0)).mean((1, 2)) if len(g) > 1 else np.zeros(1)
    return dict(luma=float(g.mean()), contrast=float(g.std((1, 2)).mean()), sat=float(hsv[..., 1].mean() / 255.), edges=float(ed),
                motion=float(np.median(d)), held=float((d < .35).mean()), dark=float((g < 24).mean()), bright=float((g > 235).mean()))


def defects(fr, cuts=(), allow=(), dark=None, light=None):
    """allow: declared frames for freezes and flashes; dark / light: frames where a near-black / near-white picture is declared (default: allow)"""
    dark = allow if dark is None else dark; light = allow if light is None else light
    g = fr.mean(-1).astype(np.float32); d = np.r_[0, np.abs(np.diff(g, axis=0)).mean((1, 2))]; out = []
    for f in range(2, len(g) - 2):                                            # same rules as tools/pops.py
        if f in cuts or f + 1 in cuts or any(abs(f - a) <= 1 for a in allow): continue
        back = np.abs(g[f + 1] - g[f - 1]).mean()
        if d[f] > 14 and d[f + 1] > 14 and back < .35 * min(d[f], d[f + 1]): out.append(('one-frame flash', f))
    cover = {a + k for a in allow for k in (-1, 0, 1)}                         # declared frames (a hold declares its range with to=)
    def frozen(f0, f1):                                                       # one still picture on frames f0..f1-1 (f0 = its first frame): flag when 14+ are undeclared
        bad = sum(1 for q in range(max(0, f0), f1) if q not in cover)
        if bad >= 14: out.append(('frozen run %d (%d undeclared)' % (f1 - f0, bad), f1))
    run = 0
    for f in range(1, len(g)):
        if d[f] < .35: run += 1
        else:
            if run: frozen(f - run - 1, f)
            run = 0
    if run: frozen(len(g) - run - 1, len(g))                                      # a freeze that reaches the cut follows the same rule
    m = g.mean((1, 2))
    for f in np.where((m < 4) | (m > 246))[0]:
        if not any(abs(int(f) - a) <= 1 for a in (dark if m[f] < 4 else light)): out.append(('near black' if m[f] < 4 else 'near white', int(f)))
    return out


def sheet(rows, path, label=True):
    if not rows: return False                                                 # nothing rendered yet: the 'complete' gate reports it
    ims = []
    for name, fr in rows:
        idx = [int(len(fr) * q / 100) for q in (8, 28, 50, 72, 94)]; r = [fr[min(i, len(fr) - 1)].copy() for i in idx]
        if label: cv2.putText(r[0], name, (6, 18), 0, .5, (255, 255, 0), 1, cv2.LINE_AA)
        ims.append(np.hstack(r))
    cv2.imwrite(path, cv2.cvtColor(np.vstack(ims), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])


# ------------------------------------------------------------------ audio
def audio_of(mp4):
    raw = subprocess.run([FF, '-v', 'error', '-i', mp4, '-vn', '-ac', '1', '-ar', '24000', '-f', 'f32le', '-'], capture_output=True).stdout
    return np.frombuffer(raw, np.float32)


def loudness(mp4):
    r = subprocess.run([FF, '-hide_banner', '-nostats', '-i', mp4, '-vn', '-af', 'ebur128=peak=true', '-f', 'null', '-'], capture_output=True, text=True).stderr
    I = re.findall(r'I:\s+(-?[\d.]+) LUFS', r); P = re.findall(r'Peak:\s+(-?[\d.inf]+) dBFS', r)
    return (float(I[-1]) if I else None), (float(P[-1]) if P and P[-1] not in ('-inf',) else None)


def onsets(y, sr=24000, fps=24):
    """spectral-flux onset strength per film frame (hop = 1/96 s, max over the 4 hops of a frame)"""
    hop = sr // 96; n = 1024; w = np.hanning(n).astype(np.float32); k = (len(y) - n) // hop
    if k < 4: return np.zeros(1)
    S = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(y, n)[::hop][:k] * w, axis=1)); S = np.log1p(S * 10)
    flux = np.r_[0, np.maximum(0, np.diff(S, axis=0)).sum(1)]; m = len(flux) // 4; ff = flux[:m * 4].reshape(m, 4).max(1)
    return ff / (np.median(ff) + 1e-6)


def sync(y, events, tol=2):
    o = onsets(y); hits = []; base = float(np.percentile(o, 75)) if len(o) else 0.
    for e in events:
        f = int(round(e['f'])); lo, hi = max(0, f - tol), min(len(o), f + tol + 1)
        if lo >= hi: hits.append((e, False, 0.)); continue
        pk = float(o[lo:hi].max()); hits.append((e, pk > max(3., 2.2 * base), pk))
    return hits


# ------------------------------------------------------------------ probe
def figs_of(S):
    from db.hero3 import Fig
    out = {}
    for k, v in vars(S).items():
        if isinstance(v, Fig): out[k] = v
        elif isinstance(v, (list, tuple, dict)):
            for i, q in (v.items() if isinstance(v, dict) else enumerate(v)):
                if isinstance(q, Fig): out[f'{k}[{i}]'] = q
    return out


def probe(a):
    from db import comp
    S = importlib.import_module('shots.' + a.shot).Shot(); S.setup(); n = S.n
    fr = a.frames or sorted(set([0] + list(range(10, n, 10)) + [int(e[0]) for e in getattr(S, 'EVENTS', []) if 0 <= e[0] < n] + [n - 1]))
    out = a.out or f'qa/probe_{a.shot}'; os.makedirs(out, exist_ok=True); rep = dict(shot=a.shot, n=n, frames={}, fail=[])
    if hasattr(S, 'EVENTS'):
        for e in S.EVENTS:
            if not (0 <= e[0] < n): rep['fail'].append(f'EVENTS frame {e[0]} outside 0..{n - 1}')
    thumbs = []
    for f in fr:
        im = S.frame(f); r = dict()
        if im.shape != (1080, 1920, 3) or not np.isfinite(im).all(): rep['fail'].append(f'f{f}: bad picture {im.shape} finite={np.isfinite(im).all()}')
        figs = figs_of(S); masks = {}
        for name, F in figs.items():
            q = dict(head_error=getattr(F, 'head_error', None))
            L = F.last() if getattr(F, '_roi', None) is not None and getattr(F, '_cam', None) is not None else None   # the figure as last drawn (db/hero3.py:132)
            if L is not None and L.shape[:2] == (1080, 1920):
                m = L[..., 3] > .5; ys, xs = np.where(m)
                if len(xs):
                    masks[name] = m; x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
                    q.update(bbox=[int(x0), int(y0), int(x1), int(y1)], height_px=int(y1 - y0), cover=round(float(m.mean()), 4),
                             touches_edge=bool(x0 <= 1 or y0 <= 1 or x1 >= 1918 or y1 >= 1078))
            px = F.info.get('px') if isinstance(F.info, dict) else None
            hh = F.info.get('head') if isinstance(F.info, dict) else None
            if isinstance(hh, dict) and 's' in hh: q['head_s'] = round(float(hh['s']), 1)                    # px per head unit (half a head): the face reads from ~40
            if px is not None: q['fig_px'] = round(float(px), 1)
            if q['head_error']: rep['fail'].append(f'f{f} {name}: head fell back to the built-in head: {q["head_error"][:160]}')
            D = getattr(F, '_last', None); hd = F.info.get('head') if isinstance(F.info, dict) else None
            if D is not None and hd is not None and getattr(D, 'head_fn', None) in (None, 'lane') and hd.get('s', 0) >= F.lane_min:
                from db.h3_head import lane
                if lane(F.char) is None and F.char != 'kid':
                    q['head'] = 'built-in'; rep['fail'].append(f'f{f} {name}: char {F.char!r} has no head lane, drawn with the bald built-in head at {hd["s"]:.0f} px/unit: pass head_fn= (go-character-design)')
            r[name] = q
        ks = list(masks)
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                inter = (masks[ks[i]] & masks[ks[j]]).sum(); r[f'overlap {ks[i]}/{ks[j]}'] = round(float(inter / max(1, min(masks[ks[i]].sum(), masks[ks[j]].sum()))), 3)
        rep['frames'][f] = r
        im8 = comp.to8(comp.finish(im, f, **getattr(S, 'finish', {})), f); t = cv2.resize(im8, (480, 270), interpolation=cv2.INTER_AREA); cv2.putText(t, f'{a.shot}:{f}', (6, 262), 0, .5, (255, 255, 0), 1, cv2.LINE_AA); thumbs.append(t)
        print(f, json.dumps(r, default=str)[:300], flush=True)
    while len(thumbs) % 4: thumbs.append(np.zeros_like(thumbs[0]))
    comp.save(f'{out}/probe_sheet.jpg', np.vstack([np.hstack(thumbs[i:i + 4]) for i in range(0, len(thumbs), 4)]), 88)
    json.dump(rep, open(f'{out}/probe.json', 'w'), indent=1, default=str)
    print('PROBE', 'FAIL' if rep['fail'] else 'PASS', *rep['fail'][:12], sep='\n  '); print(f'{out}/probe_sheet.jpg'); return 1 if rep['fail'] else 0


# ------------------------------------------------------------------ film
def film_qa(a):
    import film as FM
    ref = json.load(open(a.ref)) if a.ref and os.path.exists(a.ref) else None; out = a.out; os.makedirs(out, exist_ok=True)
    rep = dict(shots={}, gates={}, defects=[]); rows = []; ev = json.load(open('out/events.json'))['events'] if os.path.exists('out/events.json') else []
    for s, a0, n in FM.SHOTS:
        p = f'out/{s}.mkv'
        if not os.path.exists(p): rep['defects'].append((s, 'missing render')); continue
        fr = frames_of(p); m = metrics(fr); m['frames'] = len(fr); m['want'] = n; rep['shots'][s] = m; rows.append((s, fr))
        allow = [int(e['lf']) for e in ev if e['shot'] == s and re.search(r'impact|hit|flash|white|black|hold|silence|still|freeze|cut', e['kind'] + ' ' + str(e['opts'].get('note', '')))]
        allow += sum([list(range(int(e['lf']), int(e['opts'].get('to', e['lf'])) + 1)) for e in ev if e['shot'] == s and 'to' in e['opts'] and re.search(r'hold|silence|still|freeze|white|black|stop|flash|impact', e['kind'])], [])   # only picture holds, not sound beds (rain to=...)
        rng_ = lambda kx, nx: sum([list(range(int(e['lf']), int(e['opts'].get('to', e['lf'])) + 1)) for e in ev if e['shot'] == s and (re.search(kx, e['kind']) or re.search(nx, str(e['opts'].get('note', '')), re.I))], [])
        dark = rng_(r'impact|black|fade|cut', r'^black\b(?=\s*(?:$|[;,.:])|\s+-)|\bblack (?:screen|frame)\b|\bto black\b|\bblack-?out\b')   # kind, or a note that says the SCREEN is black (a1: 'silence', note 'black; ...')
        light = rng_(r'impact|white|flash', r'^white\b(?=\s*(?:$|[;,.:])|\s+-)|\bwhite (?:screen|frame)\b|\bto white\b|\bwhite-?out\b')      # a white flash does not excuse a black frame, and vice versa
        rep['defects'] += [(s,) + d for d in defects(fr, allow=allow, dark=dark, light=light)]
        if len(fr) != n: rep['defects'].append((s, f'{len(fr)} frames, film.py says {n}'))
    sheet(rows, f'{out}/contact_sheet.jpg')
    G = rep['gates']; G['complete'] = all(m['frames'] == m['want'] for m in rep['shots'].values()) and len(rep['shots']) == len(FM.SHOTS)
    G['no picture defects'] = not rep['defects']
    if ref:
        band = ref['band']; bad = []
        for s, m in rep['shots'].items():
            for k, (lo, hi) in band.items():
                if not (lo <= m[k] <= hi): bad.append(f'{s}.{k}={m[k]:.4f} not in [{lo:.4f}, {hi:.4f}]')
        rep['style_outside_band'] = bad; G['style inside the original band'] = not bad
    sizes = {}                                                                # shot sizes from the probes (qa.py probe <id> --out qa/probe_<id>)
    for s, _, _ in FM.SHOTS:
        pj = f'qa/probe_{s}/probe.json'
        if os.path.exists(pj):
            fr_ = json.load(open(pj))['frames'].values(); v = [q for d in fr_ for q in d.values() if isinstance(q, dict)]
            if v: sizes[s] = dict(max_height=max(q.get('height_px', 0) for q in v), max_head_s=max(q.get('head_s', 0) for q in v))
    rep['sizes'] = sizes
    if sizes:
        hs = [q['max_height'] for q in sizes.values() if q['max_height']]
        G['a face reads somewhere (head_s >= 60)'] = max(q['max_head_s'] for q in sizes.values()) >= 60
        G['shot sizes vary (largest figure x2 across shots)'] = len(hs) < 2 or max(hs) >= 2 * min(hs)          # one-shot film: not applicable
    else: G['probes present (qa/probe_<id>/probe.json)'] = False
    if a.mp4:
        I, P = loudness(a.mp4); d = float(subprocess.run([FP, '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', a.mp4], capture_output=True, text=True).stdout or 0)
        rep['audio'] = dict(lufs=I, peak_dbfs=P, duration=d, want=FM.N / 24.)
        G['loudness -20..-12 LUFS'] = I is not None and -20 <= I <= -12; G['peak <= -0.5 dBFS'] = P is not None and P <= -.5
        G['duration = N/24 + tail (+-1.2 s)'] = abs(d - FM.N / 24. - 1.) <= 1.2
        y = audio_of(a.mp4); snd = [e for e in ev if SOUNDING.search(e['kind'])]; hs = sync(y, snd)
        rep['sync'] = [dict(shot=e['shot'], f=e['f'], kind=e['kind'], onset=ok, strength=round(k, 2)) for e, ok, k in hs]
        rate = sum(ok for _, ok, _ in hs) / max(1, len(hs)); rep['audio']['sync_rate'] = round(rate, 3); G['sync >= 80% of sounding events'] = rate >= .8 if hs else True
        if os.path.exists('out/mix_short_report.json'):
            mr = json.load(open('out/mix_short_report.json')); rep['audio']['unplaced'] = mr.get('unplaced', [])
            G['no fight event without a sound'] = not [u for u in mr.get('unplaced', []) if SOUNDING.search(u)]
    json.dump(rep, open(f'{out}/film.json', 'w'), indent=1, default=str)
    for k, v in rep['shots'].items(): print(k, ' '.join(f'{q}={v[q]:.4f}' if isinstance(v[q], float) else f'{q}={v[q]}' for q in v))
    for d in rep['defects'][:20]: print('  defect', d)
    for b in rep.get('style_outside_band', [])[:20]: print('  style', b)
    if 'audio' in rep: print('  audio', {k: v for k, v in rep['audio'].items() if k != 'unplaced'})
    for k, v in sizes.items(): print('  size', k, v)
    for k, v in G.items(): print(('PASS ' if v else 'FAIL ') + k)
    print(f'{out}/contact_sheet.jpg'); return 0 if all(G.values()) else 1


def make_ref(a):
    ms = {}; rows = []
    for s in a.shots:
        fr = frames_of(f'out/{s}.mkv'); ms[s] = metrics(fr); rows.append((s, fr))
    keys = ['contrast', 'sat', 'edges', 'motion']                              # luma is a story choice (night vs day): not gated
    band = {k: [min(m[k] for m in ms.values()) * .75, max(m[k] for m in ms.values()) * 1.25] for k in keys}
    json.dump(dict(source=a.shots, note='original film fight shots, rendered with tools/render.py; band = [min*0.75, max*1.25]', shots=ms, band=band), open(a.save, 'w'), indent=1)
    if a.sheet: sheet(rows, a.sheet)
    print(json.dumps(band, indent=1)); return 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['probe', 'film', 'ref']); ap.add_argument('rest', nargs='*')
    ap.add_argument('--out'); ap.add_argument('--mp4'); ap.add_argument('--ref', default='.agents/skills/go-render-and-qa/reference/original_fight.json'); ap.add_argument('--save'); ap.add_argument('--sheet')
    a = ap.parse_args()
    if a.mode == 'probe': a.shot = a.rest[0]; a.frames = [int(x) for x in a.rest[1:]]; sys.exit(probe(a))
    if a.mode == 'film': a.out = a.out or 'qa/film'; sys.exit(film_qa(a))
    a.shots = a.rest; sys.exit(make_ref(a))
