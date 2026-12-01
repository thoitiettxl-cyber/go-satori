"""python tools/render.py d4 [--range a:b] [--jobs 6] [--every 1] [--style toei|d2] [--out f]  ->  out/<shot>.mkv (near-lossless)
--style: an opt-in character look (db/style.py); use --out with it so the film's out/<shot>.mkv is not replaced by a preview.
With a usable CUDA GPU (db/gpu.py) workers return raw float frames and the parent applies comp.finish+to8 on one CUDA
context, overlapped with the workers' rendering; without a GPU the workers finish on CPU exactly as before (GO_NOGPU forces that)."""
import sys, os, importlib, argparse, time, subprocess, json
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')); sys.path.insert(0, ROOT); os.chdir(ROOT)
os.environ.setdefault('NUMBA_NUM_THREADS', '2')
import numpy as np, cv2
from multiprocessing import Pool
from db import comp, W, H
FF = os.path.join(ROOT, '.mm/env/bin/ffmpeg'); FF = FF if os.path.exists(FF) or os.path.exists(FF + '.exe') else 'ffmpeg'; S = None; DIAG = None


def init(name, sty='', diag='', raw=False):
    global S, DIAG, RAW
    from db import style; style.set(sty)
    cv2.setNumThreads(1); DIAG = diag; RAW = raw; S = importlib.import_module('shots.' + name).Shot(); S.setup()


def vec(v): return [float(x) for x in np.asarray(v).ravel()[:2]]


def diag(f):
    """per-frame figure facts for the d2 comparison metrics (atomically one json per frame; rendering itself is unchanged)"""
    F = getattr(S, '_d2fig', None)
    if F is None or not DIAG: return
    d = dict(frame=f, yaw=getattr(F, 'd2_info', {}).get('yaw'), spec=getattr(F, 'd2_info', {}).get('spec'), mirror=getattr(F, 'd2_info', {}).get('mirror'), parts=getattr(F, 'd2_info', {}).get('parts', {}), joints={})
    for k in ('wrists', 'elbows', 'shoulders', 'knees', 'feet'):
        if k in F.info: d['joints'][k] = {q: vec(v) for q, v in F.info[k].items()}
    for k in ('pelvis', 'chest', 'stomach'):
        if k in F.info: d['joints'][k] = vec(F.info[k])
    if 'head' in F.info: d['joints']['head'] = [float(F.info['head']['x']), float(F.info['head']['y'])]
    p = os.path.join(DIAG, 'f%04d.json' % f); q = p + '.%d.tmp' % os.getpid(); open(q, 'w').write(json.dumps(d)); os.replace(q, p)
    m = os.path.join(DIAG, 'f%04d.npz' % f); q = m + '.%d.tmp' % os.getpid()
    with open(q, 'wb') as fh: np.savez_compressed(fh, a=cv2.resize(F.last()[..., 3].astype(np.float32), (480, 270), interpolation=cv2.INTER_AREA))
    os.replace(q, m)


def one(f):
    im = S.frame(f); diag(f)
    if RAW:
        import cupy as cp
        if isinstance(im, cp.ndarray): im = cp.asnumpy(im)          # the one host download of a gpu-resident frame: IPC needs host memory
        cp.get_default_memory_pool().free_all_blocks()              # keep the worker's pool inside the vram budget across frames
        return f, np.ascontiguousarray(im, np.float32)              # finishing happens in the parent, on the GPU (one CUDA context, overlapped)
    im = comp.to8(comp.finish(im, f, **getattr(S, 'finish', {})), f); return f, im


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('shot'); ap.add_argument('--range'); ap.add_argument('--jobs', type=int, default=5); ap.add_argument('--out'); ap.add_argument('--style', default=''); ap.add_argument('--diag', default='')
    a = ap.parse_args(); t = time.time()
    from db import style; style.set(a.style)
    s0 = importlib.import_module('shots.' + a.shot).Shot(); s0.setup(); n = s0.n; fk = getattr(s0, 'finish', {}); del s0
    r = [int(v) for v in a.range.split(':')] if a.range else [0, n]
    out = a.out or f'out/{a.shot}.mkv'
    p = subprocess.Popen([FF, '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', '24', '-i', '-', '-threads', '3', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '6', '-pix_fmt', 'yuv444p', out], stdin=subprocess.PIPE)
    if a.diag: os.makedirs(a.diag, exist_ok=True)
    from db import gpu
    gp = gpu.available()
    print('gpu finish' if gp else 'cpu finish', flush=True)
    if gp:
        import cupy as cp
        with Pool(a.jobs, init, (a.shot, a.style, a.diag, True)) as pool:
            for f, im in pool.imap(one, range(*r), chunksize=2):
                u8 = gpu.to8_g(gpu.finish_g(cp.asarray(im), f, **fk), f)
                p.stdin.write(cp.asnumpy(u8).tobytes()); cp.get_default_memory_pool().free_all_blocks()
    else:
        with Pool(a.jobs, init, (a.shot, a.style, a.diag)) as pool:
            for f, im in pool.imap(one, range(*r), chunksize=2): p.stdin.write(im.tobytes())
    p.stdin.close(); p.wait(); print(out, '%d frames %.0fs' % (r[1] - r[0], time.time() - t))
