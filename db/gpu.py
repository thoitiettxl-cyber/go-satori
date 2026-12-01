"""CUDA image ops for db.comp: exact-parity port of the finishing pipeline (and friends) for when a CUDA GPU is present.

Everything falls back to the CPU numpy/cv2 path when cupy is missing, no device is usable, or GO_NOGPU is set:
the film renders identically on machines without a GPU.  pip extra: cupy-cuda12x[ctk] (optional, never required).

    from db import gpu
    gpu.available()          -> bool (cached; smoke-tests an actual kernel once per process)
    gpu.finish(img, f, **kw) -> float32 numpy, same contract as db.comp.finish
    gpu.to8(img, f)          -> uint8 numpy, same contract as db.comp.to8

    python -m db.gpu check   -> parity self-test against the CPU reference (exit 1 on failure)
    python -m db.gpu bench   -> timing comparison on a synthetic frame

Ops replicate cv2 semantics exactly: separable gaussian with cv2.getGaussianKernel taps (float32 sizing
round(sigma*8+1)|1) and BORDER_REFLECT_101, INTER_AREA integer downscale (box), INTER_LINEAR resize,
warpAffine bilinear reflect101.  Validated max abs diff vs cv2 <= 1.2e-4 (warpAffine fixed-point), else ~2e-7.
"""
import os
import numpy as np

f32 = np.float32

_OK = None


def available():
    """cached smoke test: cupy importable, a device present, a kernel compiles and runs"""
    global _OK
    if _OK is not None: return _OK
    if os.environ.get('GO_NOGPU'): _OK = False; return _OK
    try:
        import cupy as cp
        a = cp.ones((4, 4), cp.float32) * 2
        if float(a.sum()) != 32.: raise RuntimeError('bad compute')
        _kernels()
        _OK = True
    except Exception:
        _OK = False
    return _OK


# ------------------------------------------------------------ gpu-resident compositing interop
try:
    import cupy as _cp
    _GAbase = _cp.ndarray
except Exception:
    _cp = None
    _GAbase = object


class GA(_GAbase):
    """cupy float32 layer that never breaks numpy-land: mixed numpy operands in ufuncs upload silently (gpu compute),
    and cv2 / non-ufunc numpy calls implicit-convert it back to a host array (cpu compute, correct, residency degrades gracefully).
    Frame assembly can therefore stay on the GPU wherever it is profitable without auditing every shot expression."""
    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        conv = [_cp.asarray(x) if isinstance(x, np.ndarray) and not isinstance(x, _cp.ndarray) else x for x in inputs]
        return super().__array_ufunc__(ufunc, method, *conv, **kwargs)

    def __array__(self, dtype=None, copy=None):
        a = _cp.asnumpy(self.view(_cp.ndarray))
        return a.astype(dtype) if dtype is not None else a

    def copy(self, *a, **k):
        return _cp.ndarray.copy(self.view(_cp.ndarray), *a, **k).view(GA)

    def astype(self, dtype, *a, **k):
        return _cp.ndarray.astype(self.view(_cp.ndarray), dtype, *a, **k).view(GA)


def ga(x):
    """numpy/cupy array -> GA view (float32); passes GA through"""
    if isinstance(x, GA): return x
    return _cp.asarray(x, _cp.float32).view(GA)


# ------------------------------------------------------------ cuda kernels
_SRC = r"""
extern "C" {
__device__ __forceinline__ int ref101(int x, int n) {
    if (n == 1) return 0;
    int period = 2 * (n - 1);
    x = x % period;
    if (x < 0) x += period;
    if (x >= n) x = period - x;
    return x;
}

__global__ void convh(const float* img, const float* kern, float* out, int h, int w, int c, int klen) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int r = klen / 2;
    long base = ((long)y * w + x) * c;
    for (int ch = 0; ch < c; ch++) {
        float acc = 0.f;
        for (int t = 0; t < klen; t++) {
            int xx = ref101(x + t - r, w);
            acc += kern[t] * img[((long)y * w + xx) * c + ch];
        }
        out[base + ch] = acc;
    }
}

__global__ void convv(const float* img, const float* kern, float* out, int h, int w, int c, int klen) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int r = klen / 2;
    long base = ((long)y * w + x) * c;
    for (int ch = 0; ch < c; ch++) {
        float acc = 0.f;
        for (int t = 0; t < klen; t++) {
            int yy = ref101(y + t - r, h);
            acc += kern[t] * img[((long)yy * w + x) * c + ch];
        }
        out[base + ch] = acc;
    }
}

__global__ void area_down(const float* img, float* out, int h, int w, int c, int q) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int hw = w / q, hh = h / q;
    if (x >= hw || y >= hh) return;
    float inv = 1.f / (q * q);
    for (int ch = 0; ch < c; ch++) {
        float acc = 0.f;
        for (int dy = 0; dy < q; dy++)
            for (int dx = 0; dx < q; dx++)
                acc += img[((long)(y * q + dy) * w + (x * q + dx)) * c + ch];
        out[((long)y * hw + x) * c + ch] = acc * inv;
    }
}

__global__ void linear_up(const float* img, float* out, int sh, int sw, int c, int dh, int dw) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh) return;
    float fx = ((float)x + .5f) * ((float)sw / dw) - .5f;
    float fy = ((float)y + .5f) * ((float)sh / dh) - .5f;
    int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
    float ax = fx - x0, ay = fy - y0;
    int x1 = x0 + 1, y1 = y0 + 1;
    x0 = x0 < 0 ? 0 : (x0 >= sw ? sw - 1 : x0);
    x1 = x1 < 0 ? 0 : (x1 >= sw ? sw - 1 : x1);
    y0 = y0 < 0 ? 0 : (y0 >= sh ? sh - 1 : y0);
    y1 = y1 < 0 ? 0 : (y1 >= sh ? sh - 1 : y1);
    for (int ch = 0; ch < c; ch++) {
        float v00 = img[((long)y0 * sw + x0) * c + ch];
        float v01 = img[((long)y0 * sw + x1) * c + ch];
        float v10 = img[((long)y1 * sw + x0) * c + ch];
        float v11 = img[((long)y1 * sw + x1) * c + ch];
        out[((long)y * dw + x) * c + ch] = (v00 * (1 - ax) + v01 * ax) * (1 - ay) + (v10 * (1 - ax) + v11 * ax) * ay;
    }
}

__global__ void warpa(const float* img, const float* Minv, float* out, int h, int w, int c) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    float sx = Minv[0] * x + Minv[1] * y + Minv[2];
    float sy = Minv[3] * x + Minv[4] * y + Minv[5];
    int x0 = (int)floorf(sx), y0 = (int)floorf(sy);
    float ax = sx - x0, ay = sy - y0;
    for (int ch = 0; ch < c; ch++) {
        float acc = 0.f;
        for (int j = 0; j < 2; j++) {
            int yy = ref101(y0 + j, h);
            float wy = j ? ay : 1 - ay;
            for (int i = 0; i < 2; i++) {
                int xx = ref101(x0 + i, w);
                float wx = i ? ax : 1 - ax;
                acc += wx * wy * img[((long)yy * w + xx) * c + ch];
            }
        }
        out[((long)y * w + x) * c + ch] = acc;
    }
}
}
"""

_MOD = None


def _kernels():
    global _MOD
    if _MOD is None:
        import cupy as cp
        _MOD = cp.RawModule(code=_SRC)
    return _MOD


def _launch(fn, h, w, args):
    bx, by = 16, 16
    fn(((w + bx - 1) // bx, (h + by - 1) // by), (bx, by), args)


def _c3(a):
    return a.shape[2] if a.ndim == 3 else 1


def gaussian_blur(img, sigma):
    """cv2.GaussianBlur(img, (0,0), sigma) exact for float32, BORDER_REFLECT_101; img cupy (h,w[,c])"""
    import cupy as cp, cv2
    ks = int(np.round(sigma * 8 + 1)) | 1
    kern = cp.asarray(cv2.getGaussianKernel(ks, sigma).ravel().astype(f32))
    h, w = img.shape[:2]; c = _c3(img)
    tmp = cp.empty_like(img); out = cp.empty_like(img)
    m = _kernels()
    _launch(m.get_function('convh'), h, w, (img, kern, tmp, h, w, c, len(kern)))
    _launch(m.get_function('convv'), h, w, (tmp, kern, out, h, w, c, len(kern)))
    return out


def resize_area_down(img, q):
    """cv2.resize INTER_AREA downscale by exact integer factor q; img cupy"""
    import cupy as cp
    h, w = img.shape[:2]; c = _c3(img)
    hh, ww = h // q, w // q
    out = cp.empty((hh, ww) + ((c,) if img.ndim == 3 else ()), img.dtype)
    _launch(_kernels().get_function('area_down'), hh, ww, (img, out, h, w, c, q))
    return out


def resize_linear(img, dw, dh):
    """cv2.resize(img, (dw, dh), INTER_LINEAR) for float32; img cupy"""
    import cupy as cp
    sh, sw = img.shape[:2]; c = _c3(img)
    out = cp.empty((dh, dw) + ((c,) if img.ndim == 3 else ()), img.dtype)
    _launch(_kernels().get_function('linear_up'), dh, dw, (img, out, sh, sw, c, dh, dw))
    return out


def warp_affine(img, Minv):
    """cv2.warpAffine(img, M, (w,h), INTER_LINEAR, BORDER_REFLECT_101) given Minv = dst->src map; img cupy; result stays GA so frame-level residency propagates through warps"""
    import cupy as cp
    h, w = img.shape[:2]; c = _c3(img)
    out = cp.empty_like(img)
    M = cp.asarray(np.ascontiguousarray(Minv, dtype=f32))
    _launch(_kernels().get_function('warpa'), h, w, (img, M, out, h, w, c))
    return out.view(GA)


def warpf(img, M, w, h):
    """cv2.warpAffine(img, M, (w, h), INTER_LINEAR, BORDER_REFLECT_101) dispatch: on-device for a gpu-resident frame (the kernel takes the dst->src map), cv2 otherwise"""
    import cupy as cp, cv2
    if isinstance(img, cp.ndarray):
        return warp_affine(cp.ascontiguousarray(img, cp.float32), cv2.invertAffineTransform(M.astype(np.float64)))
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def lumg(img):
    return img[..., 0] * .299 + img[..., 1] * .587 + img[..., 2] * .114

def bloom_g(layer, thr=.45, r=(5, 18, 52), wts=(.45, .32, .26), col=None, amt=.6):
    """ki_core.bloom on the GPU, exact same math: 1/8 area downscale, thresholded multi-scale gaussian pile, linear upscale.
    layer cupy (h,w,4) premult; returns cupy (h,w,3) additive light.  non-multiple-of-8 sizes fall back to CPU roundtrip."""
    import cupy as cp
    h, w = layer.shape[:2]
    if w % 8 or h % 8:
        from .ki_core import bloom as bloom_cpu
        return cp.asarray(bloom_cpu(cp.asnumpy(layer), thr, r, wts, col, amt), cp.float32)
    q = resize_area_down(layer[..., :3].copy(), 8) if layer.shape[2] == 4 else resize_area_down(layer.copy(), 8)
    m = cp.clip((q.max(-1) - thr) / (1 - thr), 0, 1)[..., None] * q
    o = gaussian_blur(m, r[0] / 8.) * wts[0]
    for s, wt in zip(r[1:], wts[1:]): o = o + gaussian_blur(m, s / 8.) * wt
    if col is not None:
        from .ki_core import C
        o = o * cp.asarray(C(col), cp.float32)
    return (resize_linear(cp.ascontiguousarray(o, cp.float32), w, h) * amt).view(GA)


# ------------------------------------------------------------ finishing
class _Plates:
    """per-(h,w) uploaded plates: vignette + the 5 grain noises, built once per process like comp's CPU caches"""

    def __init__(self, h, w):
        import cupy as cp, cv2
        y, x = np.mgrid[0:h, 0:w].astype(f32)
        d = np.sqrt(((x - w / 2) / (w * .60)) ** 2 + ((y - h / 2) / (h * .70)) ** 2)
        self.vig = cp.asarray((np.clip(d - .5, 0, 1) ** 1.5)[..., None].astype(f32))
        self.grain = []
        for seed in range(5):
            r = np.random.default_rng(1000 + seed)
            n = r.standard_normal((h + 64, w + 64)).astype(f32)
            n = cv2.GaussianBlur(n, (0, 0), .75)
            c = r.standard_normal((h + 64, w + 64, 3)).astype(f32)
            c = cv2.GaussianBlur(c, (0, 0), 1.1)
            n = n / n.std() * .85 + c.mean(-1) / c.std() * .2
            self.grain.append(cp.asarray(n.astype(f32)))


_plates = {}


def _plate(h, w):
    if (h, w) not in _plates: _plates[h, w] = _Plates(h, w)
    return _plates[h, w]


def _rgb(hx):
    hx = hx.lstrip('#')
    return np.array([int(hx[i:i + 2], 16) / 255. for i in (0, 2, 4)], f32)


def finish_g(img, f=0, bloom=.30, bloom_thr=.78, halation='#ffd9c8', grain=.013, vig=.16, lift=.012, ca=.9, shoulder=True,
             grade=None, soft=.16, sat=1.0):
    """comp.finish computed on the GPU; input cupy array (h, w, 3) float32, output cupy float32.  Mirrors db/comp.py:206 exactly."""
    import cupy as cp, cv2
    h, w = img.shape[:2]
    P = _plate(h, w)
    img = cp.maximum(cp.asarray(img, dtype=cp.float32), 0)
    L = lumg(img)
    q = resize_area_down(img, 4)
    if soft > 0:
        d = gaussian_blur(q, 11); d = resize_linear(d, w, h)
        img = img + (cp.maximum(img, 1 - (1 - cp.clip(img, 0, 1)) * (1 - cp.clip(d, 0, 1) * .5)) - img) * soft
    hi = (cp.clip((L - bloom_thr) / (1 - bloom_thr), 0, 2))[..., None] * cp.clip(img, 0, 1.6)
    q = resize_area_down(hi, 4)
    b = .4 * gaussian_blur(q, 2.2) + .34 * gaussian_blur(q, 7) + .3 * gaussian_blur(q, 22)
    b = resize_linear(b, w, h) * cp.asarray(_rgb(halation)) * bloom
    img = 1 - (1 - cp.minimum(img, 1.3)) * (1 - cp.clip(b, 0, .95))
    if ca > 0:
        img = cp.ascontiguousarray(img)
        for c, s in ((0, 1 + ca / 1900.), (2, 1 - ca / 1900.)):
            M = np.float32([[s, 0, (1 - s) * w / 2], [0, s, (1 - s) * h / 2]])
            Minv = cv2.invertAffineTransform(M.astype(np.float64))
            ch = cp.ascontiguousarray(img[..., c])
            img[..., c] = warp_affine(ch, Minv)
    img = img * (1 - vig * 1.5 * P.vig)
    if grade is not None:
        sh, mid, hg, amt = grade; l = lumg(cp.clip(img, 0, 1))[..., None]
        t = img * cp.asarray(np.asarray(mid, f32)); t = t + (1 - l) ** 2 * (cp.asarray(_rgb(sh) if isinstance(sh, str) else np.asarray(sh, f32)) - .0) * .5 - (1 - l) ** 2 * .0
        t = t * (1 - l ** 2 * .35) + l ** 2 * .35 * cp.asarray(_rgb(hg) if isinstance(hg, str) else np.asarray(hg, f32)) * cp.maximum(t, l)
        img = img * (1 - amt) + t * amt
    if sat != 1:
        l = lumg(img)[..., None]; img = l + (img - l) * sat
    img = lift + img * (1 - lift)
    if shoulder:
        kn, ce = .84, .985
        img = cp.where(img > kn, kn + (ce - kn) * cp.tanh((img - kn) / (ce - kn)), img)
    r = np.random.default_rng(9000 + f)
    ox, oy = int(r.integers(0, 64)), int(r.integers(0, 64))
    g = P.grain[f % 5][oy:oy + h, ox:ox + w]
    env = cp.clip(1.1 - .9 * lumg(img) ** 1.4, .18, 1.1)
    img = img + (g * env * grain)[..., None]
    return cp.clip(img, 0, 1)


def finish(img, f=0, **kw):
    """drop-in GPU replacement for comp.finish: numpy in, numpy out; an already-resident cupy frame goes in zero-copy"""
    import cupy as cp
    if isinstance(img, cp.ndarray): out = finish_g(img, f, **kw)
    else: out = finish_g(cp.asarray(np.ascontiguousarray(img, dtype=f32)), f, **kw)
    return cp.asnumpy(out).astype(f32)


def to8_g(img, f=0, dither=None):
    """comp.to8 on GPU; dither = the cpu-computed noise field (uploaded once per call by to8)"""
    import cupy as cp
    r = np.random.default_rng(77 + f)
    d = r.random(img.shape[:2], dtype=f32)[..., None] - .5 if dither is None else dither
    return cp.clip(img * 255 + cp.asarray(d) + .5, 0, 255).astype(cp.uint8)


def to8(img, f=0):
    """drop-in GPU replacement for comp.to8: numpy float in, numpy uint8 out"""
    import cupy as cp
    return cp.asnumpy(to8_g(cp.asarray(np.ascontiguousarray(img, dtype=f32)), f))


# ------------------------------------------------------------ self test
if __name__ == '__main__' and len(os.sys.argv) > 1:
    sys = os.sys
    if not available():
        print('gpu: not available (cupy missing, no device, or GO_NOGPU set)'); sys.exit(0 if os.environ.get('GO_NOGPU') else 1)
    import cupy as cp, cv2, time
    rng = np.random.default_rng(7)
    W, H = 1920, 1080
    img = rng.random((H, W, 3), dtype=f32); img[200:400, 600:900] = 1.0
    img2 = cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA)

    def cmp(name, cpu, gpu, tol):
        gpu = cp.asnumpy(gpu) if not isinstance(gpu, np.ndarray) else gpu
        d = np.abs(cpu.astype(np.float64) - gpu.astype(np.float64))
        print('%-24s max %+.3e mean %.3e %s' % (name, d.max(), d.mean(), 'OK' if d.max() <= tol else 'FAIL'))
        return d.max() <= tol

    if sys.argv[1] == 'check':
        bad = 0
        for sigma, im in ((11, img2), (2.2, img2), (7, img2), (22, img2), (1.0, img), (.75, img)):
            bad += not cmp('gaussian %g' % sigma, cv2.GaussianBlur(im, (0, 0), sigma), gaussian_blur(cp.asarray(im), sigma), 1e-4)
        bad += not cmp('area_down x4', cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA), resize_area_down(cp.asarray(img), 4), 1e-6)
        bad += not cmp('linear_up x4', cv2.resize(img2, (W, H), interpolation=cv2.INTER_LINEAR), resize_linear(cp.asarray(img2), W, H), 2e-4)
        for s in (1 + .9 / 1900., 1 - .9 / 1900.):
            M = np.float32([[s, 0, (1 - s) * W / 2], [0, s, (1 - s) * H / 2]])
            bad += not cmp('warpAffine %.5f' % s, cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101), warp_affine(cp.asarray(img), cv2.invertAffineTransform(M.astype(np.float64))), 2e-4)
        # finish parity against the CPU reference implementation in db.comp
        from db import comp
        imf = np.clip(img * 1.1, 0, None).astype(f32)
        kw = dict(bloom=0.08, vig=0.1, soft=0.04, grain=0.008, halation='#fff0dc', lift=0.0)
        ref = comp.finish_cpu(imf.copy(), 30, **kw) if hasattr(comp, 'finish_cpu') else None
        if ref is not None:
            bad += not cmp('finish (frame-like)', ref, finish(imf, 30, **kw), 1e-3)
            u8c = comp.to8(ref, 30); u8g = to8(ref, 30)
            dd = np.abs(u8c.astype(int) - u8g.astype(int))
            print('%-24s differ1 %d px, >1: %d %s' % ('to8 chain', (dd > 0).sum(), (dd > 1).sum(), 'OK' if (dd > 1).sum() == 0 else 'FAIL'))
            bad += (dd > 1).sum() != 0
        print('bad:', bad)
        sys.exit(1 if bad else 0)
    if sys.argv[1] == 'bench':
        def bench(fn, n=10, warmup=2):
            for _ in range(warmup): fn()
            t = time.perf_counter()
            for _ in range(n): fn()
            return (time.perf_counter() - t) / n
        from db import comp
        kw = dict()
        cpu_fn = getattr(comp, 'finish_cpu', comp.finish)
        print('cpu finish %.1f ms' % (bench(lambda: cpu_fn(img.copy(), 30)) * 1e3))
        print('gpu finish %.1f ms (incl. transfers)' % (bench(lambda: finish(img, 30)) * 1e3))
        print('gpu to8    %.1f ms (incl. transfers)' % (bench(lambda: to8(img, 30)) * 1e3))
        print('cpu to8    %.1f ms' % (bench(lambda: comp.to8(img, 30)) * 1e3))
