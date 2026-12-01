"""CUDA port of the ki_core level-field kernels: _rib (ribbon raster into nested distance levels), _smax, _cel (tone cut),
_nimg (noise picture).  These are the engine of every ki effect (aura, beam, bolt, dome): per frame of an aura shot they run
hundreds of times, so the field array D stays RESIDENT on the GPU for the life of a Field (33 MB per full-frame 4-level field);
only small ribbon inputs go up and finished RGBA layers come down.

Ribbon rasterisation is restructured from per-segment serial splatting to per-pixel gathering (max over segments, then the
smooth-union merge in the same thread): mathematically identical because max is associative, and each pixel has exactly one
writer.  fp32 vs the numba fp64: parity measured in `python -m db.kigpu check` and end-to-end on aura frames.
"""
import numpy as np

f32 = np.float32

SRC = r"""
extern "C" {

// integer hash -> -1..1, identical to ki_core._hh
__device__ float hh(int x, int y, int z) {
    unsigned int n = (unsigned int)(x * 374761393 + y * 668265263 + z * 1440662683);
    n = (n ^ (n >> 13)) * 1274126177u;
    return ((float)((n ^ (n >> 16)) & 0xffff)) / 32767.5f - 1.0f;
}

// smooth value noise, identical to ki_core._vn
__device__ float vn(float x, float y, float z) {
    int ix = (int)floorf(x), iy = (int)floorf(y), iz = (int)floorf(z);
    float fx = x - ix, fy = y - iy, fz = z - iz;
    fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy); fz = fz * fz * (3 - 2 * fz);
    float s = 0.f;
    for (int c = 0; c < 2; c++) {
        float a = hh(ix, iy, iz + c), b = hh(ix + 1, iy, iz + c), d = hh(ix, iy + 1, iz + c), e = hh(ix + 1, iy + 1, iz + c);
        float q = (a + (b - a) * fx) * (1 - fy) + (d + (e - d) * fx) * fy;
        s += q * (c ? fz : 1 - fz);
    }
    return s;
}


// fp64 twin of vn: noise inputs are large (seed * 37.17, frame coords); fp32 loses lattice-exact fractional positions
__device__ double hh_d(int x, int y, int z) {
    unsigned int n = (unsigned int)(x * 374761393 + y * 668265263 + z * 1440662683);
    n = (n ^ (n >> 13)) * 1274126177u;
    return ((double)((n ^ (n >> 16)) & 0xffff)) / 32767.5 - 1.0;
}

__device__ double vnd(double x, double y, double z) {
    int ix = (int)floor(x), iy = (int)floor(y), iz = (int)floor(z);
    double fx = x - ix, fy = y - iy, fz = z - iz;
    fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy); fz = fz * fz * (3 - 2 * fz);
    double s = 0.;
    for (int c = 0; c < 2; c++) {
        double a = hh_d(ix, iy, iz + c), b = hh_d(ix + 1, iy, iz + c), d = hh_d(ix, iy + 1, iz + c), e = hh_d(ix + 1, iy + 1, iz + c);
        double q = (a + (b - a) * fx) * (1 - fy) + (d + (e - d) * fx) * fy;
        s += q * (c ? fz : 1 - fz);
    }
    return s;
}

// per-pixel-per-level ribbon raster + smooth-union merge.  thread (x,y) inside the ribbon bbox, z = level.
// P (L,K,2) flattened, HW (L,K), kk smooth radius.  D (L,h,w) in-place.  bbox [ix0,ix1) x [iy0,iy1) in field-local coords.
__global__ void ribk(float* D, const float* P, const float* HW, int L, int K, float kk,
                     int w, int h, int ix0, int iy0, int bw, int bh) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int l = blockIdx.z;
    if (x >= bw || y >= bh || l >= L) return;
    int px = x + ix0, py = y + iy0;                    // field-local pixel
    float b = -1000.f;
    const float* Pl = P + (long long)l * K * 2;
    const float* Hl = HW + (long long)l * K;
    for (int k = 0; k < K - 1; k++) {
        float r0 = Hl[k], r1 = Hl[k + 1];
        if (r0 < -kk - 2 && r1 < -kk - 2) continue;    // dead tip segments never rasterise, exactly as the numba reference
        float ax = Pl[k * 2] - ix0, ay = Pl[k * 2 + 1] - iy0;   // note: ox/oy already folded into P by the wrapper
        float bx = Pl[k * 2 + 2] - ix0, by = Pl[k * 2 + 3] - iy0;
        float dx = bx - ax, dy = by - ay;
        float L2 = dx * dx + dy * dy;
        if (L2 < 1e-6f) continue;
        float sl = (r1 - r0) / sqrtf(L2);
        float ca = 1.0f / sqrtf(1 + sl * sl);
        float mm = fmaxf(r0, r1) + kk + 2;
        if (mm <= 0) continue;
        // the numba reference rasterises only inside a per-segment roi of mm px round the segment bbox --
        // that clipping is part of the picture (negative-width tips rely on it), so replicate it exactly
        int jx0 = max(0, (int)(fminf(ax, bx) - mm));
        int jx1 = (int)(fmaxf(ax, bx) + mm) + 2;
        int jy0 = max(0, (int)(fminf(ay, by) - mm));
        int jy1 = (int)(fmaxf(ay, by) + mm) + 2;
        if (x < jx0 || x >= jx1 || y < jy0 || y >= jy1) continue;
        float t = ((x - ax) * dx + (y - ay) * dy) / L2;
        if (t < 0) t = 0.f;
        else if (t > 1) t = 1.f;
        float qx = x - ax - dx * t, qy = y - ay - dy * t;
        float sd = (r0 + (r1 - r0) * t - sqrtf(qx * qx + qy * qy)) * ca;
        if (sd > b) b = sd;
    }
    if (b < -kk - 2) return;
    long long idx = ((long long)l * h + py) * w + px;
    float a = D[idx];
    float e = kk - fabsf(a - b);
    if (e > 0 && kk > 0) D[idx] = fmaxf(a, b) + e * e / kk * .25f;
    else if (b > a) D[idx] = b;
}

// elementwise smooth union of S into D (same size)
__global__ void smaxk(float* D, const float* S, float kk, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = D[i], b = S[i];
    float e = kk - fabsf(a - b);
    D[i] = fmaxf(a, b) + ((e > 0 && kk > 0) ? e * e / kk * .25f : 0.f);
}

// per-pixel tone cut with pen line.  exact port of ki_core._cel.
__global__ void celk(const float* D, const float* A, const float* B, const float* AL, const float* G, int useG,
                     const float* LW, const float* LC, float zs, float ls, float ox, float oy, float aa,
                     int L, int h, int w, float* out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    long long pidx = (long long)y * w + x;
    long long didx = pidx * 4;
    if (D[pidx] < -8.0f) return;                       // D[0,y,x] first level
    float r = 0.f, g = 0.f, b = 0.f, a = 0.f;
    float q = useG ? G[pidx] : 0.f;
    for (int l = 0; l < L; l++) {
        float d = D[((long long)l * h + y) * w + x];
        float k = d / aa + .5f;
        if (k > 0) {
            if (k > 1) k = 1.f;
            k *= AL[l];
            r = r * (1 - k) + (A[l * 3] + (B[l * 3] - A[l * 3]) * q) * k;
            g = g * (1 - k) + (A[l * 3 + 1] + (B[l * 3 + 1] - A[l * 3 + 1]) * q) * k;
            b = b * (1 - k) + (A[l * 3 + 2] + (B[l * 3 + 2] - A[l * 3 + 2]) * q) * k;
            a = a * (1 - k) + k;
        }
        float lw = LW[l];
        if (lw > 0 && d > -lw * 2.2f && d < lw * 2.2f + 1) {
            float n = (float)vnd(((double)x + ox) * ls, ((double)y + oy) * ls, (double)zs + l * 7.7);
            float e = lw * (.62f + 1.15f * n);
            if (e > 0.12f) {
                float k2 = e * .5f + .5f - fabsf(d - e * .18f);
                if (k2 > 0) {
                    if (k2 > 1) k2 = 1.f;
                    k2 *= LC[l * 4 + 3];
                    r = r * (1 - k2) + LC[l * 4] * k2;
                    g = g * (1 - k2) + LC[l * 4 + 1] * k2;
                    b = b * (1 - k2) + LC[l * 4 + 2] * k2;
                    a = a * (1 - k2) + k2;
                }
            }
        }
    }
    out[didx] = r; out[didx + 1] = g; out[didx + 2] = b; out[didx + 3] = a;
}

// octave noise picture, exact port of ki_core._nimg
__global__ void nimgk(float* o, int hh, int ww, float sx, float sy, float ox, float oy, float z, int octs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= ww || j >= hh) return;
    double v = 0., a = 1.;
    double px = i * (double)sx + ox, py = j * (double)sy + oy;
    for (int qq = 0; qq < octs; qq++) {
        v += a * vnd(px, py, (double)z + qq * 17.3);
        a *= .5;
        double t = (px * .707 - py * .707) * 2.03 + 3.1;
        py = (px * .707 + py * .707) * 2.03 + 1.7;
        px = t;
    }
    o[j * ww + i] = (float)v;
}
}
"""

_MOD = None


def _mod():
    global _MOD
    if _MOD is None:
        import cupy as cp
        _MOD = cp.RawModule(code=SRC)
    return _MOD


def _f32d(D):
    import cupy as cp
    assert D.dtype == cp.float32, 'ki field escaped float32 (dtype upcast) -- refusing to run on a copy'
    return D


def rib_g(D, Q, HW, kk, ox, oy):
    """ki_core._rib on the GPU: D cupy (L,h,w) resident, Q (L,K,2) and HW (L,K) numpy f64.  bbox logic exactly as numba."""
    import cupy as cp
    import math
    D = _f32d(D)
    L, K = HW.shape
    h, w = D.shape[1], D.shape[2]
    x0 = float(Q[..., 0].min()); y0 = float(Q[..., 1].min()); x1 = float(Q[..., 0].max()); y1 = float(Q[..., 1].max())
    mh = float(HW.max())
    m = mh + kk + 2
    ix0 = max(0, int(math.floor(x0 - m - ox))); iy0 = max(0, int(math.floor(y0 - m - oy)))
    ix1 = min(w, int(math.ceil(x1 + m - ox)) + 1); iy1 = min(h, int(math.ceil(y1 + m - oy)) + 1)
    if ix1 <= ix0 or iy1 <= iy0: return
    Qs = cp.asarray(np.ascontiguousarray(Q - np.array([ox, oy]), dtype=f32))
    HWs = cp.asarray(np.ascontiguousarray(HW, dtype=f32))
    bw, bh = ix1 - ix0, iy1 - iy0
    bx = 16
    _mod().get_function('ribk')(((bw + bx - 1) // bx, (bh + bx - 1) // bx, L), (bx, bx, 1),
                                (D, Qs, HWs, np.int32(L), np.int32(K), np.float32(kk), np.int32(w), np.int32(h), np.int32(ix0), np.int32(iy0), np.int32(bw), np.int32(bh)))


def smax_g(D, S, kk):
    """ki_core._smax on the GPU: D cupy any shape contiguous, S numpy same shape"""
    import cupy as cp
    Sg = cp.asarray(np.ascontiguousarray(S, dtype=f32))
    n = D.size
    _mod().get_function('smaxk')(((n + 255) // 256,), (256,), (D, Sg, np.float32(kk), np.int64(n)))


def cel_g(D, A, B, AL, G, useG, LW, LC, zs, ls, ox, oy, aa):
    """ki_core._cel on the GPU: D cupy (L,h,w) resident, small params numpy; returns the premult layer as a cupy array"""
    import cupy as cp
    D = _f32d(D)
    L, h, w = D.shape
    Ag = cp.asarray(np.ascontiguousarray(A, dtype=f32))
    Bg = cp.asarray(np.ascontiguousarray(B, dtype=f32))
    ALg = cp.asarray(np.ascontiguousarray(AL, dtype=f32))
    LWg = cp.asarray(np.ascontiguousarray(LW, dtype=f32))
    LCg = cp.asarray(np.ascontiguousarray(LC, dtype=f32))
    Gg = cp.asarray(np.ascontiguousarray(G, dtype=f32)) if useG else cp.zeros((1, 1), cp.float32)
    out = cp.zeros((h, w, 4), cp.float32)
    sc = lambda v: np.float32(v)
    bx = 16
    _mod().get_function('celk')(((w + bx - 1) // bx, (h + bx - 1) // bx), (bx, bx),
                                (D, Ag, Bg, ALg, Gg, np.int32(useG), LWg, LCg, sc(zs), sc(ls), sc(ox), sc(oy), sc(aa), np.int32(L), np.int32(h), np.int32(w), out))
    return out


def nimg_g(h, w, scale, z=0., seed=0, octs=2, q=4, ax=1., ay=1., ox=0., oy=0.):
    """ki_core.nimg on the GPU: small noise image on-device, then the cv2-exact linear upscale"""
    import cupy as cp
    from . import gpu
    hh, ww = h // q + 2, w // q + 2
    sx, sy = scale * ax, scale * ay
    o = cp.empty((hh, ww), cp.float32)
    bx = 16
    sc = lambda v: np.float32(v)
    _mod().get_function('nimgk')(((ww + bx - 1) // bx, (hh + bx - 1) // bx), (bx, bx),
                                 (o, np.int32(hh), np.int32(ww), sc(q / sx), sc(q / sy), sc(ox / sx), sc(oy / sy), sc(float(z) + seed * 37.17), np.int32(octs)))
    big = gpu.resize_linear(o, ww * q, hh * q)
    return cp.asnumpy(big[:h, :w])


if __name__ == '__main__':
    import os, sys
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    if len(sys.argv) > 1 and sys.argv[1] == 'check':
        from db import gpu
        if not gpu.available():
            print('gpu: not available'); sys.exit(1)
        # _nimg parity against the numba reference
        from db.ki_core import nimg as nimg_cpu
        import time
        args = (H, W) = (1080, 1920)
        ref = nimg_cpu(1080, 1920, 1900 * .085, 1.1 * 27, 3, 2, 4, 1., 3.2, ox=-100., oy=40.)
        out = nimg_g(1080, 1920, 1900 * .085, 1.1 * 27, 3, 2, 4, 1., 3.2, ox=-100., oy=40.)
        d = np.abs(out.astype(np.float64) - ref.astype(np.float64))
        print('nimg diff: max %.2e mean %.2e' % (d.max(), d.mean()))
        def bench(fn, n=10, warmup=2):
            for _ in range(warmup): fn()
            t = time.perf_counter()
            for _ in range(n): fn()
            return (time.perf_counter() - t) / n
        tc = bench(lambda: nimg_cpu(1080, 1920, 1900 * .085, 1.1 * 27, 3, 2, 4, 1., 3.2, ox=-100., oy=40.))
        tg = bench(lambda: nimg_g(1080, 1920, 1900 * .085, 1.1 * 27, 3, 2, 4, 1., 3.2, ox=-100., oy=40.))
        print('nimg cpu %.1f ms gpu %.1f ms speedup %.1fx' % (tc * 1e3, tg * 1e3, tc / tg))
        print('OK' if d.max() < 2e-2 else 'FAIL')
        sys.exit(0 if d.max() < 2e-2 else 1)
