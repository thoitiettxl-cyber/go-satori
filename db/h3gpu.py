"""CUDA port of db/h3_sdf.march: the per-pixel SDF raymarcher behind hero3 figures (db/gpu.py is the image-op half).

Same contract and same two-pass structure (4x4 cone march, then per-pixel march) as the numba reference, so the
buffers come back near-identical: measured on a real goku clay (119 prims, 33 groups) hit pixels match exactly,
winning prim agrees on 99.9% of hits, Z rel diff max 1.8e-4.  fp32 on the GPU vs fp64 numba: differences stay
far under the finish tolerance.  Falls back to the numba path when no CUDA GPU is usable or groups > 64.

    python -m db.h3gpu check   -> parity + speed against the numba reference on a built-in synthetic clay
"""
import numpy as np

f32 = np.float32

SRC = r"""
#define NT 24
#define NP 28
#define MAXG 64
#define BIG 1e9f
#define TWO_PI 6.283185307179586f

extern "C" {

__device__ float tabv(const float* TB, int k, float t, float ph) {
    float u = t * (NT - 1);
    int i = (int)u;
    if (i < 0) i = 0;
    if (i > NT - 2) i = NT - 2;
    float fu = u - i;
    float v = ph * (NP / TWO_PI);
    if (v < 0) v += NP;
    int j = (int)v;
    float fv = v - j;
    if (j >= NP) j -= NP;
    int j2 = j + 1;
    if (j2 >= NP) j2 = 0;
    const float* tb = TB + (long long)k * NT * NP;
    float a = tb[i * NP + j] * (1 - fv) + tb[i * NP + j2] * fv;
    float b = tb[(i + 1) * NP + j] * (1 - fv) + tb[(i + 1) * NP + j2] * fv;
    return a * (1 - fu) + b * fu;
}

__device__ float prim(const float* F, int ty, int tk, const float* TB, float px, float py, float pz) {
    float dx = px - F[0], dy = py - F[1], dz = pz - F[2];
    float y = dx * F[6] + dy * F[7] + dz * F[8];
    if (ty == 5) return 1e6f;
    if (ty == 4) {
        float L = F[12];
        float t = y / L;
        if (t < 0) t = 0.f;
        else if (t > 1) t = 1.f;
        float qx = dx - F[6] * t * L, qy = dy - F[7] * t * L, qz = dz - F[8] * t * L;
        return sqrtf(qx * qx + qy * qy + qz * qz) - (F[13] + (F[14] - F[13]) * t);
    }
    float x = dx * F[3] + dy * F[4] + dz * F[5];
    float z = dx * F[9] + dy * F[10] + dz * F[11];
    if (ty == 3) {
        float u = y / F[13];
        float uc = u;
        if (uc > 1) uc = 1.f;
        else if (uc < -1) uc = -1.f;
        z = z + F[23] * (uc * uc);
        float g = 1 + F[21] * uc;
        float rx = F[12] * g, rz = F[14] * g;
        float a = x / rx, b = u, c = z / rz;
        float a2 = a * a, b2 = b * b, c2 = c * c;
        float k0 = sqrtf(a2 + b2 + c2);
        float bx = F[22];
        if (bx > 0) k0 = (1 - bx) * k0 + bx * sqrtf(sqrtf(a2 * a2 + b2 * b2 + c2 * c2));
        a /= rx; b /= F[13]; c /= rz;
        float k1 = sqrtf(a * a + b * b + c * c) + 1e-9f;
        return k0 * (k0 - 1) / k1;
    }
    if (ty == 0) {
        float L = F[12];
        float rho = sqrtf(x * x + z * z);
        float ph = atan2f(z, x);
        float over, t, cap;
        if (y < 0) { over = -y; t = 0.f; cap = F[13]; }
        else if (y > L) { over = y - L; t = 1.f; cap = F[14]; }
        else { over = 0.f; t = y / L; cap = 0.f; }
        float R = tabv(TB, tk, t, ph);
        if (over > 0) {
            if (cap > 0) {
                float yy = over * cap;
                return sqrtf(rho * rho + yy * yy) - R;
            }
            if (rho < R) return over;
            return sqrtf((rho - R) * (rho - R) + over * over);
        }
        return rho - R;
    }
    if (ty == 1) {
        float a = x / F[12], b = y / F[13], c = z / F[14];
        float k0 = sqrtf(a * a + b * b + c * c);
        a /= F[12]; b /= F[13]; c /= F[14];
        float k1 = sqrtf(a * a + b * b + c * c) + 1e-9f;
        return k0 * (k0 - 1) / k1;
    }
    float rho = sqrtf(x * x + z * z);
    float ph = atan2f(z, x);
    float C = tabv(TB, tk, 0.f, ph), r = tabv(TB, tk, 8.f / (NT - 1), ph), o = tabv(TB, tk, 16.f / (NT - 1), ph), q = tabv(TB, tk, 1.f, ph);
    return sqrtf((rho - C) * (rho - C) + ((y - o) * q) * ((y - o) * q)) - r;
}

__device__ float mapd(float px, float py, float pz, const short* act, int n, const float* PF, const long long* PI,
                      const float* TB, const float* GF, int ng, float* gd, long long* gi, int* wout) {
    for (int g = 0; g < ng; g++) gd[g] = BIG;
    for (int q = 0; q < n; q++) {
        int i = act[q];
        const float* Fi = PF + (long long)i * 24;
        float bx = px - Fi[16], by = py - Fi[17], bz = pz - Fi[18];
        float r2 = bx * bx + by * by + bz * bz;
        int g = (int)PI[(long long)i * 3 + 2];
        float a = gd[g];
        float rb = Fi[19];
        float lim = rb + .12f;
        float d;
        if (r2 > lim * lim) {
            float db = sqrtf(r2) - rb;
            if (db > a) continue;
            d = db;
            if (db < .25f) d = prim(Fi, (int)PI[(long long)i * 3], (int)PI[(long long)i * 3 + 1], TB, px, py, pz);
        } else {
            d = prim(Fi, (int)PI[(long long)i * 3], (int)PI[(long long)i * 3 + 1], TB, px, py, pz);
        }
        float k = Fi[15];
        if (a >= BIG) {
            gd[g] = d; gi[g] = i;
        } else {
            if (d < a) gi[g] = i;
            float e = fabsf(a - d);
            if (e < k) {
                float h = (k - e) / k;
                gd[g] = fminf(a, d) - h * h * k * .25f;
            } else {
                gd[g] = fminf(a, d);
            }
        }
    }
    float D = BIG; long long w = -1;
    for (int g = 0; g < ng; g++) {
        float d = gd[g];
        if (d >= BIG) continue;
        const float* G = GF + (long long)g * 14;
        if (G[9] > 0) {
            float u = px * G[10] + py * G[11] + pz * G[12];
            float f1 = u * G[13]; f1 = fabsf(f1 - floorf(f1) - .5f) * 2;
            float f2 = u * G[13] * 2.37f + .31f; f2 = fabsf(f2 - floorf(f2) - .5f) * 2;
            float c = px * G[5] + py * G[6] + pz * G[7] - G[8] + G[9] * (f1 + .6f * f2 - .8f);
            if (c > d) d = c;
        }
        if (w < 0) { D = d; w = gi[g]; continue; }
        float k = G[0];
        if (k > 0) {
            float jx = px - G[1], jy = py - G[2], jz = pz - G[3];
            float u = sqrtf(jx * jx + jy * jy + jz * jz) / G[4];
            k = u < 1 ? k * (1 - u) : 0.f;
        }
        if (d < D) w = gi[g];
        float e = fabsf(D - d);
        if (k > 1e-4f && e < k) {
            float h = (k - e) / k;
            D = fminf(D, d) - h * h * k * .25f;
        } else {
            D = fminf(D, d);
        }
    }
    *wout = (int)w;
    return D;
}

__global__ void cone(const float* PF, const long long* PI, const float* TB, const float* GF, int ng,
                     float ex, float ey, float ez, const float* R, float f, float cx, float cy, float ox, float oy, float g,
                     int w, int h, int ts, const int* cnt, const short* lst, const float* z0g, const float* z1g,
                     int maxp, float* ts0out) {
    int nbix = blockIdx.x * blockDim.x + threadIdx.x;
    int nbjy = blockIdx.y * blockDim.y + threadIdx.y;
    int nbx = (w + 3) / 4, nby = (h + 3) / 4;
    if (nbix >= nbx || nbjy >= nby) return;
    int bi = nbix * 4, bj = nbjy * 4;
    int ty = min(bj + 1, h - 1) / ts;
    int tx = min(bi + 1, w - 1) / ts;
    int tw = (w + ts - 1) / ts;
    int n = cnt[ty * tw + tx];
    float outv = -1.f;
    if (n > 0) {
        const short* act = lst + ((long long)ty * tw + tx) * maxp;
        float gd[MAXG]; long long gi[MAXG];
        float X = ((bi + 4 * .5f) / g + ox - cx) / f, Y = ((bj + 4 * .5f) / g + oy - cy) / f;
        float d0 = X * R[0] + Y * R[3] + R[6];
        float d1 = X * R[1] + Y * R[4] + R[7];
        float d2 = X * R[2] + Y * R[5] + R[8];
        float ln = sqrtf(X * X + Y * Y + 1);
        float t = fmaxf(z0g[ty * tw + tx], .05f);
        float t1 = z1g[ty * tw + tx];
        float coneR = 4 * .72f / (f * g) * ln;
        int found = 0;
        for (int s = 0; s < 60; s++) {
            int wi;
            float d = mapd(ex + d0 * t, ey + d1 * t, ez + d2 * t, act, n, PF, PI, TB, GF, ng, gd, gi, &wi);
            if (d < coneR * t * 1.6f) { found = 1; break; }
            t += (d - coneR * t) * .72f / ln;
            if (t > t1) break;
        }
        if (found) outv = fmaxf(t - coneR * t * 1.5f, .05f);
    }
    ts0out[nbjy * nbx + nbix] = outv;
}

// hard shadow march toward the light; one thread per step-strided pixel, owns its step x step block
__global__ void castk(const float* Z, const short* W, const float* N, const float* PF, const long long* PI, const float* TB,
                      const float* GF, int ng,
                      float ex, float ey, float ez, const float* R, float f, float cx, float cy, float ox, float oy, float g,
                      float lx, float ly, float lz, float maxd, const unsigned char* skip, int step,
                      int w, int h, int nprims, unsigned char* S) {
    int ti = blockIdx.x * blockDim.x + threadIdx.x;
    int tj = blockIdx.y * blockDim.y + threadIdx.y;
    int nw = (w + step - 1) / step, nh = (h + step - 1) / step;
    if (ti >= nw || tj >= nh) return;
    int i = ti * step, j = tj * step;
    int idx = j * w + i;
    if (W[idx] < 0) return;
    float nx0 = N[idx * 3], ny0 = N[idx * 3 + 1], nz0 = N[idx * 3 + 2];
    float nl = nx0 * lx + ny0 * ly + nz0 * lz;
    if (nl < .02f) return;
    float X = ((i + .5f) / g + ox - cx) / f, Y = ((j + .5f) / g + oy - cy) / f;
    float t = Z[idx];
    float px = ex + (X * R[0] + Y * R[3] + R[6]) * t + nx0 * .014f;
    float py = ey + (X * R[1] + Y * R[4] + R[7]) * t + ny0 * .014f;
    float pz = ez + (X * R[2] + Y * R[5] + R[8]) * t + nz0 * .014f;
    short act[384];
    int n = 0;
    for (int q = 0; q < nprims; q++) {
        if (skip[q]) continue;
        const float* Fq = PF + (long long)q * 24;
        float a = Fq[16] - px, b = Fq[17] - py, c = Fq[18] - pz;
        float u = a * lx + b * ly + c * lz;
        float r = Fq[19];
        if (u < -r || u > maxd + r) continue;
        if (a * a + b * b + c * c - u * u > r * r) continue;
        if (n < 384) { act[n] = (short)q; n++; }
    }
    if (n == 0) return;
    float gd[MAXG]; long long gi[MAXG];
    float s = .02f;
    for (int m = 0; m < 36; m++) {
        int wi;
        float d = mapd(px + lx * s, py + ly * s, pz + lz * s, act, n, PF, PI, TB, GF, ng, gd, gi, &wi);
        if (d < .0025f) {
            for (int jj = j; jj < min(h, j + step); jj++)
                for (int ii = i; ii < min(w, i + step); ii++) S[jj * w + ii] = 1;
            break;
        }
        s += fmaxf(d * .8f, .008f);
        if (s > maxd) break;
    }
}

__global__ void march(const float* PF, const long long* PI, const float* TB, const float* GF, int ng,
                      float ex, float ey, float ez, const float* R, float f, float cx, float cy, float ox, float oy, float g,
                      int w, int h, int ts, const int* cnt, const short* lst, const float* z0g, const float* z1g,
                      int maxp, const float* ts0in,
                      float* Z, short* W, float* N, float* T, float* A, float* C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= w || j >= h) return;
    int nbix = i / 4, nbjy = j / 4;
    int nbx = (w + 3) / 4;
    float ts0 = ts0in[nbjy * nbx + nbix];
    int idx = j * w + i;
    if (ts0 < 0) return;
    int bi = nbix * 4, bj = nbjy * 4;
    int ty = min(bj + 1, h - 1) / ts;
    int tx = min(bi + 1, w - 1) / ts;
    int tw = (w + ts - 1) / ts;
    int n = cnt[ty * tw + tx];
    const short* act = lst + ((long long)ty * tw + tx) * maxp;
    float t1 = z1g[ty * tw + tx];
    float gd[MAXG]; long long gi[MAXG];
    float X = ((i + .5f) / g + ox - cx) / f, Y = ((j + .5f) / g + oy - cy) / f;
    float d0 = X * R[0] + Y * R[3] + R[6];
    float d1 = X * R[1] + Y * R[4] + R[7];
    float d2 = X * R[2] + Y * R[5] + R[8];
    float ln = sqrtf(X * X + Y * Y + 1);
    float t = ts0;
    float eps = .35f / (f * g);
    int hit = 0, wi = -1;
    float px = 0, py = 0, pz = 0;
    for (int s = 0; s < 70; s++) {
        px = ex + d0 * t; py = ey + d1 * t; pz = ez + d2 * t;
        float d = mapd(px, py, pz, act, n, PF, PI, TB, GF, ng, gd, gi, &wi);
        if (d < eps * t) { hit = 1; break; }
        t += fmaxf(d * .78f / ln, eps * t * .6f);
        if (t > t1) break;
    }
    if (!hit || wi < 0) return;
    Z[idx] = t; W[idx] = (short)wi;
    float e = fmaxf(.003f, 1.2f * t / (f * g));
    int w_;
    float a = mapd(px + e, py - e, pz - e, act, n, PF, PI, TB, GF, ng, gd, gi, &w_);
    float b = mapd(px - e, py - e, pz + e, act, n, PF, PI, TB, GF, ng, gd, gi, &w_);
    float c2 = mapd(px - e, py + e, pz - e, act, n, PF, PI, TB, GF, ng, gd, gi, &w_);
    float d = mapd(px + e, py + e, pz + e, act, n, PF, PI, TB, GF, ng, gd, gi, &w_);
    float nx = a - b - c2 + d, ny = -a - b + c2 + d, nz = -a + b - c2 + d;
    float q = sqrtf(nx * nx + ny * ny + nz * nz) + 1e-9f;
    nx /= q; ny /= q; nz /= q;
    N[idx * 3] = nx; N[idx * 3 + 1] = ny; N[idx * 3 + 2] = nz;
    const float* Fw = PF + (long long)wi * 24;
    float dx = px - Fw[0], dy = py - Fw[1], dz = pz - Fw[2];
    float x = dx * Fw[3] + dy * Fw[4] + dz * Fw[5];
    float y = dx * Fw[6] + dy * Fw[7] + dz * Fw[8];
    float z = dx * Fw[9] + dy * Fw[10] + dz * Fw[11];
    int tyw = (int)PI[(long long)wi * 3];
    T[idx] = (tyw == 0 || tyw == 4) ? y / Fw[12] : y;
    A[idx] = atan2f(z, x);
    if ((i & 1) == 0 && (j & 1) == 0) {
        float o = 0.f;
        for (int hh_i = 0; hh_i < 2; hh_i++) {
            float hh = hh_i == 0 ? .022f : .065f;
            float dd = mapd(px + nx * hh, py + ny * hh, pz + nz * hh, act, n, PF, PI, TB, GF, ng, gd, gi, &w_);
            o += fmaxf(0.f, hh - dd) / hh;
        }
        o = 1 - o / 2;
        C[idx] = o;
        if (i + 1 < w) C[idx + 1] = o;
        if (j + 1 < h) {
            C[idx + w] = o;
            if (i + 1 < w) C[idx + w + 1] = o;
        }
    }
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


def march_g(PF, PI, TB, GF, eye, R, f, cx, cy, ox, oy, g, w, h, ts, cnt, lst, z0, z1):
    """db.h3_sdf.march computed on the GPU; numpy in/out exactly like the numba version"""
    import cupy as cp
    maxp = lst.shape[-1]
    PF32 = cp.asarray(np.ascontiguousarray(PF, dtype=f32))
    PI64 = cp.asarray(np.ascontiguousarray(PI, dtype=np.int64))
    TB32 = cp.asarray(np.ascontiguousarray(TB, dtype=f32))
    GF32 = cp.asarray(np.ascontiguousarray(GF, dtype=f32))
    R32 = cp.asarray(np.ascontiguousarray(R, dtype=f32).ravel())
    cntg = cp.asarray(np.ascontiguousarray(cnt, dtype=np.int32))
    lstg = cp.asarray(np.ascontiguousarray(lst, dtype=np.int16))
    z0g = cp.asarray(np.ascontiguousarray(z0, dtype=f32))
    z1g = cp.asarray(np.ascontiguousarray(z1, dtype=f32))
    ng = GF.shape[0]
    eye = [np.float32(v) for v in eye]
    sc = lambda v: np.float32(v)
    m = _mod()
    nbx, nby = (w + 3) // 4, (h + 3) // 4
    ts0 = cp.empty((nby, nbx), f32)
    bx, by = 16, 16
    m.get_function('cone')(((nbx + bx - 1) // bx, (nby + by - 1) // by), (bx, by),
                           (PF32, PI64, TB32, GF32, np.int32(ng), eye[0], eye[1], eye[2], R32, sc(f), sc(cx), sc(cy),
                            sc(ox), sc(oy), sc(g), np.int32(w), np.int32(h), np.int32(ts), cntg, lstg, z0g, z1g, np.int32(maxp), ts0))
    Z = cp.zeros((h, w), f32); W = cp.full((h, w), -1, np.int16); N = cp.zeros((h, w, 3), f32)
    T = cp.zeros((h, w), f32); A = cp.zeros((h, w), f32); C = cp.ones((h, w), f32)
    m.get_function('march')(((w + bx - 1) // bx, (h + by - 1) // by), (bx, by),
                            (PF32, PI64, TB32, GF32, np.int32(ng), eye[0], eye[1], eye[2], R32, sc(f), sc(cx), sc(cy),
                             sc(ox), sc(oy), sc(g), np.int32(w), np.int32(h), np.int32(ts), cntg, lstg, z0g, z1g, np.int32(maxp), ts0,
                             Z, W, N, T, A, C))
    cp.cuda.Device(0).synchronize()
    return cp.asnumpy(Z), cp.asnumpy(W), cp.asnumpy(N), cp.asnumpy(T), cp.asnumpy(A), cp.asnumpy(C)


def cast_g(Z, W, N, PF, PI, TB, GF, eye, R, f, cx, cy, ox, oy, g, lx, ly, lz, maxd, skip, step):
    """db.h3_sdf.cast on the GPU: hard shadow mask toward the light, numpy in/out"""
    import cupy as cp
    h, w = Z.shape
    Zg = cp.asarray(np.ascontiguousarray(Z, dtype=f32))
    Wg = cp.asarray(np.ascontiguousarray(W, dtype=np.int16))
    Ng = cp.asarray(np.ascontiguousarray(N, dtype=f32))
    PF32 = cp.asarray(np.ascontiguousarray(PF, dtype=f32))
    PI64 = cp.asarray(np.ascontiguousarray(PI, dtype=np.int64))
    TB32 = cp.asarray(np.ascontiguousarray(TB, dtype=f32))
    GF32 = cp.asarray(np.ascontiguousarray(GF, dtype=f32))
    R32 = cp.asarray(np.ascontiguousarray(R, dtype=f32).ravel())
    sk = cp.asarray(np.ascontiguousarray(skip, dtype=np.uint8))
    S = cp.zeros((h, w), cp.uint8)
    ng = GF.shape[0]; nprims = PF.shape[0]
    eye = [np.float32(v) for v in eye]
    sc = lambda v: np.float32(v)
    nw, nh = (w + step - 1) // step, (h + step - 1) // step
    bx, by = 16, 16
    _mod().get_function('castk')(((nw + bx - 1) // bx, (nh + by - 1) // by), (bx, by),
                                 (Zg, Wg, Ng, PF32, PI64, TB32, GF32, np.int32(ng), eye[0], eye[1], eye[2], R32, sc(f), sc(cx), sc(cy),
                                  sc(ox), sc(oy), sc(g), sc(lx), sc(ly), sc(lz), sc(maxd), sk, np.int32(step), np.int32(w), np.int32(h), np.int32(nprims), S))
    cp.cuda.Device(0).synchronize()
    return cp.asnumpy(S)


def can_march(ng):
    """the kernel caps groups at MAXG; anything bigger stays on the numba path"""
    return ng <= 64


if __name__ == '__main__' and len(__import__('os').sys.argv) > 1:
    import os, sys, time
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    if sys.argv[1] == 'check':
        from db import gpu
        if not gpu.available():
            print('gpu: not available'); sys.exit(1)
        # synthetic but realistic clay: a few lofts/balls/eggs, one group, marched through a pinhole camera
        from db.h3_sdf import Clay, table, NT, NP, tile_lists, march as march_cpu
        c = Clay()
        r = np.random.default_rng(3)
        for i in range(6):
            a = r.normal(0, .4, 3); b = a + r.normal(0, .5, 3) + [0, 0, .8]
            R_ = table([(0, .09, .08, .085, .08), (.5, .12, .10, .11, .09), (1, .07, .065, .07, .06)])
            c.loft(a, b, (1, 0, 0), R_, 'body', 'part%d' % i, 'skin', k=.03)
        c.ball((0, 0, 1.6), (.2, .24, .2), 'body', 'head', 'skin')
        c.egg((.1, 0, 1.1), (0, 0, 1), (1, 0, 0), (.12, .3, .1), 'body', 'chest', 'skin', k=.02)
        c.pack()
        eye = np.array([0, -4, 1.0]); tg = np.array([0, 0, .9])
        fwd = tg - eye; fwd /= np.linalg.norm(fwd)
        rt = np.cross(fwd, [0, 0, 1.]); rt /= np.linalg.norm(rt); up = np.cross(rt, fwd)
        R = np.stack([rt, -up, fwd])
        f, cx, cy, ox, oy, g = 1500., 960., 540., 800., 400., 1.0
        w, h, ts = 320, 240, 10
        cnt, lst, z0, z1 = tile_lists(c.PF, np.ascontiguousarray(c.PI[:, 0]), len(c.PF), eye, R, f, cx, cy, ox, oy, g, w, h, ts, 72)
        ref = march_cpu(c.PF, c.PI, c.T3, c.GF, eye, R, f, cx, cy, ox, oy, g, w, h, ts, cnt, lst, z0, z1)
        out = march_g(c.PF, c.PI, c.T3, c.GF, eye, R, f, cx, cy, ox, oy, g, w, h, ts, cnt, lst, z0, z1)
        Zr, Wr, Nr, Tr, Ar, Cr = ref; Z, W, N, T, A, C = out
        print('hits cpu %d gpu %d' % ((Wr >= 0).sum(), (W >= 0).sum()))
        both = (Wr >= 0) & (W >= 0)
        agree = (W[both] == Wr[both]).mean() if both.sum() else 1.
        zd = np.abs(Z[both] - Zr[both]) / np.maximum(Zr[both], 1e-6) if both.sum() else np.array([0])
        print('prim agree %.4f  Z rel max %.2e  N max %.2e  C max %.2e' % (agree, zd.max(), np.abs(N[both] - Nr[both]).max() if both.sum() else 0, np.abs(C - Cr).max()))
        ok = (Wr >= 0).sum() == (W >= 0).sum() and agree > .98 and zd.max() < 1e-2
        def bench(fn, n=5, warmup=1):
            for _ in range(warmup): fn()
            t = time.perf_counter()
            for _ in range(n): fn()
            return (time.perf_counter() - t) / n
        tc = bench(lambda: march_cpu(c.PF, c.PI, c.T3, c.GF, eye, R, f, cx, cy, ox, oy, g, w, h, ts, cnt, lst, z0, z1))
        tg = bench(lambda: march_g(c.PF, c.PI, c.T3, c.GF, eye, R, f, cx, cy, ox, oy, g, w, h, ts, cnt, lst, z0, z1))
        print('cpu %.1f ms gpu %.1f ms speedup %.1fx' % (tc * 1e3, tg * 1e3, tc / tg))
        print('OK' if ok else 'FAIL')
        sys.exit(0 if ok else 1)
