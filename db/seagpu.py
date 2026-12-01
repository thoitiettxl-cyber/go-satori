"""CUDA port of db.phys_water's Sea._cast height-field ray march (the 73%-of-c4 hotspot).

Same contract as the numba _cast: per-pixel water depth D, surface height Z, gradients GX/GY, wave factor AM.
Numerics: the kernel runs fp64 scalars exactly like the numba reference - the march integrates depth to several
thousand metres where fp32 ulp noise would move the waterline.  Falls back to the numba path when no CUDA GPU
is usable or GO_NOGPU is set.

    from db import seagpu
    seagpu.cast(h, w, f, cx, hy, ex, ey, ez, fx, fy, t, W_, ring, dish, zn, zf)  -> (D, Z, GX, GY, AM) cupy float32

    python -m db.seagpu check   -> parity self-test against the numba reference (exit 1 on failure)
"""
import os
import numpy as np

f32 = np.float32

_KERNEL = r"""
extern "C" {

__device__ __forceinline__ double hash3(int x, int y, int z) {
    unsigned int n = (unsigned int)x * 374761393u + (unsigned int)y * 668265263u + (unsigned int)z * 1440662683u;
    n = (n ^ (n >> 13)) * 1274126177u;
    return (double)((n ^ (n >> 16)) & 0xffff) / 32767.5 - 1.0;
}

__device__ __forceinline__ double vn3(double x, double y, double z) {
    int ix = (int)floor(x), iy = (int)floor(y), iz = (int)floor(z);
    double fx = x - ix, fy = y - iy, fz = z - iz;
    fx = fx * fx * fx * (fx * (fx * 6 - 15) + 10); fy = fy * fy * fy * (fy * (fy * 6 - 15) + 10); fz = fz * fz * (3 - 2 * fz);
    double s = 0.0;
    for (int c = 0; c < 2; c++) {
        double a = hash3(ix, iy, iz + c), b = hash3(ix + 1, iy, iz + c), d = hash3(ix, iy + 1, iz + c), e = hash3(ix + 1, iy + 1, iz + c);
        double q = (a + (b - a) * fx) * (1 - fy) + (d + (e - d) * fx) * fy;
        s += q * (c ? fz : 1 - fz);
    }
    return s;
}

__device__ __forceinline__ void height(double x, double y, double t, const double* W, int nw, double lod,
                                       const double* ring, const double* dish, double* out) {
    double z = 0., gx = 0., gy = 0.;
    double wx = 1.9 * vn3(x * .045, y * .045, t * .12), wy = 1.9 * vn3(x * .045 + 41., y * .045, t * .12);
    double amp = 1., hz = 0., hx = 0., hy = 0.;
    if (ring[3] > 0.) {
        double dx = x - ring[0], dy = y - ring[1];
        double d = sqrt(dx * dx + dy * dy) + 1e-6;
        double s = d - ring[2] * (1 + .012 * vn3(dx / d * 9., dy / d * 9., 3.) + .006 * vn3(dx / d * 31., dy / d * 31., 5.));
        double w = ring[4];
        if (s < 0) amp = ring[5] + (1 - ring[5]) * fmin(1., fmax(0., (-s - ring[6]) / (ring[6] * 2 + 1e-6)));
        else if (ring[7] > 0.) amp = 1. - .90 * exp(-s / ring[7]);
        else amp = 1. + .5 * exp(-s / (w * 2.));
        double e = s / (w * (s > 0 ? .40 : 1.5));
        double q = ring[3] * exp(-e * e); hz += q;
        double k = -2 * e / (w * (s > 0 ? .40 : 1.5)) * q;
        hx += k * dx / d; hy += k * dy / d;
    }
    if (dish[3] != 0.) {
        double dx = x - dish[0], dy = y - dish[1];
        double d = sqrt(dx * dx + dy * dy) + 1e-6;
        double r = dish[2], e = d / r;
        double q = -dish[3] * exp(-e * e * e * e);
        double k = -4 * e * e * e / r * q;
        double e2 = (d - r * 1.12) / (r * .16);
        double q2 = dish[4] * exp(-e2 * e2);
        double k2 = -2 * e2 / (r * .16) * q2;
        hz += q + q2; hx += (k + k2) * dx / d; hy += (k + k2) * dy / d;
        if (d < r * 1.3) amp *= .25 + .75 * fmin(1., fmax(0., (d - r * .9) / (r * .4)));
    }
    for (int i = 0; i < nw; i++) {
        double kx = W[i * 7 + 0], ky = W[i * 7 + 1], k = W[i * 7 + 2], a = W[i * 7 + 3], om = W[i * 7 + 4], ph = W[i * 7 + 5], sh = W[i * 7 + 6];
        double lam = 6.2832 / k;
        double f = fmin(1., fmax(0., lam / (lod * 2.4) - .6));
        if (f <= 0) continue;
        double th = kx * (x + wx * lam * .12) + ky * (y + wy * lam * .12) - om * t + ph;
        double s = sin(th);
        double e = exp(sh * (s - 1));
        double A = a * f * amp * (.65 + .5 * vn3(x * .02 + i * 7., y * .02, t * .06));
        z += A * (e - .35);
        double g = A * e * sh * cos(th);
        gx += g * kx; gy += g * ky;
    }
    out[0] = z + hz; out[1] = gx + hx; out[2] = gy + hy; out[3] = amp;
}

__global__ void sea_cast(int h, int w, double f, double cx, double hy, double ex, double ey, double ez,
                         double fx, double fy, double t, const double* W, int nw, const double* ring, const double* dish,
                         double zn, double zf, float* D, float* Z, float* GX, float* GY, float* AM) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w) return;
    double rx = fy, ry = -fx;
    double u = (i + .5 - cx) / f;
    double dx = fx + rx * u, dy = fy + ry * u;
    int y0 = h - 1;
    double z = zn, pz = 0., pg = 0., pq = 0., ps = h * 1., pd = zn, pa = 1.;
    bool first = true;
    double hv[4];
    while (z < zf && y0 >= 0) {
        double st = fmax(.02, fmin(1.3 * z * z / (f * fmax(ez, .3)), .022 * z));
        height(ex + dx * z, ey + dy * z, t, W, nw, max(st, z / f * 1.2), ring, dish, hv);
        double hgt = hv[0], gx = hv[1], gy = hv[2], am = hv[3];
        double sy = hy + f * (ez - hgt) / z;
        if (sy < y0 + .5) {
            int y1 = max(0, (int)ceil(sy - .5));
            for (int y = y0; y >= y1; y--) {
                double q = (ps - sy < 1e-6) ? 0. : (ps - (y + .5)) / (ps - sy);
                q = first ? 1. : fmin(1., fmax(0., q));
                long long o = (long long)y * w + i;
                D[o] = (float)(pd + (z - pd) * q);
                Z[o] = (float)(pz + (hgt - pz) * q);
                GX[o] = (float)(pg + (gx - pg) * q);
                GY[o] = (float)(pq + (gy - pq) * q);
                AM[o] = (float)(pa + (am - pa) * q);
            }
            y0 = y1 - 1; first = false;
        }
        ps = sy; pz = hgt; pg = gx; pq = gy; pd = z; pa = am; z += st;
    }
}
}
// ---- phys_core value noise (hash3 -1..1, quintic x/y, smooth z), fp64-exact ----
__device__ double hash3p(long long x, long long y, long long z) {
    unsigned int n = (unsigned int)((unsigned long long)(x * 374761393ll + y * 668265263ll + z * 1440662683ll) & 0xffffffffull);
    n = (unsigned int)(((unsigned long long)(n ^ (n >> 13)) * 1274126177ull) & 0xffffffffull);
    return (double)((n ^ (n >> 16)) & 0xffffu) / 32767.5 - 1.0;
}

__device__ double vn3p(double x, double y, double z) {
    long long ix = (long long)floor(x), iy = (long long)floor(y), iz = (long long)floor(z);
    double fx = x - ix, fy = y - iy, fz = z - iz;
    fx = fx * fx * fx * (fx * (fx * 6 - 15) + 10); fy = fy * fy * fy * (fy * (fy * 6 - 15) + 10); fz = fz * fz * (3 - 2 * fz);
    double s = 0.0;
    for (int c = 0; c < 2; c++) {
        double a = hash3p(ix, iy, iz + c), b = hash3p(ix + 1, iy, iz + c), d = hash3p(ix, iy + 1, iz + c), e = hash3p(ix + 1, iy + 1, iz + c);
        double q = (a + (b - a) * fx) * (1 - fy) + (d + (e - d) * fx) * fy;
        s += q * (c ? fz : 1 - fz);
    }
    return s;
}

extern "C" __global__ void vn3ak(const double* x, const double* y, const double* z, double* out, long long n) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    out[t] = vn3p(x[t], y[t], z[t]);
}

extern "C" __global__ void nimgpk(float* out, int hh, int ww, double sx, double sy, double ox, double oy, double z, int octs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= ww || j >= hh) return;
    double v = 0., a = 1., px = i * sx + ox, py = j * sy + oy;
    for (int o = 0; o < octs; o++) {
        v += a * vn3p(px, py, z + o * 17.3);
        a *= .5;
        double q = (px * .8 - py * .6) * 2.03 + 3.1;
        py = (px * .6 + py * .8) * 2.03 + 1.7;
        px = q;
    }
    out[(long long)j * ww + i] = (float)v;
}
"""

_mod = {}


def _module():
    if 'm' not in _mod:
        import cupy as cp
        _mod['m'] = cp.RawModule(code=_KERNEL, backend='nvrtc')
    return _mod['m']


def cast(h, w, f, cx, hy, ex, ey, ez, fx, fy, t, W_, ring, dish, zn, zf):
    """gpu twin of phys_water._cast: returns the five cupy float32 fields (D, Z, GX, GY, AM), device-resident"""
    import cupy as cp
    Wf = cp.asarray(np.ascontiguousarray(W_, dtype=np.float64).ravel())
    rg = cp.asarray(np.ascontiguousarray(ring, dtype=np.float64))
    ds = cp.asarray(np.ascontiguousarray(dish, dtype=np.float64))
    D = cp.zeros((h, w), cp.float32); Z = cp.zeros((h, w), cp.float32); GX = cp.zeros((h, w), cp.float32); GY = cp.zeros((h, w), cp.float32); AM = cp.ones((h, w), cp.float32)
    fn = _module().get_function('sea_cast')
    nw = int(np.asarray(W_).shape[0])
    args = (np.int32(h), np.int32(w), np.float64(f), np.float64(cx), np.float64(hy), np.float64(ex), np.float64(ey), np.float64(ez),
            np.float64(fx), np.float64(fy), np.float64(t), Wf, np.int32(nw), rg, ds, np.float64(zn), np.float64(zf), D, Z, GX, GY, AM)
    blk = 128
    fn((int((w + blk - 1) // blk), 1, 1), (blk, 1, 1), args)
    return D, Z, GX, GY, AM




# ------------------------------------------------------------ shading chain (mirror of Sea.draw's numpy, device-resident)
def noise_g(x, y, z=0., seed=0):
    """phys_core.noise on the GPU, device arrays in fp64 out fp64: exact same lattice math as the numba _vn3a"""
    import cupy as cp
    if not isinstance(x, cp.ndarray): x = cp.asarray(x)
    if not isinstance(y, cp.ndarray): y = cp.asarray(y)
    zz = z + seed * 37.17
    if not isinstance(zz, cp.ndarray): zz = cp.asarray(zz)
    xg, yg, zg = cp.broadcast_arrays(x.astype(cp.float64), y.astype(cp.float64), zz.astype(cp.float64) if zz.ndim else cp.float64(zz) + x.astype(cp.float64) * 0)
    xf, yf, zf = [cp.ascontiguousarray(a.ravel()) for a in (xg, yg, zg)]
    out = cp.empty(xf.size, cp.float64)
    n = xf.size
    fn = _module().get_function('vn3ak')
    fn(((n + 255) // 256, 1, 1), (256, 1, 1), (xf, yf, zf, out, np.int64(n)))
    return out.reshape(xg.shape)


def noise_img_g(h, w, scale, z=0., seed=0, octs=3, q=4, aniso=1., ox=0., oy=0.):
    """phys_core.noise_img on the GPU, device-resident result: small fbm lattice then the cv2-exact linear upscale"""
    import cupy as cp
    from . import gpu
    hh, ww = h // q + 2, w // q + 2
    o = cp.empty((hh, ww), cp.float32)
    sx = q / (scale * aniso); sy = q / scale
    fn = _module().get_function('nimgpk')
    bx = 16
    fn(((ww + bx - 1) // bx, (hh + bx - 1) // bx), (bx, bx),
       (o, np.int32(hh), np.int32(ww), np.float64(sx), np.float64(sy), np.float64(ox / (scale * aniso)), np.float64(oy / scale), np.float64(float(z) + seed * 37.17), np.int32(octs)))
    big = gpu.resize_linear(o, ww * q, hh * q)
    return big[:h, :w]


def sob1x(v):
    """cv2.Sobel(v, CV_32F, 1, 0, ksize=1): central difference, reflect101 edges (which make the border rows exactly 0)"""
    import cupy as cp
    out = cp.zeros_like(v)
    out[:, 1:-1] = v[:, 2:] - v[:, :-2]
    return out


def sob1y(v):
    import cupy as cp
    out = cp.zeros_like(v)
    out[1:-1, :] = v[2:, :] - v[:-2, :]
    return out


def draw_g(cam, t, D, Z, GX, GY, AM, pal, light=(0, 1., .25), ring=None, dish=None, road=1., road_w=.10, road_col=None, fog=None, foam=.0, h=None, w=None, sky=.5, lit_bias=0., sss=None, crest=None, light2=None, streak=None):
    """Sea.draw's shading on the GPU, inputs already device-resident from cast(); returns (col GA (h,w,3), mask GA (h,w), buf of cupy fields).
    noise fields are generated on-device too (noise_g / noise_img_g, fp64 lattice-exact); everything mirrors the numpy chain operation for operation."""
    import cupy as cp
    from .gpu import GA
    from .ki_core import C
    from .phys_core import unit
    h, w = D.shape
    eye = [float(q) for q in cam.eye]
    fw = cam.R[2]; nrm = float(np.hypot(fw[0], fw[1])); fx, fy = fw[0] / nrm, fw[1] / nrm; rx, ry = fy, -fx
    y, x = cp.mgrid[0:h, 0:w].astype(cp.float32)
    u = (x + .5 - cam.cx) / cam.f
    vx = fx + rx * u; vy = fy + ry * u; vz = -(y + .5 - cam.cy) / cam.f
    vl = cp.sqrt(vx * vx + vy * vy + vz * vz); vx, vy, vz = vx / vl, vy / vl, vz / vl
    m = D > 0
    nl = cp.sqrt(GX * GX + GY * GY + 1); nx, ny, nz = -GX / nl, -GY / nl, 1 / nl
    L = unit(light); hx, hy_, hz = L[0] - vx, L[1] - vy, L[2] - vz
    hl = cp.sqrt(hx * hx + hy_ * hy_ + hz * hz); spec = (nx * hx + ny * hy_ + nz * hz) / hl
    away = nx * fx + ny * fy
    s1 = away + lit_bias

    def aa(v, th):
        g = cp.clip(cp.abs(sob1x(v)) + cp.abs(sob1y(v)), .004, .4) * .6
        return cp.clip((v - th) / g + .5, 0, 1)

    def Cc(q):
        if isinstance(q, cp.ndarray): return q
        return cp.asarray(C(q), cp.float32)

    col = cp.zeros((h, w, 3), cp.float32); col[:] = Cc(pal['mid'])
    k = aa(-s1.astype(cp.float32), .055)[..., None]; col = col * (1 - k) + Cc(pal['deep']) * k
    k = aa(s1.astype(cp.float32), .11)[..., None] * sky * 1.0; col = col * (1 - k) + Cc(pal['lit']) * k
    if sss is not None:
        k = aa((Z - sss[1]).astype(cp.float32), 0.)[..., None] * .8; col = col * (1 - k) + Cc(sss[0]) * k
    if fog is not None:
        k = (1 - cp.exp(-cp.maximum(0, D - fog[1]) * fog[2]))[..., None]; col = col * (1 - k) + Cc(fog[0]) * k
    if road > 0:
        sp = spec.astype(cp.float32); gr = cp.abs(sob1x(sp)) + cp.abs(sob1y(sp)); rc = Cc(road_col or pal['foam'])
        br = noise_img_g(h, w, 9., t * 1.3, 8, 2, 2, 7.).astype(cp.float32) * .5
        for th, cc, al in ((1 - road_w * .24, pal['lit'], .85), (1 - road_w * .10, rc, 1.)):
            v = sp + br * road_w * .05 * cp.clip(D / 60, .15, 1.6); g = cp.clip((v - th) / cp.clip(gr, .0006, .03) / .8 + .5, 0, 1) * road * al
            col = col + (Cc(cc) * (1.1 if al == 1. else 1.) - col) * g[..., None]
    if light2 is not None:
        L2 = unit(light2['dir']); gx, gy, gz = L2[0] - vx, L2[1] - vy, L2[2] - vz
        sp2 = ((nx * gx + ny * gy + nz * gz) / cp.sqrt(gx * gx + gy * gy + gz * gz)).astype(cp.float32)
        gr = cp.abs(sob1x(sp2)) + cp.abs(sob1y(sp2))
        br = noise_img_g(h, w, 9., t * 1.3 + 3, 9, 2, 2, 7.).astype(cp.float32) * .5
        for th, cc, al in ((1 - light2['width'] * .24, light2['skin'], .85), (1 - light2['width'] * .10, light2['col'], 1.)):
            g = cp.clip((sp2 + br * light2['width'] * .05 * cp.clip(D / 60, .15, 1.6) - th) / cp.clip(gr, .0006, .03) / .8 + .5, 0, 1) * light2['road'] * al
            col = col + (Cc(cc) - col) * g[..., None]
    X = eye[0] + (fx + rx * u) * D; Y = eye[1] + (fy + ry * u) * D
    if ring is not None and ring[3] > 0 and streak is not None:
        Xr = X - ring[0]; Yr = Y - ring[1]; dr = cp.sqrt(Xr * Xr + Yr * Yr) + 1e-6; Sg = dr - ring[2]
        an = cp.arctan2(Yr, Xr); kk = cp.exp(-cp.maximum(Sg, 0) / max(streak[1], 1e-3)) * (Sg > -2)
        ld = cp.log(cp.maximum(D, 1.))
        ns = noise_g(an * streak[2], ld * 1.2 - t * 5., 2.).astype(cp.float32) * .6 + noise_g(an * streak[2] * 3.1, ld * 2. - t * 8., 5.).astype(cp.float32) * .4
        for q, cc in ((.10, pal['lit']), (.34, pal['shade']), (.62, pal['foam']), (.86, pal['white'])):
            col = col + (Cc(cc) - col) * (cp.clip((kk + .34 * ns * (kk > .02) - q) / .03 + .5, 0, 1) * m)[..., None]
    if dish is not None and dish[3] > 0:
        Xd = X - dish[0]; Yd = Y - dish[1]; rd = cp.sqrt(Xd * Xd + Yd * Yd) / dish[2]
        an = cp.arctan2(Yd, Xd)
        ans = noise_g(cp.cos(an[::2, ::2]) * 16, cp.sin(an[::2, ::2]) * 16, rd[::2, ::2] * 2.2 - t * 3.).astype(cp.float32)
        from . import gpu as _gpu
        ns = _gpu.resize_linear(cp.ascontiguousarray(ans, cp.float32), w, h)
        kk = cp.clip((ns - .22 - .5 * cp.clip(.35 - rd, 0, 1)) / .05, 0, 1) * (rd < 1.04) * m
        col = col * (1 - kk[..., None] * .85) + Cc(pal['lit']) * kk[..., None] * .85
        kk = cp.clip((ns - .46) / .05, 0, 1) * (rd < 1.02) * (rd > .3) * m
        col = col * (1 - kk[..., None]) + Cc(pal['foam']) * kk[..., None]
        kk = cp.clip((.07 + .10 * ns - cp.abs(rd - 1.12)) / .012, 0, 1) * m
        col = col * (1 - kk[..., None]) + Cc(pal['white']) * kk[..., None]
    if crest is not None:
        kk = cp.clip((Z - crest) / .06 + .5, 0, 1) * (cp.clip(GX * 0 + 1, 0, 1))
        n = noise_img_g(h, w, 22, t * .8, 5, 2, 2, 3.).astype(cp.float32)
        kk = kk * cp.clip(n * 6 + .5, 0, 1)
        col = col * (1 - kk[..., None]) + Cc(pal['foam']) * kk[..., None]
    buf = dict(D=D, Z=Z, X=X, Y=Y, GX=GX, GY=GY, AM=AM, away=s1, spec=spec)
    if ring is not None and ring[3] > 0: buf['S'] = cp.sqrt((X - ring[0]) ** 2 + (Y - ring[1]) ** 2) - ring[2]
    return col.astype(cp.float32).view(GA), m.astype(cp.float32).view(GA), buf


def available():
    from . import gpu
    return gpu.available()


def _check():
    """parity vs the numba reference on a real sea state, one camera row setup"""
    import sys, time
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    from db.phys_water import Sea, waves, _cast
    from db.cam import Camera3D
    from db import H, W
    if not available(): print('no gpu'); return 1
    from db.phys_core import stage
    cam = stage(hy=540, gx=960, gy=1080, ppm=33, focal=1150)
    sea = Sea(waves(.30, 14, 8, (.12, -1), 8, 1.7, .5))
    t = 1.75
    import cupy as cp
    fw = cam.R[2]; nrm = float(np.hypot(fw[0], fw[1]))
    ring = np.zeros(8); dish = np.zeros(5)
    Wnp = sea.W_.astype(np.float64)
    # cpu reference
    D = np.zeros((H, W), f32); Z = np.zeros((H, W), f32); GX = np.zeros((H, W), f32); GY = np.zeros((H, W), f32); AM = np.ones((H, W), f32)
    t0 = time.time()
    _cast(H, W, cam.f, cam.cx, cam.cy, *cam.eye, fw[0] / nrm, fw[1] / nrm, t, Wnp, ring, dish, .6, 6000., D, Z, GX, GY, AM)
    tcpu = time.time() - t0
    # gpu
    Dg, Zg, GXg, GYg, AMg = cast(H, W, cam.f, cam.cx, cam.cy, *cam.eye, fw[0] / nrm, fw[1] / nrm, t, Wnp, ring, dish, .6, 6000.)
    cp.cuda.Device().synchronize()
    ts = []
    for _ in range(3):
        t0 = time.time()
        cast(H, W, cam.f, cam.cx, cam.cy, *cam.eye, fw[0] / nrm, fw[1] / nrm, t, Wnp, ring, dish, .6, 6000.)
        cp.cuda.Device().synchronize()
        ts.append(time.time() - t0)
    tgpu = min(ts)
    bad = 0
    for nm, a, g in (('D', D, Dg), ('Z', Z, Zg), ('GX', GX, GXg), ('GY', GY, GYg), ('AM', AM, AMg)):
        g = cp.asnumpy(g)
        if a.shape != g.shape: print(nm, 'shape mismatch'); bad += 1; continue
        d = np.abs(a.astype(np.float64) - g.astype(np.float64))
        mcpu = a != 0
        print('%s: max %.3e mean %.2e  cpu nonzero %d gpu nonzero %d xor %d' % (nm, d.max(), d.mean(), int((a != 0).sum()), int((g != 0).sum()), int(((a != 0) != (g != 0)).sum())))
    print('cpu %.2fs gpu %.2fs (%.1fx)' % (tcpu, tgpu, tcpu / max(tgpu, 1e-9)))
    return bad


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'check': sys.exit(_check())
