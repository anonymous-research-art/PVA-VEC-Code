"""
Minimal offline ray tracer for the manuscript figures (numpy + numba, no GPU or 3-D library needed).

Scenes are built from oriented boxes, spheres, capsules, capped cylinders and a textured ground rectangle.
Lighting is one soft-shadowed sun plus a sky dome sampled with distance-limited ambient occlusion, which
gives the matte look of an architectural model. Unlit translucent capsules and triangles (sensor rays,
view frusta) are alpha-composited in depth order in front of the first opaque hit.

    sc = Scene(); m = sc.mat("#e9e6df"); sc.box((0, 0, 0), (1, 1, 2), m)
    cam = Camera(eye, target, fov=30, size=(1200, 900))
    rgb, depth = render(sc, cam)

`Camera.project` maps world points to pixels so that vector overlays can be registered on the render.
"""
import math

import numpy as np
from numba import njit, prange

EPS = 1e-4
INF = 1e30


def srgb_to_lin(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def hex_lin(h):
    h = h.lstrip("#")
    return srgb_to_lin(np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0)


def _rgb(c):
    return hex_lin(c) if isinstance(c, str) else np.asarray(c, dtype=np.float64)


# ------------------------------------------------------------------------------------------ scene
class Scene:
    def __init__(self):
        self.mats, self.boxes, self.sph, self.caps, self.cyls = [], [], [], [], []
        self.tcaps, self.ttris = [], []
        self.ground = None
        self.light = dict(sun_dir=(-0.45, -0.55, 0.70), sun_col=(1.0, 0.96, 0.90), sun_int=0.95, sun_ang=0.045,
                          sky_zen=(0.70, 0.80, 0.98), sky_hor=(0.95, 0.96, 1.0), sky_int=0.50,
                          bounce=(0.30, 0.29, 0.27), ao_dist=3.0, exposure=1.0, bg=(1.0, 1.0, 1.0))

    # materials: albedo (linear), emis = unlit share, spec = highlight strength,
    # kind 0 plain, 1 building facade (window bands), 2 roof with parapet rim
    def mat(self, color, emis=0.0, spec=0.0, kind=0, p0=0.0, p1=0.0):
        self.mats.append([*_rgb(color), emis, spec, float(kind), p0, p1])
        return len(self.mats) - 1

    def obox(self, center, half, mat, yaw=0.0, R=None):
        if R is None:
            c, s = math.cos(yaw), math.sin(yaw)
            R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        R = np.asarray(R, dtype=np.float64)
        self.boxes.append([*center, *half, *R[:, 0], *R[:, 1], *R[:, 2], float(mat)])

    def box(self, lo, hi, mat):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        self.obox((lo + hi) / 2, (hi - lo) / 2, mat)

    def sphere(self, c, r, mat):
        self.sph.append([*c, r, float(mat)])

    def capsule(self, a, b, r, mat):
        self.caps.append([*a, *b, r, float(mat)])

    def cylinder(self, a, b, r, mat):
        self.cyls.append([*a, *b, r, float(mat)])

    def tube(self, pts, r, mat, min_seg=1e-4):
        pts = np.asarray(pts, dtype=np.float64)
        last = pts[0]
        for p in pts[1:]:
            if np.linalg.norm(p - last) >= min_seg:
                self.capsule(last, p, r, mat)
                last = p

    def tcapsule(self, a, b, r, color, alpha):
        self.tcaps.append([*a, *b, r, *_rgb(color), alpha])

    def ttri(self, p0, p1, p2, color, alpha):
        self.ttris.append([*p0, *p1, *p2, *_rgb(color), alpha])

    def set_ground(self, tex_srgb, x0, x1, y0, y1, emis=0.0, spec=0.0):
        """Ground rectangle at z = 0. tex_srgb[i, j] is the colour at x = x0 + i dx, y = y0 + j dy."""
        self.ground = dict(tex=np.ascontiguousarray(srgb_to_lin(tex_srgb[..., :3])), ext=(x0, x1, y0, y1),
                           emis=emis, spec=spec)

    def arrays(self):
        def arr(lst, w):
            return np.array(lst, dtype=np.float64).reshape(-1, w) if lst else np.zeros((0, w))
        caps = arr(self.caps, 8)
        # capsule chunks with bounding boxes (the path tubes are the bulk of the primitives)
        n = len(caps)
        if n:
            mid = 0.5 * (caps[:, :3] + caps[:, 3:6])
            order = np.lexsort((np.arange(n),))        # keep insertion order: tubes are spatially coherent
            caps = caps[order]
            mid = mid[order]
        cs = 8
        nch = (n + cs - 1) // cs
        chunks = np.zeros((nch, 8))
        for k in range(nch):
            c = caps[k * cs:(k + 1) * cs]
            r = c[:, 6:7]
            lo = np.minimum(c[:, :3] - r, c[:, 3:6] - r).min(0)
            hi = np.maximum(c[:, :3] + r, c[:, 3:6] + r).max(0)
            chunks[k] = [*lo, *hi, k * cs, min((k + 1) * cs, n)]
        g = self.ground
        if g is None:
            gtex, gext, gpar = np.zeros((2, 2, 3)), np.array([0.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0])
        else:
            gtex, gext, gpar = g["tex"], np.array(g["ext"], dtype=np.float64), np.array([1.0, g["emis"], g["spec"]])
        L = self.light
        sd = np.array(L["sun_dir"], dtype=np.float64)
        sd /= np.linalg.norm(sd)
        lp = np.array([*sd, *(np.array(L["sun_col"]) * L["sun_int"]), L["sun_ang"],
                       *(np.array(L["sky_zen"]) * L["sky_int"]), *(np.array(L["sky_hor"]) * L["sky_int"]),
                       *L["bounce"], L["ao_dist"], L["exposure"], *L["bg"]], dtype=np.float64)
        return (arr(self.mats, 8), arr(self.boxes, 16), arr(self.sph, 5), caps, chunks, arr(self.cyls, 8),
                arr(self.tcaps, 11), arr(self.ttris, 13), gtex, gext, gpar, lp)


class Camera:
    def __init__(self, eye, target, fov=35.0, size=(1200, 800), up=(0, 0, 1), ortho=None):
        """fov: vertical field of view in degrees. ortho: if given, the visible height in world units."""
        self.eye, self.target = np.asarray(eye, float), np.asarray(target, float)
        self.w, self.h = int(size[0]), int(size[1])
        f = self.target - self.eye
        f /= np.linalg.norm(f)
        r = np.cross(f, np.asarray(up, float))
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        self.f, self.r, self.u = f, r, u
        self.ortho = ortho
        self.th = math.tan(math.radians(fov) / 2)

    def pack(self):
        return np.array([*self.eye, *self.f, *self.r, *self.u, self.th, self.w, self.h,
                         0.0 if self.ortho is None else self.ortho], dtype=np.float64)

    def project(self, P):
        """World points (..., 3) -> pixel x, pixel y (origin top-left), depth along the view axis."""
        P = np.asarray(P, dtype=np.float64)
        d = P - self.eye
        z = d @ self.f
        x, y = d @ self.r, d @ self.u
        if self.ortho is None:
            sx, sy = x / (z * self.th), y / (z * self.th)
        else:
            sx, sy = x / (self.ortho / 2), y / (self.ortho / 2)
        px = (sx * self.h / 2) + self.w / 2
        py = self.h / 2 - sy * self.h / 2
        return px, py, z


# ------------------------------------------------------------------------------------------ intersections
@njit(cache=True, fastmath=True)
def _hit_box(ox, oy, oz, dx, dy, dz, B, i):
    px, py, pz = ox - B[i, 0], oy - B[i, 1], oz - B[i, 2]
    tmin, tmax = -INF, INF
    ax, sg = 0, 1.0
    for k in range(3):
        a0, a1, a2 = B[i, 6 + 3 * k], B[i, 7 + 3 * k], B[i, 8 + 3 * k]
        o = px * a0 + py * a1 + pz * a2
        d = dx * a0 + dy * a1 + dz * a2
        h = B[i, 3 + k]
        if abs(d) < 1e-12:
            if abs(o) > h:
                return -1.0, 0, 1.0
        else:
            t1, t2 = (-h - o) / d, (h - o) / d
            s = -1.0
            if t1 > t2:
                t1, t2 = t2, t1
                s = 1.0
            if t1 > tmin:
                tmin, ax, sg = t1, k, s
            if t2 < tmax:
                tmax = t2
            if tmin > tmax:
                return -1.0, 0, 1.0
    if tmax < EPS:
        return -1.0, 0, 1.0
    if tmin < EPS:            # origin inside the box
        return EPS, ax, sg
    return tmin, ax, sg


@njit(cache=True, fastmath=True)
def _hit_sphere(ox, oy, oz, dx, dy, dz, cx, cy, cz, r):
    px, py, pz = ox - cx, oy - cy, oz - cz
    b = px * dx + py * dy + pz * dz
    c = px * px + py * py + pz * pz - r * r
    h = b * b - c
    if h < 0.0:
        return -1.0
    h = math.sqrt(h)
    t = -b - h
    if t > EPS:
        return t
    t = -b + h
    return t if t > EPS else -1.0


@njit(cache=True, fastmath=True)
def _hit_capsule(ox, oy, oz, dx, dy, dz, C, i):
    ax, ay, az = C[i, 0], C[i, 1], C[i, 2]
    bax, bay, baz = C[i, 3] - ax, C[i, 4] - ay, C[i, 5] - az
    r = C[i, 6]
    oax, oay, oaz = ox - ax, oy - ay, oz - az
    baba = bax * bax + bay * bay + baz * baz
    bard = bax * dx + bay * dy + baz * dz
    baoa = bax * oax + bay * oay + baz * oaz
    rdoa = dx * oax + dy * oay + dz * oaz
    oaoa = oax * oax + oay * oay + oaz * oaz
    a = baba - bard * bard
    b = baba * rdoa - baoa * bard
    c = baba * oaoa - baoa * baoa - r * r * baba
    h = b * b - a * c
    if h >= 0.0 and a > 1e-14:
        t = (-b - math.sqrt(h)) / a
        y = baoa + t * bard
        if 0.0 < y < baba:
            return t if t > EPS else -1.0
        if y <= 0.0:
            ocx, ocy, ocz = oax, oay, oaz
        else:
            ocx, ocy, ocz = oax - bax, oay - bay, oaz - baz
        b2 = dx * ocx + dy * ocy + dz * ocz
        c2 = ocx * ocx + ocy * ocy + ocz * ocz - r * r
        h2 = b2 * b2 - c2
        if h2 > 0.0:
            t = -b2 - math.sqrt(h2)
            return t if t > EPS else -1.0
    elif a <= 1e-14:          # ray parallel to the axis: only the end spheres can be hit
        best = -1.0
        for e in range(2):
            ocx, ocy, ocz = oax - e * bax, oay - e * bay, oaz - e * baz
            b2 = dx * ocx + dy * ocy + dz * ocz
            c2 = ocx * ocx + ocy * ocy + ocz * ocz - r * r
            h2 = b2 * b2 - c2
            if h2 > 0.0:
                t = -b2 - math.sqrt(h2)
                if t > EPS and (best < 0.0 or t < best):
                    best = t
        return best
    return -1.0


@njit(cache=True, fastmath=True)
def _hit_cyl(ox, oy, oz, dx, dy, dz, C, i):
    """Capped cylinder. Returns t and the normal."""
    ax, ay, az = C[i, 0], C[i, 1], C[i, 2]
    bax, bay, baz = C[i, 3] - ax, C[i, 4] - ay, C[i, 5] - az
    ra = C[i, 6]
    ocx, ocy, ocz = ox - ax, oy - ay, oz - az
    baba = bax * bax + bay * bay + baz * baz
    bard = bax * dx + bay * dy + baz * dz
    baoc = bax * ocx + bay * ocy + baz * ocz
    k2 = baba - bard * bard
    k1 = baba * (ocx * dx + ocy * dy + ocz * dz) - baoc * bard
    k0 = baba * (ocx * ocx + ocy * ocy + ocz * ocz) - baoc * baoc - ra * ra * baba
    h = k1 * k1 - k2 * k0
    if h < 0.0:
        return -1.0, 0.0, 0.0, 0.0
    h = math.sqrt(h)
    if k2 > 1e-14:
        t = (-k1 - h) / k2
        y = baoc + t * bard
        if 0.0 < y < baba:
            if t <= EPS:
                return -1.0, 0.0, 0.0, 0.0
            s = y / baba
            return t, (ocx + t * dx - bax * s) / ra, (ocy + t * dy - bay * s) / ra, (ocz + t * dz - baz * s) / ra
    else:
        y = baoc + (1.0 if bard > 0 else -1.0) * -INF
    if abs(bard) < 1e-14:
        return -1.0, 0.0, 0.0, 0.0
    t = ((0.0 if y < 0.0 else baba) - baoc) / bard
    if abs(k1 + k2 * t) < h and t > EPS:
        s = (1.0 if y > 0.0 else -1.0) / math.sqrt(baba)
        return t, bax * s, bay * s, baz * s
    return -1.0, 0.0, 0.0, 0.0


@njit(cache=True, fastmath=True)
def _hit_aabb(ox, oy, oz, ix, iy, iz, K, k, tmax):
    t1, t2 = (K[k, 0] - ox) * ix, (K[k, 3] - ox) * ix
    tn, tf = min(t1, t2), max(t1, t2)
    t1, t2 = (K[k, 1] - oy) * iy, (K[k, 4] - oy) * iy
    tn, tf = max(tn, min(t1, t2)), min(tf, max(t1, t2))
    t1, t2 = (K[k, 2] - oz) * iz, (K[k, 5] - oz) * iz
    tn, tf = max(tn, min(t1, t2)), min(tf, max(t1, t2))
    return tf >= max(tn, 0.0) and tn < tmax


@njit(cache=True, fastmath=True)
def _inv(d):
    if abs(d) < 1e-12:
        return 1e12 if d >= 0 else -1e12
    return 1.0 / d


@njit(cache=True, fastmath=True)
def _trace(ox, oy, oz, dx, dy, dz, tmax, anyhit, B, S, C, K, Y, gext, gon):
    """Nearest opaque hit. Returns t, kind (0 none, 1 box, 2 sphere, 3 capsule, 4 cylinder, 5 ground), index,
    and the normal for kinds that compute it during intersection."""
    best, kind, idx = tmax, 0, -1
    nx, ny, nz = 0.0, 0.0, 1.0
    if gon > 0.5 and dz < -1e-9:
        t = -oz / dz
        if EPS < t < best:
            x, y = ox + t * dx, oy + t * dy
            if gext[0] <= x <= gext[1] and gext[2] <= y <= gext[3]:
                best, kind, idx = t, 5, 0
                if anyhit:
                    return best, kind, idx, 0.0, 0.0, 1.0
    for i in range(B.shape[0]):
        t, ax, sg = _hit_box(ox, oy, oz, dx, dy, dz, B, i)
        if 0.0 < t < best:
            best, kind, idx = t, 1, i
            nx, ny, nz = sg * B[i, 6 + 3 * ax], sg * B[i, 7 + 3 * ax], sg * B[i, 8 + 3 * ax]
            if anyhit:
                return best, kind, idx, nx, ny, nz
    for i in range(S.shape[0]):
        t = _hit_sphere(ox, oy, oz, dx, dy, dz, S[i, 0], S[i, 1], S[i, 2], S[i, 3])
        if 0.0 < t < best:
            best, kind, idx = t, 2, i
            if anyhit:
                return best, kind, idx, nx, ny, nz
    if K.shape[0] > 0:
        ix, iy, iz = _inv(dx), _inv(dy), _inv(dz)
        for k in range(K.shape[0]):
            if _hit_aabb(ox, oy, oz, ix, iy, iz, K, k, best):
                for i in range(int(K[k, 6]), int(K[k, 7])):
                    t = _hit_capsule(ox, oy, oz, dx, dy, dz, C, i)
                    if 0.0 < t < best:
                        best, kind, idx = t, 3, i
                        if anyhit:
                            return best, kind, idx, nx, ny, nz
    for i in range(Y.shape[0]):
        t, a, b, c = _hit_cyl(ox, oy, oz, dx, dy, dz, Y, i)
        if 0.0 < t < best:
            best, kind, idx = t, 4, i
            nx, ny, nz = a, b, c
            if anyhit:
                return best, kind, idx, nx, ny, nz
    if kind == 0:
        return -1.0, 0, -1, 0.0, 0.0, 1.0
    return best, kind, idx, nx, ny, nz


@njit(cache=True, fastmath=True)
def _rand(state):
    state[0] = (state[0] * np.uint64(6364136223846793005) + np.uint64(1442695040888963407))
    x = state[0] >> np.uint64(33)
    return float(x) / 2147483648.0


@njit(cache=True, fastmath=True)
def _basis(nx, ny, nz):
    if abs(nz) < 0.999:
        tx, ty, tz = -ny, nx, 0.0
    else:
        tx, ty, tz = 1.0, 0.0, 0.0
    l = math.sqrt(tx * tx + ty * ty + tz * tz)
    tx, ty, tz = tx / l, ty / l, tz / l
    bx, by, bz = ny * tz - nz * ty, nz * tx - nx * tz, nx * ty - ny * tx
    return tx, ty, tz, bx, by, bz


@njit(cache=True, fastmath=True)
def _shade(px, py, pz, nx, ny, nz, vx, vy, vz, ar, ag, ab, emis, spec, ns, na, st, B, S, C, K, Y, gext, gon, lp):
    sx, sy, sz = lp[0], lp[1], lp[2]
    # sun with a finite disc: soft shadow
    ndl = nx * sx + ny * sy + nz * sz
    vis = 0.0
    if ndl > 0.0:
        tx, ty, tz, bx, by, bz = _basis(sx, sy, sz)
        ang = math.tan(lp[6])
        for _ in range(ns):
            r = ang * math.sqrt(_rand(st))
            ph = 6.283185307 * _rand(st)
            c, s = r * math.cos(ph), r * math.sin(ph)
            dx, dy, dz = sx + c * tx + s * bx, sy + c * ty + s * by, sz + c * tz + s * bz
            l = math.sqrt(dx * dx + dy * dy + dz * dz)
            dx, dy, dz = dx / l, dy / l, dz / l
            t, k, i, a, b, c2 = _trace(px + nx * 2e-3, py + ny * 2e-3, pz + nz * 2e-3, dx, dy, dz, INF, True,
                                       B, S, C, K, Y, gext, gon)
            if k == 0:
                vis += 1.0
        vis /= ns
    # sky dome with distance-limited ambient occlusion
    tx, ty, tz, bx, by, bz = _basis(nx, ny, nz)
    er, eg, eb = 0.0, 0.0, 0.0
    aod = lp[16]
    for _ in range(na):
        u = _rand(st)
        ph = 6.283185307 * _rand(st)
        r = math.sqrt(u)
        c, s, w = r * math.cos(ph), r * math.sin(ph), math.sqrt(max(0.0, 1.0 - u))
        dx, dy, dz = c * tx + s * bx + w * nx, c * ty + s * by + w * ny, c * tz + s * bz + w * nz
        t, k, i, a, b, c2 = _trace(px + nx * 2e-3, py + ny * 2e-3, pz + nz * 2e-3, dx, dy, dz, aod, True,
                                   B, S, C, K, Y, gext, gon)
        if k == 0:
            if dz >= 0.0:
                m = dz
                er += lp[10] + (lp[7] - lp[10]) * m
                eg += lp[11] + (lp[8] - lp[11]) * m
                eb += lp[12] + (lp[9] - lp[12]) * m
            else:
                er += lp[13]
                eg += lp[14]
                eb += lp[15]
    er, eg, eb = er / na, eg / na, eb / na
    d = max(ndl, 0.0) * vis
    lr = ar * (lp[3] * d + er)
    lg = ag * (lp[4] * d + eg)
    lb = ab * (lp[5] * d + eb)
    if spec > 0.0 and d > 0.0:
        hx, hy, hz = sx + vx, sy + vy, sz + vz
        l = math.sqrt(hx * hx + hy * hy + hz * hz)
        ndh = max(0.0, (nx * hx + ny * hy + nz * hz) / l)
        sp = spec * vis * ndh ** 48.0
        lr, lg, lb = lr + sp * lp[3], lg + sp * lp[4], lb + sp * lp[5]
    return (1.0 - emis) * lr + emis * ar, (1.0 - emis) * lg + emis * ag, (1.0 - emis) * lb + emis * ab


@njit(cache=True, fastmath=True)
def _tex(gtex, gext, x, y):
    n0, n1 = gtex.shape[0], gtex.shape[1]
    u = (x - gext[0]) / (gext[1] - gext[0]) * (n0 - 1)
    v = (y - gext[2]) / (gext[3] - gext[2]) * (n1 - 1)
    i, j = int(math.floor(u)), int(math.floor(v))
    i, j = min(max(i, 0), n0 - 2), min(max(j, 0), n1 - 2)
    fu, fv = min(max(u - i, 0.0), 1.0), min(max(v - j, 0.0), 1.0)
    w00, w10, w01, w11 = (1 - fu) * (1 - fv), fu * (1 - fv), (1 - fu) * fv, fu * fv
    r = w00 * gtex[i, j, 0] + w10 * gtex[i + 1, j, 0] + w01 * gtex[i, j + 1, 0] + w11 * gtex[i + 1, j + 1, 0]
    g = w00 * gtex[i, j, 1] + w10 * gtex[i + 1, j, 1] + w01 * gtex[i, j + 1, 1] + w11 * gtex[i + 1, j + 1, 1]
    b = w00 * gtex[i, j, 2] + w10 * gtex[i + 1, j, 2] + w01 * gtex[i, j + 1, 2] + w11 * gtex[i + 1, j + 1, 2]
    return r, g, b


@njit(cache=True, fastmath=True)
def _hit_tri(ox, oy, oz, dx, dy, dz, T, i):
    e1x, e1y, e1z = T[i, 3] - T[i, 0], T[i, 4] - T[i, 1], T[i, 5] - T[i, 2]
    e2x, e2y, e2z = T[i, 6] - T[i, 0], T[i, 7] - T[i, 1], T[i, 8] - T[i, 2]
    px, py, pz = dy * e2z - dz * e2y, dz * e2x - dx * e2z, dx * e2y - dy * e2x
    det = e1x * px + e1y * py + e1z * pz
    if abs(det) < 1e-12:
        return -1.0
    inv = 1.0 / det
    tx, ty, tz = ox - T[i, 0], oy - T[i, 1], oz - T[i, 2]
    u = (tx * px + ty * py + tz * pz) * inv
    if u < 0.0 or u > 1.0:
        return -1.0
    qx, qy, qz = ty * e1z - tz * e1y, tz * e1x - tx * e1z, tx * e1y - ty * e1x
    v = (dx * qx + dy * qy + dz * qz) * inv
    if v < 0.0 or u + v > 1.0:
        return -1.0
    t = (e2x * qx + e2y * qy + e2z * qz) * inv
    return t if t > EPS else -1.0


@njit(cache=True, fastmath=True)
def _facade(M, mi, B, bi, px, py, pz, nx, ny, nz):
    """Procedural detail of buildings: glazing bands on the walls, a parapet rim on the roof."""
    ar, ag, ab, emis, spec = M[mi, 0], M[mi, 1], M[mi, 2], M[mi, 3], M[mi, 4]
    kind = int(M[mi, 5])
    if kind == 0:
        return ar, ag, ab, emis, spec
    lx, ly, lz = px - B[bi, 0], py - B[bi, 1], pz - B[bi, 2]
    u0 = lx * B[bi, 6] + ly * B[bi, 7] + lz * B[bi, 8]
    u1 = lx * B[bi, 9] + ly * B[bi, 10] + lz * B[bi, 11]
    u2 = lx * B[bi, 12] + ly * B[bi, 13] + lz * B[bi, 14]
    h0, h1, h2 = B[bi, 3], B[bi, 4], B[bi, 5]
    floor_h, band = M[mi, 6], M[mi, 7]
    if abs(nz) < 0.5:                                   # wall
        z = u2 + h2                                     # height above the base
        top = 2.0 * h2
        if abs(nx * B[bi, 6] + ny * B[bi, 7] + nz * B[bi, 8]) > 0.5:
            w, hw = u1, h1
        else:
            w, hw = u0, h0
        f = (z - 0.38 * floor_h) / floor_h
        fr = f - math.floor(f)
        edge = hw - abs(w)
        if f > 0.0 and fr < band and z < top - 0.30 * floor_h and edge > 0.10 * floor_h:
            m = (w + hw) / (0.62 * floor_h)
            if m - math.floor(m) > 0.10:                # glass, with thin mullions in between
                return 0.105, 0.150, 0.205, 0.10, 0.9
            return ar * 0.72, ag * 0.72, ab * 0.72, emis, spec
        return ar, ag, ab, emis, spec
    rim = min(h0 - abs(u0), h1 - abs(u1))               # roof
    if rim < 0.09 * floor_h:
        return ar * 0.80, ag * 0.80, ab * 0.80, emis, spec
    return ar * 0.93, ag * 0.93, ab * 0.94, emis, spec


@njit(cache=True, fastmath=True)
def _soft(c):
    """Soft shoulder above 0.8 so that sunlit whites keep their shading instead of clipping."""
    if c <= 0.8:
        return c
    return 0.8 + 0.2 * math.tanh((c - 0.8) / 0.2)


@njit(cache=True, fastmath=True, parallel=True)
def _render(cam, M, B, S, C, K, Y, TC, TT, gtex, gext, gpar, lp, aa, ns, na, seed):
    w, h = int(cam[13]), int(cam[14])
    img = np.zeros((h, w, 3))
    dep = np.full((h, w), INF)
    ex, ey, ez = cam[0], cam[1], cam[2]
    fx, fy, fz = cam[3], cam[4], cam[5]
    rx, ry, rz = cam[6], cam[7], cam[8]
    ux, uy, uz = cam[9], cam[10], cam[11]
    th, orth = cam[12], cam[15]
    gon = gpar[0]
    for j in prange(h):
        st = np.zeros(1, dtype=np.uint64)
        st[0] = np.uint64(seed + 7919 * j + 1)
        tl = np.zeros((24, 5))
        for i in range(w):
            cr, cg, cb = 0.0, 0.0, 0.0
            for sj in range(aa):
                for si in range(aa):
                    fx_ = (i + (si + _rand(st)) / aa) / h * 2.0 - w / h
                    fy_ = 1.0 - (j + (sj + _rand(st)) / aa) / h * 2.0
                    if orth > 0.0:
                        ox = ex + (fx_ * rx + fy_ * ux) * orth / 2
                        oy = ey + (fx_ * ry + fy_ * uy) * orth / 2
                        oz = ez + (fx_ * rz + fy_ * uz) * orth / 2
                        dx, dy, dz = fx, fy, fz
                    else:
                        ox, oy, oz = ex, ey, ez
                        dx = fx + th * (fx_ * rx + fy_ * ux)
                        dy = fy + th * (fx_ * ry + fy_ * uy)
                        dz = fz + th * (fx_ * rz + fy_ * uz)
                        l = math.sqrt(dx * dx + dy * dy + dz * dz)
                        dx, dy, dz = dx / l, dy / l, dz / l
                    t, kind, idx, nx, ny, nz = _trace(ox, oy, oz, dx, dy, dz, INF, False, B, S, C, K, Y, gext, gon)
                    if kind == 0:
                        r, g, b = lp[18], lp[19], lp[20]
                        t = INF
                    else:
                        px, py, pz = ox + t * dx, oy + t * dy, oz + t * dz
                        if kind == 5:
                            ar, ag, ab = _tex(gtex, gext, px, py)
                            emis, spec = gpar[1], gpar[2]
                            nx, ny, nz = 0.0, 0.0, 1.0
                        elif kind == 1:
                            ar, ag, ab, emis, spec = _facade(M, int(B[idx, 15]), B, idx, px, py, pz, nx, ny, nz)
                        else:
                            if kind == 2:
                                mi = int(S[idx, 4])
                                nx, ny, nz = (px - S[idx, 0]) / S[idx, 3], (py - S[idx, 1]) / S[idx, 3], (pz - S[idx, 2]) / S[idx, 3]
                            elif kind == 3:
                                mi = int(C[idx, 7])
                                bax, bay, baz = C[idx, 3] - C[idx, 0], C[idx, 4] - C[idx, 1], C[idx, 5] - C[idx, 2]
                                pax, pay, paz = px - C[idx, 0], py - C[idx, 1], pz - C[idx, 2]
                                bb = bax * bax + bay * bay + baz * baz
                                hh = 0.0
                                if bb > 1e-18:
                                    hh = min(max((pax * bax + pay * bay + paz * baz) / bb, 0.0), 1.0)
                                nx, ny, nz = (pax - hh * bax) / C[idx, 6], (pay - hh * bay) / C[idx, 6], (paz - hh * baz) / C[idx, 6]
                            else:
                                mi = int(Y[idx, 7])
                            ar, ag, ab, emis, spec = M[mi, 0], M[mi, 1], M[mi, 2], M[mi, 3], M[mi, 4]
                        if nx * dx + ny * dy + nz * dz > 0.0:
                            nx, ny, nz = -nx, -ny, -nz
                        r, g, b = _shade(px, py, pz, nx, ny, nz, -dx, -dy, -dz, ar, ag, ab, emis, spec, ns, na, st,
                                         B, S, C, K, Y, gext, gon, lp)
                    if si == aa // 2 and sj == aa // 2:
                        dep[j, i] = t * (dx * fx + dy * fy + dz * fz) if t < INF else INF
                    # translucent layers in front of the opaque hit, composited back to front
                    nt = 0
                    for q in range(TC.shape[0]):
                        tt = _hit_capsule(ox, oy, oz, dx, dy, dz, TC, q)
                        if 0.0 < tt < t and nt < 24:
                            tl[nt, 0], tl[nt, 1], tl[nt, 2], tl[nt, 3], tl[nt, 4] = tt, TC[q, 7], TC[q, 8], TC[q, 9], TC[q, 10]
                            nt += 1
                    for q in range(TT.shape[0]):
                        tt = _hit_tri(ox, oy, oz, dx, dy, dz, TT, q)
                        if 0.0 < tt < t and nt < 24:
                            tl[nt, 0], tl[nt, 1], tl[nt, 2], tl[nt, 3], tl[nt, 4] = tt, TT[q, 9], TT[q, 10], TT[q, 11], TT[q, 12]
                            nt += 1
                    if nt > 0:
                        for a in range(1, nt):                      # insertion sort, far to near
                            b_ = a
                            while b_ > 0 and tl[b_, 0] > tl[b_ - 1, 0]:
                                for c_ in range(5):
                                    tmp = tl[b_, c_]
                                    tl[b_, c_] = tl[b_ - 1, c_]
                                    tl[b_ - 1, c_] = tmp
                                b_ -= 1
                        for a in range(nt):
                            al = tl[a, 4]
                            r, g, b = (1 - al) * r + al * tl[a, 1], (1 - al) * g + al * tl[a, 2], (1 - al) * b + al * tl[a, 3]
                    ex_ = lp[17]
                    cr += _soft(r * ex_)
                    cg += _soft(g * ex_)
                    cb += _soft(b * ex_)
            n = aa * aa
            img[j, i, 0], img[j, i, 1], img[j, i, 2] = cr / n, cg / n, cb / n
    return img, dep


def render(scene, cam, aa=3, shadow=4, ao=6, seed=1):
    """Returns the sRGB image (h, w, 3) in [0, 1] and the view-axis depth of each pixel."""
    arrs = scene.arrays()
    img, dep = _render(cam.pack(), *arrs, aa, shadow, ao, seed)
    return lin_to_srgb(img), dep
