"""
Renders of Fig. 2: the three ingredients of the method, each as a rendered scene.
  (a, b) footprint of the forward LiDAR in front of a wall: nominal samples against visibility weights
  (c, d) pull of the coverage metric on the partition layout: rectangle (cosine) modes against free-space modes
  (e)    camera altitude with and without the cumulative-detection term

Everything drawn is computed from the models of the experiments: the LiDAR constants of Benchmark I, the
prior potentials of the logged partition trial (results/logs/2d_A.npz), the camera and p(r) of Benchmark II
and the mean altitudes of Table III (results/stats/ablation.json).

    python -m figures.concept [draft] [ab cd e]         then: python -m figures.compose fig2
"""
import math
import sys

import cv2
import numpy as np

from experiments.common import OURS, RESULTS, load, path, save
from figures import raytracer as rt
from figures import scene as C

DRAFT = "draft" in sys.argv
Q = dict(aa=2, shadow=3, ao=4) if DRAFT else dict(aa=4, shadow=8, ao=12)
RES = 0.5 if DRAFT else 1.0
U = 10.0                       # one workspace width in scene units
WALL, WALL_TOP = "#3d424c", "#646b78"
FLOOR, FLOOR_LINE = "#e4e2dc", "#d6d4cd"

trial = np.load(path("logs", "2d", "A", "npz"))


# ------------------------------------------------------------------------------------------ helpers
class Floor:
    """Floor texture with painting in world coordinates. tex[i, j] <-> x = x0 + i / ppm, y = y0 + j / ppm."""

    def __init__(self, x0, x1, y0, y1, ppm, color=FLOOR, grid=0.5, line=FLOOR_LINE):
        self.ext, self.ppm = (x0, x1, y0, y1), ppm
        ni, nj = int(round((x1 - x0) * ppm)) + 1, int(round((y1 - y0) * ppm)) + 1
        self.t = np.empty((ni, nj, 3))
        self.t[:] = C.hexrgb(color)
        if grid:
            X = x0 + np.arange(ni)[:, None] / ppm
            Y = y0 + np.arange(nj)[None, :] / ppm
            m = np.minimum(np.abs(X / grid - np.round(X / grid)), np.abs(Y / grid - np.round(Y / grid))) * grid < 1.2 / ppm
            self.t[m] = C.hexrgb(line)

    def px(self, x, y):                       # cv2 point (col, row) with sub-pixel shift 4
        return (int(round((y - self.ext[2]) * self.ppm * 16)), int(round((x - self.ext[0]) * self.ppm * 16)))

    def _blend(self, mask, color, alpha):
        a = (mask.astype(np.float64) / 255.0 * alpha)[..., None]
        self.t = self.t * (1 - a) + C.hexrgb(color) * a

    def poly(self, pts, color, alpha=1.0):
        m = np.zeros(self.t.shape[:2], np.uint8)
        cv2.fillPoly(m, [np.array([self.px(x, y) for x, y in pts], np.int32)], 255, lineType=cv2.LINE_AA, shift=4)
        self._blend(m, color, alpha)

    def disc(self, x, y, r, color, alpha=1.0):
        m = np.zeros(self.t.shape[:2], np.uint8)
        cv2.circle(m, self.px(x, y), int(round(r * self.ppm * 16)), 255, -1, lineType=cv2.LINE_AA, shift=4)
        self._blend(m, color, alpha)

    def ring(self, x, y, r, w, color, alpha=1.0):
        m = np.zeros(self.t.shape[:2], np.uint8)
        cv2.circle(m, self.px(x, y), int(round(r * self.ppm * 16)), 255, max(1, int(round(w * self.ppm))),
                   lineType=cv2.LINE_AA, shift=4)
        self._blend(m, color, alpha)

    def apply(self, sc, emis=0.25):
        sc.set_ground(self.t, *self.ext, emis=emis)


def add_wall(sc, x0, x1, y0, y1, h, color=WALL, top=WALL_TOP):
    sc.box((x0, y0, 0.0), (x1, y1, h), sc.mat(color))
    sc.box((x0, y0, h), (x1, y1, h + 0.03), sc.mat(top))


def add_rover(sc, x, y, yaw, s=1.0, accent=C.BLUE):
    """Differential-drive robot with a LiDAR puck; body radius 0.4 scene units at s = 1."""
    c, sn = math.cos(yaw), math.sin(yaw)
    f, l = np.array([c, sn, 0.0]), np.array([-sn, c, 0.0])
    o = np.array([x, y, 0.0])
    up = np.array([0, 0, 1.0])
    m_body, m_top = sc.mat("#2b3038", spec=0.4), sc.mat("#f2f3f5", spec=0.3)
    m_acc, m_wheel = sc.mat(accent, emis=0.45, spec=0.5), sc.mat("#15171b")
    sc.cylinder(o + up * 0.10 * s, o + up * 0.36 * s, 0.40 * s, m_body)
    sc.cylinder(o + up * 0.36 * s, o + up * 0.40 * s, 0.37 * s, m_top)
    sc.cylinder(o + up * 0.40 * s, o + up * 0.56 * s, 0.17 * s, m_acc)                       # LiDAR
    sc.cylinder(o + up * 0.56 * s, o + up * 0.58 * s, 0.14 * s, sc.mat("#101216"))
    for sg in (1, -1):
        w = o + l * sg * 0.36 * s + up * 0.17 * s
        sc.cylinder(w - l * sg * 0.05 * s, w + l * sg * 0.07 * s, 0.17 * s, m_wheel)
    sc.capsule(o + f * 0.10 * s + up * 0.41 * s, o + f * 0.33 * s + up * 0.41 * s, 0.035 * s, m_acc)   # heading mark


def add_cone(sc, base, tip, r, mat, n=12):
    base, tip = np.asarray(base, float), np.asarray(tip, float)
    for k in range(n):
        a, b = base + (tip - base) * k / n, base + (tip - base) * (k + 1) / n
        sc.cylinder(a, b, r * (1 - (k + 0.5) / n), mat)


def add_pin(sc, x, y, color, s=1.0, floor=None):
    """Undetected target (hollow red ring, as in the other figures) or a neutral ball."""
    paint = None if floor is None else (lambda px, py, r, col, al: floor.disc(px, py, r, col, al))
    if color == C.CRIT:
        C.add_target(sc, (x, y), False, scale=s, paint=paint, flat=True)
        return
    sc.capsule((x, y, 0.0), (x, y, 0.62 * s), 0.035 * s, sc.mat("#f7f7f7", emis=0.4))
    sc.sphere((x, y, 0.80 * s), 0.24 * s, sc.mat(color, emis=0.55, spec=0.5))
    if paint is not None:
        paint(x, y, 0.44 * s, "#ffffff", 0.95)
        paint(x, y, 0.34 * s, color, 1.0)
        paint(x, y, 0.19 * s, "#ffffff", 0.95)


def new_scene(sun=(-0.30, -0.35, 0.89)):
    sc = rt.Scene()
    sc.light.update(sun_dir=sun, sun_int=0.85, sky_int=0.60, ao_dist=2.0)
    return sc


# ------------------------------------------------------------------------------------------ (a, b) footprint
OBS_AB = (0.455, 0.505)        # wall of the illustration (workspace units), across the whole view
POSE_AB = (0.30, 0.455, 0.0)


def box_sdf2(p, box):
    q = np.abs(p - box[:2]) - box[2:]
    return np.sqrt(np.sum(np.maximum(q, 0.0) ** 2, axis=-1)) + np.minimum(np.maximum(q[..., 0], q[..., 1]), 0.0)


def lidar(pose, boxes):
    """Sample grid, transmittance and weights of Benchmark I (constants of the experiment)."""
    x, y, th = pose
    r_max, n_r, n_s = 0.34, 13, 18
    deltas = np.linspace(-np.deg2rad(32), np.deg2rad(32), n_r)
    r = np.linspace(0, r_max, n_s)
    D, Rg = np.meshgrid(deltas, r, indexing="ij")
    o = np.array([x, y]) + 0.055 * np.array([np.cos(th), np.sin(th)])
    pts = o + np.stack([np.cos(D + th), np.sin(D + th)], -1) * Rg[..., None]
    sdf = np.min(np.stack([box_sdf2(pts, np.asarray(b)) for b in boxes], 0), 0)
    sig = 150.0 / (1.0 + np.exp(sdf / 0.010))
    T = np.exp(-np.cumsum(sig * (r_max / (n_s - 1)), axis=1))
    eta = (Rg + 0.05) / (1.0 + (Rg / 0.34) ** 2)
    return pts, T, eta / eta.mean(), o, deltas


SEQ_BLUE = ["#cfe2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]


def ramp(stops, t):
    cs = np.array([C.hexrgb(c) for c in stops])
    xs = np.linspace(0, 1, len(stops))
    return np.array([np.interp(t, xs, cs[:, k]) for k in range(3)])


def panel_ab(weighted, size):
    wall = np.array([[0.48, 0.5, 0.025, 2.0]])
    pts, T, eta, o, deltas = lidar(POSE_AB, wall)
    fl = Floor(0.0, 10.0, 0.0, 10.0, 150 * (0.5 if DRAFT else 1.0))
    # beam: the nominal sector, or the part of it in front of the wall
    ang = np.linspace(deltas[0], deltas[-1], 40)
    far = 0.34 * U
    if weighted:
        d = (OBS_AB[0] - o[0]) * U / np.cos(ang)
        fan = [(o[0] * U, o[1] * U)] + [(o[0] * U + r * math.cos(a), o[1] * U + r * math.sin(a))
                                        for a, r in zip(ang, np.minimum(d, far))]
        fl.poly(fan, C.BLUE, 0.20)
        # unseen ground behind the wall
        sh = [(OBS_AB[1] * U, o[1] * U + (OBS_AB[1] - o[0]) * U * math.tan(ang[0]))] + \
             [(o[0] * U + far * math.cos(a), o[1] * U + far * math.sin(a)) for a in ang] + \
             [(OBS_AB[1] * U, o[1] * U + (OBS_AB[1] - o[0]) * U * math.tan(ang[-1]))]
        fl.poly(sh, "#3b3f48", 0.16)
    else:
        fan = [(o[0] * U, o[1] * U)] + [(o[0] * U + far * math.cos(a), o[1] * U + far * math.sin(a)) for a in ang]
        fl.poly(fan, C.BLUE, 0.20)
    sc = new_scene(sun=(-0.25, 0.45, 0.86))
    behind = pts[..., 0] > OBS_AB[1]
    w = (T * eta) / (T * eta).max()
    m_uni = sc.mat(C.BLUE, emis=0.75)
    for i in range(pts.shape[0]):
        for j in range(1, pts.shape[1]):
            x, y = pts[i, j] * U
            if weighted:
                if w[i, j] < 0.03:
                    continue
                r = 0.030 + 0.058 * math.sqrt(w[i, j])
                sc.sphere((x, y, 0.0), r, sc.mat(ramp(SEQ_BLUE, 0.25 + 0.75 * T[i, j]) ** 2.2, emis=0.75))
            else:
                sc.sphere((x, y, 0.0), 0.062, m_uni)
                if behind[i, j]:
                    fl.ring(x, y, 0.112, 0.034, C.CRIT)
    tx, ty = 6.15, 4.25                           # a target behind the wall, inside the nominal footprint
    add_pin(sc, tx, ty, C.CRIT, s=0.72, floor=fl)
    fl.apply(sc)
    add_wall(sc, OBS_AB[0] * U, OBS_AB[1] * U, -2.0, 12.0, 0.55)
    add_rover(sc, POSE_AB[0] * U, POSE_AB[1] * U, 0.0, s=1.0)
    cam = rt.Camera((-1.35, 4.55, 12.2), (4.92, 4.55, 0.0), fov=21.5, size=size)
    return rt.render(sc, cam, **Q)[0]


# ------------------------------------------------------------------------------------------ (c, d) pull of the metric
SEQ_POT = ["#f7f6f3", "#fde9df", "#f9c7b0", "#f08a62", "#c8431a"]


def ascent_path(F, pose, obstacles):
    """Steepest ascent of the potential from the robot: the direction in which the metric pulls coverage."""
    G = F.shape[0]
    gl = np.linspace(0.0, 1.0, G)
    dFx, dFy = np.gradient(F, gl, gl)
    sdf = lambda p: np.min(np.stack([box_sdf2(p, b) for b in obstacles], 0), 0)
    q = np.array(pose[:2], dtype=float)
    trace = [q.copy()]
    for _ in range(900):
        i, j = np.clip((q * (G - 1)).round().astype(int), 0, G - 1)
        g = np.array([dFx[i, j], dFy[i, j]])
        if np.linalg.norm(g) < 1e-9:
            break
        nq = q + 0.004 * g / np.linalg.norm(g)
        if sdf(nq[None])[0] < 0.014 or not (0.03 < nq[0] < 0.97 and 0.03 < nq[1] < 0.97):
            break
        if len(trace) > 20 and np.linalg.norm(nq - trace[-20]) < 0.012:
            break
        q = nq
        trace.append(q.copy())
    return np.array(trace)


def panel_cd(key, size):
    F = trial[key].astype(np.float64)
    obst = trial["obstacles"].astype(np.float64)
    G = F.shape[0]
    gl = np.linspace(0, 1, G)
    gx, gy = np.meshgrid(gl, gl, indexing="ij")
    free = np.min(np.stack([box_sdf2(np.stack([gx, gy], -1), b) for b in obst], 0), 0) > 0.0
    lo, hi = F[free].min(), F[free].max()
    ppm = int(90 * (0.5 if DRAFT else 1.0))
    fl = Floor(0.0, 10.0, 0.0, 10.0, ppm, grid=0)
    n = fl.t.shape[0]
    t = np.clip((cv2.resize(F.astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC) - lo) / (hi - lo), 0, 1)
    lev = 10
    band = np.floor(np.clip(t, 0, 0.9999) * lev) / (lev - 1)
    cs = np.array([C.hexrgb(c) for c in SEQ_POT])
    xs = np.linspace(0, 1, len(SEQ_POT))
    fl.t = np.stack([np.interp(band, xs, cs[:, k]) for k in range(3)], -1)
    fr = (t * lev) % 1.0                                    # thin contour between bands
    edge = (np.minimum(fr, 1 - fr) * (hi - lo) / lev) / (np.hypot(*np.gradient(t * (hi - lo))) + 1e-12) < 0.7
    fl.t[edge & (t > 0.001) & (t < 0.999)] *= 0.86
    ascent = ascent_path(F, trial["pose"], obst) * U
    ok = key == "potential_free"
    col = C.BLUE if ok else "#2b2e35"
    sc = new_scene(sun=(-0.35, 0.30, 0.89))
    for tx, ty in trial["targets"] * U:
        add_pin(sc, tx, ty, C.CRIT, s=1.15, floor=fl)
    fl.apply(sc, emis=0.35)
    for cx, cy, hx, hy in obst * U:
        add_wall(sc, cx - hx, cx + hx, cy - hy, cy + hy, 1.05)
    m_b = sc.mat("#b9bcc2")
    for x0, x1, y0, y1 in ((-0.25, 0, -0.25, 10.25), (10, 10.25, -0.25, 10.25), (0, 10, -0.25, 0), (0, 10, 10, 10.25)):
        sc.box((x0, y0, -0.3), (x1, y1, 0.45), m_b)
    sc.box((-0.25, -0.25, -0.3), (10.25, 10.25, -0.004), m_b)
    m_p = sc.mat(col, emis=0.6, spec=0.3)
    z = 0.22
    P3 = np.concatenate([ascent, np.full((len(ascent), 1), z)], -1)
    head = 0.62
    seg = np.linalg.norm(np.diff(P3, axis=0), axis=1)
    cut = np.searchsorted(np.cumsum(seg[::-1]), head)
    body = P3[:max(len(P3) - cut, 2)]
    sc.tube(body, 0.13, m_p)
    d = P3[-1] - body[-1]
    d /= np.linalg.norm(d)
    add_cone(sc, body[-1], body[-1] + d * head, 0.34, m_p)
    add_rover(sc, trial["pose"][0] * U, trial["pose"][1] * U, float(trial["pose"][2]), s=1.25,
              accent=C.BLUE if ok else "#8b8982")
    cam = rt.Camera((5.0, -6.25, 22.5), (5.0, 5.1, 0.0), fov=25.5, size=size, up=(0, 1, 0))
    return rt.render(sc, cam, **Q)[0]


# ------------------------------------------------------------------------------------------ (e) altitude
TILT = C.TILT


def cam_rays():
    u = np.linspace(-math.tan(C.VFOV_HALF), math.tan(C.VFOV_HALF), 7)
    v = np.linspace(-math.tan(C.HFOV_HALF), math.tan(C.HFOV_HALF), 7)
    ug, vg = np.meshgrid(u, v, indexing="ij")
    ct, st = math.cos(TILT), math.sin(TILT)
    d = np.stack([st + ug.ravel() * ct, vg.ravel(), -ct + ug.ravel() * st], -1)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def panel_e(size, ortho=9.6):
    """Both mean altitudes of Table III over one target, seen from the side with an orthographic camera,
    so that altitude is a linear image coordinate shared with the plot next to the render."""
    altitude = load(RESULTS / "stats" / "ablation.json")["II"]
    z_hi, z_lo = altitude["No survival term"]["mean_z_m"], altitude[OURS]["mean_z_m"]
    fl = Floor(-1.0, 13.0, -1.5, 8.0, 70 * (0.5 if DRAFT else 1.0), color="#d3d6da", grid=1.0, line="#c3c7cc")
    sc = new_scene(sun=(-0.35, -0.50, 0.79))
    rays = cam_rays()
    xt, yt = 6.4, 2.6
    out = []
    for zz, col, a_face, sc_d in ((z_hi, "#8b8982", 0.13, 1.9), (z_lo, C.BLUE, 0.26, 1.9)):
        cam_p = np.array([xt - zz * math.tan(TILT), yt, zz])
        ends = cam_p + rays * (zz / -rays[:, 2])[:, None]
        p = C.p_det(np.linalg.norm(ends - cam_p, axis=1) / 10.0)
        m_d = sc.mat(col, emis=0.85)
        for e, pp in zip(ends, p):
            sc.sphere((e[0], e[1], 0.0), 0.045 + 0.20 * math.sqrt(pp), m_d)
        c4 = [ends[k] for k in (0, 6, 48, 42)]
        for k in range(4):
            sc.ttri(cam_p, c4[k], c4[(k + 1) % 4], col, a_face)
            sc.tcapsule(cam_p, c4[k], 0.022, col, 0.55)
        fl.poly([(c[0], c[1]) for c in c4], col, 0.16 + 0.45 * float(p.mean()))
        C.add_drone(sc, cam_p + np.array([0, 0, 0.12]), 0.0, scale=sc_d, accent=col)
        out.append((cam_p, float(p[24])))
    add_pin(sc, xt, yt, "#2b2e35", s=1.0, floor=fl)
    fl.apply(sc, emis=0.30)
    sc.box((-1.0, -1.5, -0.4), (13.0, 8.0, -0.004), sc.mat("#dcdad5"))
    for k, (x0, x1, y0, y1, h) in enumerate(((2.25, 3.95, 5.4, 7.1, 5.2), (7.75, 9.45, 5.4, 7.1, 2.8))):
        sc.box((x0, y0, 0.0), (x1, y1, h), sc.mat(C.BUILDING_TINTS[k], kind=1, p0=0.86, p1=0.46))
    el = math.radians(19.0)
    tgt = np.array([5.85, yt, 3.75])
    eye = tgt + 40.0 * np.array([0.0, -math.cos(el), math.sin(el)])
    cam = rt.Camera(eye, tgt, size=size, ortho=ortho)
    img = rt.render(sc, cam, **Q)[0]
    # altitude at the top and bottom image rows for points above the target (orthographic: linear in the row)
    _, py0, _ = cam.project(np.array([xt, yt, 0.0]))
    _, py1, _ = cam.project(np.array([xt, yt, 1.0]))
    row_to_z = lambda r: (r - py0) / (py1 - py0)
    meta = dict(z_top=float(row_to_z(0.0)), z_bot=float(row_to_z(size[1])),
                drones=[[float(v) for v in cam.project(c)[:2]] + [float(c[2])] for c, _ in out],
                p_center=[pc for _, pc in out])
    return img, meta


if __name__ == "__main__":
    want = [a for a in sys.argv[1:] if a != "draft"]
    C.OUT.mkdir(exist_ok=True)
    if not want or "ab" in want:
        s = (int(677 * RES), int(800 * RES))
        C.save_png(C.OUT / "concept_a.png", panel_ab(False, s))
        C.save_png(C.OUT / "concept_b.png", panel_ab(True, s))
    if not want or "cd" in want:
        s = (int(745 * RES), int(800 * RES))
        C.save_png(C.OUT / "concept_c.png", panel_cd("potential_cos", s))
        C.save_png(C.OUT / "concept_d.png", panel_cd("potential_free", s))
    if not want or "e" in want:
        img, meta = panel_e((int(615 * RES), int(800 * RES)))
        C.save_png(C.OUT / "concept_e.png", img)
        save(C.OUT / "concept_e.json", meta)
        print(meta)
