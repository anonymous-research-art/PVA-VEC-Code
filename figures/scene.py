"""
Shared pieces of the rendered figures: palette, the Benchmark II camera model (a numpy transcription of
pva_vec/urban3d.py, used only to redraw logged trials), and builders of the rendered scenes.
"""
import math
from pathlib import Path

import cv2
import numpy as np

from experiments.common import ROOT

OUT = Path(__file__).resolve().parent / "out"       # intermediate renders
FIG = ROOT / "paper" / "fig"

# palette shared with the tables and the other figures of the manuscript
INK, INK2 = "#0b0b0b", "#52514e"
BLUE, BLUE_TRACK, BLUE_WASH = "#2a78d6", "#b7d3f6", "#edf4fd"
GRAY, GRAY_TRACK = "#8b8982", "#dddcd6"
CRIT, GOOD = "#d03b3b", "#0ca30c"
CYAN = "#12b5e5"            # sensor rays that reach the ground
BLOCK = "#f0522b"           # sensor rays stopped by an obstacle
BASEPATH = "#3a3d45"        # baseline path

S = 10.0                    # block side (m)


def hexrgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0


# ------------------------------------------------------------------------------------------ sensor model (Benchmark II)
R0 = 0.36                   # slant range of p = 0.5 (normalized units; 3.6 m)
SIGMA_BAYES = 0.042
P_MAX = 0.92
GRID_N = 80
TILT, HFOV_HALF, VFOV_HALF = math.radians(22.0), math.radians(24.0), math.radians(20.0)


def box_sdf(P, b):
    c = np.array([b[0], b[1], 0.5 * b[4]])
    h = np.array([b[2], b[3], 0.5 * b[4]])
    q = np.abs(P - c) - h
    outside = np.sqrt(np.sum(np.maximum(q, 0.0) ** 2, axis=-1) + 1e-10) - 1e-5
    inside = np.minimum(np.max(q, axis=-1), 0.0)
    return outside + inside


def urban_sdf(P, buildings):
    return np.min(np.stack([box_sdf(P, b) for b in buildings], axis=0), axis=0)


def ground_projection(x, ray_dirs):
    px, py, pz, psi = float(x[0]), float(x[1]), max(float(x[2]), 0.05), float(x[3])
    c, s = math.cos(psi), math.sin(psi)
    dw = np.stack([c * ray_dirs[:, 0] - s * ray_dirs[:, 1], s * ray_dirs[:, 0] + c * ray_dirs[:, 1], ray_dirs[:, 2]], -1)
    t = pz / np.maximum(-dw[:, 2], 0.15)
    hits = np.stack([px + t * dw[:, 0], py + t * dw[:, 1]], -1)
    return np.array([px, py, pz]), hits, t, dw


def true_visibility(x, ray_dirs, buildings):
    """Hard ray test of the evaluator: 24 samples per ray, in-bounds ground hit."""
    cam, hits, rng, dw = ground_projection(x, ray_dirs)
    h3 = np.concatenate([hits, np.zeros((len(hits), 1))], -1)
    al = np.linspace(0.03, 0.99, 24)
    pts = (1.0 - al[None, :, None]) * cam[None, None, :] + al[None, :, None] * h3[:, None, :]
    sdf = urban_sdf(pts.reshape(-1, 3), buildings).reshape(len(hits), 24)
    inb = (hits[:, 0] >= 0) & (hits[:, 0] <= 1) & (hits[:, 1] >= 0) & (hits[:, 1] <= 1)
    return cam, hits, rng, sdf.min(1) > 0.0, inb


def p_det(r):
    return 1.0 / (1.0 + (np.maximum(r, 0.02) / R0) ** 4)


def effort_curves(z_m):
    """Detection probability of the central ray and the effort of the planner per look over uniform ground
    (Eq. (9) with the footprint area of Benchmark II), against altitude in metres."""
    du, dv = 2.0 * math.tan(VFOV_HALF) / 6.0, 2.0 * math.tan(HFOV_HALF) / 6.0
    rr = (z_m / S) / math.cos(TILT)
    p = 1.0 / (1.0 + (rr / R0) ** 4)
    share = np.minimum(1.0, du * dv * rr ** 2 / math.cos(TILT) / (2.0 * math.pi * SIGMA_BAYES ** 2))
    return p, -np.log1p(-np.minimum(p, P_MAX)) * share


def grid():
    lin = np.linspace(0.0, 1.0, GRID_N)
    gx, gy = np.meshgrid(lin, lin, indexing="ij")
    return np.stack([gx.ravel(), gy.ravel()], -1)


def free_mask(buildings):
    g = grid()
    return (urban_sdf(np.concatenate([g, np.full((len(g), 1), 0.01)], -1), buildings) > 0.01).astype(np.float64)


def remaining(traj, q0, ray_dirs, buildings, upto=None):
    """q0(x) prod_j [1 - P_det(x | s_j)] over the executed states: the numerator of the Bayes update (14)
    accumulated from the prior, i.e. the probability that a target is at x and still undetected.
    Returned for every step as (n, 80, 80)."""
    g = grid()
    free = free_mask(buildings)
    cur = q0.ravel().astype(np.float64) * free
    out = []
    n = len(traj) if upto is None else upto + 1
    for j in range(n):
        _, hits, rng, vis, inb = true_visibility(traj[j], ray_dirs, buildings)
        p = p_det(rng) * (vis & inb)
        d2 = ((g[:, None, :] - hits[None, :, :]) ** 2).sum(-1)
        pd = np.clip((np.exp(-d2 / (2 * SIGMA_BAYES ** 2)) * p[None, :]).max(1), 0.0, P_MAX)
        cur = cur * (1.0 - pd)
        out.append(cur.reshape(GRID_N, GRID_N).copy())
    return np.array(out)


def ray_ends(x, ray_dirs, buildings, scale=S):
    """Exact end points of the 49 camera rays in metres: ground hits inside the block, and facade or roof hits."""
    cam, hits, rng, dw = ground_projection(x, ray_dirs)
    cam_m = cam * scale
    vis, occ = [], []
    for k in range(len(dw)):
        d = dw[k]
        t_g = cam_m[2] / max(-d[2], 0.15)
        t_o = np.inf
        for b in buildings:
            cx, cy, hx, hy, H = np.asarray(b, dtype=np.float64) * scale
            lo, hi = np.array([cx - hx, cy - hy, 0.0]), np.array([cx + hx, cy + hy, H])
            inv = 1.0 / np.where(np.abs(d) > 1e-9, d, 1e-9)
            t1, t2 = (lo - cam_m) * inv, (hi - cam_m) * inv
            tn, tf = np.max(np.minimum(t1, t2)), np.min(np.maximum(t1, t2))
            if tf >= max(tn, 0.0):
                t_o = min(t_o, tn if tn > 1e-4 else tf)
        pg = cam_m + t_g * d
        if t_o < t_g - 1e-3:
            occ.append(cam_m + t_o * d)
        elif 0.0 <= pg[0] <= scale and 0.0 <= pg[1] <= scale:
            vis.append(pg)
    return cam_m, np.array(vis).reshape(-1, 3), np.array(occ).reshape(-1, 3)


# ------------------------------------------------------------------------------------------ ground texture
HEAT_STOPS = [(0.00, "#fff0cf"), (0.30, "#fdc679"), (0.62, "#f58a3a"), (1.00, "#d2401c")]


def heat_rgba(t):
    """t in [0, 1] -> colour and opacity of the belief paint."""
    t = np.clip(t, 0.0, 1.0)
    xs = np.array([s for s, _ in HEAT_STOPS])
    cs = np.array([hexrgb(c) for _, c in HEAT_STOPS])
    rgb = np.stack([np.interp(t, xs, cs[:, k]) for k in range(3)], -1)
    a = np.clip((t - 0.035) / 0.22, 0.0, 1.0)
    a = a * a * (3 - 2 * a) * 0.95
    return rgb, a


def ground_texture(prior, qmax, remaining=None, margin=0.9, ppm=90, base="#d3d6da", line="#c3c7cc", apron="#ebe9e4",
                   gamma=0.62, scale=S, pale="#f7c9ac", pale_alpha=0.80, grid_step=1.0):
    """sRGB texture of the plinth top: paved block with a joint grid and the target belief painted on it.
    The prior is a pale wash; `remaining` (prior times the miss probability of the views so far) is painted
    on top in saturated colour, so searched ground fades back to the wash.
    Index [i, j] <-> x = -margin + i / ppm, y = -margin + j / ppm."""
    n = int(round((scale + 2 * margin) * ppm)) + 1
    xs = -margin + np.arange(n) / ppm
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    tex = np.empty((n, n, 3))
    tex[:] = hexrgb(apron)
    inside = (X >= 0) & (X <= scale) & (Y >= 0) & (Y <= scale)
    tex[inside] = hexrgb(base)
    if grid_step:
        gxr, gyr = X / grid_step, Y / grid_step
        joint = (np.minimum(np.abs(gxr - np.round(gxr)), np.abs(gyr - np.round(gyr))) * grid_step < 0.016 * scale / S) & inside
        tex[joint] = hexrgb(line)
    m = int(round(margin * ppm))
    k = n - 2 * m

    def up(q):
        t = np.zeros((n, n))
        u = cv2.resize(np.asarray(q, dtype=np.float32), (k, k), interpolation=cv2.INTER_CUBIC)
        t[m:m + k, m:m + k] = np.clip(u / max(qmax, 1e-12), 0.0, 1.0) ** gamma
        return t

    if prior is not None:
        t = up(prior)
        if remaining is None:
            rgb, a = heat_rgba(t)
        else:
            a = np.clip((t - 0.035) / 0.30, 0.0, 1.0)
            a = a * a * (3 - 2 * a) * pale_alpha
            rgb = np.broadcast_to(hexrgb(pale), tex.shape)
        tex = tex * (1 - a[..., None]) + rgb * a[..., None]
    if remaining is not None:
        rgb, a = heat_rgba(up(remaining))
        tex = tex * (1 - a[..., None]) + rgb * a[..., None]
    d = np.maximum(np.abs(X - scale / 2), np.abs(Y - scale / 2))
    tex[(d > scale / 2) & (d < scale / 2 + 0.007 * scale)] = hexrgb("#8f949c")       # curb
    return tex, (-margin, scale + margin, -margin, scale + margin), ppm


def paint_disc(tex, ext, ppm, xy, r, color, alpha=1.0, r_in=0.0):
    """Paint a flat disc or ring (world units) on the ground texture."""
    x0, y0 = ext[0], ext[2]
    ci, cj = (xy[0] - x0) * ppm, (xy[1] - y0) * ppm
    R = int(math.ceil(r * ppm)) + 2
    i0, i1 = max(int(ci) - R, 0), min(int(ci) + R + 1, tex.shape[0])
    j0, j1 = max(int(cj) - R, 0), min(int(cj) + R + 1, tex.shape[1])
    if i0 >= i1 or j0 >= j1:
        return
    I, J = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1), indexing="ij")
    d = np.hypot(I - ci, J - cj) / ppm
    a = np.clip((r - d) * ppm, 0, 1) * np.clip((d - r_in) * ppm + 1, 0, 1) * alpha
    tex[i0:i1, j0:j1] = tex[i0:i1, j0:j1] * (1 - a[..., None]) + hexrgb(color) * a[..., None]


# ------------------------------------------------------------------------------------------ scene builders
BUILDING_TINTS = ["#f1eee8", "#eceae6", "#e6e9ee", "#efe9df", "#e9ecef", "#f0ede6"]


def add_city(sc, buildings, scale=S, margin=0.9, plinth="#dcdad5"):
    m_pl = sc.mat(plinth)
    sc.box((-margin, -margin, -0.42), (scale + margin, scale + margin, -0.004), m_pl)
    for k, b in enumerate(np.asarray(buildings, dtype=np.float64) * scale):
        cx, cy, hx, hy, H = b
        m = sc.mat(BUILDING_TINTS[k % len(BUILDING_TINTS)], spec=0.0, kind=1, p0=0.86, p1=0.46)
        sc.box((cx - hx, cy - hy, 0.0), (cx + hx, cy + hy, H), m)


def add_drone(sc, pos, yaw, scale=1.0, body="#23272e", accent=BLUE):
    """Quadrotor with a forward camera gimbal; about 1.1 m across at scale 1."""
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    pos = np.asarray(pos, dtype=np.float64)

    def T(v):
        return pos + R @ (np.asarray(v, dtype=np.float64) * scale)

    m_body, m_acc = sc.mat(body, spec=0.6), sc.mat(accent, emis=0.45, spec=0.6)
    m_arm, m_mot = sc.mat("#2a2e36", spec=0.3), sc.mat("#3d434d", spec=0.6)
    m_rot, m_rim = sc.mat("#a9b1bb", emis=0.30), sc.mat("#23272e")
    sc.capsule(T((-0.13, 0, 0)), T((0.15, 0, 0)), 0.105 * scale, m_body)               # fuselage
    sc.capsule(T((-0.10, 0, 0.055)), T((0.08, 0, 0.055)), 0.082 * scale, m_acc)         # canopy
    sc.sphere(T((0.22, 0, -0.085)), 0.078 * scale, sc.mat("#0e1014", spec=1.0))          # gimbal camera
    sc.sphere(T((0.262, 0, -0.118)), 0.036 * scale, sc.mat("#62d6ff", emis=0.8))         # lens
    for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        hub = (0.33 * sx, 0.33 * sy, 0.02)
        sc.capsule(T((0.06 * sx, 0.05 * sy, 0.0)), T(hub), 0.030 * scale, m_arm)
        sc.cylinder(T((hub[0], hub[1], -0.045)), T((hub[0], hub[1], 0.070)), 0.056 * scale, m_mot)
        sc.cylinder(T((hub[0], hub[1], 0.072)), T((hub[0], hub[1], 0.080)), 0.232 * scale, m_rim)
        sc.cylinder(T((hub[0], hub[1], 0.080)), T((hub[0], hub[1], 0.088)), 0.212 * scale, m_rot)
        sc.capsule(T((0.10 * sx, 0.09 * sy, -0.04)), T((0.16 * sx, 0.16 * sy, -0.21)), 0.017 * scale, m_arm)  # leg


def add_target(sc, xy, found, scale=1.0, tex=None, paint=None, flat=False):
    """Target marker on a stem: a solid green ball once detected, a hollow red ring while undetected
    (the filled and open markers of the other figures). `tex` or `paint(x, y, r, colour, alpha)` adds the
    matching mark on the ground."""
    col = GOOD if found else CRIT
    m = sc.mat(col, emis=0.55, spec=0.5)
    x, y = float(xy[0]), float(xy[1])
    if flat:                                    # open ring lying on the ground (for views from above)
        n, R = 24, 0.30 * scale
        if paint is not None:
            paint(x, y, R + 0.13 * scale, "#ffffff", 0.95)
        for k in range(n):
            a0, a1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
            sc.capsule((x + R * math.cos(a0), y + R * math.sin(a0), 0.09 * scale),
                       (x + R * math.cos(a1), y + R * math.sin(a1), 0.09 * scale), 0.085 * scale, m)
        return
    zc = 0.80 * scale
    sc.capsule((x, y, 0.0), (x, y, 0.62 * scale), 0.035 * scale, sc.mat("#f7f7f7", emis=0.4))
    if found:
        sc.sphere((x, y, zc), 0.24 * scale, m)
    else:
        n, R = 20, 0.235 * scale
        for k in range(n):
            a0, a1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
            sc.capsule((x + R * math.cos(a0), y + R * math.sin(a0), zc), (x + R * math.cos(a1), y + R * math.sin(a1), zc),
                       0.072 * scale, m)
        sc.sphere((x, y, 0.66 * scale), 0.075 * scale, m)
    if paint is None and tex is not None:
        t, ext, ppm = tex
        paint = lambda px, py, r, c, al: paint_disc(t, ext, ppm, (px, py), r, c, al)
    if paint is not None:
        paint(x, y, 0.46 * scale, "#ffffff", 0.95)
        paint(x, y, 0.36 * scale, col, 1.0)
        paint(x, y, 0.20 * scale, "#ffffff", 0.95)


def add_rays(sc, cam_m, vis, occ, r=0.013, a_vis=0.5, a_occ=0.75, dot=0.085):
    """Camera rays: cyan to the ground (dot area follows the single-look detection probability p(r)),
    red-orange where a building stops them."""
    m_v, m_o = sc.mat(CYAN, emis=0.9), sc.mat(BLOCK, emis=0.9)
    for p in vis:
        rng = np.linalg.norm(p - cam_m) / S
        k = math.sqrt(p_det(rng) / 0.5)
        sc.tcapsule(cam_m, p, r, CYAN, a_vis)
        sc.sphere((p[0], p[1], 0.01), dot * min(max(k, 0.45), 1.35), m_v)
    for p in occ:
        sc.tcapsule(cam_m, p, r * 1.15, BLOCK, a_occ)
        sc.sphere(p, dot * 0.95, m_o)


def save_png(path, rgb):
    cv2.imwrite(str(path), cv2.cvtColor((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
