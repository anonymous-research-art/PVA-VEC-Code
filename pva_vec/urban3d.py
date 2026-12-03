"""
Benchmark II: search for ground targets in a city block by an aerial robot with a forward-tilted camera.

Coordinates are normalized: the block is the unit square (10 m x 10 m), altitude 0.12 to 1.15 (1.2 m to
11.5 m), buildings 2.8 m to 5.2 m tall. Shared by every method: the blocks, the double-integrator
dynamics, the camera footprint on the ground with its differentiable (Beer-Lambert) and hard ray
visibility, the body and speed barrier, the slant-range detection model with its Bayesian belief update,
and the trial generator. The block is fixed at import by the environment variable PVA_LAYOUT_3D (A, B, C).
"""
import os

import jax
import jax.numpy as jnp
import numpy as np
from jax import jit, vmap
from jax.scipy.stats import multivariate_normal as mvn
from lqrax import iLQR

from .spectral import CosineBasis

NAME = "3d"
LAYOUT = os.environ.get("PVA_LAYOUT_3D", "A")
# Two buildings, or a building and the block boundary, either touch or are at least 1.2 m apart.
# buildings: (cx, cy, hx, hy, height), standing on the ground; start: ranges of (x, y, yaw)
LAYOUTS = {
    # block: a central tower
    "A": dict(buildings=[[0.48, 0.45, 0.055, 0.230, 0.52], [0.77, 0.55, 0.105, 0.055, 0.44],
                         [0.21, 0.19, 0.080, 0.070, 0.34], [0.20, 0.81, 0.075, 0.068, 0.38],
                         [0.50, 0.05, 0.065, 0.050, 0.28], [0.80, 0.80, 0.068, 0.068, 0.48]],
              start=((0.14, 0.30), (0.36, 0.62), (-0.35, 0.35))),
    # gate: two towers with a 1.8 m street between them and a screen block behind it
    "B": dict(buildings=[[0.46, 0.205, 0.055, 0.205, 0.50], [0.46, 0.795, 0.055, 0.205, 0.46],
                         [0.70, 0.50, 0.050, 0.130, 0.40], [0.82, 0.82, 0.060, 0.060, 0.44],
                         [0.82, 0.18, 0.060, 0.060, 0.36], [0.20, 0.81, 0.070, 0.070, 0.30]],
              start=((0.14, 0.30), (0.36, 0.64), (-0.35, 0.35))),
    # courtyard: joined slabs around a yard with openings of 1.25 m and 1.35 m
    "C": dict(buildings=[[0.44, 0.60, 0.050, 0.240, 0.50], [0.62, 0.34, 0.130, 0.045, 0.42],
                         [0.80, 0.63, 0.045, 0.110, 0.46], [0.56, 0.80, 0.070, 0.040, 0.36],
                         [0.22, 0.20, 0.075, 0.070, 0.32], [0.83, 0.08, 0.050, 0.080, 0.40]],
              start=((0.12, 0.28), (0.36, 0.64), (-0.35, 0.35))),
}
BUILDINGS = jnp.array(LAYOUTS[LAYOUT]["buildings"], dtype=jnp.float32)
_b = np.asarray(BUILDINGS, dtype=np.float64)
BOXES = np.stack([_b[:, 0], _b[:, 1], 0.5 * _b[:, 4], _b[:, 2], _b[:, 3], 0.5 * _b[:, 4]], axis=1)    # (centre, half extent)
_BOXES_TUPLE = tuple((float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])) for r in BOXES)

WORLD_SCALE_M = 10.0
POS = 3                         # position coordinates of the state [x, y, z, yaw, vx, vy, vz, yaw rate]
LIMITS = (0.55, 0.55, 0.35, 2.4)    # speed limits of the control channels
Z_MIN, Z_MAX = 0.12, 1.15
BODY_RADIUS = 0.032
SAFE_MARGIN = 0.058
MARGIN = 0.04                   # border of the block kept clear by the barrier
CLEAR_BAND = 0.030              # the distance covered in one step at the horizontal speed limit
DT = 0.05
HORIZON = 34
MAX_STEPS = 400
SOLVER_ITERS = 5


# ------------------------------------------------------------------------------------------ geometry
def building_sdf_xyz(px, py, pz):
    """Unrolled exact signed distance to the static buildings for arbitrary array shapes."""
    res = None
    for cx, cy, cz, hx, hy, hz in _BOXES_TUPLE:
        qx = jnp.abs(px - cx) - hx
        qy = jnp.abs(py - cy) - hy
        qz = jnp.abs(pz - cz) - hz
        ox = jnp.maximum(qx, 0.0)
        oy = jnp.maximum(qy, 0.0)
        oz = jnp.maximum(qz, 0.0)
        d = (jnp.sqrt(ox * ox + oy * oy + oz * oz + 1e-10) - 1e-5) + jnp.minimum(jnp.maximum(jnp.maximum(qx, qy), qz), 0.0)
        res = d if res is None else jnp.minimum(res, d)
    return res


def building_sdf_xyz_val_grad(px, py, pz):
    """Exact signed distance and its spatial gradient (gx, gy, gz) for arbitrary array shapes."""
    best_d = best_gx = best_gy = best_gz = None
    for cx, cy, cz, hx, hy, hz in _BOXES_TUPLE:
        dx_, dy_, dz_ = px - cx, py - cy, pz - cz
        qx = jnp.abs(dx_) - hx
        qy = jnp.abs(dy_) - hy
        qz = jnp.abs(dz_) - hz
        ox = jnp.maximum(qx, 0.0)
        oy = jnp.maximum(qy, 0.0)
        oz = jnp.maximum(qz, 0.0)
        r = jnp.sqrt(ox * ox + oy * oy + oz * oz + 1e-10)
        m = jnp.maximum(jnp.maximum(qx, qy), qz)
        d = (r - 1e-5) + jnp.minimum(m, 0.0)
        inv_r = 1.0 / r
        in_box = m < 0.0
        gx = (ox * inv_r + (in_box & (qx >= qy) & (qx >= qz)).astype(jnp.float32)) * jnp.where(dx_ >= 0.0, 1.0, -1.0)
        gy = (oy * inv_r + (in_box & (qy > qx) & (qy >= qz)).astype(jnp.float32)) * jnp.where(dy_ >= 0.0, 1.0, -1.0)
        gz = (oz * inv_r + (in_box & (qz > qx) & (qz > qy)).astype(jnp.float32)) * jnp.where(dz_ >= 0.0, 1.0, -1.0)
        if best_d is None:
            best_d, best_gx, best_gy, best_gz = d, gx, gy, gz
        else:
            take = d < best_d
            best_d = jnp.where(take, d, best_d)
            best_gx = jnp.where(take, gx, best_gx)
            best_gy = jnp.where(take, gy, best_gy)
            best_gz = jnp.where(take, gz, best_gz)
    return best_d, best_gx, best_gy, best_gz


@jit
def box_sdf(pt3, bldg):
    c = jnp.array([bldg[0], bldg[1], 0.5 * bldg[4]])
    h = jnp.array([bldg[2], bldg[3], 0.5 * bldg[4]])
    q = jnp.abs(pt3 - c) - h
    outside = jnp.sqrt(jnp.sum(jnp.square(jnp.maximum(q, 0.0))) + 1e-10) - 1e-5
    inside = jnp.minimum(jnp.max(q), 0.0)
    return outside + inside


@jit
def building_sdf(pt3):
    return building_sdf_xyz(pt3[0], pt3[1], pt3[2])


@jit
def body_sdf(pt3):
    """Clearance of the body centre: buildings, the vertical faces of the block and the ground."""
    fence = jnp.minimum(jnp.min(pt3[:2]), jnp.min(1.0 - pt3[:2]))
    return jnp.minimum(building_sdf_xyz(pt3[0], pt3[1], pt3[2]), jnp.minimum(fence, pt3[2]))


@jit
def ground_sdf(pt2):
    return building_sdf_xyz(pt2[0], pt2[1], jnp.float32(0.01))


def is_free(pts):
    return building_sdf_xyz(pts[..., 0], pts[..., 1], jnp.float32(0.01)) > 0.01


# ------------------------------------------------------------------------------------------ dynamics
class Quadrotor(iLQR):
    def dyn(self, xt, ut):
        return jnp.array([xt[4], xt[5], xt[6], xt[7], ut[0], ut[1], ut[2], ut[3]])


AGENT = Quadrotor(dt=DT, x_dim=8, u_dim=4,
                  Q=jnp.diag(jnp.array([0.08, 0.08, 0.08, 0.01, 0.008, 0.008, 0.008, 0.005])),
                  R=jnp.diag(jnp.array([0.02, 0.02, 0.02, 0.015])))

# ------------------------------------------------------------------------------------------ belief grid
GRID_N = 80
_lin = jnp.linspace(0.0, 1.0, GRID_N)
GRIDS = jnp.stack([g.ravel() for g in jnp.meshgrid(_lin, _lin, indexing="ij")], axis=-1)
DX = _lin[1] - _lin[0]
FREE_MASK = is_free(GRIDS).astype(jnp.float32)
TRAVERSABLE = np.ones((GRID_N, GRID_N), dtype=bool)        # the robot flies over the buildings
COS = CosineBasis(GRID_N)


def mixture(trial):
    def pdf(x):
        val = 0.0
        for m, c, w in zip(trial["means"], trial["covs"], trial["weights"]):
            val = val + w * mvn.pdf(x, m, c)
        return val

    return pdf


def prior(trial):
    raw = vmap(mixture(trial))(GRIDS) * FREE_MASK
    return raw / (jnp.sum(raw) * DX * DX + 1e-12)


# ------------------------------------------------------------------------------------------ camera
TILT_RAD = jnp.deg2rad(22.0)    # optical axis tilted forward from nadir
HFOV_HALF = jnp.deg2rad(24.0)
VFOV_HALF = jnp.deg2rad(20.0)
CAM_G = 7
N_RAYS = N_SAMPLES = CAM_G * CAM_G
N_MARCH = 12
SIGMA_MAX = 120.0               # extinction inside a building
TAU_VIS = 0.012
TAU_BND = 0.015

_ug, _vg = jnp.meshgrid(jnp.linspace(-jnp.tan(VFOV_HALF), jnp.tan(VFOV_HALF), CAM_G),
                        jnp.linspace(-jnp.tan(HFOV_HALF), jnp.tan(HFOV_HALF), CAM_G), indexing="ij")
_ct, _st = jnp.cos(TILT_RAD), jnp.sin(TILT_RAD)
_dx = _st + _ug.ravel() * _ct
_dy = _vg.ravel()
_dz = -_ct + _ug.ravel() * _st
_norms = jnp.sqrt(_dx ** 2 + _dy ** 2 + _dz ** 2)
RAY_DIRS_BODY = jnp.stack([_dx / _norms, _dy / _norms, _dz / _norms], axis=-1)     # x forward, y left, z up
_MARCH = jnp.linspace(0.06, 0.96, N_MARCH)


@jit
def camera_ground_projection(xt):
    """Camera position (3,), ground hits (N_RAYS, 2) and slant ranges (N_RAYS,) of the rays."""
    x, y, z, psi = xt[0], xt[1], jnp.maximum(xt[2], 0.05), xt[3]
    c, s = jnp.cos(psi), jnp.sin(psi)
    dx_w = c * RAY_DIRS_BODY[:, 0] - s * RAY_DIRS_BODY[:, 1]
    dy_w = s * RAY_DIRS_BODY[:, 0] + c * RAY_DIRS_BODY[:, 1]
    t_hit = z / jnp.maximum(-RAY_DIRS_BODY[:, 2], 0.15)
    hits_xy = jnp.stack([x + t_hit * dx_w, y + t_hit * dy_w], axis=-1)
    return jnp.array([x, y, z]), hits_xy, t_hit


def footprint_points(xt):
    return camera_ground_projection(xt)[1]


def _ray_sdfs(cam_pos, hits_xy, alphas):
    px = ((1.0 - alphas[None, :]) * cam_pos[0] + alphas[None, :] * hits_xy[:, 0:1]).reshape(-1)
    py = ((1.0 - alphas[None, :]) * cam_pos[1] + alphas[None, :] * hits_xy[:, 1:2]).reshape(-1)
    pz = jnp.broadcast_to((1.0 - alphas[None, :]) * cam_pos[2], (N_RAYS, len(alphas))).reshape(-1)
    return building_sdf_xyz(px, py, pz).reshape(N_RAYS, len(alphas))


@jit
def transmittance(cam_pos, hits_xy, ranges):
    """Differentiable Beer-Lambert transmittance of every ray through the buildings."""
    sigma_occ = SIGMA_MAX * jax.nn.sigmoid(-_ray_sdfs(cam_pos, hits_xy, _MARCH) / TAU_VIS)
    dl = ranges[:, None] / float(N_MARCH)
    return jnp.exp(-jnp.sum(sigma_occ * dl, axis=1))


@jit
def ray_visibility(xt):
    """Ground hits, slant ranges and the mask of the rays that reach the ground inside the block."""
    cam_pos, hits_xy, ranges = camera_ground_projection(xt)
    # The dense march fractions are built inside the compiled function: computed op by op they differ
    # in the last bit, which on rare states flips a hard visibility test and with it a stored record.
    unoccluded = jnp.all(_ray_sdfs(cam_pos, hits_xy, jnp.linspace(0.03, 0.99, 24)) > 0.0, axis=1)
    in_bounds = ((hits_xy[:, 0] >= 0.0) & (hits_xy[:, 0] <= 1.0) &
                 (hits_xy[:, 1] >= 0.0) & (hits_xy[:, 1] <= 1.0))
    return hits_xy, ranges, unoccluded & in_bounds


def visible_points(xt):
    hits_xy, _, valid = ray_visibility(xt)
    return hits_xy, valid


def footprint_gaussian(xt):
    """Centre and spread of the Gaussian that stands for the footprint in the KL baseline."""
    z = jnp.maximum(xt[2], 0.08)
    offset = z * jnp.tan(TILT_RAD)
    mu = jnp.array([xt[0] + offset * jnp.cos(xt[3]), xt[1] + offset * jnp.sin(xt[3])])
    return mu, jnp.clip(z * 0.36, 0.04, 0.35)


# ------------------------------------------------------------------------------------------ detection
R0_RES = 0.36                   # slant range at which one look detects with probability 0.5 (3.6 m)
P_MAX = 0.92                    # cap of the detection probability of one look in the belief update
DETECT_RADIUS = 0.036
DETECTED = 0.95
SIGMA_BAYES = 0.042             # width of the spatial kernel of a look
_INV_2SIG2 = 1.0 / (2.0 * SIGMA_BAYES ** 2)
_G_NORM2 = jnp.sum(GRIDS * GRIDS, axis=-1)
_UNIF = FREE_MASK / (jnp.sum(FREE_MASK) * DX * DX)


@jit
def p_det(r):
    """Detection probability of one look at slant range r (ground-sampling resolution)."""
    return 1.0 / (1.0 + (jnp.maximum(r, 0.02) / R0_RES) ** 4)


@jit
def detection_map(xt):
    """Probability that the look from xt detects a target at each grid cell (unoccluded rays only)."""
    hits_xy, ranges, valid = ray_visibility(xt)
    p_ray = p_det(ranges) * valid.astype(jnp.float32)
    dx2 = jnp.square(_lin[:, None] - hits_xy[None, :, 0])
    dy2 = jnp.square(_lin[:, None] - hits_xy[None, :, 1])
    d2 = (dx2[:, None, :] + dy2[None, :, :]).reshape(-1)
    kern = jax.lax.optimization_barrier(
        jnp.exp(-d2 * _INV_2SIG2).reshape(GRID_N * GRID_N, N_RAYS) * p_ray[None, :]
    )
    return jnp.clip(jnp.max(kern, axis=1), 0.0, P_MAX)


@jit
def belief_update(q_flat, xt):
    """Negative-observation Bayes update of the target belief after the look from xt."""
    q = q_flat * (1.0 - detection_map(xt)) * FREE_MASK
    mass = jnp.sum(q) * DX * DX
    return jnp.where(mass > 1e-6, q / (mass + 1e-12), _UNIF)


class Detector:
    """Ground-truth detection. The closest visible ray within DETECT_RADIUS of a target is one look at its
    slant range; a target is detected once the looks at it reach a detection probability of DETECTED."""

    def __init__(self, targets):
        self.targets = targets
        self.survival = np.ones(len(targets), dtype=np.float64)
        self.found_step = np.full(len(targets), -1, dtype=int)
        self.visible = []           # visible fraction of the footprint per look

    @property
    def found(self):
        return (1.0 - self.survival) >= DETECTED

    def look(self, xt, step):
        hits, ranges, valid = (np.asarray(a) for a in ray_visibility(xt))
        self.visible.append(float(np.mean(valid)))
        if np.any(valid):
            vh, vr = hits[valid], ranges[valid]
            for k, tp in enumerate(self.targets):
                d2 = np.sum((vh - tp[None, :]) ** 2, axis=-1)
                im = int(np.argmin(d2))
                if d2[im] <= DETECT_RADIUS ** 2:
                    self.survival[k] *= (1.0 - 1.0 / (1.0 + (float(vr[im]) / R0_RES) ** 4))
        self.found_step[(self.found_step < 0) & self.found] = step

    def summary(self):
        return {"det_prob": float(np.mean(1.0 - self.survival))}


# ------------------------------------------------------------------------------------------ barrier
@jit
def barrier(x_traj):
    px, py, pz = x_traj[..., 0], x_traj[..., 1], x_traj[..., 2]
    vx, vy, vz, w_psi = x_traj[..., 4], x_traj[..., 5], x_traj[..., 6], x_traj[..., 7]
    b_xy = 25.0 * (jnp.maximum(px - 0.95, 0.0) ** 2 + jnp.maximum(py - 0.95, 0.0) ** 2 +
                   jnp.maximum(0.05 - px, 0.0) ** 2 + jnp.maximum(0.05 - py, 0.0) ** 2)
    b_z = 35.0 * (jnp.maximum(Z_MIN - pz, 0.0) ** 2 + jnp.maximum(pz - Z_MAX, 0.0) ** 2)
    r_arm = 0.028
    rx = jnp.stack([px, px + r_arm, px + r_arm, px - r_arm, px - r_arm], axis=-1)
    ry = jnp.stack([py, py + r_arm, py - r_arm, py + r_arm, py - r_arm], axis=-1)
    rz = jnp.broadcast_to(pz[..., None], rx.shape)
    rsdfs = building_sdf_xyz(rx, ry, rz)
    b_bldg = 320.0 * jnp.sum(jnp.maximum(SAFE_MARGIN - rsdfs, 0.0) ** 2, axis=-1)
    fence = jnp.minimum(jnp.minimum(px, py), jnp.minimum(1.0 - px, 1.0 - py))
    clear = jnp.minimum(rsdfs[..., 0], jnp.minimum(fence, pz)) - BODY_RADIUS
    b_clear = (2000.0 / DT) * jnp.maximum(CLEAR_BAND - clear, 0.0) ** 2
    b_v = (20.0 / DT) * (jnp.maximum(jnp.abs(vx) - 0.55, 0.0) ** 2 +
                         jnp.maximum(jnp.abs(vy) - 0.55, 0.0) ** 2 +
                         jnp.maximum(jnp.abs(vz) - 0.35, 0.0) ** 2 +
                         0.05 * jnp.maximum(jnp.abs(w_psi) - 2.4, 0.0) ** 2)
    return jnp.sum(b_xy + b_z + b_bldg + b_clear + b_v, axis=-1) * DT


# ------------------------------------------------------------------------------------------ trials
def generate_trials(n, seed):
    """Start in the west, alternately low (1.8 m) and high (7.8 m). Five equally weighted prior modes on
    the free ground of the block and one target drawn from each: the targets are a draw from the prior."""
    rng = np.random.default_rng(seed)
    lay = LAYOUTS[LAYOUT]
    cov3 = [jnp.array([[0.011, 0.002], [0.002, 0.011]], dtype=jnp.float32),
            jnp.array([[0.012, -0.002], [-0.002, 0.011]], dtype=jnp.float32),
            jnp.array([[0.0125, 0.001], [0.001, 0.012]], dtype=jnp.float32)]
    trials = []
    for k in range(n):
        z_init = 0.18 if (k % 2 == 0) else 0.78
        sx = rng.uniform(*lay["start"][0])
        sy = rng.uniform(*lay["start"][1])
        spsi = rng.uniform(*lay["start"][2])
        means = []
        while len(means) < 5:
            c = rng.uniform(0.12, 0.88, size=2)
            if float(ground_sdf(jnp.array(c))) > 0.05 and np.hypot(c[0] - sx, c[1] - sy) > 0.25 and \
                    all(np.linalg.norm(c - o) > 0.22 for o in means):
                means.append(c)
        covs = [cov3[i % 3] for i in range(len(means))]
        targets = []
        for m, cv in zip(means, covs):
            for _ in range(400):
                cand = rng.multivariate_normal(m, np.asarray(cv, dtype=np.float64))
                if not (0.08 <= cand[0] <= 0.92 and 0.08 <= cand[1] <= 0.92):
                    continue
                if float(ground_sdf(jnp.array(cand))) > 0.035:
                    targets.append(cand)
                    break
        trials.append({"trial_id": k, "z_init": z_init,
                       "x0": jnp.array([sx, sy, z_init, spsi, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
                       "means": [jnp.array(m, dtype=jnp.float32) for m in means], "covs": covs,
                       "weights": [1.0 / len(means)] * len(means),
                       "targets": np.array(targets, dtype=np.float32)})
    return trials
