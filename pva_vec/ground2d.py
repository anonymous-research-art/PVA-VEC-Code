"""
Benchmark I: search of an occluded planar workspace (the unit square) by a differential-drive robot
with a forward LiDAR.

Shared by every method: the layouts, the second-order dynamics, the LiDAR footprint with its
differentiable (Beer-Lambert) and hard line-of-sight visibility, the body and speed barrier, the
yaw-rate-limited detection model with its Bayesian belief update, and the trial generator.
The layout is fixed at import by the environment variable PVA_LAYOUT_2D (A ... F).
"""
import os

import jax
import jax.numpy as jnp
import numpy as np
from jax import jit, vmap
from jax.scipy.stats import multivariate_normal as mvn
from lqrax import iLQR

from .spectral import CosineBasis

NAME = "2d"
LAYOUT = os.environ.get("PVA_LAYOUT_2D", "A")
# obstacles: boxes (cx, cy, hx, hy); start: ranges of (x, y, heading); modes: (x, y) ranges of the prior means
LAYOUTS = {
    # partition: a wall with a doorway at the top and a baffle that screens the lower-right alcove
    "A": dict(obstacles=[[0.48, 0.40, 0.025, 0.34], [0.79, 0.52, 0.110, 0.025]],
              start=((0.18, 0.34), (0.24, 0.56), (-0.45, 0.45)),
              modes=(((0.56, 0.64), (0.22, 0.42)), ((0.74, 0.88), (0.20, 0.40)), ((0.64, 0.84), (0.66, 0.84)))),
    # doorway: a wall with a central door and a screen behind it
    "B": dict(obstacles=[[0.48, 0.22, 0.025, 0.16], [0.48, 0.78, 0.025, 0.16], [0.71, 0.50, 0.025, 0.17]],
              start=((0.16, 0.32), (0.30, 0.70), (-0.45, 0.45)),
              modes=(((0.82, 0.88), (0.42, 0.58)), ((0.58, 0.66), (0.14, 0.26)), ((0.58, 0.66), (0.74, 0.86)))),
    # serpentine: two staggered walls
    "C": dict(obstacles=[[0.36, 0.38, 0.025, 0.32], [0.64, 0.62, 0.025, 0.32]],
              start=((0.14, 0.24), (0.24, 0.56), (-0.45, 0.45)),
              modes=(((0.46, 0.54), (0.18, 0.40)), ((0.76, 0.86), (0.60, 0.84)), ((0.76, 0.86), (0.30, 0.48)))),
    # pillars: five pillars with targets in their shadows
    "D": dict(obstacles=[[0.40, 0.28, 0.06, 0.06], [0.40, 0.72, 0.06, 0.06], [0.60, 0.50, 0.06, 0.06],
                         [0.78, 0.24, 0.06, 0.06], [0.78, 0.76, 0.06, 0.06]],
              start=((0.10, 0.16), (0.30, 0.70), (-0.45, 0.45)),
              modes=(((0.54, 0.60), (0.22, 0.34)), ((0.72, 0.80), (0.44, 0.56)), ((0.88, 0.92), (0.68, 0.84)))),
    # nested rooms: a wall with a door and, behind it, a room open only at its east side
    "E": dict(obstacles=[[0.50, 0.13, 0.025, 0.07], [0.50, 0.69, 0.025, 0.25], [0.6325, 0.52, 0.1075, 0.025]],
              start=((0.12, 0.28), (0.30, 0.70), (-0.45, 0.45)),
              modes=(((0.66, 0.80), (0.16, 0.32)), ((0.60, 0.72), (0.70, 0.84)), ((0.80, 0.88), (0.64, 0.84)))),
    # cul-de-sac: a U-shaped wall that opens toward the start
    "F": dict(obstacles=[[0.62, 0.50, 0.025, 0.225], [0.5075, 0.70, 0.0875, 0.025], [0.5075, 0.30, 0.0875, 0.025]],
              start=((0.10, 0.24), (0.36, 0.64), (-0.45, 0.45)),
              modes=(((0.76, 0.86), (0.40, 0.60)), ((0.70, 0.86), (0.76, 0.88)), ((0.70, 0.86), (0.12, 0.24)))),
}
OBSTACLES = jnp.array(LAYOUTS[LAYOUT]["obstacles"])
BOXES = np.asarray(OBSTACLES, dtype=np.float64)      # (centre, half extent) rows
_BOXES_TUPLE = tuple((float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in BOXES)
_BOXES_NP32 = np.asarray(OBSTACLES, dtype=np.float32)

POS = 2                         # position coordinates of the state [x, y, heading, v, omega]
LIMITS = (0.45, 2.6)            # speed limits of the control channels: |v|, |omega|
BODY_RADIUS = 0.040
SAFE_MARGIN = 0.074
MARGIN = 0.06                   # border of the workspace kept clear by the barrier
DT = 0.05
HORIZON = 38
MAX_STEPS = 300
SOLVER_ITERS = 7


# ------------------------------------------------------------------------------------------ geometry
def obs_sdf_xy(px, py):
    """Unrolled exact signed distance to the static obstacle boxes for arbitrary array shapes."""
    res = None
    for cx, cy, hx, hy in _BOXES_TUPLE:
        qx = jnp.abs(px - cx) - hx
        qy = jnp.abs(py - cy) - hy
        ox = jnp.maximum(qx, 0.0)
        oy = jnp.maximum(qy, 0.0)
        d = (jnp.sqrt(ox * ox + oy * oy + 1e-10) - 1e-5) + jnp.minimum(jnp.maximum(qx, qy), 0.0)
        res = d if res is None else jnp.minimum(res, d)
    return res


def obs_sdf_xy_val_grad(px, py):
    """Exact signed distance and its spatial gradient (gx, gy) for arbitrary array shapes."""
    best_d = best_gx = best_gy = None
    for cx, cy, hx, hy in _BOXES_TUPLE:
        dx_ = px - cx
        dy_ = py - cy
        qx = jnp.abs(dx_) - hx
        qy = jnp.abs(dy_) - hy
        ox = jnp.maximum(qx, 0.0)
        oy = jnp.maximum(qy, 0.0)
        r = jnp.sqrt(ox * ox + oy * oy + 1e-10)
        m = jnp.maximum(qx, qy)
        d = (r - 1e-5) + jnp.minimum(m, 0.0)
        inv_r = 1.0 / r
        in_box = m < 0.0
        gx = (ox * inv_r + (in_box & (qx >= qy)).astype(jnp.float32)) * jnp.where(dx_ >= 0.0, 1.0, -1.0)
        gy = (oy * inv_r + (in_box & (qy > qx)).astype(jnp.float32)) * jnp.where(dy_ >= 0.0, 1.0, -1.0)
        if best_d is None:
            best_d, best_gx, best_gy = d, gx, gy
        else:
            take = d < best_d
            best_d = jnp.where(take, d, best_d)
            best_gx = jnp.where(take, gx, best_gx)
            best_gy = jnp.where(take, gy, best_gy)
    return best_d, best_gx, best_gy


@jit
def box_sdf(pt, box):
    c, h = box[:2], box[2:]
    q = jnp.abs(pt - c) - h
    outside = jnp.sqrt(jnp.sum(jnp.square(jnp.maximum(q, 0.0))) + 1e-10) - 1e-5
    inside = jnp.minimum(jnp.maximum(q[0], q[1]), 0.0)
    return outside + inside


@jit
def obs_sdf(pt):
    return obs_sdf_xy(pt[0], pt[1])


@jit
def body_sdf(pt):
    """Clearance of the body centre: obstacles and the boundary of the workspace."""
    return jnp.minimum(obs_sdf_xy(pt[0], pt[1]), jnp.minimum(jnp.min(pt), jnp.min(1.0 - pt)))


def is_free(pts):
    return obs_sdf_xy(pts[..., 0], pts[..., 1]) > 0.0


# ------------------------------------------------------------------------------------------ dynamics
class DiffDrive(iLQR):
    def dyn(self, xt, ut):
        theta, v, omega = xt[2], xt[3], xt[4]
        return jnp.array([v * jnp.cos(theta), v * jnp.sin(theta), omega, ut[0], ut[1]])


AGENT = DiffDrive(dt=DT, x_dim=5, u_dim=2, Q=jnp.diag(jnp.array([0.1, 0.1, 0.005, 0.005, 0.005])),
                  R=jnp.diag(jnp.array([0.02, 0.02])))

# ------------------------------------------------------------------------------------------ belief grid
GRID_N = 100
_lin = jnp.linspace(0.0, 1.0, GRID_N)
GRIDS = jnp.stack([g.ravel() for g in jnp.meshgrid(_lin, _lin, indexing="ij")], axis=-1)
DX = _lin[1] - _lin[0]
FREE_MASK = is_free(GRIDS).astype(jnp.float32)
TRAVERSABLE = np.asarray(FREE_MASK).reshape(GRID_N, GRID_N) > 0.5      # where the robot can be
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


# ------------------------------------------------------------------------------------------ LiDAR
R_MAX = 0.34
CONE_RAD = jnp.deg2rad(32.0)
NUM_RAYS = 13
NUM_SAMPLES = 18
N_SAMPLES = NUM_RAYS * NUM_SAMPLES
DR = R_MAX / (NUM_SAMPLES - 1)
OFFSET_X_BODY = 0.055
SIGMA_MAX = 150.0               # extinction inside an obstacle
TAU_VIS = 0.010
TAU_BND = 0.015

_D_GRID, R_GRID = jnp.meshgrid(jnp.linspace(-CONE_RAD, CONE_RAD, NUM_RAYS), jnp.linspace(0.0, R_MAX, NUM_SAMPLES),
                               indexing="ij")
_DIR_BODY = jnp.stack([jnp.cos(_D_GRID), jnp.sin(_D_GRID)], axis=-1)
_eta = (R_GRID + 0.05) / (1.0 + (R_GRID / 0.34) ** 2)
ETA_NORM = _eta / jnp.mean(_eta)        # range response of a sample, mean one


@jit
def lidar_points(xt):
    """Footprint samples (NUM_RAYS, NUM_SAMPLES, 2)."""
    x, y, theta = xt[0], xt[1], xt[2]
    c, s = jnp.cos(theta), jnp.sin(theta)
    R = jnp.array([[c, -s], [s, c]])
    origin = jnp.array([x, y]) + R @ jnp.array([OFFSET_X_BODY, 0.0])
    dir_world = jnp.einsum("rsj,ij->rsi", _DIR_BODY, R)
    return origin[None, None, :] + dir_world * R_GRID[..., None]


def footprint_points(xt):
    return lidar_points(xt).reshape(-1, 2)


@jit
def transmittance(pts):
    """Differentiable Beer-Lambert transmittance from the sensor to every sample."""
    sdfs = obs_sdf_xy(pts[..., 0], pts[..., 1])
    sigma_occ = SIGMA_MAX * jax.nn.sigmoid(-sdfs / TAU_VIS)
    return jnp.exp(-jnp.cumsum(sigma_occ * DR, axis=1))


@jit
def visible_points(xt):
    """Samples (N, 2) and the mask of those in line of sight and inside the workspace."""
    pts = lidar_points(xt)
    sdfs = obs_sdf_xy(pts[..., 0], pts[..., 1])
    unoccluded = jnp.cumprod((sdfs > 0.0).astype(jnp.int32), axis=1).astype(jnp.bool_)
    in_bounds = ((pts[..., 0] >= 0.0) & (pts[..., 0] <= 1.0) &
                 (pts[..., 1] >= 0.0) & (pts[..., 1] <= 1.0))
    return pts.reshape(-1, 2), (unoccluded & in_bounds).reshape(-1)


def footprint_gaussian(xt):
    """Centre and spread of the Gaussian that stands for the footprint in the KL baseline."""
    offset = OFFSET_X_BODY + 0.45 * R_MAX
    return jnp.array([xt[0] + offset * jnp.cos(xt[2]), xt[1] + offset * jnp.sin(xt[2])]), 0.085


# ------------------------------------------------------------------------------------------ detection
P_LOOK = 0.65                   # detection probability of one look at rest
P_MAX = 0.9999                  # cap of the detection probability of one look (never reached: P_LOOK < P_MAX)
W_BLUR = 0.87                   # rad/s, a third of the yaw-rate limit
DETECT_RADIUS = 0.028
SURV_FOUND = 0.05
SIGMA_BAYES = 0.030             # width of the spatial kernel of a look
_INV_2SIG2 = 1.0 / (2.0 * SIGMA_BAYES ** 2)
_G_NORM2 = jnp.sum(GRIDS * GRIDS, axis=-1)
_LIN_NP = np.linspace(0.0, 1.0, GRID_N, dtype=np.float32)
_FREE_NP = np.asarray(FREE_MASK, dtype=np.float32)
_DX_F = float(DX)
_UNIF_NP = (_FREE_NP / (float(_FREE_NP.sum()) * _DX_F * _DX_F)).astype(np.float32)
_LX_NP = (float(OFFSET_X_BODY) + np.asarray(_DIR_BODY[..., 0] * R_GRID, dtype=np.float32))
_LY_NP = np.asarray(_DIR_BODY[..., 1] * R_GRID, dtype=np.float32)


@jit
def sample_quality(xt):
    """A scan smears while the robot turns: quality 1 / (1 + (omega / W_BLUR)^2) for every sample."""
    return jnp.ones_like(R_GRID) / (1.0 + (xt[4] / W_BLUR) ** 2)


@jit
def detection_map(xt):
    """Probability that the look from xt detects a target at each grid cell (line of sight only)."""
    pts, valid = visible_points(xt)
    dx2 = jnp.square(_lin[:, None] - pts[None, :, 0])
    dy2 = jnp.square(_lin[:, None] - pts[None, :, 1])
    d2 = (dx2[:, None, :] + dy2[None, :, :]).reshape(GRID_N * GRID_N, N_SAMPLES)
    d2 = jnp.where(valid[None, :], d2, 1e6)
    qual = 1.0 / (1.0 + (xt[4] / W_BLUR) ** 2)
    return jnp.minimum(P_LOOK * qual * jnp.exp(-jnp.min(jax.lax.optimization_barrier(d2), axis=1) * _INV_2SIG2), P_MAX)


def belief_update(q_flat, xt):
    """Negative-observation Bayes update of the target belief after the look from xt."""
    xt_np = np.asarray(xt, dtype=np.float32)
    x, y, th, om = float(xt_np[0]), float(xt_np[1]), float(xt_np[2]), float(xt_np[4])
    c, s = np.cos(th), np.sin(th)
    px = x + c * _LX_NP - s * _LY_NP
    py = y + s * _LX_NP + c * _LY_NP
    sdfs = np.full_like(px, 1e9)
    for cx, cy, hx, hy in _BOXES_NP32:
        qx = np.abs(px - cx) - hx
        qy = np.abs(py - cy) - hy
        ox = np.maximum(qx, 0.0)
        oy = np.maximum(qy, 0.0)
        d = (np.sqrt(ox * ox + oy * oy + 1e-10) - 1e-5) + np.minimum(np.maximum(qx, qy), 0.0)
        np.minimum(sdfs, d, out=sdfs)
    unocc = np.cumprod(sdfs > 0.0, axis=1, dtype=bool)
    vis = unocc & (px >= 0.0) & (px <= 1.0) & (py >= 0.0) & (py <= 1.0)
    q_np = np.asarray(q_flat, dtype=np.float32) * _FREE_NP
    vpx, vpy = px[vis], py[vis]
    if vpx.size > 0:
        r_cut = 0.165  # exp(-r_cut^2 / (2 * SIGMA_BAYES^2)) < 3e-7
        ix0 = max(0, int(np.floor((float(vpx.min()) - r_cut) * (GRID_N - 1))))
        ix1 = min(GRID_N, int(np.ceil((float(vpx.max()) + r_cut) * (GRID_N - 1))) + 1)
        iy0 = max(0, int(np.floor((float(vpy.min()) - r_cut) * (GRID_N - 1))))
        iy1 = min(GRID_N, int(np.ceil((float(vpy.max()) + r_cut) * (GRID_N - 1))) + 1)
        dx2 = (_LIN_NP[ix0:ix1, None] - vpx[None, :]) ** 2
        dy2 = (_LIN_NP[iy0:iy1, None] - vpy[None, :]) ** 2
        min_d2 = (dx2[:, None, :] + dy2[None, :, :]).min(axis=2)
        qual = 1.0 / (1.0 + (om / W_BLUR) ** 2)
        det_sub = np.minimum((P_LOOK * qual) * np.exp(-min_d2 * _INV_2SIG2), P_MAX)
        q2d = q_np.reshape(GRID_N, GRID_N)
        q2d[ix0:ix1, iy0:iy1] *= (1.0 - det_sub)
    mass = float(q_np.sum()) * _DX_F * _DX_F
    out = (q_np / (mass + 1e-12)).astype(np.float32) if mass > 1e-6 else _UNIF_NP
    return jnp.asarray(out)


class Detector:
    """Ground-truth detection. The closest visible sample within DETECT_RADIUS of a target is one look;
    looks accumulate until the probability that the target escaped them falls below SURV_FOUND."""

    def __init__(self, targets):
        self.targets = targets
        self.survival = np.ones(len(targets))
        self.found = np.zeros(len(targets), dtype=bool)
        self.found_step = np.full(len(targets), -1, dtype=int)
        self.visible = []           # visible fraction of the footprint per look
        self.quality = []           # sensing quality of the looks at targets not yet found

    def look(self, xt, step):
        pts, valid = (np.asarray(a) for a in visible_points(xt))
        self.visible.append(float(np.mean(valid)))
        if not valid.any():
            return
        qual = np.asarray(sample_quality(xt)).reshape(-1)[valid]
        d2 = np.sum((pts[valid][:, None, :] - self.targets[None, :, :]) ** 2, axis=-1)
        j = np.argmin(d2, axis=0)
        hit = d2[j, np.arange(len(self.targets))] <= DETECT_RADIUS ** 2
        self.survival = np.where(hit, self.survival * (1.0 - P_LOOK * qual[j]), self.survival)
        self.quality += [float(v) for v in qual[j][hit & ~self.found]]
        new = ~self.found & (self.survival < SURV_FOUND)
        self.found_step[new] = step
        self.found = self.found | new

    def summary(self):
        return {"n_looks": len(self.quality), "look_quality_sum": float(np.sum(self.quality))}


# ------------------------------------------------------------------------------------------ barrier
@jit
def barrier(x_traj):
    px, py, th, v, omega = x_traj[..., 0], x_traj[..., 1], x_traj[..., 2], x_traj[..., 3], x_traj[..., 4]
    b_ws = 25.0 * (jnp.maximum(px - 0.94, 0.0) ** 2 + jnp.maximum(py - 0.94, 0.0) ** 2 +
                   jnp.maximum(0.06 - px, 0.0) ** 2 + jnp.maximum(0.06 - py, 0.0) ** 2)
    c, s = jnp.cos(th), jnp.sin(th)
    fx, fy, sx, sy = c * 0.032, s * 0.032, -s * 0.020, c * 0.020
    bpx = jnp.stack([px, px + fx, px - fx, px + sx, px - sx], axis=-1)
    bpy = jnp.stack([py, py + fy, py - fy, py + sy, py - sy], axis=-1)
    bsdfs = obs_sdf_xy(bpx, bpy)
    b_obs = 260.0 * jnp.sum(jnp.maximum(SAFE_MARGIN - bsdfs, 0.0) ** 2, axis=-1)
    bd_sdf = jnp.minimum(bsdfs[..., 0], jnp.minimum(jnp.minimum(px, py), jnp.minimum(1.0 - px, 1.0 - py)))
    clear = bd_sdf - BODY_RADIUS
    b_clear = (2000.0 / DT) * jnp.maximum(0.020 - clear, 0.0) ** 2
    b_vel = (20.0 / DT) * (jnp.maximum(jnp.abs(v) - 0.45, 0.0) ** 2 +
                           0.05 * jnp.maximum(jnp.abs(omega) - 2.6, 0.0) ** 2)
    return jnp.sum(b_ws + b_obs + b_clear + b_vel, axis=-1) * DT


# ------------------------------------------------------------------------------------------ trials
def generate_trials(n, seed):
    """Start pose in the west, three prior modes in the ranges of the layout, one target near each mean."""
    rng = np.random.default_rng(seed)
    lay = LAYOUTS[LAYOUT]
    covs = [jnp.array([[0.0040, 0.0008], [0.0008, 0.0040]]),
            jnp.array([[0.0045, -0.0008], [-0.0008, 0.0045]]),
            jnp.array([[0.0050, 0.0005], [0.0005, 0.0045]])]
    trials = []
    for k in range(n):
        sx = rng.uniform(*lay["start"][0])
        sy = rng.uniform(*lay["start"][1])
        sth = rng.uniform(*lay["start"][2])
        means = [np.array([rng.uniform(*mx), rng.uniform(*my)]) for mx, my in lay["modes"]]
        targets = []
        for m in means:
            for _ in range(50):
                cand = np.clip(m + rng.normal(0.0, 0.022, size=2), 0.08, 0.92)
                if float(obs_sdf(jnp.array(cand))) > 0.035:
                    targets.append(cand)
                    break
        trials.append({"trial_id": k, "x0": jnp.array([sx, sy, sth, 0.0, 0.0], dtype=jnp.float32),
                       "means": [jnp.array(m) for m in means], "covs": covs, "weights": [0.42, 0.33, 0.25],
                       "targets": np.array(targets, dtype=np.float32)})
    return trials
