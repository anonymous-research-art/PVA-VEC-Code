"""
Bayes-PVA-VEC: physics- and visibility-aware volumetric ergodic control in closed loop with the
line-of-sight Bayesian belief update of the environment.

    J = w_e * (ergodic metric of the visibility-weighted statistic) + w_s * P_miss + barrier

The statistic is the time average of the sample weights over the window of the last `mem` executed and
the next H planned looks; P_miss is the probability that a target drawn from the belief escapes the
planned looks.
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax import grad, jit, vmap
from jax.lax import optimization_barrier as optbar

from .ilqr import NZ_STEP_SIZES, _bryson, _pulses, _rescale, make_lqr_stepper, shift
from .spectral import FreeSpaceBasis, splat_pair

# w_e, w_s and the pulse fraction `seed` of the solver are selected on the development trials
# (experiments/tune.py). The other entries are switched by the ablations:
#   basis  "free": Neumann modes of the traversable region; "cos": cosine modes of the square
#   vis    visibility weighting of the footprint samples
#   mem    executed looks in the window of the statistic (the horizon H; 0: planned looks only)
DEFAULTS = {
    "2d": dict(modes=128, w_e=4.0, w_s=8.0, seed=0.5, basis="free", vis=True, mem=38),
    "3d": dict(modes=128, w_e=3.0, w_s=16.0, seed=1.0, basis="free", vis=True, mem=34),
}
V_MIN = 0.05            # transmittance below this value counts as occluded
SELF_WEIGHT = 1e-3      # weight of the robot position in the statistic, per nominal footprint sample

_PLANNERS = {}


def planner(env, **overrides):
    """The planner of a benchmark, cached per setting."""
    cfg = {**DEFAULTS[env.NAME], **overrides}
    key = (env.NAME, tuple(sorted(cfg.items())))
    if key not in _PLANNERS:
        _PLANNERS[key] = Planner(env, cfg)
    return _PLANNERS[key]


def _make_basis_ops(basis, cfg, G):
    """Linear projection and adjoint operators for either FreeSpaceBasis or CosineBasis."""
    if cfg["basis"] == "free":
        M_nk = basis._modes_T  # (G*G, K), contiguous
        coeff_shape = (M_nk.shape[1],)

        def coeffs_1(wg_flat):
            return wg_flat @ M_nk

        def coeffs_b(wg_batch):
            return wg_batch @ M_nk

        def adjoint_1(r_k):
            return M_nk @ r_k

        return coeffs_1, coeffs_b, adjoint_1, coeff_shape

    on_grid = basis.on_grid  # (G, n)
    on_grid_T = jnp.array(np.ascontiguousarray(np.asarray(on_grid).T))  # (n, G)
    inv_norm = 1.0 / basis.norm  # (n, n)
    n = basis.n
    coeff_shape = (n, n)

    def coeffs_1(wg_flat):
        return (on_grid_T @ wg_flat.reshape(G, G) @ on_grid) * inv_norm

    def coeffs_b(wg_batch):
        B = wg_batch.shape[0]
        tmp = (wg_batch.reshape(B * G, G) @ on_grid).reshape(B, G, n)
        out = jnp.einsum("ng,bgm->bnm", on_grid_T, tmp)
        return out * inv_norm[None, :, :]

    def adjoint_1(r_k):
        return (on_grid @ (r_k * inv_norm) @ on_grid_T).reshape(-1)

    return coeffs_1, coeffs_b, adjoint_1, coeff_shape


def _build_2d_kernels(env, cfg, basis, lam, blur, dx_sq, coeffs_1, coeffs_b, adjoint_1):
    G, H, Hf = env.GRID_N, env.HORIZON, float(env.HORIZON)
    NR, NS, N = env.NUM_RAYS, env.NUM_SAMPLES, env.N_SAMPLES
    vis = bool(cfg["vis"])
    w_e, w_s = float(cfg["w_e"]), float(cfg["w_s"])
    w_self = SELF_WEIGHT * float(N)

    r_vec = np.linspace(0.0, float(env.R_MAX), NS, dtype=np.float32)
    ray_ang = np.linspace(-float(env.CONE_RAD), float(env.CONE_RAD), NR, dtype=np.float32)
    lx = (float(env.OFFSET_X_BODY) + np.cos(ray_ang)[:, None] * r_vec[None, :]).astype(np.float32).reshape(N)
    ly = (np.sin(ray_ang)[:, None] * r_vec[None, :]).astype(np.float32).reshape(N)
    PX_MAT = jnp.array(np.ascontiguousarray(np.stack([np.ones(N, dtype=np.float32), lx, ly], axis=0)))
    ROT_MAT = jnp.array(np.ascontiguousarray(np.stack([lx, ly], axis=0)))
    tril_dr = jnp.triu(jnp.ones((NS, NS), dtype=jnp.float32)) * float(env.DR)
    tril_dr_T = jnp.array(np.ascontiguousarray(np.asarray(tril_dr).T))

    kern_area = 2.0 * np.pi * env.SIGMA_BAYES ** 2
    d_delta = 2.0 * float(env.CONE_RAD) / (NR - 1)
    share_f = jnp.clip((env.R_GRID + 0.5 * env.DR) * d_delta * env.DR / kern_area, 0.0, 1.0).astype(jnp.float32).reshape(N)
    eta_norm_f = env.ETA_NORM.astype(jnp.float32).reshape(N)
    ONES_N = jnp.ones((N,), dtype=jnp.float32)

    mhalf = float(0.5 - env.MARGIN)
    inv_tb = float(1.0 / env.TAU_BND)
    inv_tv = float(1.0 / env.TAU_VIS)
    inv_1vm = float(1.0 / (1.0 - V_MIN))
    inv_wb = float(1.0 / env.W_BLUR)
    grad_barrier = grad(env.barrier)
    erg_axes = tuple(range(1, lam.ndim + 1))

    def _splat_one(args):
        px, py, ef, wf = args
        return splat_pair(px, py, ef, wf, G)

    def look_executed(x0):
        c0, s0 = jnp.cos(x0[2]), jnp.sin(x0[2])
        px0 = jnp.array([x0[0], c0, -s0], dtype=jnp.float32) @ PX_MAT
        py0 = jnp.array([x0[1], s0, c0], dtype=jnp.float32) @ PX_MAT
        if vis:
            sdfs0 = env.obs_sdf_xy(px0, py0)
            sig0 = env.SIGMA_MAX * jax.nn.sigmoid(-sdfs0 * inv_tv)
            T0 = jnp.maximum(jnp.exp(-(sig0.reshape(NR, NS) @ tril_dr).reshape(-1)) - V_MIN, 0.0) * inv_1vm
        else:
            T0 = jnp.ones((N,), dtype=jnp.float32)
        in0 = (jax.nn.sigmoid((mhalf - jnp.abs(px0 - 0.5)) * inv_tb) *
               jax.nn.sigmoid((mhalf - jnp.abs(py0 - 0.5)) * inv_tb))
        qual0 = 1.0 / (1.0 + (x0[4] * inv_wb) ** 2)
        w0 = T0 * in0 * eta_norm_f * qual0
        gx0, gy0 = jnp.clip(px0, 0.0, 1.0) * (G - 1), jnp.clip(py0, 0.0, 1.0) * (G - 1)
        i0 = jnp.clip(jnp.floor(gx0), 0, G - 2).astype(jnp.int32)
        j0 = jnp.clip(jnp.floor(gy0), 0, G - 2).astype(jnp.int32)
        tx, ty = gx0 - i0, gy0 - j0
        i0g = i0 * G + j0
        wg0 = jnp.zeros(G * G, dtype=jnp.float32)
        wg0 = wg0.at[i0g].add((1.0 - tx) * (1.0 - ty) * w0, mode="promise_in_bounds")
        wg0 = wg0.at[i0g + G].add(tx * (1.0 - ty) * w0, mode="promise_in_bounds")
        wg0 = wg0.at[i0g + 1].add((1.0 - tx) * ty * w0, mode="promise_in_bounds")
        wg0 = wg0.at[i0g + G + 1].add(tx * ty * w0, mode="promise_in_bounds")
        return coeffs_1(wg0), jnp.sum(w0)

    def loss_batch(x_batch, U, phik, past_c, past_m):
        B = x_batch.shape[0]
        BH = B * H
        xf = x_batch.reshape(BH, 5)
        x, y, th, om = xf[:, 0], xf[:, 1], xf[:, 2], xf[:, 4]
        c, s = jnp.cos(th), jnp.sin(th)
        px1 = (jnp.stack([x, c, -s], axis=-1) @ PX_MAT).reshape(-1)
        py1 = (jnp.stack([y, s, c], axis=-1) @ PX_MAT).reshape(-1)
        if vis:
            sdfs1 = env.obs_sdf_xy(px1, py1)
            sig1 = env.SIGMA_MAX * jax.nn.sigmoid(-sdfs1 * inv_tv)
            cs1 = (sig1.reshape(-1, NS) @ tril_dr).reshape(-1)
            T1 = jnp.maximum(jnp.exp(-cs1) - V_MIN, 0.0) * inv_1vm
        else:
            T1 = 1.0
        in1 = (jax.nn.sigmoid((mhalf - jnp.abs(px1 - 0.5)) * inv_tb) *
               jax.nn.sigmoid((mhalf - jnp.abs(py1 - 0.5)) * inv_tb))
        Tw2 = (T1 * in1).reshape(BH, N)
        qual = 1.0 / (1.0 + (om * inv_wb) ** 2)
        log_q = -jnp.log1p(-jnp.minimum(env.P_LOOK * qual, env.P_MAX))
        ef_b = (Tw2 * (log_q[:, None] * share_f[None, :])).reshape(B, -1)
        wf_b = optbar((Tw2 * (qual[:, None] * eta_norm_f[None, :])).reshape(B, -1))

        eg3, wg2 = jax.lax.map(_splat_one, (px1.reshape(B, -1), py1.reshape(B, -1), ef_b, wf_b))
        total = env.barrier(x_batch)

        if w_e != 0.0:
            ox, oy = jnp.clip(xf[:, 0], 0.0, 1.0) * (G - 1), jnp.clip(xf[:, 1], 0.0, 1.0) * (G - 1)
            oi0 = jnp.clip(jnp.floor(ox), 0, G - 2).astype(jnp.int32)
            oj0 = jnp.clip(jnp.floor(oy), 0, G - 2).astype(jnp.int32)
            otx, oty = ox - oi0, oy - oj0
            oi0g = jnp.repeat(jnp.arange(B, dtype=jnp.int32) * (G * G), H) + oi0 * G + oj0
            wg = wg2.reshape(-1)
            wg = wg.at[oi0g].add((1.0 - otx) * (1.0 - oty) * w_self, mode="promise_in_bounds")
            wg = wg.at[oi0g + G].add(otx * (1.0 - oty) * w_self, mode="promise_in_bounds")
            wg = wg.at[oi0g + 1].add((1.0 - otx) * oty * w_self, mode="promise_in_bounds")
            wg = wg.at[oi0g + G + 1].add(otx * oty * w_self, mode="promise_in_bounds")
            wg2 = wg.reshape(B, G * G)
            mass = jnp.sum(wf_b, axis=-1) + past_m + Hf * w_self
            ck = (coeffs_b(wg2) + past_c[None]) / mass.reshape((B,) + (1,) * lam.ndim)
            ergodic = jnp.sum(lam[None] * jnp.square(ck - phik[None]), axis=erg_axes)
            total = total + w_e * ergodic

        if w_s != 0.0:
            tmp = (eg3.reshape(B * G, G) @ blur).reshape(B, G, G)
            exposure = jnp.swapaxes((jnp.swapaxes(tmp, 1, 2).reshape(B * G, G) @ blur).reshape(B, G, G), 1, 2).reshape(B, G * G)
            p_miss = jnp.sum(optbar(U[None, :] * jnp.exp(-exposure)), axis=-1) * dx_sq
            total = total + w_s * p_miss

        return total

    def loss_grad(x_traj, U, phik, past_c, past_m):
        x, y, th, om = x_traj[:, 0], x_traj[:, 1], x_traj[:, 2], x_traj[:, 4]
        c, s = jnp.cos(th), jnp.sin(th)
        rx2 = jnp.stack([c, -s], axis=-1) @ ROT_MAT
        ry2 = jnp.stack([s, c], axis=-1) @ ROT_MAT
        rx1, ry1 = rx2.reshape(-1), ry2.reshape(-1)
        px1 = (x[:, None] + rx2).reshape(-1)
        py1 = (y[:, None] + ry2).reshape(-1)

        if vis:
            sdfs1, sdf_gx1, sdf_gy1 = env.obs_sdf_xy_val_grad(px1, py1)
            sig_occ1 = jax.nn.sigmoid(-sdfs1 * inv_tv)
            sigma_occ1 = env.SIGMA_MAX * sig_occ1
            cs1 = (sigma_occ1.reshape(-1, NS) @ tril_dr).reshape(-1)
            T_raw1 = jnp.exp(-cs1)
            T_vis1 = jnp.maximum(T_raw1 - V_MIN, 0.0) * inv_1vm
        else:
            T_vis1 = jnp.ones_like(px1)

        dx_h1, dy_h1 = px1 - 0.5, py1 - 0.5
        sx_in1 = jax.nn.sigmoid((mhalf - jnp.abs(dx_h1)) * inv_tb)
        sy_in1 = jax.nn.sigmoid((mhalf - jnp.abs(dy_h1)) * inv_tb)
        inside1 = sx_in1 * sy_in1
        Tw1 = T_vis1 * inside1

        om_s = om * inv_wb
        qual = 1.0 / (1.0 + om_s * om_s)
        p_eff = jnp.minimum(env.P_LOOK * qual, env.P_MAX)
        log_q = -jnp.log1p(-p_eff)
        dqual_dom = -2.0 * qual * qual * om_s * inv_wb
        dlogq_dom = (env.P_LOOK / (1.0 - p_eff)) * dqual_dom
        Tw2 = Tw1.reshape(H, N)
        ef1 = (Tw2 * (log_q[:, None] * share_f[None, :])).reshape(-1)
        wf1 = optbar((Tw2 * (qual[:, None] * eta_norm_f[None, :])).reshape(-1))

        in_x1, in_y1 = (px1 > 0.0) & (px1 < 1.0), (py1 > 0.0) & (py1 < 1.0)
        gx_c, gy_c = jnp.clip(px1, 0.0, 1.0) * (G - 1), jnp.clip(py1, 0.0, 1.0) * (G - 1)
        i0 = jnp.clip(jnp.floor(gx_c), 0, G - 2).astype(jnp.int32)
        j0 = jnp.clip(jnp.floor(gy_c), 0, G - 2).astype(jnp.int32)
        tx, ty = gx_c - i0, gy_c - j0
        a00, a10, a01, a11 = (1.0 - tx) * (1.0 - ty), tx * (1.0 - ty), (1.0 - tx) * ty, tx * ty
        i0g = i0 * G + j0
        ew = jnp.stack([ef1, wf1], axis=-1)
        out = jnp.zeros((G * G, 2), dtype=jnp.float32)
        out = out.at[i0g].add(a00[:, None] * ew, mode="promise_in_bounds")
        out = out.at[i0g + G].add(a10[:, None] * ew, mode="promise_in_bounds")
        out = out.at[i0g + 1].add(a01[:, None] * ew, mode="promise_in_bounds")
        out = out.at[i0g + G + 1].add(a11[:, None] * ew, mode="promise_in_bounds")
        eg2 = out[:, 0].reshape(G, G)
        wg = out[:, 1]

        sc = float(G - 1)
        if w_e != 0.0:
            ox_in, oy_in = (x > 0.0) & (x < 1.0), (y > 0.0) & (y < 1.0)
            ox_c, oy_c = jnp.clip(x, 0.0, 1.0) * (G - 1), jnp.clip(y, 0.0, 1.0) * (G - 1)
            oi0 = jnp.clip(jnp.floor(ox_c), 0, G - 2).astype(jnp.int32)
            oj0 = jnp.clip(jnp.floor(oy_c), 0, G - 2).astype(jnp.int32)
            otx, oty = ox_c - oi0, oy_c - oj0
            oi0g = oi0 * G + oj0
            wg = wg.at[oi0g].add((1.0 - otx) * (1.0 - oty) * w_self, mode="promise_in_bounds")
            wg = wg.at[oi0g + G].add(otx * (1.0 - oty) * w_self, mode="promise_in_bounds")
            wg = wg.at[oi0g + 1].add((1.0 - otx) * oty * w_self, mode="promise_in_bounds")
            wg = wg.at[oi0g + G + 1].add(otx * oty * w_self, mode="promise_in_bounds")
            mass = jnp.sum(wf1) + past_m + Hf * w_self
            ck = (coeffs_1(wg) + past_c) / mass
            r_k = (2.0 * w_e / mass) * lam * (ck - phik)
            P_grid = adjoint_1(r_k)
            d_mass = -jnp.sum(r_k * ck)
            op00, op10, op01, op11 = P_grid[oi0g], P_grid[oi0g + G], P_grid[oi0g + 1], P_grid[oi0g + G + 1]
            g_ox = jnp.where(ox_in, sc * w_self * ((1.0 - oty) * (op10 - op00) + oty * (op11 - op01)), 0.0)
            g_oy = jnp.where(oy_in, sc * w_self * ((1.0 - otx) * (op01 - op00) + otx * (op11 - op10)), 0.0)
        else:
            P_grid = jnp.zeros(G * G, dtype=jnp.float32)
            d_mass = jnp.float32(0.0)
            g_ox = jnp.zeros(H, dtype=jnp.float32)
            g_oy = jnp.zeros(H, dtype=jnp.float32)

        if w_s != 0.0:
            exposure = (blur @ eg2 @ blur).reshape(-1)
            g_exp = (-w_s * dx_sq) * (U * jnp.exp(-exposure)).reshape(G, G)
            Q_grid = (blur @ g_exp @ blur).reshape(-1)
        else:
            Q_grid = jnp.zeros(G * G, dtype=jnp.float32)

        QP = jnp.stack([Q_grid, P_grid], axis=-1)
        qp00, qp10, qp01, qp11 = QP[i0g], QP[i0g + G], QP[i0g + 1], QP[i0g + G + 1]
        q00, p00 = qp00[:, 0], qp00[:, 1]
        q10, p10 = qp10[:, 0], qp10[:, 1]
        q01, p01 = qp01[:, 0], qp01[:, 1]
        q11, p11 = qp11[:, 0], qp11[:, 1]
        g_ef1 = a00 * q00 + a10 * q10 + a01 * q01 + a11 * q11
        g_wf1 = a00 * p00 + a10 * p10 + a01 * p01 + a11 * p11 + d_mass
        g_px_sp = jnp.where(in_x1, sc * (ef1 * ((1.0 - ty) * (q10 - q00) + ty * (q11 - q01)) +
                                         wf1 * ((1.0 - ty) * (p10 - p00) + ty * (p11 - p01))), 0.0)
        g_py_sp = jnp.where(in_y1, sc * (ef1 * ((1.0 - tx) * (q01 - q00) + tx * (q11 - q10)) +
                                         wf1 * ((1.0 - tx) * (p01 - p00) + tx * (p11 - p10))), 0.0)

        g_ef2, g_wf2 = g_ef1.reshape(H, N), g_wf1.reshape(H, N)
        g_Tw1 = (g_ef2 * (log_q[:, None] * share_f[None, :]) + g_wf2 * (qual[:, None] * eta_norm_f[None, :])).reshape(-1)
        g_om = (g_ef2 * Tw2) @ share_f * dlogq_dom + (g_wf2 * Tw2) @ eta_norm_f * dqual_dom

        g_in1 = g_Tw1 * T_vis1
        g_px_in = g_in1 * sy_in1 * sx_in1 * (1.0 - sx_in1) * (-jnp.where(dx_h1 >= 0.0, 1.0, -1.0) * inv_tb)
        g_py_in = g_in1 * sx_in1 * sy_in1 * (1.0 - sy_in1) * (-jnp.where(dy_h1 >= 0.0, 1.0, -1.0) * inv_tb)
        g_px1 = g_px_sp + g_px_in
        g_py1 = g_py_sp + g_py_in
        if vis:
            g_Traw1 = jnp.where(T_raw1 > V_MIN, g_Tw1 * inside1 * inv_1vm, 0.0)
            g_cs1 = -g_Traw1 * T_raw1
            g_sig1 = (g_cs1.reshape(-1, NS) @ tril_dr_T).reshape(-1)
            g_sdfs1 = -g_sig1 * sigma_occ1 * (1.0 - sig_occ1) * inv_tv
            g_px1 = g_px1 + g_sdfs1 * sdf_gx1
            g_py1 = g_py1 + g_sdfs1 * sdf_gy1

        g_x = g_px1.reshape(H, N) @ ONES_N + g_ox
        g_y = g_py1.reshape(H, N) @ ONES_N + g_oy
        g_th = (-g_px1 * ry1 + g_py1 * rx1).reshape(H, N) @ ONES_N
        return grad_barrier(x_traj) + jnp.stack([g_x, g_y, g_th, jnp.zeros(H, dtype=jnp.float32), g_om], axis=-1)

    return look_executed, loss_batch, loss_grad


def _build_3d_kernels(env, cfg, basis, lam, blur, dx_sq, coeffs_1, coeffs_b, adjoint_1):
    G, H, Hf = env.GRID_N, env.HORIZON, float(env.HORIZON)
    NR, NM = env.N_RAYS, env.N_MARCH
    vis = bool(cfg["vis"])
    w_e, w_s = float(cfg["w_e"]), float(cfg["w_s"])
    w_self = SELF_WEIGHT * float(NR)

    kern_area = 2.0 * np.pi * env.SIGMA_BAYES ** 2
    du = 2.0 * float(np.tan(env.VFOV_HALF)) / (env.CAM_G - 1)
    dv = 2.0 * float(np.tan(env.HFOV_HALF)) / (env.CAM_G - 1)
    cos_inc = jnp.maximum(-env.RAY_DIRS_BODY[:, 2], 0.45).astype(jnp.float32)
    inv_neg_dz = (1.0 / jnp.maximum(-env.RAY_DIRS_BODY[:, 2], 0.15)).astype(jnp.float32)
    rdx = np.asarray(env.RAY_DIRS_BODY[:, 0] * inv_neg_dz, dtype=np.float32)
    rdy = np.asarray(env.RAY_DIRS_BODY[:, 1] * inv_neg_dz, dtype=np.float32)
    RAY_MAT = jnp.array(np.ascontiguousarray(np.stack([rdx, rdy], axis=0)))  # (2, 49)
    rdx_j, rdy_j = jnp.array(rdx), jnp.array(rdy)
    march = env._MARCH.astype(jnp.float32)
    om_m = (1.0 - env._MARCH).astype(jnp.float32)
    share_scale = (du * dv / cos_inc / kern_area).astype(jnp.float32)
    ONES_NM = jnp.ones((NM,), dtype=jnp.float32)
    ONES_NR = jnp.ones((NR,), dtype=jnp.float32)

    mhalf = float(0.5 - env.MARGIN)
    inv_tb = float(1.0 / env.TAU_BND)
    inv_tv = float(1.0 / env.TAU_VIS)
    inv_1vm = float(1.0 / (1.0 - V_MIN))
    inv_r0 = float(1.0 / env.R0_RES)
    inv_nm = 1.0 / float(NM)
    grad_barrier = grad(env.barrier)
    erg_axes = tuple(range(1, lam.ndim + 1))

    def _splat_one(args):
        px, py, ef, wf = args
        return splat_pair(px, py, ef, wf, G)

    def look_executed(x0):
        x, y, z, psi = x0[0], x0[1], jnp.maximum(x0[2], 0.05), x0[3]
        c, s = jnp.cos(psi), jnp.sin(psi)
        ox = z * (c * rdx_j - s * rdy_j)
        oy = z * (s * rdx_j + c * rdy_j)
        hx, hy = x + ox, y + oy
        ranges = z * inv_neg_dz
        if vis:
            px3 = (x + ox[None, :] * march[:, None]).reshape(-1)
            py3 = (y + oy[None, :] * march[:, None]).reshape(-1)
            pz3 = jnp.broadcast_to(z * om_m[:, None], (NM, NR)).reshape(-1)
            sig = optbar(env.SIGMA_MAX * jax.nn.sigmoid(-env.building_sdf_xyz(px3, py3, pz3) * inv_tv))
            T0 = jnp.maximum(jnp.exp(-(ONES_NM @ sig.reshape(NM, NR)) * (ranges * inv_nm)) - V_MIN, 0.0) * inv_1vm
        else:
            T0 = jnp.ones((NR,), dtype=jnp.float32)
        in0 = (jax.nn.sigmoid((mhalf - jnp.abs(hx - 0.5)) * inv_tb) *
               jax.nn.sigmoid((mhalf - jnp.abs(hy - 0.5)) * inv_tb))
        r_s = jnp.maximum(ranges, 0.02) * inv_r0
        r_s2 = r_s * r_s
        w0 = T0 * in0 / (1.0 + r_s2 * r_s2)
        gx0, gy0 = jnp.clip(hx, 0.0, 1.0) * (G - 1), jnp.clip(hy, 0.0, 1.0) * (G - 1)
        i0 = jnp.clip(jnp.floor(gx0), 0, G - 2).astype(jnp.int32)
        j0 = jnp.clip(jnp.floor(gy0), 0, G - 2).astype(jnp.int32)
        tx, ty = gx0 - i0, gy0 - j0
        i0g = i0 * G + j0
        wg0 = jnp.zeros(G * G, dtype=jnp.float32)
        wg0 = wg0.at[i0g].add((1.0 - tx) * (1.0 - ty) * w0, mode="promise_in_bounds")
        wg0 = wg0.at[i0g + G].add(tx * (1.0 - ty) * w0, mode="promise_in_bounds")
        wg0 = wg0.at[i0g + 1].add((1.0 - tx) * ty * w0, mode="promise_in_bounds")
        wg0 = wg0.at[i0g + G + 1].add(tx * ty * w0, mode="promise_in_bounds")
        return coeffs_1(wg0), jnp.sum(w0)

    def loss_batch(x_batch, U, phik, past_c, past_m):
        B = x_batch.shape[0]
        BH = B * H
        xf = x_batch.reshape(BH, 8)
        x, y, z, psi = xf[:, 0:1], xf[:, 1:2], jnp.maximum(xf[:, 2:3], 0.05), xf[:, 3]
        c, s = jnp.cos(psi), jnp.sin(psi)
        ox = z * (jnp.stack([c, -s], axis=-1) @ RAY_MAT)  # (BH, 49)
        oy = z * (jnp.stack([s, c], axis=-1) @ RAY_MAT)
        hx1 = (x + ox).reshape(-1)
        hy1 = (y + oy).reshape(-1)
        rng2 = z * inv_neg_dz[None, :]
        rng1 = rng2.reshape(-1)

        if vis:
            m = march[:, None, None]
            px3 = (x[None] + ox[None] * m).reshape(-1)
            py3 = (y[None] + oy[None] * m).reshape(-1)
            pz3 = jnp.broadcast_to(z[None] * om_m[:, None, None], (NM, BH, NR)).reshape(-1)
            sdfs1 = env.building_sdf_xyz(px3, py3, pz3)
            sig1 = optbar(env.SIGMA_MAX * jax.nn.sigmoid(-sdfs1 * inv_tv))
            sigma_sum1 = ONES_NM @ sig1.reshape(NM, -1)
            T1 = jnp.maximum(jnp.exp(-sigma_sum1 * (rng1 * inv_nm)) - V_MIN, 0.0) * inv_1vm
        else:
            T1 = 1.0

        in1 = (jax.nn.sigmoid((mhalf - jnp.abs(hx1 - 0.5)) * inv_tb) *
               jax.nn.sigmoid((mhalf - jnp.abs(hy1 - 0.5)) * inv_tb))
        Tw1 = T1 * in1
        r_s = jnp.maximum(rng1, 0.02) * inv_r0
        r_s2 = r_s * r_s
        p_raw1 = 1.0 / (1.0 + r_s2 * r_s2)
        p1 = jnp.clip(p_raw1, 0.0, env.P_MAX)
        share1 = jnp.clip((share_scale[None, :] * rng2 * rng2).reshape(-1), 0.0, 1.0)
        ef_b = (Tw1 * (-jnp.log1p(-p1)) * share1).reshape(B, -1)
        wf_b = optbar((Tw1 * p_raw1).reshape(B, -1))

        eg3, wg2 = jax.lax.map(_splat_one, (hx1.reshape(B, -1), hy1.reshape(B, -1), ef_b, wf_b))
        total = env.barrier(x_batch)

        if w_e != 0.0:
            ox_, oy_ = jnp.clip(xf[:, 0], 0.0, 1.0) * (G - 1), jnp.clip(xf[:, 1], 0.0, 1.0) * (G - 1)
            oi0 = jnp.clip(jnp.floor(ox_), 0, G - 2).astype(jnp.int32)
            oj0 = jnp.clip(jnp.floor(oy_), 0, G - 2).astype(jnp.int32)
            otx, oty = ox_ - oi0, oy_ - oj0
            oi0g = jnp.repeat(jnp.arange(B, dtype=jnp.int32) * (G * G), H) + oi0 * G + oj0
            wg = wg2.reshape(-1)
            wg = wg.at[oi0g].add((1.0 - otx) * (1.0 - oty) * w_self, mode="promise_in_bounds")
            wg = wg.at[oi0g + G].add(otx * (1.0 - oty) * w_self, mode="promise_in_bounds")
            wg = wg.at[oi0g + 1].add((1.0 - otx) * oty * w_self, mode="promise_in_bounds")
            wg = wg.at[oi0g + G + 1].add(otx * oty * w_self, mode="promise_in_bounds")
            wg2 = wg.reshape(B, G * G)
            mass = jnp.sum(wf_b, axis=-1) + past_m + Hf * w_self
            ck = (coeffs_b(wg2) + past_c[None]) / mass.reshape((B,) + (1,) * lam.ndim)
            ergodic = jnp.sum(lam[None] * jnp.square(ck - phik[None]), axis=erg_axes)
            total = total + w_e * ergodic

        if w_s != 0.0:
            tmp = (eg3.reshape(B * G, G) @ blur).reshape(B, G, G)
            exposure = jnp.swapaxes((jnp.swapaxes(tmp, 1, 2).reshape(B * G, G) @ blur).reshape(B, G, G), 1, 2).reshape(B, G * G)
            p_miss = jnp.sum(optbar(U[None, :] * jnp.exp(-exposure)), axis=-1) * dx_sq
            total = total + w_s * p_miss

        return total

    def loss_grad(x_traj, U, phik, past_c, past_m):
        x, y, z_raw, psi = x_traj[:, 0:1], x_traj[:, 1:2], x_traj[:, 2:3], x_traj[:, 3]
        z = jnp.maximum(z_raw, 0.05)
        c, s = jnp.cos(psi), jnp.sin(psi)
        dx_r = jnp.stack([c, -s], axis=-1) @ RAY_MAT
        dy_r = jnp.stack([s, c], axis=-1) @ RAY_MAT
        ox, oy = z * dx_r, z * dy_r
        hx1, hy1 = (x + ox).reshape(-1), (y + oy).reshape(-1)
        rng2 = z * inv_neg_dz[None, :]
        rng1 = rng2.reshape(-1)

        if vis:
            m = march[:, None, None]
            px3 = (x[None] + ox[None] * m).reshape(-1)
            py3 = (y[None] + oy[None] * m).reshape(-1)
            pz3 = jnp.broadcast_to(z[None] * om_m[:, None, None], (NM, H, NR)).reshape(-1)
            sdfs1, sgx1, sgy1, sgz1 = env.building_sdf_xyz_val_grad(px3, py3, pz3)
            sig_occ1 = optbar(jax.nn.sigmoid(-sdfs1 * inv_tv))
            sigma_occ1 = env.SIGMA_MAX * sig_occ1
            sigma_sum1 = ONES_NM @ sigma_occ1.reshape(NM, -1)
            T_raw1 = jnp.exp(-sigma_sum1 * (rng1 * inv_nm))
            T_vis1 = jnp.maximum(T_raw1 - V_MIN, 0.0) * inv_1vm
        else:
            T_vis1 = jnp.ones_like(hx1)

        dx_h1, dy_h1 = hx1 - 0.5, hy1 - 0.5
        sx_in1 = jax.nn.sigmoid((mhalf - jnp.abs(dx_h1)) * inv_tb)
        sy_in1 = jax.nn.sigmoid((mhalf - jnp.abs(dy_h1)) * inv_tb)
        inside1 = sx_in1 * sy_in1
        Tw1 = T_vis1 * inside1

        r_s = jnp.maximum(rng1, 0.02) * inv_r0
        r_s2 = r_s * r_s
        p_raw1 = 1.0 / (1.0 + r_s2 * r_s2)
        p1 = jnp.clip(p_raw1, 0.0, env.P_MAX)
        log_p1 = -jnp.log1p(-p1)
        share_raw1 = (share_scale[None, :] * rng2 * rng2).reshape(-1)
        share1 = jnp.clip(share_raw1, 0.0, 1.0)
        ef1 = Tw1 * log_p1 * share1
        wf1 = optbar(Tw1 * p_raw1)

        in_x1, in_y1 = (hx1 > 0.0) & (hx1 < 1.0), (hy1 > 0.0) & (hy1 < 1.0)
        gx_c, gy_c = jnp.clip(hx1, 0.0, 1.0) * (G - 1), jnp.clip(hy1, 0.0, 1.0) * (G - 1)
        i0 = jnp.clip(jnp.floor(gx_c), 0, G - 2).astype(jnp.int32)
        j0 = jnp.clip(jnp.floor(gy_c), 0, G - 2).astype(jnp.int32)
        tx, ty = gx_c - i0, gy_c - j0
        a00, a10, a01, a11 = (1.0 - tx) * (1.0 - ty), tx * (1.0 - ty), (1.0 - tx) * ty, tx * ty
        i0g = i0 * G + j0
        ew = jnp.stack([ef1, wf1], axis=-1)
        out = jnp.zeros((G * G, 2), dtype=jnp.float32)
        out = out.at[i0g].add(a00[:, None] * ew, mode="promise_in_bounds")
        out = out.at[i0g + G].add(a10[:, None] * ew, mode="promise_in_bounds")
        out = out.at[i0g + 1].add(a01[:, None] * ew, mode="promise_in_bounds")
        out = out.at[i0g + G + 1].add(a11[:, None] * ew, mode="promise_in_bounds")
        eg2 = out[:, 0].reshape(G, G)
        wg = out[:, 1]

        sc = float(G - 1)
        if w_e != 0.0:
            ox_r, oy_r = x_traj[:, 0], x_traj[:, 1]
            ox_in, oy_in = (ox_r > 0.0) & (ox_r < 1.0), (oy_r > 0.0) & (oy_r < 1.0)
            ox_c, oy_c = jnp.clip(ox_r, 0.0, 1.0) * (G - 1), jnp.clip(oy_r, 0.0, 1.0) * (G - 1)
            oi0 = jnp.clip(jnp.floor(ox_c), 0, G - 2).astype(jnp.int32)
            oj0 = jnp.clip(jnp.floor(oy_c), 0, G - 2).astype(jnp.int32)
            otx, oty = ox_c - oi0, oy_c - oj0
            oi0g = oi0 * G + oj0
            wg = wg.at[oi0g].add((1.0 - otx) * (1.0 - oty) * w_self, mode="promise_in_bounds")
            wg = wg.at[oi0g + G].add(otx * (1.0 - oty) * w_self, mode="promise_in_bounds")
            wg = wg.at[oi0g + 1].add((1.0 - otx) * oty * w_self, mode="promise_in_bounds")
            wg = wg.at[oi0g + G + 1].add(otx * oty * w_self, mode="promise_in_bounds")
            mass = jnp.sum(wf1) + past_m + Hf * w_self
            ck = (coeffs_1(wg) + past_c) / mass
            r_k = (2.0 * w_e / mass) * lam * (ck - phik)
            P_grid = adjoint_1(r_k)
            d_mass = -jnp.sum(r_k * ck)
            op00, op10, op01, op11 = P_grid[oi0g], P_grid[oi0g + G], P_grid[oi0g + 1], P_grid[oi0g + G + 1]
            g_ox_own = jnp.where(ox_in, sc * w_self * ((1.0 - oty) * (op10 - op00) + oty * (op11 - op01)), 0.0)
            g_oy_own = jnp.where(oy_in, sc * w_self * ((1.0 - otx) * (op01 - op00) + otx * (op11 - op10)), 0.0)
        else:
            P_grid = jnp.zeros(G * G, dtype=jnp.float32)
            d_mass = jnp.float32(0.0)
            g_ox_own = jnp.zeros(H, dtype=jnp.float32)
            g_oy_own = jnp.zeros(H, dtype=jnp.float32)

        if w_s != 0.0:
            exposure = (blur @ eg2 @ blur).reshape(-1)
            g_exp = (-w_s * dx_sq) * (U * jnp.exp(-exposure)).reshape(G, G)
            Q_grid = (blur @ g_exp @ blur).reshape(-1)
        else:
            Q_grid = jnp.zeros(G * G, dtype=jnp.float32)

        QP = jnp.stack([Q_grid, P_grid], axis=-1)
        qp00, qp10, qp01, qp11 = QP[i0g], QP[i0g + G], QP[i0g + 1], QP[i0g + G + 1]
        q00, p00 = qp00[:, 0], qp00[:, 1]
        q10, p10 = qp10[:, 0], qp10[:, 1]
        q01, p01 = qp01[:, 0], qp01[:, 1]
        q11, p11 = qp11[:, 0], qp11[:, 1]
        g_ef1 = a00 * q00 + a10 * q10 + a01 * q01 + a11 * q11
        g_wf1 = a00 * p00 + a10 * p10 + a01 * p01 + a11 * p11 + d_mass
        g_hx1 = jnp.where(in_x1, sc * (ef1 * ((1.0 - ty) * (q10 - q00) + ty * (q11 - q01)) +
                                       wf1 * ((1.0 - ty) * (p10 - p00) + ty * (p11 - p01))), 0.0)
        g_hy1 = jnp.where(in_y1, sc * (ef1 * ((1.0 - tx) * (q01 - q00) + tx * (q11 - q10)) +
                                       wf1 * ((1.0 - tx) * (p01 - p00) + tx * (p11 - p10))), 0.0)

        g_Tw1 = g_ef1 * log_p1 * share1 + g_wf1 * p_raw1
        dp_dr1 = jnp.where(rng1 > 0.02, -4.0 * p_raw1 * p_raw1 * r_s2 * r_s * inv_r0, 0.0)
        dlogp_dr1 = jnp.where((p_raw1 > 0.0) & (p_raw1 < env.P_MAX), dp_dr1 / (1.0 - p1), 0.0)
        dshare_dr1 = jnp.where((share_raw1 > 0.0) & (share_raw1 < 1.0), 2.0 * (share_scale[None, :] * rng2).reshape(-1), 0.0)
        g_ranges1 = g_ef1 * Tw1 * (dlogp_dr1 * share1 + log_p1 * dshare_dr1) + g_wf1 * Tw1 * dp_dr1

        g_in1 = g_Tw1 * T_vis1
        g_hx1 = g_hx1 + g_in1 * sy_in1 * sx_in1 * (1.0 - sx_in1) * (-jnp.where(dx_h1 >= 0.0, 1.0, -1.0) * inv_tb)
        g_hy1 = g_hy1 + g_in1 * sx_in1 * sy_in1 * (1.0 - sy_in1) * (-jnp.where(dy_h1 >= 0.0, 1.0, -1.0) * inv_tb)

        g_hx2, g_hy2 = g_hx1.reshape(H, NR), g_hy1.reshape(H, NR)
        if vis:
            g_Traw1 = jnp.where(T_raw1 > V_MIN, g_Tw1 * inside1 * inv_1vm, 0.0)
            g_exp_arg1 = -g_Traw1 * T_raw1
            g_ranges1 = g_ranges1 + g_exp_arg1 * (sigma_sum1 * inv_nm)
            g_sig_sum1 = g_exp_arg1 * (rng1 * inv_nm)
            g_sdfs1 = (-(g_sig_sum1[None, :] * (sigma_occ1 * (1.0 - sig_occ1) * inv_tv).reshape(NM, -1))).reshape(-1)
            g_px3 = optbar((g_sdfs1 * sgx1).reshape(NM, -1))
            g_py3 = optbar((g_sdfs1 * sgy1).reshape(NM, -1))
            g_pz3 = optbar((g_sdfs1 * sgz1).reshape(NM, -1))
            g_px_sum = (ONES_NM @ g_px3).reshape(H, NR)
            g_py_sum = (ONES_NM @ g_py3).reshape(H, NR)
            g_ox_ray = g_hx2 + (march @ g_px3).reshape(H, NR)
            g_oy_ray = g_hy2 + (march @ g_py3).reshape(H, NR)
            g_pz_m_sum = (om_m @ g_pz3).reshape(H, NR)
        else:
            g_px_sum = 0.0
            g_py_sum = 0.0
            g_ox_ray = g_hx2
            g_oy_ray = g_hy2
            g_pz_m_sum = 0.0

        g_x = (g_hx2 + g_px_sum) @ ONES_NR + g_ox_own
        g_y = (g_hy2 + g_py_sum) @ ONES_NR + g_oy_own
        g_z_pos = (g_ranges1.reshape(H, NR) * inv_neg_dz[None, :] + g_ox_ray * dx_r + g_oy_ray * dy_r + g_pz_m_sum) @ ONES_NR
        g_z = jnp.where(z_raw[:, 0] > 0.05, g_z_pos, 0.0)
        g_psi = (-g_ox_ray * oy + g_oy_ray * ox) @ ONES_NR
        z4 = jnp.zeros(H, dtype=jnp.float32)
        return grad_barrier(x_traj) + jnp.stack([g_x, g_y, g_z, g_psi, z4, z4, z4, z4], axis=-1)

    return look_executed, loss_batch, loss_grad


class Planner:
    bayes = True

    def __init__(self, env, cfg):
        self.env, self.mem = env, int(cfg["mem"])
        G = env.GRID_N
        lin = np.linspace(0.0, 1.0, G)
        gxy = np.stack(np.meshgrid(lin, lin, indexing="ij"), axis=-1)
        domain = env.TRAVERSABLE & np.all((gxy >= env.MARGIN) & (gxy <= 1.0 - env.MARGIN), axis=-1)
        dx = float(lin[1] - lin[0])
        dx_sq = dx * dx
        dom = jnp.array(domain.reshape(-1).astype(np.float32))
        i = np.arange(G)
        blur = jnp.array(np.exp(-((i[:, None] - i[None, :]) * dx) ** 2 /
                                (2.0 * env.SIGMA_BAYES ** 2)).astype(np.float32))

        if cfg["basis"] == "free":
            basis = FreeSpaceBasis(domain, cfg["modes"])
            lam = basis.weights()
        else:
            basis = env.COS
            lam = basis.weights(sobolev=True)

        coeffs_1, coeffs_b, adjoint_1, coeff_shape = _make_basis_ops(basis, cfg, G)
        builder = _build_2d_kernels if env.NAME == "2d" else _build_3d_kernels
        look_executed, loss_batch, loss_grad = builder(
            env, cfg, basis, lam, blur, dx_sq, coeffs_1, coeffs_b, adjoint_1
        )

        agent = _bryson(env.AGENT, env.LIMITS)
        pulses = _pulses(env.HORIZON, env.LIMITS, env.DT, cfg["seed"])
        descent = make_lqr_stepper(env, agent)
        mem = self.mem
        zero_c = jnp.zeros(coeff_shape, dtype=jnp.float32)
        zero_m = jnp.float32(0.0)

        @jit
        def step(x0, u_init, q_flat, win_c, win_m, ptr):
            U_raw = q_flat * dom
            U = U_raw / (jnp.sum(U_raw) * dx_sq + 1e-12)
            phik = basis.project(q_flat)

            if mem > 0:
                c_now, m_now = look_executed(x0)
                win_c = win_c.at[ptr].set(c_now)
                win_m = win_m.at[ptr].set(m_now)
                ptr_new = (ptr + 1) % mem
                past_c = jnp.sum(win_c, axis=0)
                past_m = jnp.sum(win_m)
            else:
                ptr_new = ptr
                past_c, past_m = zero_c, zero_m

            if pulses is not None:
                cand = jnp.concatenate([u_init[None], u_init[None] + pulses], axis=0)
                x_cand = vmap(agent.traj_sim, in_axes=(None, 0))(x0, cand)
                c_cand = loss_batch(x_cand, U, phik, past_c, past_m)
                best = jnp.argmin(c_cand)
                u0, x_cur, c_cur = cand[best], x_cand[best], c_cand[best]
            else:
                u0 = u_init
                x_cur = agent.traj_sim(x0, u0)
                c_cur = loss_batch(x_cur[None], U, phik, past_c, past_m)[0]

            def cond(state):
                return (state[0] < env.SOLVER_ITERS) & state[4]

            def body(state):
                k, u, x, c0, _ = state
                v = _rescale(descent(x, u, loss_grad(x, U, phik, past_c, past_m)), "bryson", env.LIMITS)
                u_try = u[None] + NZ_STEP_SIZES[:, None, None] * v[None]
                x_try = vmap(agent.traj_sim, in_axes=(None, 0))(x0, u_try)
                c_try = loss_batch(x_try, U, phik, past_c, past_m)
                best_nz = jnp.argmin(c_try)
                better = c_try[best_nz] < c0
                return (k + 1,
                        jnp.where(better, u_try[best_nz], u),
                        jnp.where(better, x_try[best_nz], x),
                        jnp.where(better, c_try[best_nz], c0),
                        better)

            _, u_fin, x_fin, _, _ = jax.lax.while_loop(
                cond, body, (jnp.int32(0), u0, x_cur, c_cur, jnp.bool_(True))
            )
            return x_fin[0], shift(u_fin), win_c, win_m, ptr_new

        self.basis, self.domain = basis, domain
        self._coeff_shape = coeff_shape
        self._step = step

    def reset(self, trial, x, q):
        self.u = jnp.zeros((self.env.HORIZON, self.env.AGENT.u_dim), dtype=jnp.float32)
        slots = max(self.mem, 1)
        self._win_c = jnp.zeros((slots,) + self._coeff_shape, dtype=jnp.float32)
        self._win_m = jnp.zeros((slots,), dtype=jnp.float32)
        self._ptr = jnp.int32(0)

    def act(self, x, q, t):
        x_next, self.u, self._win_c, self._win_m, self._ptr = self._step(
            x, self.u, q, self._win_c, self._win_m, self._ptr
        )
        return x_next
