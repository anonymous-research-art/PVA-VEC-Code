"""
Baselines of both benchmarks. Every method uses the dynamics, barrier, belief filter and detection model
of the environment and the shared receding-horizon iLQR.

  point, point_alt   Point-EC: ergodic control of the robot position in the cosine basis; in Benchmark II
                     (point_alt) with a cruise-altitude term, since the objective has none in altitude
  orig, bayes_orig   Orig-VEC: the same with the nominal sensor footprint, on the prior or (bayes_orig)
                     on the Bayesian belief
  kl, klcem          KL-Footprint: the footprint KL objective of Ayvali et al., by iLQR or (Benchmark I)
                     by cross-entropy optimization of the whole trajectory
  hedac              the heat potential of Bilaloglu et al., followed with the iLQR
  nbv                next-best-view: candidate views scored by expected detected belief mass, discounted
                     by geodesic distance, and reached along the geodesic path

No baseline models the yaw-rate-limited detection of Benchmark I; `cruise` lets one turn below a fraction
of the yaw-rate limit, the counterpart of the cruise altitude in Benchmark II.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import jit, vmap
from jax.scipy.ndimage import map_coordinates
from scipy import sparse
from scipy.ndimage import distance_transform_edt
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import factorized

from .ilqr import make_solver, shift

Z_CRUISE = 0.38         # default cruise altitude of the altitude-blind baselines (3.8 m)
CLEARANCE = 0.012       # obstacles are inflated by the body radius plus this for paths and heat

_POLICIES = {}


def make(env, kind, param=None, u_ref=None, lam="abs", cruise=None, seed=0.0):
    """A baseline policy, cached per setting. param: the weight of the objective (point, orig, bayes_orig,
    hedac; in Benchmark II optionally (weight, cruise altitude) for point_alt and hedac), (floor, weight)
    for kl, the distance discount for nbv. u_ref, seed: see ilqr.make_solver. lam: "abs" or "sob" modal
    weights of the cosine basis."""
    param = tuple(param) if isinstance(param, list) else param
    cruise = None if cruise is None or float(cruise) >= 1.0 else float(cruise)
    key = (env.NAME, kind, param, u_ref, lam, cruise, seed)
    if key not in _POLICIES:
        z_cruise = Z_CRUISE
        if kind in ("hedac", "point_alt") and isinstance(param, tuple):
            param, z_cruise = float(param[0]), float(param[1])
        solver = dict(u_ref=u_ref, seed=seed or 0.0, cruise=cruise)
        if kind in ("point", "point_alt", "orig", "bayes_orig"):
            policy = Ergodic(env, kind, 1.0 if param is None else float(param), lam == "sob", z_cruise, solver)
        elif kind == "kl":
            policy = KL(env, *param, solver)
        elif kind == "klcem":
            policy = KLCem(env, cruise)
        elif kind == "hedac":
            policy = Hedac(env, param, z_cruise, solver)
        else:
            policy = NBV(env, param, solver)
        _POLICIES[key] = policy
    return _POLICIES[key]


def _solver(env, loss, u_ref, seed, cruise):
    if cruise is None:
        return make_solver(env, loss, u_ref, seed)

    def cruising(x_traj, *args):
        over = jnp.maximum(jnp.abs(x_traj[:, 4]) - cruise * env.LIMITS[1], 0.0)
        return loss(x_traj, *args) + (20.0 / env.DT) * 0.05 * jnp.sum(over ** 2)

    return make_solver(env, cruising, u_ref, seed)


class _Receding:
    bayes = False

    def reset(self, trial, x, q):
        self.u = jnp.zeros((self.env.HORIZON, self.env.AGENT.u_dim), dtype=jnp.float32)

    def _apply(self, x_traj, u):
        self.u = shift(u)
        return x_traj[0]


# ============================================================================== ergodic baselines
class Ergodic(_Receding):
    def __init__(self, env, kind, w_e, sobolev, z_cruise, solver):
        self.env, self.bayes = env, kind == "bayes_orig"
        cos, H = env.COS, float(env.HORIZON)
        lam = cos.weights(sobolev)
        # Cruise-altitude weight of Benchmark II. The footprint of Orig-VEC depends on altitude, so its
        # weight is zero; the term stays in the objective, because the compiled arithmetic, and with it a
        # bit-identical replay of the stored records, depends on the terms that are present.
        w_z = 4.0 if kind == "point_alt" else 0.0

        def footprint(xt):
            pts = env.footprint_points(xt)
            inside = ((pts[:, 0] >= 0.0) & (pts[:, 0] <= 1.0) &
                      (pts[:, 1] >= 0.0) & (pts[:, 1] <= 1.0)).astype(jnp.float32)
            n = jnp.sum(inside)
            avg = cos.of_points(jnp.clip(pts, 0.0, 1.0), inside) / (n + 1e-8)
            return jnp.where(n > 0.0, avg, jnp.zeros_like(avg))

        stat = (lambda xt: cos.at(xt[:2])) if kind in ("point", "point_alt") else footprint

        def loss(x_traj, S, Z, phik):
            ck = (S + jnp.sum(vmap(stat)(x_traj), axis=0)) / (Z + H)
            cost = w_e * jnp.sum(lam * jnp.square(ck - phik))
            if env.NAME == "3d":
                cost = cost + w_z * jnp.mean(jnp.square(x_traj[:, 2] - z_cruise))
            return cost + env.barrier(x_traj)

        self._stat, self._project = jit(stat), jit(cos.project)
        self._solve = _solver(env, loss, **solver)

    def reset(self, trial, x, q):
        super().reset(trial, x, q)
        n = self.env.COS.n
        self._S, self._Z = jnp.zeros((n, n), dtype=jnp.float32), jnp.float32(0.0)
        # Coefficients of the prior, evaluated as in the runs behind the stored records: op by op in
        # Benchmark I, compiled in Benchmark II. The two differ in the last bit.
        self._phik = self.env.COS.project(q) if self.env.NAME == "2d" else self._project(q)

    def act(self, x, q, t):
        phik = self._project(q) if self.bayes else self._phik
        x_traj, u = self._solve(x, self.u, self._S, self._Z, phik)
        if not self.bayes:      # the statistic of the prior accumulates over the executed states
            self._S, self._Z = self._S + self._stat(x), self._Z + jnp.float32(1.0)
        return self._apply(x_traj, u)


# ============================================================================== KL-Footprint
@functools.lru_cache(maxsize=None)
def _kl_grid(env):
    """Coarse grid of the KL objective: points, spacing, free mask and the footprint kernel on it."""
    lin = jnp.linspace(0.0, 1.0, 36)
    pts = jnp.stack([g.ravel() for g in jnp.meshgrid(lin, lin, indexing="ij")], axis=-1)
    dx = lin[1] - lin[0]
    free = env.is_free(pts).astype(jnp.float32)

    def kernel(xt):
        mu, sigma = env.footprint_gaussian(xt)
        d2 = jnp.sum(jnp.square(pts - mu[None, :]), axis=-1)
        g = jnp.exp(-0.5 * d2 / (sigma ** 2)) * free
        return g / (jnp.sum(g) * dx * dx + 1e-8)

    def target(trial):
        raw = vmap(env.mixture(trial))(pts) * free
        return raw / (jnp.sum(raw) * dx * dx + 1e-12)

    return pts, dx, jit(kernel), target


class KL(_Receding):
    def __init__(self, env, eps, weight, solver):
        self.env = env
        pts, dx, kernel, self._target = _kl_grid(env)
        self._kernel, self._cells = kernel, len(pts)

        def loss(x_traj, P, T, q_kl):
            p = (P + jnp.sum(vmap(kernel)(x_traj), axis=0)) / (T + float(env.HORIZON))
            return weight * (-jnp.sum(q_kl * jnp.log(p + eps)) * dx ** 2) + env.barrier(x_traj)

        self._solve = _solver(env, loss, **solver)

    def reset(self, trial, x, q):
        super().reset(trial, x, q)
        self._q = self._target(trial)
        self._P, self._T = jnp.zeros(self._cells, dtype=jnp.float32), jnp.float32(0.0)

    def act(self, x, q, t):
        x_traj, u = self._solve(x, self.u, self._P, self._T, self._q)
        self._P, self._T = self._P + self._kernel(x), self._T + jnp.float32(1.0)
        return self._apply(x_traj, u)


class KLCem:
    """The KL objective over the whole budget, in the spirit of the original: cross-entropy optimization
    of piecewise-constant speed commands, planned once at the start (Benchmark I)."""
    bayes = False

    def __init__(self, env, cruise, seg=10, n_samp=256, n_elite=26, n_iter=40, eps=1e-6):
        self.env = env
        _, dx, kernel, self._target = _kl_grid(env)
        n_seg = env.MAX_STEPS // seg
        cf = 1.0 if cruise is None else cruise
        lo, hi = jnp.array([0.0, -2.4 * cf]), jnp.array([0.42, 2.4 * cf])

        def rollout(x0, params):
            def f(x, vd):
                u = jnp.array([jnp.clip(6.0 * (vd[0] - x[3]), -3.0, 3.0), jnp.clip(6.0 * (vd[1] - x[4]), -5.0, 5.0)])
                xn, _ = env.AGENT.dyn_step(x, u)
                return xn, xn

            return jax.lax.scan(f, x0, jnp.repeat(params, seg, axis=0))[1]

        def cost(params, x0, q_kl):
            xs = rollout(x0, params)
            p = jnp.mean(vmap(kernel)(xs[::2]), axis=0)
            kl = -jnp.sum(q_kl * jnp.log(p + eps)) * dx ** 2
            hit = jnp.sum(vmap(lambda x: (env.body_sdf(x[:2]) < env.BODY_RADIUS + 0.01).astype(jnp.float32))(xs))
            return kl + env.barrier(xs) + 2.0 * hit

        @jit
        def plan(x0, q_kl, key):
            mu0 = jnp.tile(jnp.array([0.30, 0.0]), (n_seg, 1))
            sd0 = jnp.tile(jnp.array([0.15, 1.4 * cf]), (n_seg, 1))

            def it(carry, k):
                mu, sd = carry
                smp = jnp.clip(mu + sd * jax.random.normal(k, (n_samp, n_seg, 2)), lo, hi)
                cs = vmap(cost, in_axes=(0, None, None))(smp, x0, q_kl)
                el = smp[jnp.argsort(cs)[:n_elite]]
                return (0.7 * jnp.mean(el, axis=0) + 0.3 * mu, 0.7 * jnp.std(el, axis=0) + 0.3 * sd), jnp.min(cs)

            (mu, _), _ = jax.lax.scan(it, (mu0, sd0), jax.random.split(key, n_iter))
            return rollout(x0, jnp.clip(mu, lo, hi))

        self._plan = plan

    def reset(self, trial, x, q):
        self._path = np.asarray(self._plan(x, self._target(trial), jax.random.PRNGKey(int(trial["trial_id"]))))

    def act(self, x, q, t):
        return jnp.array(self._path[t])


# ============================================================================== shared geometry
def _box_sdf(p, boxes):
    """Signed distance of points (N, D) to axis-aligned boxes given as (centre, half extent) rows."""
    d = p.shape[-1]
    q = np.abs(p[None] - boxes[:, None, :d]) - boxes[:, None, d:]
    outside = np.sqrt(np.sum(np.maximum(q, 0.0) ** 2, axis=-1))
    return np.min(outside + np.minimum(np.max(q, axis=-1), 0.0), axis=0)


def _sdf(env):
    return lambda p: _box_sdf(np.asarray(p, dtype=np.float64), env.BOXES)


def _on_ground(env, xy):
    return xy if env.POS == 2 else np.concatenate([xy, np.full((len(xy), 1), 0.01)], axis=1)


# ============================================================================== HEDAC
def _heat_solver(free, diff_len):
    """Factorized (I - diff_len^2 * Neumann Laplacian) on the free cells of an N x N grid."""
    N = free.shape[0]
    c = (diff_len / (1.0 / (N - 1))) ** 2
    entries = []
    for i in range(N):
        for j in range(N):
            idx = i * N + j
            if not free[i, j]:
                entries.append((idx, idx, 1.0))
                continue
            deg = 0.0
            for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ni, nj = i + di, j + dj
                if 0 <= ni < N and 0 <= nj < N and free[ni, nj]:
                    entries.append((idx, ni * N + nj, -c))
                    deg += c
            entries.append((idx, idx, 1.0 + deg))
    rows, cols, vals = zip(*entries)
    return factorized(sparse.csc_matrix((vals, (rows, cols)), shape=(N * N, N * N)))


@functools.lru_cache(maxsize=None)
def _heat_field(env):
    """Heat potential of a belief on the free configuration space (obstacles inflated by the body, so heat
    does not leak through gaps the robot cannot pass), extended to all cells by nearest neighbour."""
    G, N = env.GRID_N, env.GRID_N // 2
    lin = np.linspace(0.0, 1.0, N)
    xy = np.stack(np.meshgrid(lin, lin, indexing="ij"), axis=-1)
    free = _sdf(env)(_on_ground(env, xy.reshape(-1, 2))).reshape(N, N) > env.BODY_RADIUS + CLEARANCE
    if env.NAME == "2d":
        free = free & np.all((xy > 0.05) & (xy < 0.95), axis=-1)
    solve = _heat_solver(free, 0.25 if env.NAME == "2d" else 0.28)
    near = distance_transform_edt(~free, return_distances=False, return_indices=True)

    def field(q_flat):
        q = np.asarray(q_flat).reshape(G, G).reshape(N, 2, N, 2).mean(axis=(1, 3))
        u = solve((q * free).ravel()).reshape(N, N)
        return u[near[0], near[1]]

    return field


class Hedac(_Receding):
    bayes = True

    def __init__(self, env, w_h, z_cruise, solver):
        self.env, self._field = env, _heat_field(env)
        N = env.GRID_N // 2
        w_here, w_seen = (0.65, 0.35) if env.NAME == "2d" else (0.35, 0.65)

        def potential(xt, logu):
            """Log-potential at the robot and at the footprint samples in line of sight."""
            pts, valid = env.visible_points(xt)
            vis = jax.lax.stop_gradient(valid.astype(jnp.float32))
            pc = jnp.clip(pts, 0.0, 1.0) * (N - 1)
            u_seen = map_coordinates(logu, [pc[:, 0], pc[:, 1]], order=1, mode="nearest")
            p0 = jnp.clip(xt[:2], 0.0, 1.0) * (N - 1)
            u_here = map_coordinates(logu, [p0[0:1], p0[1:2]], order=1, mode="nearest")[0]
            n_vis = jnp.sum(vis)
            seen = jnp.where(n_vis > 0.5, jnp.sum(u_seen * vis) / (n_vis + 1e-6), u_here)
            return w_here * u_here + w_seen * seen

        def loss(x_traj, logu):
            cost = -w_h * jnp.mean(vmap(lambda xt: potential(xt, logu))(x_traj))
            if env.NAME == "3d":
                cost = cost + 4.0 * jnp.mean(jnp.square(x_traj[:, 2] - z_cruise))
            return cost + env.barrier(x_traj)

        self._solve = _solver(env, loss, **solver)

    def act(self, x, q, t):
        u = self._field(q)
        logu = np.log(u / (u.max() + 1e-12) + 1e-6).astype(np.float32)
        return self._apply(*self._solve(x, self.u, jnp.array(logu)))


# ============================================================================== NBV
def _grid_graph(free, coords, neigh, cost):
    """Sparse graph over the free nodes of a regular grid; edge length times the mean node cost."""
    shape = np.array(free.shape)
    idx = -np.ones(free.shape, dtype=np.int64)
    idx[free] = np.arange(int(free.sum()))
    it = np.argwhere(free)
    rows, cols, vals = [], [], []
    for off in neigh:
        nb = it + np.array(off)
        ok = np.all((nb >= 0) & (nb < shape), axis=1)
        a, b = it[ok], nb[ok]
        okf = free[tuple(b.T)]
        a, b = a[okf], b[okf]
        rows.append(idx[tuple(a.T)])
        cols.append(idx[tuple(b.T)])
        length = np.linalg.norm(coords[tuple(a.T)] - coords[tuple(b.T)], axis=1)
        vals.append(length * 0.5 * (cost[tuple(a.T)] + cost[tuple(b.T)]))
    n = int(free.sum())
    graph = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    return graph, coords[free]


def _shortcut(path, sdf, thresh):
    """Greedy string pulling: drop waypoints while the straight segment keeps the clearance `thresh`."""
    n = len(path)
    if n <= 2:
        return path
    d = path.shape[1]
    node_ok = sdf(path) > thresh
    alphas = np.linspace(0.0, 1.0, 14)[None, :, None]
    out, i = [path[0]], 0
    while i < n - 1:
        if not node_ok[i] or i + 2 >= n:
            j = i + 1
        else:
            cand = np.nonzero(node_ok[i + 2:])[0] + (i + 2)
            if len(cand) == 0:
                j = i + 1
            else:
                segs = path[i][None, None, :] + (path[cand, None, :] - path[i][None, None, :]) * alphas
                ok = np.nonzero(np.all(sdf(segs.reshape(-1, d)).reshape(len(cand), 14) > thresh, axis=1))[0]
                j = int(cand[ok[-1]]) if len(ok) else i + 1
        out.append(path[j])
        i = j
    return np.array(out)


def _visible_subpath(path, sdf, margin):
    """The chord from path[0] to the furthest point of the polyline that a clear straight line reaches."""
    p0 = path[0]
    if len(path) <= 2:
        return path
    m = min(float(margin), float(sdf(p0[None])[0]) - 0.002)
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    total = float(cum[-1])
    if total < 1e-4:
        return path
    ss = np.linspace(0.0, total, max(2, int(np.ceil(total / 0.02)) + 1))
    pts = np.stack([np.interp(ss, cum, path[:, k]) for k in range(path.shape[1])], axis=1)
    alphas = np.linspace(0.1, 1.0, 12)[None, :, None]
    chords = p0[None, None, :] + (pts[1:, None, :] - p0[None, None, :]) * alphas
    ok = np.nonzero(np.all(sdf(chords.reshape(-1, path.shape[1])).reshape(len(pts) - 1, 12) > m, axis=1))[0]
    best = int(ok[-1]) + 1 if len(ok) else 1
    return np.vstack([p0[None], pts[best][None]])


def _resample(path, v_ref, dt, n):
    """Reference points at arclength v_ref * dt * (j + 1) along a polyline, clamped to its end."""
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    s = np.minimum(v_ref * dt * (np.arange(n) + 1), cum[-1])
    return np.stack([np.interp(s, cum, path[:, k]) for k in range(path.shape[1])], axis=1)


def _diffdrive_ref(chord, th0, goal_xy, goal_th, v_ref, dt, n, w_ref, w_curr):
    """Kinematically consistent reference (positions, headings) of a differential drive along a chord:
    turn towards the chord, forwards or backwards, whichever is closer, then drive."""
    p0, target = chord[0], chord[-1]
    dxy = target - p0
    total = float(np.linalg.norm(dxy))
    is_final = float(np.linalg.norm(target - goal_xy)) < 1e-3
    th, s = float(th0), 0.0
    ref_xy, ref_th = np.empty((n, 2), dtype=np.float64), np.empty(n, dtype=np.float64)
    if total > 1e-4:
        psi = float(np.arctan2(dxy[1], dxy[0]))
        u = dxy / total
        e_fwd = (psi - th + np.pi) % (2.0 * np.pi) - np.pi
        e_rev = (psi + np.pi - th + np.pi) % (2.0 * np.pi) - np.pi
        if abs(abs(e_fwd) - 0.5 * np.pi) < 0.18 and abs(w_curr) > 0.05:
            des_th = psi if (e_fwd * w_curr > 0.0) else psi + np.pi
        else:
            des_th = psi if abs(e_fwd) <= abs(e_rev) else psi + np.pi
    else:
        u = np.zeros(2)
        des_th = float(goal_th)
    for j in range(n):
        if total - s > 1e-4:
            e_th = (des_th - th + np.pi) % (2.0 * np.pi) - np.pi
            th = th + float(np.clip(e_th, -w_ref * dt, w_ref * dt))
            s = min(s + v_ref * max(float(np.cos(e_th)), 0.0) * dt, total)
            ref_xy[j] = p0 + s * u
            ref_th[j] = th
        else:
            ref_xy[j] = target
            if is_final:
                e_g = (goal_th - th + np.pi) % (2.0 * np.pi) - np.pi
                th = th + float(np.clip(e_g, -w_ref * dt, w_ref * dt))
                ref_th[j] = goal_th
            else:
                ref_th[j] = des_th
    return ref_xy, ref_th


@functools.lru_cache(maxsize=None)
def _views(env):
    """Candidate views with the detection probability each gives every belief cell, and the path graph
    in which edges closer to obstacles than the preferred clearance are up to five times longer, so that
    paths leave the robot room to turn."""
    sdf = _sdf(env)
    if env.NAME == "2d":
        xs = np.linspace(0.08, 0.92, 15)
        pos = np.array([(x, y) for x in xs for y in xs])
        lin = np.linspace(0.0, 1.0, 100)
        nodes = np.stack(np.meshgrid(lin, lin, indexing="ij"), axis=-1)
        inside = np.all((nodes > 0.06) & (nodes < 0.94), axis=-1)
        neigh = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
        pref, batch = env.SAFE_MARGIN + 0.04, 48
    else:
        xs = np.linspace(0.1, 0.9, 9)
        pos = np.array([(x, y, z) for x in xs for y in xs for z in (0.25, 0.35, 0.45, 0.55, 0.65)])
        lin = np.linspace(0.05, 0.95, 19)
        nodes = np.stack(np.meshgrid(lin, lin, np.linspace(0.15, 0.80, 14), indexing="ij"), axis=-1)
        inside = True
        neigh = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)]
        pref, batch = env.SAFE_MARGIN + 0.045, 64
    pos = pos[sdf(pos) > env.SAFE_MARGIN + CLEARANCE]
    cands = np.array([(*p, yaw) for p in pos for yaw in np.arange(8) * (2 * np.pi / 8)], dtype=np.float32)

    at_rest = np.concatenate([cands, np.zeros((len(cands), env.AGENT.x_dim - cands.shape[1]), dtype=np.float32)], axis=1)
    detect = jit(vmap(lambda xt: env.detection_map(xt) * env.FREE_MASK))
    gain = np.concatenate([np.asarray(detect(jnp.array(at_rest[i:i + batch])))
                           for i in range(0, len(at_rest), batch)], axis=0)

    margin = env.BODY_RADIUS + CLEARANCE
    clearance = sdf(nodes.reshape(-1, env.POS)).reshape(nodes.shape[:-1])
    cost = 1.0 + 4.0 * np.clip((pref - clearance) / pref, 0.0, 1.0)
    graph, nodes = _grid_graph((clearance > margin) & inside, nodes, neigh, cost)
    nearest = lambda p: int(np.argmin(np.sum((nodes - np.asarray(p)[None]) ** 2, axis=1)))
    return dict(cands=cands, gain=gain, cell=float(env.DX * env.DX), graph=graph, nodes=nodes, nearest=nearest,
                cand_node=np.array([nearest(c[:env.POS]) for c in cands]), sdf=sdf, pref=pref, margin=margin)


class NBV(_Receding):
    bayes = True

    def __init__(self, env, discount, solver):
        self.env, self.discount, self.cruise = env, discount, solver["cruise"]
        P = env.POS

        def loss(x_traj, ref_pos, ref_yaw):
            e = x_traj[:, :P] - ref_pos
            return 18.0 * jnp.mean(jnp.sum(e * e, axis=-1)) + \
                0.36 * jnp.mean(1.0 - jnp.cos(x_traj[:, P] - ref_yaw)) + env.barrier(x_traj)

        self._solve = _solver(env, loss, **solver)

    def reset(self, trial, x, q):
        super().reset(trial, x, q)
        self._goal, self._goal_gain, self._planned = None, 0.0, -99

    def act(self, x, q, t):
        env, P, w = self.env, self.env.POS, _views(self.env)
        cands = w["cands"]
        p = np.asarray(x[:P], dtype=np.float64)
        dist, pred = dijkstra(w["graph"], directed=False, indices=w["nearest"](p), return_predecessors=True)
        gain = w["gain"] @ np.asarray(q) * w["cell"]
        util = gain * np.exp(-self.discount * dist[w["cand_node"]])
        util[~np.isfinite(util)] = 0.0
        best, goal = int(np.argmax(util)), self._goal
        reached = goal is not None and np.linalg.norm(p - cands[goal, :P]) < (0.035 if P == 2 else 0.04) and \
            abs((float(x[P]) - cands[goal, P] + np.pi) % (2 * np.pi) - np.pi) < 0.35
        if goal is None or reached or gain[goal] < 0.4 * self._goal_gain or \
                (t - self._planned >= 12 and util[best] > 1.2 * util[goal]):
            goal = self._goal = best
            self._goal_gain, self._planned = float(gain[best]), t

        node, chain = int(w["cand_node"][goal]), []
        while node >= 0:
            chain.append(w["nodes"][node])
            node = int(pred[node])
        path = np.vstack([p[None], np.array(chain[::-1]), cands[goal, :P][None].astype(np.float64)])
        chord = _visible_subpath(_shortcut(path, w["sdf"], w["pref"]), w["sdf"], w["margin"])
        if P == 2:
            ref_pos, ref_yaw = _diffdrive_ref(chord, float(x[2]), cands[goal, :2].astype(np.float64), float(cands[goal, 2]),
                                              0.36, float(env.DT), env.HORIZON,
                                              w_ref=2.6 * self.cruise if self.cruise is not None else 2.0,
                                              w_curr=float(x[4]))
            ref_yaw = jnp.array(ref_yaw, dtype=jnp.float32)
        else:
            ref_pos = _resample(chord, 0.45, float(env.DT), env.HORIZON)
            ref_yaw = jnp.float32(cands[goal, 3])
        return self._apply(*self._solve(x, self.u, jnp.array(ref_pos, dtype=jnp.float32), ref_yaw))
