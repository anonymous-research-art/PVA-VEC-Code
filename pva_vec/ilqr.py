"""
Receding-horizon iLQR step shared by every planner.

u_ref  None: the LQR descent direction as it is; a number: its largest component is scaled to that
       value; "bryson": control weights by Bryson's rule and the largest component, measured against
       its speed limit, scaled to one.
seed   0: the iterations start from the shifted previous plan. f > 0: from the best of that plan and
       the plan plus one acceleration pulse of either sign per control channel, each gaining f times
       the speed limit of its channel.
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax import grad, jit, vmap

STEP_SIZES = jnp.array([0.0, 0.0078125, 0.03125, 0.125, 0.5, 2.0], dtype=jnp.float32)
NZ_STEP_SIZES = STEP_SIZES[1:]
PULSE_STEPS = 7


def _bryson(agent, limits):
    r0 = float(np.asarray(agent.R)[0, 0])
    R = jnp.diag(jnp.array([r0 * (limits[0] / l) ** 2 for l in limits], dtype=jnp.float32))
    return type(agent)(dt=agent.dt, x_dim=agent.x_dim, u_dim=agent.u_dim, Q=agent.Q, R=R)


def _pulses(horizon, limits, dt, frac):
    if not frac:
        return None
    P = np.zeros((2 * len(limits), horizon, len(limits)), dtype=np.float32)
    for ch, lim in enumerate(limits):
        a = float(frac) * float(lim) / (PULSE_STEPS * float(dt))
        P[2 * ch, :PULSE_STEPS, ch] = a
        P[2 * ch + 1, :PULSE_STEPS, ch] = -a
    return jnp.array(P)


def _rescale(v, u_ref, limits):
    if u_ref is None:
        return v
    if u_ref == "bryson":
        rel = jnp.array([l / limits[0] for l in limits], dtype=v.dtype)
        return v / (jnp.max(jnp.abs(v) / rel[None, :]) + 1e-9)
    return v * (u_ref / (jnp.max(jnp.abs(v)) + 1e-9))


def make_lqr_stepper(env, agent):
    """Returns descent(x, u, g) -> v. Precomputes the Riccati pass when dynamics are LTI (Benchmark II)."""
    z_u = jnp.zeros((env.HORIZON, agent.u_dim), dtype=jnp.float32)
    if env.NAME == "3d":
        x_dum = jnp.zeros((env.HORIZON, agent.x_dim), dtype=jnp.float32)
        A = vmap(agent.dfdx, in_axes=(0, 0))(x_dum, z_u)
        B = vmap(agent.dfdu, in_axes=(0, 0))(x_dum, z_u)
        A_rev, B_rev = A[::-1], B[::-1]
        P_rev = agent.P_dyn_rev_scan(jnp.zeros((agent.x_dim, agent.x_dim), dtype=jnp.float32), A_rev, B_rev)
        P_traj = P_rev[::-1]
        z0 = jnp.zeros(agent.x_dim, dtype=jnp.float32)

        def descent(x, u, g):
            r_rev = agent.r_dyn_rev_scan(z0, P_rev, A_rev, B_rev, g[::-1], z_u)
            r_traj = r_rev[::-1]
            z_traj = agent.z_traj_sim(z0, P_traj, r_traj, A, B, z_u)
            return vmap(agent.z2v, in_axes=(0, 0, 0, 0, 0))(z_traj, P_traj, r_traj, B, z_u)

        return descent

    def descent(x, u, g):
        A = vmap(agent.dfdx, in_axes=(0, 0))(x, u)
        B = vmap(agent.dfdu, in_axes=(0, 0))(x, u)
        v, _ = agent.solve(A, B, g, z_u)
        return v

    return descent


def make_solver(env, loss, u_ref=None, seed=0.0, loss_batch=None, loss_grad=None):
    """loss(x_traj, *args) -> scalar. Returns solve(x0, u_init, *args) -> (x_traj, u_traj).

    Optional loss_batch(x_batch, *args) and loss_grad(x_traj, *args) let a planner supply
    vectorized/analytic evaluators for the same objective.
    """
    agent = _bryson(env.AGENT, env.LIMITS) if u_ref == "bryson" else env.AGENT
    pulses = _pulses(env.HORIZON, env.LIMITS, env.DT, seed)
    d_loss = loss_grad if loss_grad is not None else grad(loss)
    eval_batch = loss_batch if loss_batch is not None else (
        lambda x_batch, *args: vmap(lambda x: loss(x, *args))(x_batch)
    )
    descent = make_lqr_stepper(env, agent)

    @jit
    def solve(x0, u_init, *args):
        if pulses is not None:
            cand = jnp.concatenate([u_init[None], u_init[None] + pulses], axis=0)
            x_cand = vmap(agent.traj_sim, in_axes=(None, 0))(x0, cand)
            c_cand = eval_batch(x_cand, *args)
            best = jnp.argmin(c_cand)
            u0, x_cur, c_cur = cand[best], x_cand[best], c_cand[best]
        else:
            u0 = u_init
            x_cur = agent.traj_sim(x0, u0)
            c_cur = eval_batch(x_cur[None], *args)[0]

        def cond(state):
            return (state[0] < env.SOLVER_ITERS) & state[4]

        def body(state):
            k, u, x, c0, _ = state
            v = _rescale(descent(x, u, d_loss(x, *args)), u_ref, env.LIMITS)
            u_try = u[None] + NZ_STEP_SIZES[:, None, None] * v[None]
            x_try = vmap(agent.traj_sim, in_axes=(None, 0))(x0, u_try)
            c_try = eval_batch(x_try, *args)
            best_nz = jnp.argmin(c_try)
            better = c_try[best_nz] < c0
            return (k + 1,
                    jnp.where(better, u_try[best_nz], u),
                    jnp.where(better, x_try[best_nz], x),
                    jnp.where(better, c_try[best_nz], c0),
                    better)

        _, u_fin, x_fin, _, _ = jax.lax.while_loop(cond, body, (jnp.int32(0), u0, x_cur, c_cur, jnp.bool_(True)))
        return x_fin, u_fin

    return solve


def shift(u):
    """Warm start of the next step: the plan moved one step ahead, ending at rest."""
    return jnp.roll(u, shift=-1, axis=0).at[-1].set(jnp.zeros(u.shape[1]))
