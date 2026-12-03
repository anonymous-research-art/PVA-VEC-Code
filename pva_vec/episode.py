"""
One search trial: a policy drives the robot until every target is detected or the step budget is spent.

A policy has `bayes` (whether it plans on the Bayesian belief or on the prior), `reset(trial, x, prior)`
and `act(x, q, t) -> next state`.
"""
import time

import numpy as np


def run(env, policy, trial):
    q = env.prior(trial)
    prior = np.asarray(q).reshape(env.GRID_N, env.GRID_N).copy()
    x = trial["x0"]
    detector = env.Detector(trial["targets"])
    detector.look(x, 0)
    policy.reset(trial, x, q)
    if policy.bayes:
        q = env.belief_update(q, x)

    traj, collisions, times = [np.asarray(x)], 0, []
    steps = env.MAX_STEPS
    for t in range(env.MAX_STEPS):
        t0 = time.perf_counter()
        x = policy.act(x, q, t)
        x.block_until_ready()
        times.append(time.perf_counter() - t0)
        traj.append(np.asarray(x))
        collisions += float(env.body_sdf(x[:env.POS])) < env.BODY_RADIUS
        detector.look(x, t + 1)
        if policy.bayes:
            q = env.belief_update(q, x)
        if detector.found.all():
            steps = t + 1
            break

    traj = np.array(traj)
    result = {"success": bool(detector.found.all()), "targets_found": int(detector.found.sum()),
              "completion_step": int(steps), "mean_vis_ratio": float(np.mean(detector.visible)),
              "collisions": int(collisions),
              "ms_per_step": float(np.mean(times[1:]) * 1000.0) if len(times) > 1 else 0.0,
              **detector.summary()}
    if env.POS == 3:
        result["mean_z_m"] = float(np.mean(traj[:, 2]) * env.WORLD_SCALE_M)
    # arrays of the run: executed states, step at which each target was detected (-1: never), prior
    result.update(traj=traj, found_step=detector.found_step.tolist(), prior=prior, targets=trial["targets"])
    return result
