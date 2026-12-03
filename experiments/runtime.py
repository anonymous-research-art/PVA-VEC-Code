"""
Wall-clock cost of a control step and of the eigensolve of the free-space basis, measured in one process
with four threads. Run it alone on an idle machine; it overwrites results/stats/runtime.json.

    python -m experiments.runtime
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4")

import platform
import time

import jax
import numpy as np

import pva_vec
from experiments import common as C
from experiments.evaluate import make_policy
from pva_vec import episode, planner
from pva_vec.spectral import FreeSpaceBasis

TIMED = {C.OURS: 3, "Cosine basis": 3, "Orig-VEC": 2, "NBV": 2, "HEDAC": 2}       # method: trials


def _time_trial(env, policy, trial):
    """Measures planning (including initialization), belief update, and full closed-loop step times."""
    q = env.prior(trial)
    x = trial["x0"]
    detector = env.Detector(trial["targets"])
    detector.look(x, 0)
    policy.reset(trial, x, q)
    if policy.bayes:
        q = env.belief_update(q, x)
        jax.block_until_ready(q)

    plan_ms, belief_ms, total_ms = [], [], []
    for t in range(env.MAX_STEPS):
        t0 = time.perf_counter()
        x = policy.act(x, q, t)
        x.block_until_ready()
        t1 = time.perf_counter()
        detector.look(x, t + 1)
        if policy.bayes:
            t2 = time.perf_counter()
            q = env.belief_update(q, x)
            jax.block_until_ready(q)
            t3 = time.perf_counter()
            b_ms = (t3 - t2) * 1000.0
        else:
            b_ms = 0.0
        p_ms = (t1 - t0) * 1000.0
        plan_ms.append(p_ms)
        belief_ms.append(b_ms)
        total_ms.append(p_ms + b_ms)
        if detector.found.all():
            break
    return {
        "ms_per_step": float(np.mean(plan_ms[1:])) if len(plan_ms) > 1 else float(np.mean(plan_ms)),
        "plan_all_ms": float(np.mean(plan_ms)),
        "belief_ms": float(np.mean(belief_ms)),
        "total_ms": float(np.mean(total_ms)),
        "p95_total_ms": float(np.percentile(total_ms, 95)),
        "max_total_ms": float(np.max(total_ms)),
    }


out = {"machine": platform.processor(), "threads_per_process": int(os.environ["OMP_NUM_THREADS"])}
for dim in ("2d", "3d"):
    env = pva_vec.benchmark(dim)
    domain = planner.planner(env).domain
    t0 = time.perf_counter()
    FreeSpaceBasis(domain, planner.DEFAULTS[dim]["modes"])
    out[dim] = {
        "eigensolve_s": time.perf_counter() - t0,
        "free_cells": int(domain.sum()),
        "ms_per_step": {},
        "belief_ms_per_step": {},
        "total_ms_per_step": {},
        "p95_total_ms": {},
        "max_total_ms": {},
    }
    trials = env.generate_trials(C.N_EVAL, C.EVAL_SEED[dim]["A"])
    for name, n in TIMED.items():
        policy = make_policy(env, name)
        episode.run(env, policy, trials[0])         # compiles
        recs = [_time_trial(env, policy, t) for t in trials[:n]]
        out[dim]["ms_per_step"][name] = [r["ms_per_step"] for r in recs]
        out[dim]["belief_ms_per_step"][name] = [r["belief_ms"] for r in recs]
        out[dim]["total_ms_per_step"][name] = [r["total_ms"] for r in recs]
        out[dim]["p95_total_ms"][name] = [r["p95_total_ms"] for r in recs]
        out[dim]["max_total_ms"][name] = [r["max_total_ms"] for r in recs]
        print(
            f"{dim} {name:15s} | plan={[round(r['ms_per_step'], 1) for r in recs]} "
            f"| belief={[round(r['belief_ms'], 2) for r in recs]} "
            f"| total={[round(r['total_ms'], 1) for r in recs]} "
            f"| p95={[round(r['p95_total_ms'], 1) for r in recs]} "
            f"| max={[round(r['max_total_ms'], 1) for r in recs]}",
            flush=True,
        )
C.save(C.RESULTS / "stats" / "runtime.json", out)
