"""
Evaluation of every method on fresh trials: 50 per layout, drawn from the seeds in common.EVAL_SEED, which
no parameter selection has seen. The baselines run with the settings of results/selection_<dim>.json, the
proposed planner with pva_vec.planner.DEFAULTS.

    python -m experiments.evaluate run 2d A          the six baselines and the proposed planner
    python -m experiments.evaluate ablation 2d A     the ablation variants on the same trials
    python -m experiments.evaluate repeat 2d         second run of the proposed planner on layout A
    python -m experiments.evaluate log 2d A          trajectory log of the trial shown in the figures

Finished chunks are cached in results/cache, so an interrupted run resumes.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from experiments import common as C
from experiments.common import OURS

CHUNK = 10          # trials per task; a task compiles its planner once
# evaluation trials shown in the figures, and the methods shown for the partition (Fig. 3) and the gate
# (Fig. 1); every other layout shows the proposed planner alone (Fig. 4)
FIGURE_TRIAL = {"2d": {"A": 29, "B": 3, "C": 30, "D": 17, "E": 0, "F": 37}, "3d": {"A": 22, "B": 10, "C": 9}}
LOGGED = {("2d", "A"): ["Orig-VEC", "KL-Footprint", "HEDAC", "NBV", "Cosine basis", OURS],
          ("3d", "B"): ["Orig-VEC", "NBV", OURS]}


def make_policy(env, name):
    from pva_vec import baselines, planner
    if name in C.BASELINES:
        return baselines.make(env, **C.selection(env.NAME)[name]["setting"])
    return planner.planner(env, **C.ABLATIONS.get(name, {}))


def over_speed(env, traj):
    """Steps above a monitored speed limit by more than 5 %: forward speed and yaw rate (Benchmark I),
    translational speeds (Benchmark II)."""
    vel = traj[:, env.POS + 1:]
    return np.any([np.abs(vel[:, c]) > env.LIMITS[c] * 1.05 for c in range(2 if env.POS == 2 else 3)], axis=0)


def record(env, run):
    """Scalar record of a run: its outcome, and speed-limit compliance, clearance and rests of its path."""
    import jax.numpy as jnp
    traj, P = run["traj"], env.POS
    vel = traj[:, P + 1:]
    rec = {k: v for k, v in run.items() if isinstance(v, (bool, int, float))}
    over = over_speed(env, traj)
    planar = np.abs(vel[:, 0]) if P == 2 else np.linalg.norm(vel[:, :2], axis=1)
    still = np.all(np.abs(vel[5:]) < 0.05 * np.array(env.LIMITS), axis=1)      # every speed below 5 % of its limit
    run_len = longest = 0
    for s in still:
        run_len = run_len + 1 if s else 0
        longest = max(longest, run_len)
    rec.update({
        "over_speed_frac": float(np.mean(over)),
        "v_max": float(np.max(np.abs(vel[:, :P - 1]))),
        "min_clearance": min(float(env.body_sdf(jnp.array(s[:P]))) for s in traj) - float(env.BODY_RADIUS),
        "mean_speed": float(np.mean(planar)),
        "longest_wait": int(longest), "wait_frac": float(np.mean(still)) if len(still) else 0.0})
    if P == 2:
        v, w = traj[:, 3], traj[:, 4]
        rec.update({"reverse_frac": float(np.mean(v < -0.02)),
                    "reverse_dist": float(np.sum(np.maximum(-v, 0.0)) * float(env.DT)),
                    "mean_yaw_rate": float(np.mean(np.abs(w))),
                    "mean_quality": float(np.mean(1.0 / (1.0 + (w / float(env.W_BLUR)) ** 2)))})
    else:
        rec["det_steps"] = run["found_step"]
    return rec


def summarize(rows, names):
    out = {}
    for m in names:
        col = lambda k: np.array([r[m][k] for r in rows])
        steps, ok, coll = col("completion_step"), col("success").astype(int), col("collisions")
        safe = int(np.sum((ok == 1) & (coll == 0)))
        d = {"success_count": int(ok.sum()), "safe_success_count": safe,
             "success_rate_pct": float(100 * ok.mean()), "safe_success_rate_pct": float(100 * safe / len(rows)),
             "mean_targets_found": float(col("targets_found").mean()),
             "steps_mean": float(steps.mean()), "steps_std": float(steps.std()), "steps_median": float(np.median(steps)),
             "steps_iqr": [float(np.percentile(steps, 25)), float(np.percentile(steps, 75))],
             "vis_mean": float(col("mean_vis_ratio").mean()), "vis_std": float(col("mean_vis_ratio").std()),
             "total_collisions": int(coll.sum()), "collision_trials": int(np.sum(coll > 0)),
             "ms_per_step_mean": float(col("ms_per_step").mean())}
        if "mean_z_m" in rows[0][m]:
            d.update({"mean_z_m": float(col("mean_z_m").mean()), "std_z_m": float(col("mean_z_m").std()),
                      "mean_det_prob_pct": float(100 * col("det_prob").mean())})
        out[m] = d
        print(f"{m:24s} | all {d['success_count']:2d} safe {safe:2d} | found {d['mean_targets_found']:.2f} | "
              f"steps {d['steps_mean']:6.1f} (med {d['steps_median']:5.0f}) | coll {d['total_collisions']:3d} in "
              f"{d['collision_trials']:2d} | vis {d['vis_mean']:.2f}"
              + (f" | z {d['mean_z_m']:.1f}" if "mean_z_m" in d else ""), flush=True)
    return out


def _work(task):
    import pva_vec
    from pva_vec import episode
    dim, layout, name, ids = task
    env = pva_vec.benchmark(dim, layout)
    trials = env.generate_trials(C.N_EVAL, C.EVAL_SEED[dim][layout])
    policy = make_policy(env, name)
    out = {}
    for i in ids:
        out[i] = record(env, episode.run(env, policy, trials[i]))
        print(f"[{dim} {layout} {name[:18]:18s} {i:2d}] {out[i]['targets_found']}/{out[i]['completion_step']}"
              f"/c{out[i]['collisions']}", flush=True)
    return out


def run_methods(tag, dim, layout, names, workers):
    """Runs the methods on the evaluation trials of a layout. Returns rows [{trial_id, name: record}]."""
    cache_path = C.path(f"cache/{tag}", dim, layout)
    cache = C.load(cache_path) if cache_path.exists() else {}
    tasks = []
    for name in names:
        todo = [i for i in range(C.N_EVAL) if str(i) not in cache.get(name, {})]
        tasks += [(dim, layout, name, todo[k:k + CHUNK]) for k in range(0, len(todo), CHUNK)]
    print(f"{tag} {dim} {layout}: {len(tasks)} chunks to run", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(_work, t): t for t in tasks}
        for f in as_completed(futures):
            cache.setdefault(futures[f][2], {}).update({str(i): r for i, r in f.result().items()})
            C.save(cache_path, cache, indent=None)
    rows = [{"trial_id": i} for i in range(C.N_EVAL)]
    if dim == "3d":
        import pva_vec
        trials = pva_vec.benchmark(dim, layout).generate_trials(C.N_EVAL, C.EVAL_SEED[dim][layout])
        for row, tr in zip(rows, trials):
            row["z_init_m"] = float(tr["z_init"] * 10.0)
    for name in names:
        for row in rows:
            row[name] = cache[name][str(row["trial_id"])]
    return rows


def evaluate(dim, layout, workers):
    from pva_vec import planner
    rows = run_methods("eval", dim, layout, C.METHODS, workers)
    sel = C.selection(dim)
    C.save(C.path("eval", dim, layout),
           {"n_trials": C.N_EVAL, "seed": C.EVAL_SEED[dim][layout], "layout": layout,
            "selected": {m: sel[m]["setting"] for m in C.BASELINES}, "config": planner.DEFAULTS[dim],
            "methods": summarize(rows, C.METHODS), "raw": rows})


def ablation(dim, layout, workers):
    full = {r["trial_id"]: r[OURS] for r in C.load(C.path("eval", dim, layout))["raw"]}
    rows = run_methods("ablation", dim, layout, list(C.ABLATIONS), workers)
    rows = [{"trial_id": r["trial_id"], OURS: full[r["trial_id"]], **{m: r[m] for m in C.ABLATIONS}} for r in rows]
    C.save(C.path("ablation", dim, layout),
           {"n_trials": C.N_EVAL, "seed": C.EVAL_SEED[dim][layout], "layout": layout, "variants": C.ABLATIONS,
            "methods": summarize(rows, [OURS] + list(C.ABLATIONS)), "raw": rows})


def repeat(dim, workers):
    """Second run of the proposed planner on the first layout, to verify that trials replay."""
    a = [r[OURS] for r in C.load(C.path("eval", dim, "A"))["raw"]]
    b = [r[OURS] for r in run_methods("repeat", dim, "A", [OURS], workers)]
    safe = lambda rs: sum(r["success"] and r["collisions"] == 0 for r in rs)
    median = lambda rs: float(np.median([r["completion_step"] for r in rs]))
    dif = [abs(x["completion_step"] - y["completion_step"]) for x, y in zip(a, b)]
    out = {"n": len(b), "first": {"success": sum(r["success"] for r in a), "safe": safe(a), "steps_median": median(a)},
           "second": {"success": sum(r["success"] for r in b), "safe": safe(b), "steps_median": median(b),
                      "collisions": sum(r["collisions"] for r in b)},
           "identical_trials": sum(d == 0 for d in dif),
           "outcome_changed": sum(x["success"] != y["success"] for x, y in zip(a, b)),
           "median_abs_step_diff": float(np.median(dif))}
    print(f"repeat {dim}: {out}", flush=True)
    C.save(C.path("repeat", dim), {**out, "raw_second": b})


# ---------------------------------------------------------------------------------- figure logs
def log(dim, layout, trial_id=None):
    """Replays one evaluation trial, checks every run against its stored record and writes the executed
    paths to results/logs/<dim>_<layout>.npz for the figures."""
    import jax.numpy as jnp
    import pva_vec
    from pva_vec import episode, planner
    env = pva_vec.benchmark(dim, layout)
    names = LOGGED.get((dim, layout), [OURS])
    trial_id = FIGURE_TRIAL[dim][layout] if trial_id is None else trial_id
    trial = env.generate_trials(C.N_EVAL, C.EVAL_SEED[dim][layout])[trial_id]
    stored = {}
    for kind in ("eval", "ablation"):
        if C.path(kind, dim, layout).exists():
            stored.update(next(r for r in C.load(C.path(kind, dim, layout))["raw"] if r["trial_id"] == trial_id))

    out = {"trial_id": trial_id, "targets": trial["targets"]}
    out["obstacles" if dim == "2d" else "buildings"] = np.asarray(env.OBSTACLES if dim == "2d" else env.BUILDINGS)
    for name in names:
        run = episode.run(env, make_policy(env, name), trial)
        rec, traj = record(env, run), run["traj"]
        differs = [k for k in rec if k != "ms_per_step" and k in stored.get(name, {}) and rec[k] != stored[name][k]]
        print(f"[{dim} {layout} {trial_id}] {name:16s} found {rec['targets_found']}/{len(trial['targets'])} steps "
              f"{rec['completion_step']} collisions {rec['collisions']} | "
              + ("no stored record" if name not in stored else
                 "matches its stored record" if not differs else f"DIFFERS from its stored record in {differs}"),
              flush=True)
        out.update({"prior": run["prior"], f"{name}/traj": traj, f"{name}/found_step": np.array(run["found_step"]),
                    f"{name}/steps": rec["completion_step"], f"{name}/collisions": rec["collisions"]})
        if dim == "2d":     # line-of-sight samples of every second look, and the steps in collision
            seen = [np.asarray(p)[np.asarray(v)] for p, v in (env.visible_points(jnp.array(s)) for s in traj[::2])]
            out[f"{name}/coverage"] = np.vstack([s for s in seen if len(s)])
            out[f"{name}/collision_mask"] = np.array([float(env.body_sdf(jnp.array(s[:2]))) < env.BODY_RADIUS
                                                      for s in traj])
    if dim == "3d":
        out["ray_dirs_body"] = np.asarray(env.RAY_DIRS_BODY)
    if (dim, layout) == ("2d", "A"):
        # Fig. 2(c, d): potential sum_k lambda_k phi_k f_k of the prior in the two bases
        q, cos, free = env.prior(trial), env.COS, planner.planner(env).basis
        grid = np.asarray(cos.on_grid)
        out["potential_cos"] = grid @ np.asarray(cos.weights(sobolev=True) * cos.project(q) / cos.norm) @ grid.T
        out["potential_free"] = np.tensordot(np.asarray(free.weights() * free.project(q)), free.modes, axes=1)
        out["pose"] = np.asarray(trial["x0"])
    C.path("logs", dim, layout).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(C.path("logs", dim, layout, "npz"), **out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["run", "ablation", "repeat", "log"])
    ap.add_argument("dim", choices=["2d", "3d"])
    ap.add_argument("layout", nargs="?", default="A")
    ap.add_argument("--trial", type=int, help="log: evaluation trial (default: the trial of the figure)")
    ap.add_argument("--workers", type=int, default=6, help="single-thread worker processes")
    a = ap.parse_args()
    if a.command == "run":
        evaluate(a.dim, a.layout, a.workers)
    elif a.command == "ablation":
        ablation(a.dim, a.layout, a.workers)
    elif a.command == "repeat":
        repeat(a.dim, a.workers)
    else:
        log(a.dim, a.layout, a.trial)
