"""
Parameter selection on development trials that the evaluation does not use. Every method follows the same
staged rule, which refines its best setting on the pooled development layouts until the selection no longer
changes.

    python -m experiments.tune 2d merge          selection from the development records
    python -m experiments.tune 2d rule           the staged rule, followed for the proposed planner
    python -m experiments.tune 2d run A          runs settings on the development trials of a layout

results/dev/<dim>_<layout>.json holds the record of every setting that was run. `run` adds records to the
directory given by --records; with a new directory it replays the stored settings from scratch.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from experiments import common as C
from experiments.common import OURS

POOL = ("A", "B", "C")
FIELDS = ("success", "collisions", "targets_found", "completion_step", "over_steps", "n_steps")
SUMS = ("n", "safe", "all", "found_sum", "steps_sum", "collisions", "coll_trials", "over_steps", "n_steps")
GRID_FRACTION = 0.5                         # pulse fraction at which the weight grid of the planner is run
FRACTIONS = (0.0, 0.25, 0.5, 1.0)
WEIGHT_GRID = {"2d": ([0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0], [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]),
               "3d": ([1.0, 1.5, 2.0, 3.0, 4.5, 6.0, 9.0], [4.0, 8.0, 16.0, 24.0, 32.0, 48.0])}


def key(method, setting):
    return json.dumps([method, setting], sort_keys=True)


def records_path(records, dim, layout):
    return (C.RESULTS / "dev" if records is None else C.ROOT / records) / f"{dim}_{layout}.json"


def load_runs(dim, layout, records=None):
    """{key: run} of a layout; a run holds the method, its setting and one list per field over the trials."""
    p = records_path(records, dim, layout)
    return {key(r["method"], r["setting"]): r for r in C.load(p)["runs"]} if p.exists() else {}


def aggregate(run):
    ok, coll = np.array(run["success"], dtype=bool), np.array(run["collisions"])
    return {"n": len(ok), "safe": int(np.sum(ok & (coll == 0))), "all": int(ok.sum()),
            "found_sum": int(np.sum(run["targets_found"])), "steps_sum": int(np.sum(run["completion_step"])),
            "collisions": int(coll.sum()), "coll_trials": int(np.sum(coll > 0)),
            "over_steps": int(np.sum(run["over_steps"])), "n_steps": int(np.sum(run["n_steps"]))}


def rank(a):
    return (a["safe"] / a["n"], a["all"] / a["n"], a["found_sum"] / a["n"], -a["steps_sum"] / a["n"])


def admissible(a):
    return a["over_steps"] < 0.01 * a["n_steps"]


def order(a):
    return (admissible(a),) + rank(a)


def results(dim, records=None):
    """Per-layout aggregates {layout: {key: aggregate}} and the aggregates pooled over the three layouts."""
    per = {L: {k: aggregate(r) for k, r in load_runs(dim, L, records).items()} for L in POOL}
    pooled = {k: {f: sum(per[L][k][f] for L in POOL) for f in SUMS} for k in per["A"] if all(k in per[L] for L in POOL)}
    return per, pooled


def show(a):
    return (f"safe {a['safe']:2d}/{a['n']} all {a['all']:2d} mean {a['steps_sum'] / a['n']:6.1f} coll {a['collisions']:3d} "
            f"over {100 * a['over_steps'] / a['n_steps']:.2f}%{'' if admissible(a) else ' (not admissible)'}")


# ---------------------------------------------------------------------------------- selection
def merge(dim, records=None):
    """Best admissible setting of every method on the pooled development trials -> results/selection_<dim>.json"""
    from pva_vec import planner
    per, pooled = results(dim, records)
    selected, candidates = {}, {}
    for method in C.METHODS:
        cands = sorted(((json.loads(k)[1], a, k) for k, a in pooled.items() if json.loads(k)[0] == method),
                       key=lambda c: order(c[1]), reverse=True)
        print(f"== {method}")
        for setting, a, k in cands:
            print(f"   {json.dumps(setting):84s} {show(a)} | " + ", ".join(f"{L} {per[L][k]['safe']}" for L in POOL))
        setting, a, _ = cands[0]
        assert admissible(a), method
        selected[method] = {"setting": setting, "safe": a["safe"], "all": a["all"], "n": a["n"],
                            "steps_mean": a["steps_sum"] / a["n"], "over_pct": 100 * a["over_steps"] / a["n_steps"],
                            "collisions": a["collisions"]}
        candidates[method] = [{"setting": s, "pooled": a, **{L: per[L][k] for L in POOL}} for s, a, k in cands]
    C.save(C.RESULTS / f"selection_{dim}.json", {"selected": selected, "candidates": candidates})
    print("\nselected:")
    for method, s in selected.items():
        print(f"  {method:16s} {s}")
    ours = selected[OURS]["setting"]
    if any(planner.DEFAULTS[dim][k] != v for k, v in ours.items()):
        print(f"NOTE: pva_vec.planner.DEFAULTS[{dim!r}] differs from the selected setting {ours}")


def rule(dim, records=None):
    """Follows the staged rule literally for the proposed planner on the recorded settings and prints the
    path, the settings the rule asks for that were not run, and whether the selection is closed."""
    from pva_vec import planner
    per, pooled = results(dim, records)
    mem = planner.DEFAULTS[dim]["mem"]
    w_e_grid, w_s_grid = WEIGHT_GRID[dim]
    k_of = lambda w_e, w_s, f: key(OURS, {"mem": mem, "seed": f, "w_e": w_e, "w_s": w_s})
    setting = lambda k: json.loads(k)[1]
    mine = lambda res: [k for k in res if json.loads(k)[0] == OURS and setting(k)["mem"] == mem]
    best_first = lambda keys, res: sorted((k for k in keys if admissible(res[k])), key=lambda k: rank(res[k]), reverse=True)
    label = lambda k, res: f"(w_e {setting(k)['w_e']:g}, w_s {setting(k)['w_s']:g}, f {setting(k)['seed']:g}) {show(res[k])}"

    def asked(ranked):
        """What the rule asks for around a ranking: the other pulse fractions of its two best settings of the
        grid fraction, and the neighbouring grid values of its best setting at its pulse fraction."""
        need = [k_of(setting(k)["w_e"], setting(k)["w_s"], f)
                for k in [k for k in ranked if setting(k)["seed"] == GRID_FRACTION][:2] for f in FRACTIONS if f != GRID_FRACTION]
        s = setting(ranked[0])
        i, j = w_e_grid.index(s["w_e"]), w_s_grid.index(s["w_s"])
        need += [k_of(w_e_grid[a], s["w_s"], s["seed"]) for a in (i - 1, i + 1) if 0 <= a < len(w_e_grid)]
        need += [k_of(s["w_e"], w_s_grid[b], s["seed"]) for b in (j - 1, j + 1) if 0 <= b < len(w_s_grid)]
        return set(need)

    grid = [k for k in mine(per["A"]) if setting(k)["seed"] == GRID_FRACTION]
    top = best_first(grid, per["A"])[:3]
    print(f"grid on layout A at f = {GRID_FRACTION}: {len(grid)} settings; three best admissible:")
    for k in top:
        print("   ", label(k, per["A"]), "| pooled:", show(pooled[k]) if k in pooled else "not run")
    cands, missing = {k for k in top if k in pooled}, {k for k in top if k not in pooled}
    for it in range(20):
        ranked = best_first(cands, pooled)
        new = asked(ranked) - cands
        missing |= new - set(pooled)
        print(f"round {it}: selected {label(ranked[0], pooled)}; adds {len(new & set(pooled))} settings")
        if not new & set(pooled):
            break
        cands |= new & set(pooled)
    print("settings the rule asked for that were not run:", [setting(k) for k in sorted(missing)])

    ranked = best_first(mine(pooled), pooled)
    print(f"\nall {len(mine(pooled))} pooled settings of the proposed planner: selected {label(ranked[0], pooled)}")
    for k in ranked[1:6]:
        print("   next", label(k, pooled))
    print("the rule still asks for (empty: the selection is closed):", [setting(k) for k in sorted(asked(ranked) - set(pooled))])


# ---------------------------------------------------------------------------------- development runs
def _work(task):
    import pva_vec
    from pva_vec import baselines, episode, planner
    from experiments.evaluate import over_speed
    dim, layout, method, setting = task
    env = pva_vec.benchmark(dim, layout)
    trials = env.generate_trials(C.N_DEV[dim], C.DEV_SEED[dim][layout])
    policy = planner.planner(env, **setting) if method == OURS else baselines.make(env, **setting)
    run = {"method": method, "setting": setting, **{f: [] for f in FIELDS}}
    for trial in trials:
        r = episode.run(env, policy, trial)
        row = {**r, "over_steps": int(over_speed(env, r["traj"]).sum()), "n_steps": len(r["traj"])}
        for f in FIELDS:
            run[f].append(row[f])
    return run


def run(dim, layout, settings=None, records=None, workers=6):
    """Runs [method, setting] pairs on the development trials of a layout and adds them to the records.
    Default: every setting of the stored records of that layout."""
    todo = C.load(C.ROOT / settings) if settings else [json.loads(k) for k in load_runs(dim, layout)]
    done = load_runs(dim, layout, records)
    todo = [(m, s) for m, s in todo if key(m, s) not in done]
    print(f"{dim} {layout}: {len(todo)} settings to run, {len(done)} recorded", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(_work, (dim, layout, m, s)) for m, s in todo]):
            r = f.result()
            done[key(r["method"], r["setting"])] = r
            C.save(records_path(records, dim, layout),
                   {"benchmark": dim, "layout": layout, "seed": C.DEV_SEED[dim][layout], "n_trials": C.N_DEV[dim],
                    "runs": list(done.values())}, indent=None)
            print(f"{r['method']:16s} {json.dumps(r['setting']):84s} {show(aggregate(r))}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dim", choices=["2d", "3d"])
    ap.add_argument("command", choices=["merge", "rule", "run"])
    ap.add_argument("layout", nargs="?", choices=POOL)
    ap.add_argument("--records", help="directory of development records, relative to the repository (default: results/dev)")
    ap.add_argument("--settings", help="run: JSON file with a list of [method, setting] pairs")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.command == "merge":
        merge(a.dim, a.records)
    elif a.command == "rule":
        rule(a.dim, a.records)
    else:
        run(a.dim, a.layout, a.settings, a.records, a.workers)
