"""
Statistics of the manuscript from the stored evaluation records (no simulation).

    python -m experiments.stats table              Table II: every layout and the pooled trials; LaTeX rows
    python -m experiments.stats ablation           Table III: every variant, pooled over the layouts; LaTeX rows
    python -m experiments.stats layouts            per layout: outcome, speed limits, tests; repeat run
    python -m experiments.stats motion 2d          side statistics quoted in the text (add --ablation)

Every other method is compared with the proposed one on the same trials by paired two-sided tests: Wilcoxon
signed-rank on the steps (unfinished trials count the budget) and exact McNemar on (safe) success,
Bonferroni-adjusted over the six baselines or the five variants. Safe success: all targets found, no collision.
"""
import argparse

import numpy as np
from scipy.stats import binomtest, wilcoxon

from experiments import common as C
from experiments.common import OURS

STATS = C.RESULTS / "stats"


def bonferroni(ps):
    ps = np.asarray(ps, dtype=float)
    return np.minimum(1.0, len(ps) * ps)


def wilson(k, n, z=1.959964):
    """95 % Wilson interval of a rate, in percent."""
    p, den = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (c - h), 100 * (c + h)


def col(rows, m, k):
    return np.array([r[m][k] for r in rows])


def success(rows, m):
    return col(rows, m, "success").astype(bool)


def safe(rows, m):
    return success(rows, m) & (col(rows, m, "collisions") == 0)


def mcnemar(a, b):
    """Exact two-sided McNemar test of paired binary outcomes; p-value and the two discordant counts."""
    n01, n10 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    return (float(binomtest(n01, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0), n01, n10


def compare(rows, others):
    """Every other method against the proposed one; step differences are other minus proposed."""
    out = {}
    for m in others:
        d = col(rows, m, "completion_step") - col(rows, OURS, "completion_step")
        p_safe, only_ours, only_other = mcnemar(safe(rows, OURS), safe(rows, m))
        both = safe(rows, OURS) & safe(rows, m)
        out[m] = {"steps_p": float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0,
                  "steps_median_diff": float(np.median(d)), "steps_mean_diff": float(np.mean(d)),
                  "slower_trials": int(np.sum(d > 0)), "faster_trials": int(np.sum(d < 0)),
                  "both_safe": int(both.sum()),
                  "steps_median_diff_both_safe": float(np.median(d[both])) if both.any() else None,
                  "safe_p": p_safe, "safe_only_ours": only_ours, "safe_only_other": only_other,
                  "success_p": mcnemar(success(rows, OURS), success(rows, m))[0]}
    for fam in ("steps_p", "safe_p", "success_p"):
        for m, p in zip(others, bonferroni([out[m][fam] for m in others])):
            out[m][fam + "_bonf"] = float(p)
    return out


def summary(rows, m):
    steps, coll = col(rows, m, "completion_step").astype(float), col(rows, m, "collisions")
    s = {"n": len(rows), "safe": int(safe(rows, m).sum()), "all": int(success(rows, m).sum()),
         "steps_median": float(np.median(steps)), "steps_mean": float(steps.mean()),
         "steps_iqr": [float(np.percentile(steps, 25)), float(np.percentile(steps, 75))],
         "collisions": int(coll.sum()), "coll_trials": int((coll > 0).sum()),
         "found_mean": float(np.mean(col(rows, m, "targets_found"))),
         "los": float(np.mean(col(rows, m, "mean_vis_ratio")))}
    if "mean_z_m" in rows[0][m]:
        s["mean_z_m"] = float(np.mean(col(rows, m, "mean_z_m")))
    if "n_looks" in rows[0][m]:        # Benchmark I: sensing quality of the looks that fell on a target
        s["look_quality"] = float(col(rows, m, "look_quality_sum").sum() / max(col(rows, m, "n_looks").sum(), 1))
        s["mean_yaw_rate"] = float(np.mean(col(rows, m, "mean_yaw_rate")))
    wait = col(rows, m, "longest_wait")     # rests: consecutive steps with every speed below 5 % of its limit
    s.update({"wait_max": int(wait.max()), "wait_ge10": int((wait >= 10).sum()),
              "wait_frac": float(np.mean(col(rows, m, "wait_frac")))})
    return s


def num(v):
    return f"{v:.1f}" if abs(v - round(v)) > 1e-9 else f"{int(round(v))}"


def pct(k, n):
    return int(100.0 * k / n + 0.5)


def describe(m, s, t=None):
    lo, hi = wilson(s["safe"], s["n"])
    q1, q3 = s["steps_iqr"]
    line = (f"{m:22s} safe {s['safe']:3d}/{s['n']} ({100 * s['safe'] / s['n']:5.1f}%, Wilson {lo:.1f}-{hi:.1f}) "
            f"all {s['all']:3d} | steps med {s['steps_median']:6.1f} IQR [{q1:.1f},{q3:.1f}] mean {s['steps_mean']:6.1f} | "
            f"coll {s['collisions']} in {s['coll_trials']} | found {s['found_mean']:.2f} | LOS {s['los']:.2f}")
    if "mean_z_m" in s:
        line += f" | z {s['mean_z_m']:.1f} m"
    if "look_quality" in s:
        line += f" | look quality {s['look_quality']:.2f}, yaw rate {s['mean_yaw_rate']:.2f}"
    line += (f" | longest rest {s['wait_max']}, trials with a rest >= 10 steps {s['wait_ge10']}, "
             f"at rest {100 * s['wait_frac']:.1f}%")
    if t is not None:
        line += (f"\n{'':22s} vs ours: steps Bonf {t['steps_p_bonf']:.1e}, median {t['steps_median_diff']:+.1f} mean "
                 f"{t['steps_mean_diff']:+.1f} (slower {t['slower_trials']}, faster {t['faster_trials']}); "
                 f"on the {t['both_safe']} trials both complete safely, median {t['steps_median_diff_both_safe']}; "
                 f"safe Bonf {t['safe_p_bonf']:.1e} (only ours {t['safe_only_ours']}, only other "
                 f"{t['safe_only_other']}); success Bonf {t['success_p_bonf']:.1e}")
    return line


# ---------------------------------------------------------------------------------- Table II
def table():
    out = {}
    for dim, bench in C.BENCHMARK.items():
        per = C.rows("eval", dim)
        groups = list(zip(C.LAYOUTS[dim].values(), per)) + [("All", [r for rows in per for r in rows])]
        out[bench] = {name: {"summary": {m: summary(rows, m) for m in C.METHODS},
                             "tests": compare(rows, C.BASELINES)} for name, rows in groups}
        g = out[bench]["All"]
        print(f"\n===== Benchmark {bench}, pooled over {len(per)} layouts ({len(groups[-1][1])} trials)")
        for m in C.METHODS:
            print(describe(m, g["summary"][m], g["tests"].get(m)))
    print("\n% Table II: layout | safe %, median steps of every method")
    for bench, groups in out.items():
        if bench != "I":
            print(r"\midrule")
        for name, g in groups.items():
            n = g["summary"][OURS]["n"]
            cells = []
            for m in C.METHODS:
                pair = [f"{pct(g['summary'][m]['safe'], n)}", num(g["summary"][m]["steps_median"])]
                cells += [rf"\textbf{{{c}}}" for c in pair] if (m == OURS and name == "All") else pair
            label = name
            if name == "All":
                print(r"\addlinespace[1.5pt]")
                label = rf"\textbf{{All {'six' if bench == 'I' else 'three'} ({n} trials)}}"
            head = rf"\textbf{{{bench}}}" if name == next(iter(groups)) else ""
            print(f"{head} & {label} & " + " & ".join(cells) + r" \\")
    C.save(STATS / "table.json", out)


# ---------------------------------------------------------------------------------- Table III
def ablation():
    out, variants = {}, list(C.ABLATIONS)
    for dim, bench in C.BENCHMARK.items():
        per = C.rows("ablation", dim)
        rows = [r for raw in per for r in raw]
        tests = compare(rows, variants)
        print(f"\n===== Benchmark {bench}: ablation pooled over {len(per)} layouts ({len(rows)} trials)")
        out[bench] = {}
        for m in [OURS] + variants:
            s = summary(rows, m)
            s["per_layout_safe"] = [int(safe(raw, m).sum()) for raw in per]
            print(describe(m, s, tests.get(m)) + f" | per layout {s['per_layout_safe']}")
            out[bench][m] = {**s, **tests.get(m, {})}
    print("\n% Table III: variant | I: meter, safe %, steps, look quality | II: meter, safe %, steps, mean altitude")

    def cells(bench, m, family):
        s = out[bench][m]
        p = pct(s["safe"], s["n"])
        return [rf"\meter[{family}]{{{p}}}", f"{p}", num(s["steps_median"]),
                f"{s['look_quality']:.2f}" if bench == "I" else f"{s['mean_z_m']:.1f}"]

    print("Full method & " + " & ".join(cells("I", OURS, "ours") + cells("II", OURS, "ours")) + r" \\")
    for m in variants:
        print(f"{m} & " + " & ".join(cells("I", m, "abl") + cells("II", m, "abl")) + r" \\")
    C.save(STATS / "ablation.json", out)


# ---------------------------------------------------------------------------------- per layout
def by_start(rows, names):
    """Benchmark II by start altitude (1.8 m or 7.8 m)."""
    out = {}
    for tag, pick in (("low start", lambda r: r["z_init_m"] < 4.0), ("high start", lambda r: r["z_init_m"] >= 4.0)):
        sub = [r for r in rows if pick(r)]
        out[tag] = {m: {"n": len(sub), "safe": int(safe(sub, m).sum()),
                        "steps_median": float(np.median(col(sub, m, "completion_step")))} for m in names}
        print(f"  {tag:10s} (n={len(sub)}): " + ", ".join(
            f"{m} {out[tag][m]['safe']} safe / median {out[tag][m]['steps_median']:.0f}" for m in names))
    return out


def layout_stats(rows, names):
    others = [m for m in names if m != OURS]
    tests, speed = compare(rows, others), {}
    budget = int(max(col(rows, m, "completion_step").max() for m in names))
    for m in names:
        print(describe(m, summary(rows, m), tests.get(m)))
        speed[m] = {"over_speed_pct": float(100 * np.mean(col(rows, m, "over_speed_frac"))),
                    "v_max": float(np.max(col(rows, m, "v_max"))),
                    "mean_speed": float(np.mean(col(rows, m, "mean_speed"))),
                    "worst_clearance": float(np.min(col(rows, m, "min_clearance")))}
        s = speed[m]
        line = (f"{'':22s} above a speed limit in {s['over_speed_pct']:.1f}% of steps (max {s['v_max']:.2f}), "
                f"mean speed {s['mean_speed']:.2f}, worst clearance {s['worst_clearance']:+.3f}")
        if "mean_yaw_rate" in rows[0][m]:
            back = col(rows, m, "reverse_dist")
            line += (f" | reverse driving {100 * col(rows, m, 'reverse_frac').mean():.1f}% of steps, "
                     f"{back.mean():.3f} per trial, more than 0.02 in {int((back > 0.02).sum())} trials")
        if "det_steps" in rows[0][m]:       # step of the k-th detection; undetected targets count the budget
            D = np.array([sorted(d if d >= 0 else budget for d in r[m]["det_steps"]) for r in rows])
            kth = " / ".join(f"{np.median(D[:, k]):.0f}" for k in range(D.shape[1]))
            line += (f" | k-th detection, median step {kth}; all but the last target found in "
                     f"{int(np.sum(D[:, -2] < budget))} trials")
        print(line)
    k, n = int(safe(rows, OURS).sum()), len(rows)
    return {"n": n, "ours_safe": k, "ours_wilson": wilson(k, n), "tests": tests, "speed": speed}


def layouts():
    out = {}
    for dim in C.LAYOUTS:
        for kind, names in (("eval", C.METHODS), ("ablation", [OURS] + list(C.ABLATIONS))):
            for L, name in C.LAYOUTS[dim].items():
                rows = C.load(C.path(kind, dim, L))["raw"]
                print(f"\n===== Benchmark {C.BENCHMARK[dim]}, {name}, {kind} ({len(rows)} trials)")
                out[f"{kind}/{dim}_{L}"] = layout_stats(rows, names)
                if dim == "3d" and kind == "eval":
                    out[f"{kind}/{dim}_{L}"]["by_start"] = by_start(rows, names)
        rep = C.load(C.path("repeat", dim))
        out[f"repeat/{dim}"] = {k: v for k, v in rep.items() if k != "raw_second"}
        print(f"\n--- repeat run, Benchmark {C.BENCHMARK[dim]}: {out[f'repeat/{dim}']}")
    C.save(STATS / "layouts.json", out)


# ---------------------------------------------------------------------------------- side statistics
def motion(dim, variants=False):
    """Pooled over the layouts of a benchmark, weighted by steps where a share of steps is reported."""
    per = C.rows("ablation" if variants else "eval", dim)
    for m in ([OURS] + list(C.ABLATIONS)) if variants else C.METHODS:
        rows = [r[m] for raw in per for r in raw]
        steps = np.array([r["completion_step"] for r in rows], dtype=float)
        mean = lambda k: np.mean([r[k] for r in rows])
        share = lambda k, rs=rows: (100 * np.sum([r[k] * r["completion_step"] for r in rs])
                                    / np.sum([r["completion_step"] for r in rs]))
        wait = np.array([r["longest_wait"] for r in rows])
        over = " ".join(f"{share('over_speed_frac', [r[m] for r in raw]):.2f}" for raw in per)
        out = (f"{m:22s} above a speed limit in {share('over_speed_frac'):.2f}% of steps (per layout {over}), "
               f"v max {max(r['v_max'] for r in rows):.3f}"
               f" | LOS {mean('mean_vis_ratio'):.2f} | found {mean('targets_found'):.2f} | collision steps "
               f"{sum(r['collisions'] for r in rows)} in {sum(r['collisions'] > 0 for r in rows)} trials"
               f" | longest rest {wait.max()}, trials with a rest >= 10 steps {(wait >= 10).sum()}, "
               f"at rest {share('wait_frac'):.1f}% of steps | mean speed {mean('mean_speed'):.3f}"
               f" | clearance mean {mean('min_clearance'):.3f}, worst {min(r['min_clearance'] for r in rows):+.4f}")
        if dim == "2d":
            out += (f" | reverse distance {mean('reverse_dist'):.3f} | yaw rate {mean('mean_yaw_rate'):.3f}, "
                    f"sensing quality {mean('mean_quality'):.3f}")
        else:       # step at which the fourth of the five targets was detected (the budget if fewer than four)
            found = [sorted(d for d in r["det_steps"] if d >= 0) for r in rows]
            fourth = [d[3] if len(d) >= 4 else 400 for d in found]
            out += (f" | altitude {mean('mean_z_m'):.3f} m | detection probability {mean('det_prob'):.3f} | "
                    f"fourth target, median step {np.median(fourth):.1f}")
        print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["table", "ablation", "layouts", "motion"])
    ap.add_argument("dim", nargs="?", choices=["2d", "3d"], default="2d")
    ap.add_argument("--ablation", action="store_true", help="motion: the ablation variants instead of the methods")
    a = ap.parse_args()
    if a.command == "motion":
        motion(a.dim, a.ablation)
    else:
        {"table": table, "ablation": ablation, "layouts": layouts}[a.command]()
