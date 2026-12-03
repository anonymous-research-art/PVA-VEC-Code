"""Method names, layouts, seeds and file locations shared by the experiment scripts."""
import json
import os
from pathlib import Path

# One thread per process, so that a trial replays step for step.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

OURS = "Bayes-PVA-VEC"
BASELINES = ["Point-EC", "Orig-VEC", "KL-Footprint", "HEDAC", "NBV", "Bayes-Orig-VEC"]
METHODS = BASELINES + [OURS]
# shorter names of the manuscript's figures and tables; the records keep the keys above
LABELS = {"Orig-VEC": "VEC", "Bayes-Orig-VEC": "VEC (+Bayes)", OURS: "PVA-VEC (ours)"}
# every ablation changes one element of the full method (pva_vec.planner.DEFAULTS)
ABLATIONS = {"Cosine basis": {"basis": "cos"}, "No visibility": {"vis": False}, "No ergodic term": {"w_e": 0.0},
             "No survival term": {"w_s": 0.0}, "Horizon-only statistic": {"mem": 0}}

BENCHMARK = {"2d": "I", "3d": "II"}
LAYOUTS = {"2d": {"A": "Partition", "B": "Doorway", "C": "Serpentine", "D": "Pillars", "E": "Nested rooms",
                  "F": "Cul-de-sac"},
           "3d": {"A": "Block", "B": "Gate", "C": "Courtyard"}}
N_EVAL = 50
EVAL_SEED = {"2d": {"A": 2211, "B": 2221, "C": 2222, "D": 2231, "E": 2232, "F": 2233},
             "3d": {"A": 1615, "B": 1625, "C": 1635}}
# development trials, used only for the parameter selection
N_DEV = {"2d": 24, "3d": 28}
DEV_SEED = {"2d": {"A": 1001, "B": 1711, "C": 1712}, "3d": {"A": 3001, "B": 3001, "C": 3001}}


def path(kind, dim, layout=None, ext="json"):
    """results/<kind>/<dim>[_<layout>].<ext>; kind: eval, ablation, repeat, dev, logs, cache/..."""
    return RESULTS / kind / (f"{dim}_{layout}.{ext}" if layout else f"{dim}.{ext}")


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save(p, data, indent=1):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=indent)


def selection(dim):
    """Selected setting of every method, with its development statistics (written by experiments.tune)."""
    return load(RESULTS / f"selection_{dim}.json")["selected"]


def rows(kind, dim):
    """Per-trial rows of every layout of a benchmark, as a list per layout."""
    return [load(path(kind, dim, L))["raw"] for L in LAYOUTS[dim]]
