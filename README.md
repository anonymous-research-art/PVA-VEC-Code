# Physics- and Visibility-Aware Volumetric Ergodic Control for Target Search in Clutter

Code and evaluation records that reproduce the results of the manuscript. The proposed closed-loop
planner is called `Bayes-PVA-VEC` in the code and the records and PVA-VEC in the manuscript; the baselines
`Orig-VEC` and `Bayes-Orig-VEC` appear there as VEC and VEC (+Bayes) (`LABELS` in `experiments/common.py`).

```
pva_vec/               planner, baselines and the two benchmark environments
  planner.py             Bayes-PVA-VEC; selected parameters in DEFAULTS
  baselines.py           Point-EC, Orig-VEC, Bayes-Orig-VEC, KL-Footprint, HEDAC, NBV
  spectral.py            cosine basis and free-space (Neumann Laplacian) basis of the ergodic metric
  ilqr.py                receding-horizon iLQR step shared by every method
  ground2d.py            Benchmark I: ground robot with a forward LiDAR, layouts A ... F
  urban3d.py             Benchmark II: aerial robot with a tilted camera, city blocks A, B, C
  episode.py             one search trial
experiments/
  evaluate.py            evaluation, ablations, repeat run, trajectory logs of the figures
  tune.py                parameter selection on development trials
  stats.py               statistics and LaTeX rows of Tables II and III
  runtime.py             timing of a control step
  run_all.sh             the whole evaluation
  common.py              method names, layouts, seeds, file locations
figures/               Figs. 1-4 (plots.py: Figs. 3-4; teaser.py, concept.py, compose.py: rendered Figs. 1-2)
results/               stored records (below)
```

Layouts. Benchmark I: A partition, B doorway, C serpentine, D pillars, E nested rooms, F cul-de-sac.
Benchmark II: A block, B gate, C courtyard.

| `results/` | content |
|---|---|
| `eval/<dim>_<layout>.json` | 50 evaluation trials per layout, every method; per-trial records under `raw` |
| `ablation/<dim>_<layout>.json` | the ablation variants on the same trials |
| `repeat/<dim>.json` | second run of the proposed planner on layout A |
| `dev/<dim>_<layout>.json` | development trials of every setting that was run for the parameter selection |
| `selection_<dim>.json` | selected setting of every method, written by `tune.py` and read by `evaluate.py` |
| `logs/<dim>_<layout>.npz` | executed paths of the trials shown in Figs. 1-4 |
| `stats/` | derived statistics (`table`, `ablation`, `layouts`) and the measured run times |

## Setup

Python 3.12 and `pip install -r requirements.txt`: the versions with which the stored records were produced.
The scripts run one thread per process, so that a trial replays deterministically; on the machine of the
records, every run reproduces its stored record bit for bit. Other hardware can differ in the last bit of
the compiled arithmetic, after which paths diverge. The rendered Figs. 1-2 need the separate packages of
`figures/requirements.txt`. Run every command from this folder.

A one-minute check: `python -m experiments.evaluate log 3d B` replays the trial of Fig. 1 and reports
whether every run matches its stored record.

## Statistics and figures from the stored records

```
python -m experiments.stats table          # Table II with tests, LaTeX rows
python -m experiments.stats ablation       # Table III
python -m experiments.stats layouts        # per layout: outcome, speed limits, tests; repeat run
python -m experiments.stats motion 2d      # side statistics quoted in the text (3d; --ablation)
python -m figures.plots                    # Figs. 3 and 4 -> paper/fig/
python -m figures.teaser && python -m figures.concept && python -m figures.compose    # Figs. 1 and 2
```

The figure scripts write their PDFs to `paper/fig/`, which they create if it is missing.

## Evaluation

```
python -m experiments.evaluate run 2d A        # the six baselines and the proposed planner, 50 trials
python -m experiments.evaluate ablation 2d A   # the five ablation variants on the same trials
python -m experiments.evaluate repeat 2d       # second run of the proposed planner on layout A
python -m experiments.evaluate log 2d A        # trajectory log of the trial shown in the figures
bash experiments/run_all.sh                    # all of the above on every layout, then the statistics
```

`--workers N` sets the number of single-thread worker processes. The whole evaluation took about five hours
with 15 workers on a desktop CPU and overwrites `results/`; finished chunks are cached in `results/cache`.
`python -m experiments.runtime` measures the step times and should run alone on an idle machine.

## Parameter selection

The free parameters of every method were selected on development trials that the evaluation does not use.

```
python -m experiments.tune 2d merge        # rewrites results/selection_2d.json from the development records
python -m experiments.tune 2d rule         # follows the staged rule for the proposed planner
python -m experiments.tune 2d run A --records results/dev_replay    # reruns the recorded settings
```
