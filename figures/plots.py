"""
Figs. 3 and 4 of the manuscript from the stored records and trajectory logs (no simulation).

    python -m figures.plots [qual2d bench2d gen]        writes paper/fig/fig_<name>.pdf

The proposed method is the only saturated hue; baselines are gray, red marks a collision or a missed
target, green a found target. Figures are authored at their printed size (7.16 in or 3.5 in, 7 pt type).
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle

from experiments import common as C
from experiments.common import OURS

FIG = C.ROOT / "paper" / "fig"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e6e5df", "#c3c2b7"
BLUE, BLUE_TRACK, BLUE_WASH, BLUE_DARK = "#2a78d6", "#b7d3f6", "#edf4fd", "#184f95"
GRAY, GRAY_TRACK = "#8b8982", "#dddcd6"
CRIT, GOOD, OBST, PRIOR = "#d03b3b", "#0ca30c", "#33363f", "#f9c7b0"
SEQ_WARM = LinearSegmentedColormap.from_list("seq_warm", ["#ffffff", "#fde9df", PRIOR, "#f3a281"])
FULL_W, COL_W = 7.16, 3.5

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stixsans", "font.size": 7.0, "axes.labelsize": 7.0, "axes.titlesize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
    "axes.labelcolor": INK2, "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2, "xtick.major.size": 2.0, "ytick.major.size": 2.0, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "text.color": INK, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})
    plt.close(fig)
    print("wrote", name)


def log(dim, layout):
    return np.load(C.path("logs", dim, layout, "npz"))


def grid(n):
    lin = np.linspace(0.0, 1.0, n)
    return np.meshgrid(lin, lin, indexing="ij")


def robot(ax, pose, size, z=10):
    x, y, th = pose
    c, s = np.cos(th), np.sin(th)
    tri = np.array([[1.25, 0.0], [-0.8, 0.75], [-0.8, -0.75]]) * size
    ax.add_patch(Polygon(tri @ np.array([[c, -s], [s, c]]).T + np.array([x, y]), closed=True, fc=INK, ec="white",
                         lw=0.5, zorder=z))


def scene(ax, prior, boxes):
    """Prior and obstacle footprints of a unit-square map."""
    gx, gy = grid(prior.shape[0])
    ax.contourf(gx, gy, prior, levels=np.linspace(0.06, 1.0, 6) * prior.max(), cmap=SEQ_WARM, zorder=1)
    for cx, cy, hx, hy in boxes[:, :4]:
        ax.add_patch(Rectangle((cx - hx, cy - hy), 2 * hx, 2 * hy, fc=OBST, ec="none", zorder=5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


# ------------------------------------------------------------------------------------------ Fig. 3 (top)
QUAL = [("Orig-VEC", C.LABELS["Orig-VEC"]), ("KL-Footprint", "KL-Footprint"), ("HEDAC", "HEDAC"), ("NBV", "NBV"),
        ("Cosine basis", "Cosine basis (ablation)"), (OURS, C.LABELS[OURS])]


def fig_qual2d():
    z = log("2d", "A")
    fig, axes = plt.subplots(1, 6, figsize=(FULL_W, 1.72),
                             gridspec_kw={"wspace": 0.055, "left": 0.003, "right": 0.997, "top": 0.80, "bottom": 0.115})
    for ax, (key, label) in zip(axes, QUAL):
        ours = key == OURS
        tr, found = z[f"{key}/traj"], z[f"{key}/found_step"] >= 0
        steps, collisions, hit = int(z[f"{key}/steps"]), int(z[f"{key}/collisions"]), z[f"{key}/collision_mask"]
        scene(ax, z["prior"], z["obstacles"])
        seen = z[f"{key}/coverage"]
        ax.scatter(seen[:, 0], seen[:, 1], s=0.5, color=BLUE, alpha=0.16, lw=0, zorder=2, rasterized=True)
        ax.plot(tr[:, 0], tr[:, 1], color=BLUE_DARK, lw=1.0, zorder=6, solid_joinstyle="round")
        if hit.any():
            ax.scatter(tr[hit, 0], tr[hit, 1], marker="x", s=9, color=CRIT, lw=0.7, zorder=8)
        ax.scatter(tr[0, 0], tr[0, 1], s=13, facecolor="white", edgecolor=BLUE_DARK, lw=0.9, zorder=9)
        robot(ax, tr[-1, :3], size=0.034)
        for (tx, ty), ok in zip(z["targets"], found):
            if ok:
                ax.scatter(tx, ty, marker="o", s=26, color=GOOD, edgecolor="white", lw=0.7, zorder=11)
            else:
                ax.scatter(tx, ty, marker="o", s=24, facecolor="white", edgecolor=CRIT, lw=1.0, zorder=11)
        for s in ax.spines.values():
            s.set_color(BLUE if ours else AXIS)
            s.set_linewidth(1.3 if ours else 0.6)
        ax.text(0.0, 1.135, label, transform=ax.transAxes, fontsize=7.0, va="bottom", ha="left",
                fontweight="bold" if ours else "normal")
        outcome = f"{found.sum()}/3 found, " + (f"{steps} steps" if found.all() else "budget spent")
        if collisions:
            outcome = f"{found.sum()}/3 found, " + (f"{steps} steps, " if found.all() else "") + f"{collisions} collision steps"
        ax.text(0.0, 1.03, outcome, transform=ax.transAxes, fontsize=6.3, color=INK2, va="bottom", ha="left")
    h = [Line2D([], [], color=BLUE_DARK, lw=1.0),
         Line2D([], [], marker="o", ls="", ms=3.4, mfc="white", mec=BLUE_DARK, mew=0.9),
         Line2D([], [], marker=(3, 0, -90), ls="", ms=5, mfc=INK, mec="white", mew=0.4),
         Line2D([], [], marker="o", ls="", ms=2.3, mfc=BLUE, mec="none", alpha=0.55),
         Rectangle((0, 0), 1, 1, fc=PRIOR, ec="none"),
         Line2D([], [], marker="o", ls="", ms=4.4, mfc=GOOD, mec="white", mew=0.6),
         Line2D([], [], marker="o", ls="", ms=4.2, mfc="white", mec=CRIT, mew=1.0),
         Line2D([], [], marker="x", ls="", ms=3.4, mec=CRIT, mew=0.8)]
    fig.legend(h, ["path", "start", "final pose", "line-of-sight coverage", "target prior", "target found",
                   "target missed", "collision step"], loc="lower center", ncol=8, frameon=False, fontsize=6.3,
               handlelength=1.2, columnspacing=1.15, handletextpad=0.4, borderpad=0, bbox_to_anchor=(0.5, -0.012),
               labelcolor=INK2)
    save(fig, "fig_qual2d")


# ------------------------------------------------------------------------------------------ Fig. 3 (bottom)
def lane_axes(ax, n):
    """Methods are rows shared by all panels, so each name is written once."""
    ax.set_ylim(-0.62, n - 0.38)
    ax.set_yticks([])
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)


def panel_title(ax, letter, text):
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(0, 3.5), textcoords="offset points",
                fontsize=8, fontweight="bold", color=INK, va="bottom", ha="left")
    ax.annotate(text, xy=(0, 1), xycoords="axes fraction", xytext=(9.5, 3.5), textcoords="offset points",
                fontsize=7.4, color=INK, va="bottom", ha="left")


def fig_bench2d(budget=300):
    d = C.load(C.path("eval", "2d", "A"))
    stats, n = d["methods"], len(C.METHODS)
    lanes = [(m, n - 1 - i, (BLUE, BLUE_TRACK) if m == OURS else (GRAY, GRAY_TRACK)) for i, m in enumerate(C.METHODS)]
    fig = plt.figure(figsize=(FULL_W, 1.98))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.28, 1.75, 2.75, 1.50], wspace=0.11,
                          left=0.005, right=0.995, top=0.785, bottom=0.18)
    names, a, b, c = [fig.add_subplot(gs[0, k]) for k in range(4)]
    for ax in (names, a, b, c):
        ax.axhspan(-0.5, 0.5, color=BLUE_WASH, lw=0, zorder=0.1)
    legend = dict(loc="lower left", bbox_to_anchor=(-0.02, 1.13), frameon=False, fontsize=6.2, columnspacing=0.9,
                  borderpad=0, labelcolor=INK2)

    names.set_xlim(0, 1)
    names.set_ylim(-0.62, n - 0.38)
    names.axis("off")
    for m, y, (solid, _) in lanes:
        names.add_patch(Rectangle((0.0, y - 0.21), 0.035, 0.42, color=solid, lw=0, clip_on=False))
        names.text(0.075, y, C.LABELS.get(m, m), va="center", ha="left", fontsize=7.0,
                   fontweight="bold" if m == OURS else "normal", color=INK)

    lane_axes(a, n)
    for m, y, (solid, track) in lanes:
        raw, safe = stats[m]["success_rate_pct"], stats[m]["safe_success_rate_pct"]
        a.barh(y, raw, height=0.44, color=track, lw=0, zorder=2)
        a.barh(y, safe, height=0.44, color=solid, lw=0, zorder=3)
        a.text(raw + 3, y, f"{safe:.0f}", va="center", ha="left", fontsize=6.8, color=INK,
               fontweight="bold" if m == OURS else "normal", zorder=4)
        if abs(raw - safe) > 1e-9:
            a.text(raw + 3 + 5.2 * len(f"{safe:.0f}") + 1.5, y, f"/ {raw:.0f}", va="center", ha="left", fontsize=6.3,
                   color=MUTED, zorder=4)
    a.set_xlim(0, 124)
    a.set_xticks([0, 50, 100])
    a.set_xlabel("trials (%)")
    h, labels = [Rectangle((0, 0), 1, 1, color=GRAY, lw=0)], ["collision-free"]
    if any(abs(stats[m]["success_rate_pct"] - stats[m]["safe_success_rate_pct"]) > 1e-9 for m in C.METHODS):
        h, labels = h + [Rectangle((0, 0), 1, 1, color=GRAY_TRACK, lw=0)], labels + ["all targets found"]
    a.legend(h, labels, ncol=len(labels), handlelength=1.0, handleheight=0.7, handletextpad=0.4, **legend)

    lane_axes(b, n)
    b.axvline(budget, color=AXIS, lw=0.7, zorder=1)
    rng = np.random.default_rng(3)
    for m, y, (solid, _) in lanes:
        steps = np.array([r[m]["completion_step"] for r in d["raw"]], dtype=float)
        done = np.array([r[m]["success"] for r in d["raw"]], dtype=bool)
        b.scatter(steps[done], y + rng.uniform(-0.2, 0.2, size=done.sum()), s=6, color=solid, edgecolor="white",
                  lw=0.3, zorder=3, alpha=0.95)
        if (~done).any():
            b.scatter([budget], [y], s=13, facecolor="white", edgecolor=solid, lw=0.8, zorder=4)
            b.text(budget + 5, y, f"{int((~done).sum())}", va="center", ha="left", fontsize=6.3, color=INK2)
        q1, q3 = stats[m]["steps_iqr"]
        b.plot([q1, q3], [y - 0.31, y - 0.31], color=INK2, lw=1.1, solid_capstyle="butt", zorder=5)
        b.plot([stats[m]["steps_median"]] * 2, [y - 0.4, y - 0.22], color=INK, lw=1.3, zorder=6)
    b.set_xlim(budget * 0.1, budget * 1.12)
    b.set_xticks([100, 200, budget])
    b.set_xlabel(f"steps to detect all targets (budget {budget})")
    h = [Line2D([], [], marker="o", ls="", ms=3.2, mfc=GRAY, mec="white", mew=0.3),
         Line2D([], [], marker="o", ls="", ms=3.6, mfc="white", mec=GRAY, mew=0.8),
         Line2D([], [], marker="|", ls="-", ms=5, color=INK, lw=1.1, mew=1.3)]
    b.legend(h, ["completed trial", "unfinished (count)", "median, IQR"], ncol=3, handlelength=1.3,
             handletextpad=0.3, **legend)

    lane_axes(c, n)
    for m, y, (solid, _) in lanes:
        mu, sd = stats[m]["vis_mean"], stats[m]["vis_std"]
        c.plot([mu - sd, mu + sd], [y, y], color=solid, lw=1.1, solid_capstyle="butt", zorder=3)
        c.scatter([mu], [y], s=16, color=solid, edgecolor="white", lw=0.5, zorder=4)
    c.set_xlim(0, 1.04)
    c.set_xticks([0, 0.5, 1])
    c.set_xlabel("unoccluded fraction")
    for ax, letter, title in ((a, "a", "Success"), (b, "b", "Completion time"), (c, "c", "Line of sight")):
        panel_title(ax, letter, title)
    save(fig, "fig_bench2d")


# ------------------------------------------------------------------------------------------ Fig. 4
def fig_gen():
    """One evaluation trial of the proposed planner on every layout that Figs. 1 and 3 do not show."""
    fig, axes = plt.subplots(2, 4, figsize=(COL_W, 2.36),
                             gridspec_kw={"wspace": 0.07, "hspace": 0.34, "left": 0.004, "right": 0.996,
                                          "top": 0.885, "bottom": 0.012})
    panels = [("2d", L) for L in "BCDEF"] + [("3d", "A"), ("3d", "C")]
    for ax, (dim, L) in zip(axes.ravel(), panels):
        z = log(dim, L)
        tr, found = z[f"{OURS}/traj"], z[f"{OURS}/found_step"] >= 0
        scene(ax, z["prior"], z["obstacles" if dim == "2d" else "buildings"])
        if dim == "3d":     # plan view; buildings labelled with their height in metres
            for cx, cy, _, _, h in z["buildings"]:
                ax.text(cx, cy, f"{h * 10.0:.0f}", color="white", fontsize=4.2, ha="center", va="center", zorder=6)
        ax.plot(tr[:, 0], tr[:, 1], color=BLUE_DARK, lw=0.95, zorder=8, solid_joinstyle="round")
        ax.scatter(tr[0, 0], tr[0, 1], s=8, facecolor="white", edgecolor=BLUE_DARK, lw=0.8, zorder=9)
        robot(ax, (tr[-1, 0], tr[-1, 1], tr[-1, 2 if dim == "2d" else 3]), size=0.042)
        for (tx, ty), ok in zip(z["targets"], found if dim == "2d" else np.full(len(found), found.all())):
            if ok:
                ax.scatter(tx, ty, marker="o", s=13, color=GOOD, edgecolor="white", lw=0.5, zorder=11)
            else:
                ax.scatter(tx, ty, marker="o", s=12, facecolor="white", edgecolor=CRIT, lw=0.8, zorder=11)
        for sp in ax.spines.values():
            sp.set_color(AXIS)
            sp.set_linewidth(0.6)
        ax.text(0.0, 1.15, C.LAYOUTS[dim][L] + (" (3-D)" if dim == "3d" else ""), transform=ax.transAxes, fontsize=6.4,
                va="bottom", ha="left")
        ax.text(0.0, 1.03, f"{int(z[f'{OURS}/steps'])} steps" if found.all() else "budget spent", transform=ax.transAxes,
                fontsize=5.6, color=INK2, va="bottom", ha="left")
    ax = axes.ravel()[7]
    ax.axis("off")
    h = [Line2D([], [], color=BLUE_DARK, lw=1.0),
         Line2D([], [], marker="o", ls="", ms=3.0, mfc="white", mec=BLUE_DARK, mew=0.8),
         Line2D([], [], marker="o", ls="", ms=3.6, mfc=GOOD, mec="white", mew=0.5),
         Rectangle((0, 0), 1, 1, fc=PRIOR, ec="none")]
    ax.legend(h, ["path", "start", "target", "prior"], loc="center", ncol=1, frameon=False, fontsize=5.8,
              handlelength=1.5, labelspacing=0.55, handletextpad=0.5, borderpad=0, labelcolor=INK2)
    save(fig, "fig_gen")


if __name__ == "__main__":
    jobs = {"qual2d": fig_qual2d, "bench2d": fig_bench2d, "gen": fig_gen}
    for name in sys.argv[1:] or jobs:
        jobs[name]()
