"""
Assembles Figs. 1 and 2 from the renders of figures.teaser and figures.concept: vector labels, badges and
plots on top of the images.

    python -m figures.compose [fig1 fig2]

Fig. 1 is written as four panels (paper/fig/fig1_a.pdf ... fig1_d.pdf) placed side by side by LaTeX, which
typesets the method names and citations. Fig. 2 is one file (paper/fig/fig2_concept.pdf).

Each PDF holds the renders as JPEG streams (quality 95, no chroma subsampling) under a vector layer drawn by
matplotlib, which keeps type and line work sharp and the files small.
"""
import io
import sys

import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Rectangle
from PIL import Image

from experiments.common import load
from figures import scene as C

INK, INK2, AXIS = C.INK, C.INK2, "#c3c2b7"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stixsans", "font.size": 7.0, "axes.labelsize": 7.0,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
    "axes.labelcolor": INK2, "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2, "xtick.major.size": 2.0, "ytick.major.size": 2.0, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "text.color": INK, "pdf.fonttype": 42, "ps.fonttype": 42,
})

FULL_W = 7.16


def place(fig, name, x, y, w, h, frame=False):
    """Put a render on the figure; x, y, w, h in inches from the lower left corner."""
    W, H = fig.get_size_inches()
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    arr = plt.imread(C.OUT / name)[..., :3]
    im = ax.imshow(arr, interpolation="lanczos", aspect="auto")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(frame)
        sp.set_color(AXIS)
        sp.set_linewidth(0.5)
    ax.patch.set_alpha(0.0)
    fig.__dict__.setdefault("_renders", []).append((im, name, (x, y, w, h)))
    return ax, arr


def save(fig, name):
    W, H = fig.get_size_inches()
    renders = fig.__dict__.get("_renders", [])
    for im, _, _ in renders:
        im.set_visible(False)
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", transparent=True)
    doc = fitz.open()
    page = doc.new_page(width=W * 72, height=H * 72)
    for _, png, (x, y, w, h) in renders:
        jb = io.BytesIO()
        Image.open(C.OUT / png).convert("RGB").save(jb, "JPEG", quality=95, subsampling=0, optimize=True)
        page.insert_image(fitz.Rect(x * 72, (H - y - h) * 72, (x + w) * 72, (H - y) * 72), stream=jb.getvalue(),
                          keep_proportion=False)
    page.show_pdf_page(page.rect, fitz.open("pdf", buf.getvalue()), 0)
    C.FIG.mkdir(parents=True, exist_ok=True)
    doc.save(C.FIG / f"{name}.pdf", deflate=True, garbage=3)
    plt.close(fig)
    print("wrote", name)


def badge(fig, x, y, ok, r=0.052):
    """Check or cross in a filled circle; x, y, r in inches on the figure."""
    w, h = fig.get_size_inches()
    fig.patches.append(Ellipse((x / w, y / h), 2 * r / w, 2 * r / h, transform=fig.transFigure,
                               fc=C.BLUE if ok else C.CRIT, ec="white", lw=0.7, zorder=20))
    s = r * 0.48

    def ln(pts):
        fig.lines.append(Line2D([x / w + p[0] * s / w for p in pts], [y / h + p[1] * s / h for p in pts],
                                transform=fig.transFigure, color="white", lw=1.15, solid_capstyle="round",
                                solid_joinstyle="round", zorder=21))
    if ok:
        ln([(-1.0, 0.0), (-0.3, -0.75), (1.05, 0.85)])
    else:
        ln([(-0.85, -0.85), (0.85, 0.85)])
        ln([(-0.85, 0.85), (0.85, -0.85)])


# ------------------------------------------------------------------------------------------ Fig. 1
W_HERO, W_OV, H1 = 3.176, 1.268, 1.42
BUDGET = 400


def fig1():
    info = load(C.OUT / "teaser.json")
    # (a) close-up with a pictorial key
    fig = plt.figure(figsize=(W_HERO, H1))
    place(fig, "teaser_a.png", 0, 0, W_HERO, H1)
    key = [("o", C.CYAN, "ray reaches the ground"), ("o", C.BLOCK, "ray blocked"),
           ("o", C.GOOD, "target found"), ("o", C.CRIT, "target not found yet"),
           ("s", "#f58a3a", "belief left to search")]
    x0, y0, dy = 0.075, H1 - 0.095, 0.107
    fig.patches.append(FancyBboxPatch((0.012 / W_HERO, (y0 - 4 * dy - 0.07) / H1), 1.03 / W_HERO, (4 * dy + 0.145) / H1,
                                      boxstyle="round,pad=0,rounding_size=0.012", transform=fig.transFigure,
                                      fc="white", ec="none", alpha=0.86, zorder=5))
    for k, (mk, col, txt) in enumerate(key):
        y = y0 - k * dy
        hollow = col == C.CRIT
        fig.lines.append(Line2D([x0 / W_HERO], [y / H1], transform=fig.transFigure, marker=mk,
                                ms=3.6 if hollow else (4.3 if mk == "o" else 4.4), mfc="white" if hollow else col,
                                mec=col if hollow else "white", mew=1.0 if hollow else 0.5, ls="", zorder=10))
        fig.text((x0 + 0.085) / W_HERO, y / H1, txt, fontsize=6.2, color=INK2, va="center", ha="left", zorder=10)
    save(fig, "fig1_a")
    # (b)-(d) flights seen from above, with a scoreboard: targets found and steps used
    for tag in "bcd":
        ours = tag == "d"
        fig = plt.figure(figsize=(W_OV, H1))
        place(fig, f"teaser_{tag}.png", 0, H1 - W_OV, W_OV, W_OV)
        sb = fig.add_axes([0, 0, 1, 1 - W_OV / H1])
        sb.set_xlim(0, W_OV)
        sb.set_ylim(0, H1 - W_OV)
        sb.axis("off")
        yc = (H1 - W_OV) * 0.50
        found, steps = info[tag]["found"], info[tag]["steps"]
        for k in range(5):
            ok = k < found
            sb.add_patch(Circle((0.060 + 0.076 * k, yc), 0.028, fc=C.GOOD if ok else "white",
                                ec=C.GOOD if ok else C.CRIT, lw=0.9, zorder=3))
        bx0, bw = 0.455, 0.365
        col, track = (C.BLUE, C.BLUE_TRACK) if ours else (C.GRAY, C.GRAY_TRACK)
        sb.add_patch(Rectangle((bx0, yc - 0.026), bw, 0.052, fc=track, ec="none"))
        sb.add_patch(Rectangle((bx0, yc - 0.026), bw * steps / BUDGET, 0.052, fc=col, ec="none"))
        sb.text(bx0 + bw + 0.035, yc - 0.004, f"{steps} steps", fontsize=6.2, va="center", ha="left", color=INK,
                fontweight="bold" if ours else "normal")
        save(fig, f"fig1_{tag}")


# ------------------------------------------------------------------------------------------ Fig. 2
def fig2():
    H = 1.60
    fig = plt.figure(figsize=(FULL_W, H))
    top, hp = 0.185, 1.30                       # header band, panel height (inches)
    y0 = H - top - hp
    gap = 0.07
    wa, wc, we, wp = 1.10, 1.21, 1.00, 0.78
    xa = 0.015
    xb = xa + wa + gap
    xc = xb + wa + gap + 0.03
    xd = xc + wc + gap
    xe = xd + wc + gap + 0.03

    def letter(x, L):
        fig.text((x + 0.045) / FULL_W, (y0 + hp - 0.035) / H, L, fontsize=8, fontweight="bold", va="top", ha="left")

    for L, x, w in (("a", xa, wa), ("b", xb, wa), ("c", xc, wc), ("d", xd, wc)):
        place(fig, f"concept_{L}.png", x, y0, w, hp, frame=True)
        letter(x, L)
        badge(fig, x + w - 0.085, y0 + hp - 0.085, L in "bd")
    for x, txt in ((xa, "What the sensor can see"), (xc, "Where the robot can go"), (xe, "How well the sensor detects")):
        fig.text(x / FULL_W, (H - 0.04) / H, txt, fontsize=7.4, va="top", ha="left", color=INK)

    # (e) render and plot sharing the altitude axis
    _, img = place(fig, "concept_e.png", xe, y0, we, hp, frame=True)
    hpx, wpx = img.shape[:2]
    letter(xe, "e")
    meta = load(C.OUT / "concept_e.json")
    z_top, z_bot = meta["z_top"], meta["z_bot"]                 # altitude at the top and bottom image rows
    (px_hi, py_hi, z_hi), (px_lo, py_lo, z_lo) = meta["drones"]
    xp = xe + we + 0.37
    ap = fig.add_axes([xp / FULL_W, y0 / H, wp / FULL_W, hp / H])
    ap.patch.set_alpha(0.0)
    zz = np.linspace(0.02, z_top, 500)
    rate = C.effort_curves(zz)[1]
    rate_n = rate / rate.max()
    f_rate = lambda v: float(np.interp(v, zz, rate_n))
    ap.fill_betweenx(zz, 0, rate_n, color=C.BLUE_WASH, lw=0, zorder=1)
    ap.plot(rate_n, zz, color=C.BLUE, lw=1.5, zorder=4, solid_capstyle="round")
    for zv, col in ((z_hi, C.GRAY), (z_lo, C.BLUE)):
        ap.plot([0, f_rate(zv)], [zv, zv], color=col, lw=0.7, ls=(0, (1, 1.6)), zorder=3)
        ap.scatter([f_rate(zv)], [zv], s=19, color=col, edgecolor="white", lw=0.6, zorder=6)
    ap.set_ylim(z_bot, z_top)
    ap.set_xlim(0, 1.10)
    ap.set_xticks([0, 1])
    ap.set_xticklabels(["0", "max"])
    ap.tick_params(axis="x", pad=1.5)
    ap.set_yticks([0, z_lo, z_hi])
    ap.set_yticklabels(["0", f"{z_lo:.1f} m", f"{z_hi:.1f} m"])
    for lab, col, wgt in zip(ap.get_yticklabels(), (INK2, C.BLUE, INK2), ("normal", "bold", "normal")):
        lab.set_color(col)
        lab.set_fontweight(wgt)
    for sp in ("top", "right"):
        ap.spines[sp].set_visible(False)
    ap.spines["bottom"].set_position(("data", 0.0))
    ap.spines["left"].set_bounds(0.0, z_top)
    fig.text((xp + wp + 0.02) / FULL_W, 0.012 / H, "detection effort per look", fontsize=6.6, color=INK2,
             va="bottom", ha="right")
    # the two vehicles: leader to the shared axis and a badge
    for (px, py, zv), ok in (((px_hi, py_hi, z_hi), False), ((px_lo, py_lo, z_lo), True)):
        xi = xe + we * px / wpx
        yi = y0 + hp * (zv - z_bot) / (z_top - z_bot)
        fig.lines.append(Line2D([(xi + 0.22) / FULL_W, (xe + we + 0.035) / FULL_W], [yi / H, yi / H], transform=fig.transFigure,
                                color=C.BLUE if ok else C.GRAY, lw=0.7, ls=(0, (1, 1.6)), zorder=15))
        badge(fig, xi + 0.30, yi + 0.085, ok)
    save(fig, "fig2_concept")


if __name__ == "__main__":
    want = sys.argv[1:]
    if not want or "fig1" in want:
        fig1()
    if not want or "fig2" in want:
        fig2()
