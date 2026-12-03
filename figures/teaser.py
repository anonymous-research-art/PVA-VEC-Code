"""
Renders of Fig. 1: the logged gate trial of Benchmark II (results/logs/3d_B.npz) as an architectural model.
  (a)     close-up of the proposed planner at step 80: camera rays, facade occlusion, belief being cleared
  (b)-(d) the complete flights of Orig-VEC, NBV and the proposed planner seen from above

    python -m figures.teaser [draft] [a b c d]         then: python -m figures.compose fig1

The ground colour is the prior times the miss probability of the executed views, i.e. the numerator of
the Bayes update accumulated from the prior, recomputed here from the logged path.
"""
import json
import sys

import numpy as np

from experiments.common import OURS, load, path, save
from figures import raytracer as rt
from figures import scene as C

DRAFT = "draft" in sys.argv
Q = dict(aa=2, shadow=3, ao=4) if DRAFT else dict(aa=4, shadow=8, ao=12)
RES = 0.5 if DRAFT else 1.0
SUN = (0.15, 0.55, 0.82)

z = np.load(path("logs", "3d", "B", "npz"))
B, RD, q0 = z["buildings"], z["ray_dirs_body"], z["prior"].astype(np.float64)
TG = z["targets"] * C.S
OVERVIEWS = (("b", "Orig-VEC", C.BASEPATH), ("c", "NBV", C.BASEPATH), ("d", OURS, C.BLUE))


def base_scene(method, step, remaining, tex_kw=None):
    traj = z[method + "/traj"]
    step = min(step, len(traj) - 1)
    det = (z[method + "/found_step"] >= 0) & (z[method + "/found_step"] <= step)
    tex = C.ground_texture(q0, q0.max(), remaining=remaining, **(tex_kw or {}))
    sc = rt.Scene()
    sc.light.update(sun_dir=SUN, sun_int=0.90, sky_int=0.56, ao_dist=2.5)
    C.add_city(sc, B)
    return sc, tex, traj, step, det


def hero(step=80, eye=(16.75, 8.3, 7.6), target=(8.3, 3.62, 1.72), fov=27.5, aspect=3.176 / 1.42):
    R = C.remaining(z[OURS + "/traj"], q0, RD, B, upto=step)[-1]
    sc, tex, traj, step, det = base_scene(OURS, step, R)
    for xy, d in zip(TG, det):
        C.add_target(sc, xy, d, scale=0.95, tex=tex)
    P = traj[:step + 1, :3] * C.S
    sc.set_ground(tex[0], *tex[1], emis=0.30)
    sc.tube(P, 0.055, sc.mat(C.BLUE, emis=0.5, spec=0.3))
    C.add_drone(sc, P[-1], float(traj[step, 3]), scale=1.15)
    cam_m, vis, occ = C.ray_ends(traj[step], RD, B)
    C.add_rays(sc, cam_m, vis, occ)
    w = int(round(1906 * RES))
    cam = rt.Camera(eye, target, fov=fov, size=(w, int(round(w / aspect))))
    return rt.render(sc, cam, **Q)[0], dict(step=int(step), alt_m=float(P[-1, 2]), visible_rays=len(vis),
                                            occluded_rays=len(occ), found=int(det.sum()))


def overview(method, color):
    sc, tex, traj, step, det = base_scene(method, 10 ** 6, np.zeros_like(q0),
                                          tex_kw=dict(pale_alpha=0.92, pale="#f5b996"))
    for xy, d in zip(TG, det):
        C.add_target(sc, xy, d, scale=1.25, tex=tex)
    P = traj[:, :3] * C.S
    C.paint_disc(tex[0], tex[1], tex[2], P[0, :2], 0.36, "#ffffff", 1.0)
    C.paint_disc(tex[0], tex[1], tex[2], P[0, :2], 0.36, color, 1.0, r_in=0.22)
    sc.set_ground(tex[0], *tex[1], emis=0.30)
    sc.tube(P, 0.075, sc.mat(color, emis=0.5, spec=0.3))
    C.add_drone(sc, P[-1], float(traj[-1, 3]), scale=1.45, accent=color if color == C.BLUE else "#8b8982")
    n = int(round(762 * RES))
    cam = rt.Camera((5.0, 5.0 - 6.2, 40.0), (5.0, 4.9, 0.0), fov=17.6, size=(n, n), up=(0, 1, 0))
    return rt.render(sc, cam, **Q)[0], dict(steps=int(z[method + "/steps"]), found=int(det.sum()),
                                            mean_alt_m=float(P[:, 2].mean()))


if __name__ == "__main__":
    want = [a for a in sys.argv[1:] if a != "draft"]
    C.OUT.mkdir(exist_ok=True)
    info = load(C.OUT / "teaser.json") if (C.OUT / "teaser.json").exists() else {}
    if not want or "a" in want:
        img, info["a"] = hero()
        C.save_png(C.OUT / "teaser_a.png", img)
    for tag, method, color in OVERVIEWS:
        if not want or tag in want:
            img, info[tag] = overview(method, color)
            C.save_png(C.OUT / f"teaser_{tag}.png", img)
    save(C.OUT / "teaser.json", info)
    print(json.dumps(info, indent=1))
