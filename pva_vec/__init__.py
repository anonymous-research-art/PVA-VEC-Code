"""Physics- and visibility-aware volumetric ergodic control (Bayes-PVA-VEC) and its two search benchmarks."""
import importlib
import os

_MODULES = {"2d": "ground2d", "3d": "urban3d"}


def benchmark(dim, layout="A"):
    """Environment module of Benchmark I ("2d") or II ("3d"). A module builds its layout when it is first
    imported, so a process works with one layout per benchmark."""
    os.environ[f"PVA_LAYOUT_{dim.upper()}"] = layout
    env = importlib.import_module(f"{__name__}.{_MODULES[dim]}")
    if env.LAYOUT != layout:
        raise RuntimeError(f"benchmark {dim} is already loaded with layout {env.LAYOUT}")
    return env
