from __future__ import annotations

import argparse
import sys

from scripts import c6_extract as ex
from scripts import c6_finetune as ft
from scripts import c6x_setup_data as c6x

CODE = {**ft.CODE, **c6x.CODE, "scripts/c6_finetune.py": "fb6e5c78eaef09be8754e08b8274d887",
        "scripts/c6x_setup_data.py": "83ec06b755d9b49a86b4c8b6fb999ab0",
        "docs/paperB_vision_extension_amendment1.md": "41d69a735d3b86f02c1aa14f9e315c2b"}
SPLITS_MD5 = {"old": ex.SPLITS_MD5, "new": "2ac593dacfbf82b1e2f1c61d06d05a79"}
TARGETS = {"old": ex.TARGETS, "new": c6x.TARGETS}
GRIDS = {"old": ft.LRS,
         "new": {"standard": (3e-5, 1e-4, 3e-4, 1e-3), "hetero": (1e-5, 3e-5, 1e-4, 3e-4)}}
BELOW = {"old": {"standard": (3e-5, 1e-5), "hetero": (3e-6, 1e-6)},
         "new": {"standard": (1e-5, 3e-6), "hetero": (3e-6, 1e-6)}}
ABOVE = {"old": {"standard": (3e-3, 1e-2), "hetero": (3e-4, 1e-3)},
         "new": {"standard": (3e-3, 1e-2), "hetero": (1e-3, 3e-3)}}
TIE_POINTS = 1e-9


def check_code() -> None:
    for rel, want in CODE.items():
        got = ex.md5(ex.REPO / rel)
        if got != want:
            sys.exit(f"ABORT: {rel} md5 {got}, expected {want}")


def family(target: str) -> str:
    return "old" if target in TARGETS["old"] else "new"


def rates(target: str, zoo: str) -> tuple[float, ...]:
    f = family(target)
    return tuple(sorted((*BELOW[f][zoo], *GRIDS[f][zoo], *ABOVE[f][zoo])))


def best_rate(val: dict[float, float]) -> float:
    top = max(val.values())
    return min(lr for lr, v in val.items() if top - v < TIE_POINTS)


def next_rates(target: str, zoo: str, val: dict[float, float]) -> list[float]:
    f = family(target)
    todo = [lr for lr in GRIDS[f][zoo] if lr not in val]
    if todo:
        return todo
    below, above = ([lr for lr in side[f][zoo] if lr in val] for side in (BELOW, ABOVE))
    if (below and above) or below != list(BELOW[f][zoo][:len(below)]) \
            or above != list(ABOVE[f][zoo][:len(above)]):
        sys.exit(f"ABORT: {target} {zoo} holds rates {sorted(val)}, not one direction in order")
    best = best_rate(val)
    side = BELOW if best == min(val) else ABOVE if best == max(val) else None
    return [lr for lr in side[f][zoo] if lr not in val][:1] if side else []


def main(argv: list[str] | None = None, model_fn=ft.build_model, sources_fn=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="the data folder of the target")
    ap.add_argument("--splits", required=True, help="the splits file of the target")
    ap.add_argument("--out", required=True, help="runs folder: <out>/<target>/<model>/")
    ap.add_argument("--target", required=True, choices=(*TARGETS["old"], *TARGETS["new"]))
    ap.add_argument("--model", required=True)
    ap.add_argument("--lrs", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", default=[str(s) for s in ft.SEEDS])
    ap.add_argument("--workers", default="8")
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    a = ap.parse_args(argv)
    f = family(a.target)
    if not a.no_pin:
        check_code()
        if ex.md5(a.splits) != SPLITS_MD5[f]:
            sys.exit(f"ABORT: {a.splits} md5 {ex.md5(a.splits)}, expected {SPLITS_MD5[f]}")
    print(f"c6x_finetune.py md5 {ex.md5(__file__)}, splits md5 {ex.md5(a.splits)}", flush=True)
    old = ex.TARGETS, ft.LRS
    ex.TARGETS, ft.LRS = (a.target,), {z: rates(a.target, z) for z in GRIDS[f]}
    try:
        ft.main(["--root", a.root, "--splits", a.splits, "--out", a.out, "--models", a.model,
                 "--targets", a.target, "--lrs", *a.lrs, "--seeds", *a.seeds, "--workers",
                 a.workers, "--no-pin"], model_fn=model_fn,
                sources_fn=sources_fn or (ex if f == "old" else c6x).open_sources)
    finally:
        ex.TARGETS, ft.LRS = old


if __name__ == "__main__":
    main()
