from __future__ import annotations

import importlib
import inspect
import sys
from pathlib import Path

from analysis import intervals as iv
from analysis import warning_metrics as wm

USAGE = "usage: cluster_ci_recompute.py <module, e.g. analysis.paperB_stats> [its arguments]"


def cluster_ci(recs: list[dict], key: str, metric) -> tuple[float, float]:
    lo, hi, dropped = iv.cluster_ci(recs, key, metric, wm.BOOTS)
    name = getattr(metric, "__qualname__", repr(metric))
    print(f"cluster_ci_v2 key={key} metric={name} lo={lo!r} hi={hi!r} dropped={dropped}")
    return lo, hi


def boot_ci(gaps: list[float], B: int, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    lo, hi = iv.boot_ci(gaps, B, alpha, seed)
    print(f"boot_ci_v2 n={len(gaps)} B={B} lo={lo!r} hi={hi!r} dropped=0")
    return lo, hi


def refuse_existing(args: list[str]) -> None:
    if "--out" not in args or args.index("--out") + 1 >= len(args):
        return
    out = Path(args[args.index("--out") + 1])
    if out.exists() or any(out.parent.glob(out.name + "*")):
        sys.exit(f"ABORT: {out}* exists; give a new --out")


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0].startswith("-"):
        sys.exit(USAGE)
    name, args = argv[0], argv[1:]
    refuse_existing(args)
    wm.cluster_ci = cluster_ci
    mod = importlib.import_module(name)
    if name == "analysis.paired_bootstrap_lak":
        mod.boot_ci = boot_ci
    sys.argv = [str(mod.__file__), *args]
    if inspect.signature(mod.main).parameters:
        mod.main(args)
    else:
        mod.main()


if __name__ == "__main__":
    main()
