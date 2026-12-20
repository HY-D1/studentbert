from __future__ import annotations

import argparse
import hashlib
import importlib.util
import sys
from pathlib import Path

from analysis import intervals as iv
from analysis.cluster_ci_recompute import refuse_existing

UPPER = {
    "analysis.phase2_eval": ("boot", "d0ecd67479378b4d3dcbf3457253f5dc",
                             "out[min(len(out) - 1, int(0.975 * len(out)))]"),
    "analysis.phase3_eval": ("diff_ci", "a143007d38fe0a72bbd6c80e833bf37b",
                             "vals[int(0.975 * BOOTS)]"),
    "analysis.phase2_supplement": ("cluster_ci", "bf1756e7072fd077aad769a4f452b50c",
                                   "vals[int(0.975 * BOOTS)]"),
    "analysis.nlp_option1_supplement": ("cluster_boot", "b6de6a5e5859dfe02fb9b5df9cdc182c",
                                        "vals[min(len(vals) - 1, int(0.975 * len(vals)))]"),
    "analysis.nlp_budget_extension": ("paired_boot", "39d08a0959e4f99f5c01510912b2b840",
                                      "diffs[int(0.975 * n) - 1]"),
}
DEPS = {"analysis.phase3_eval": "analysis.phase2_eval"}


def upper_hook(label: str):
    def upper(vals: list[float], old_i: int) -> float:
        lo, hi = iv.equal_tail(vals)
        print(f"ci_v2 {label} n={len(vals)} lo={lo!r} hi_old={vals[old_i]!r} hi_new={hi!r}")
        return hi
    return upper


def load(name: str):
    func, md5, old = UPPER[name]
    spec = importlib.util.find_spec(name)
    src = Path(spec.origin).read_bytes()
    got = hashlib.md5(src).hexdigest()
    if got != md5:
        sys.exit(f"ABORT: {spec.origin} md5 {got}, expected the cited {md5}")
    text = src.decode()
    if text.count(old) != 1:
        sys.exit(f"ABORT: {old!r} occurs {text.count(old)} times in {spec.origin}, expected once")
    var = old.split("[", 1)[0]
    new = f"_ci_v2_upper({var}, {old[len(var) + 1:-1]})"
    mod = importlib.util.module_from_spec(spec)
    short = name.rsplit(".", 1)[1]
    mod._ci_v2_upper = upper_hook(f"{short}.{func}")
    sys.modules[name] = mod
    setattr(sys.modules["analysis"], short, mod)
    exec(compile(text.replace(old, new), spec.origin, "exec", dont_inherit=True), mod.__dict__)
    return mod


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Run a recorded module's main with equal-tail upper interval ends.")
    ap.add_argument("module", choices=sorted(UPPER))
    ap.add_argument("args", nargs=argparse.REMAINDER, help="the module's own arguments")
    a = ap.parse_args(argv)
    refuse_existing(a.args)
    if a.module in DEPS:
        load(DEPS[a.module])
    mod = load(a.module)
    sys.argv = [str(mod.__file__), *a.args]
    mod.main(a.args)


if __name__ == "__main__":
    main()
