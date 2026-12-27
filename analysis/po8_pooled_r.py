from __future__ import annotations

import argparse
import ast
from decimal import Decimal
from pathlib import Path

from analysis import po8_sources as po
from src.rounding import round_half_up

EXECUTIONS = "benchmark_final/executions.tsv"
RECORD = "tools/patches/patch_results_n3000_logme.py"
PINS = {RECORD: "754da3f4bccef1cc74fe27e60b5eacdb",
        EXECUTIONS: po.PINS[EXECUTIONS],
        "analysis/po8_sources.py": "3e18ca39b9c6b6d68410dd20652b05ea"}
SECTION_6 = po.SECTION_PINS["6"]
SEEDS = ("1", "2", "42")
PRINTED = Decimal("0.26")
COLUMNS = ("indomain", "fromednet", "fromjunyi", "fromassist")
USAGE = ("PYTHONPATH=. python analysis/po8_pooled_r.py --code-root . "
         "--out benchmark_final/po8_pooled_r.md")


def recorded(source: str) -> tuple[dict, dict]:
    found = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(source).body
             if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
             and n.targets[0].id in ("KT", "PROBE")}
    if set(found) != {"KT", "PROBE"}:
        po.abort(f"{RECORD} does not hold KT and PROBE")
    kt = {t: {c: [Decimal(str(x)) for x in v] for c, v in d.items()}
          for t, d in found["KT"].items()}
    return kt, {t: {c: Decimal(str(x)) for c, x in d.items()} for t, d in found["PROBE"].items()}


def compare(kt: dict, probe: dict, scratch: dict, now: dict, runs: dict) -> list[str]:
    rows, same_auc, moved = [], 0, []
    for t, conds in kt.items():
        exact = {c: po.cell(runs, "W6", f"edubert_{t}_kt_{po.SHORT[t]}_{c}_n3000", SEEDS)
                 for c in conds}
        same_auc += sum(round_half_up(x) == y for c, v in conds.items()
                        for x, y in zip(exact[c], v, strict=True))
        base = po.probe_mean(runs, t, "scratch")
        for c, v in conds.items():
            if c == "scratch":
                continue
            full = po.probe_mean(runs, t, c)
            if round_half_up(full) != now[t][c]:
                po.abort(f"section 6 prints {now[t][c]} for {t} {c}, not {round_half_up(full)}")
            if probe[t][c] != now[t][c]:
                moved.append(f"{t} {c} {probe[t][c]} (now {now[t][c]})")
            gain = po.mean(v) - po.mean(conds["scratch"])
            rows.append((t, c, probe[t][c] - scratch[t], gain, full - base,
                         po.mean(exact[c]) - po.mean(exact["scratch"]),
                         round_half_up(po.mean(v)) - round_half_up(po.mean(conds["scratch"])),
                         round_half_up(gain), now[t][c] - scratch[t]))
    july, gain, full, exact_gain, of_means, printed, current = (
        [float(x) for x in col] for col in list(zip(*rows, strict=True))[2:])
    tried = [("July values", july, gain),
             ("July values, gains as differences of the means printed to 4 dp", july, of_means),
             ("July values, each gain rounded to 4 dp, as section 2.1 first printed them", july,
              printed),
             ("July probe means, full-precision KT gains", july, exact_gain),
             ("probe means as section 6 prints them now, July KT gains", current, gain),
             ("full-precision probe means, July KT gains", full, gain),
             ("full precision, the same runs", full, exact_gain)]
    values = [po.pearson(x, y) for _, x, y in tried]
    match = sum(round_half_up(v, 2) == PRINTED for v in values)
    n = sum(len(v) for d in kt.values() for v in d.values())
    out = ["| target | source | probe gain, July values | KT gain, July values | probe gain, full "
           "precision | KT gain, full precision |", "|---|---|---|---|---|---|"]
    out += [f"| {t} | {c} | {a:+f} | {po.sg(b, 5)} | {po.sg(d, 5)} | {po.sg(e, 5)} |"
            for t, c, a, b, d, e, *_ in rows]
    out += ["", "| probe gain and KT gain from | Pearson | at 2 dp |", "|---|---|---|"]
    out += [f"| {name} | {po.sg(v)} | {po.sg(v, 2)} |"
            for (name, *_), v in zip(tried, values, strict=True)]
    return [*out, "",
            f"- {match} of the {len(tried)} combinations give {PRINTED:+f} at 2 dp.",
            f"- Check of the July values: {same_auc} of {n} per-seed AUCs equal the full-precision "
            f"value rounded to 4 dp; {len(moved)} of {len(rows)} probe means do not: "
            f"{', '.join(moved) or 'none'}."]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Post hoc: recompute the pooled r of RESULTS.md "
                                 "section 6 from the 4 dp values recorded in July 2026. " + USAGE)
    ap.add_argument("--code-root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    root, out = Path(a.code_root), Path(a.out)
    if out.exists():
        po.abort(f"{out} already exists; use a new --out")
    for rel, want in PINS.items():
        if not (root / rel).is_file() or po.md5((root / rel).read_bytes()) != want:
            po.abort(f"{rel} is missing or not {want}")
    s6 = po.section((root / "RESULTS.md").read_text(encoding="utf-8"), "6")
    if po.md5(s6.encode()) != SECTION_6:
        po.abort(f"RESULTS.md section 6 is not {SECTION_6}")
    kt, probe = recorded((root / RECORD).read_text(encoding="utf-8"))
    table = s6[:s6.index("CORRECTED")]
    scratch = {t: Decimal(po.row(table, t)[2].split()[0]) for t in kt}
    sources = s6[s6.index("| Probe target |"):]
    now = {t: {c: Decimal(po.row(sources, t)[1 + COLUMNS.index(c)].split()[0]) for c in probe[t]}
           for t in kt}
    lines = ["# The pooled r of RESULTS.md section 6, from the values recorded in July 2026", "",
             "Evidence class: post hoc recomputation from recorded values; no run and no change to "
             "a recorded value.", "",
             "Inputs (md5): " + ", ".join(f"{k} {v}" for k, v in PINS.items())
             + f"; RESULTS.md section 6 {SECTION_6}.", "",
             *compare(kt, probe, scratch, now, po.load_runs(root / EXECUTIONS))]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("md5", po.md5(out.read_bytes()), out)


if __name__ == "__main__":
    main()
