from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics as st
import sys
from decimal import Decimal
from itertools import permutations
from pathlib import Path

from src.rounding import round_half_up

PINS = {"embedding_analysis/coherence_results.json": "7dea204c1544e18f28cf0a03f1db949a",
        "embedding_analysis_matched/coherence_results.json": "c1aacae6d589018604e4159813317439",
        "benchmark_final/executions.tsv": "92a3e5250b50727f911fe6f09d4b225b"}
SECTION_PINS = {"0.1": "683f04b403a1390de2f6a594fec3de79", "1": "6cbefe62839a6584fd0fe22184804b29",
                "2.1": "38b7d6c369daced45af1b841f744bac0", "6": "bb604112198cb8eadabbfd72225b66e1",
                "8.2": "217c539008c401da79848722179e2d33", "11": "653fe9217873cd5723f24a6aac26f52e",
                "15.22": "4d3f5c46cf6560d7125aec7b46366add"}
NAMES = {"assist2017": ("ASSISTments 2017", "ASSIST2017"), "ednet": ("EdNet KT1", "EdNet"),
         "junyi": ("Junyi Academy", "Junyi"),
         "algebra2005": ("Algebra 2005 (KDD Cup)", "Algebra2005"),
         "bridge2006": ("Bridge to Algebra 2006 (KDD Cup)", "Bridge2006"),
         "assist2009": ("ASSISTments 2009", "ASSIST2009"),
         "algebra2006": ("Algebra 2006-2007 (KDD Cup)", "Algebra2006")}
NEW4 = ("algebra2005", "bridge2006", "assist2009", "algebra2006")
SHORT = {"assist2017": "assist", "ednet": "ednet", "junyi": "junyi"}
SIZES = ("1,366", "5,000", "15,000", "49,153", "150,000", "353,597")
SIX = ("42", "1", "2", "3", "4", "5")
USAGE = ("PYTHONPATH=. python analysis/po8_sources.py --code-root . "
         "--out benchmark_final/po8_sources.md")


def abort(msg: str) -> None:
    sys.exit(f"ABORT: {msg}")


def md5(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def section(text: str, key: str) -> str:
    head = re.escape(key) if "." in key else re.escape(key) + r"\."
    hits = list(re.finditer(rf"^#{{2,3}} {head} .*$", text, re.M))
    if len(hits) != 1:
        abort(f"RESULTS.md: {len(hits)} headings for section {key}")
    end = re.search(r"^#{2,3} ", text[hits[0].end():], re.M)
    return text[hits[0].start():hits[0].end() + end.start() if end else len(text)]


def row(text: str, *cells: str) -> list[str]:
    want = list(cells)
    for ln in text.split("\n"):
        if ln.startswith("| "):
            got = [x.strip().removeprefix("**").removesuffix("**") for x in ln.strip("| ").split("|")]
            if got[:len(want)] == want:
                return got
    abort(f"no table row starts with {want}")


def pearson(x: list[float], y: list[float]) -> float:
    return st.correlation(x, y)


def ranks(v: list) -> list[int]:
    if len(set(v)) != len(v):
        abort(f"tied values in a rank correlation: {v}")
    order = sorted(v)
    return [order.index(x) + 1 for x in v]


def spearman(x: list, y: list) -> float:
    a, b = ranks(x), ranks(y)
    n = len(a)
    return 1 - 6 * sum((p - q) ** 2 for p, q in zip(a, b, strict=True)) / (n * (n * n - 1))


def exact_p(x: list, y: list) -> tuple[int, int]:
    a, b = ranks(x), ranks(y)
    seen = sum((p - q) ** 2 for p, q in zip(a, b, strict=True))
    n = len(a)
    mid = n * (n * n - 1) // 6
    ds = [sum((p - q) ** 2 for p, q in zip(a, perm, strict=True)) for perm in permutations(b)]
    return sum(abs(d - mid) >= abs(seen - mid) for d in ds), len(ds)


def mean(v: list[Decimal]) -> Decimal:
    return sum(v) / len(v)


def sg(x: float | Decimal, places: int = 4) -> str:
    return f"{round_half_up(x, places):+f}"


def load_runs(path: Path) -> dict:
    out = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["metric"] in ("test_auc", "test_probe_acc"):
                out.setdefault((r["campaign"], r["run_id"]), []).append(Decimal(r["value"]))
    return out


def cell(runs: dict, campaign: str, stem: str, seeds: tuple) -> list[Decimal]:
    keys = [(campaign, f"{stem}_seed{s}") for s in seeds]
    if bad := [k for k in keys if len(runs.get(k, [])) != 1]:
        abort(f"executions.tsv: not exactly one row for {bad}")
    return [runs[k][0] for k in keys]


def paired_gain(runs: dict, target: str, a: tuple, b: tuple, seeds: tuple) -> Decimal:
    stem = f"edubert_{target}_kt_{SHORT[target]}_"
    x = cell(runs, a[0], stem + a[1], seeds)
    y = cell(runs, b[0], stem + b[1], seeds)
    return mean([p - q for p, q in zip(x, y, strict=True)])


def probe_mean(runs: dict, target: str, cond: str) -> Decimal:
    tag = cond.removeprefix("from") if target == "assist2017" else f"{target}_{cond}"
    return mean(cell(runs, "W6", f"edubert_{target}_probe2_{tag}", SIX[:3]))


def geometry(raw: list[dict], matched: list[dict], s01: str, s6: str) -> list[str]:
    ds = list(NAMES)
    if [r["dataset"] for r in raw] != ds or [r["dataset"] for r in matched] != ds:
        abort("the coherence files do not hold the seven datasets in the order of section 0.1")
    skills = [int(row(s01, NAMES[d][0])[2].replace(",", "")) for d in ds]
    if [r["n_skills"] for r in raw] != skills or [r["n_skills"] for r in matched] != skills:
        abort("n_skills in the coherence files differs from section 0.1")
    table = s6[:s6.index("CORRECTED")]
    acc = [Decimal(row(table, d)[1].split()[0]) for d in ds]
    gain = [Decimal(row(table, d)[3]) for d in ds]
    out = ["## 1. Section 7, embedding geometry", "",
           "| dataset | regime | skills | coherence, raw | coherence, top-100 skills | probe "
           "accuracy | probe gain |", "|---|---|---|---|---|---|---|"]
    out += [f"| {d} | {r['regime']} | {n} | {r['coherence_rho_cooccur']:+.4f} | "
            f"{m['coherence_rho_cooccur']:+.4f} | {a} | {g:+f} |"
            for d, r, m, n, a, g in zip(ds, raw, matched, skills, acc, gain, strict=True)]
    out += ["", "| coherence | pairs | Pearson with skills | Spearman with skills | Spearman with "
            "probe accuracy | Spearman with probe gain |", "|---|---|---|---|---|---|"]
    for name, rows in (("raw", raw), ("top-100 skills", matched)):
        for pairs, field in (("co-occurring", "coherence_rho_cooccur"),
                             ("all", "coherence_rho_all")):
            v = [r[field] for r in rows]
            out.append(f"| {name} | {pairs} | {sg(pearson(v, skills))} | {sg(spearman(v, skills))} "
                       f"| {sg(spearman(v, acc))} | {sg(spearman(v, gain))} |")
    out += ["", f"- Skills against probe accuracy, Spearman {sg(spearman(skills, acc))}; against "
            f"probe gain {sg(spearman(skills, gain))}."]
    for name, rows in (("raw", raw), ("top-100 skills", matched)):
        v = [r["coherence_rho_cooccur"] for r in rows]
        (k1, n), (k2, _) = exact_p(v, acc), exact_p(v, gain)
        out.append(f"- {name}, co-occurring pairs: exact two-sided permutation p = {k1}/{n} = "
                   f"{round_half_up(k1 / n)} against probe accuracy and {k2}/{n} = "
                   f"{round_half_up(k2 / n)} against probe gain.")
        lo = min((r for r in rows if r["regime"] == "corr"),
                 key=lambda r: r["coherence_rho_cooccur"])
        hi = max((r for r in rows if r["regime"] == "skill"),
                 key=lambda r: r["coherence_rho_cooccur"])
        verdict = ("the regimes separate" if lo["coherence_rho_cooccur"]
                   > hi["coherence_rho_cooccur"] else "the regimes overlap")
        out.append(f"- {name}: lowest correctness-driven {lo['dataset']} "
                   f"{lo['coherence_rho_cooccur']:+.4f}, highest skill-driven {hi['dataset']} "
                   f"{hi['coherence_rho_cooccur']:+.4f}; {verdict}.")
    return out


def scale_density(s01: str) -> list[str]:
    rows = [row(s01, NAMES[d][0]) for d in NAMES]
    n = [math.log(int(r[1].replace(",", ""))) for r in rows]
    pps = [math.log(float(r[7])) for r in rows]
    return ["", "## 2. Section 11, scale and pps", "",
            f"- log(students) against log(pps), the 7 datasets of section 0.1: Pearson "
            f"{sg(pearson(n, pps))}, Spearman {sg(spearman(n, pps))}."]


def ladder(runs: dict, s11: str) -> list[str]:
    loss = [Decimal(row(s11, s)[1].split(" / ")[0]) for s in SIZES]
    out = ["", "## 3. Section 11, pretraining loss and transfer, draw-42 encoders", "",
           "| source students | loss | assist2017 gain | junyi gain |", "|---|---|---|---|"]
    gains, shown = {}, {}
    for col, t in ((2, "assist2017"), (3, "junyi")):
        scratch = ("N3000P", "scratch_n3000")
        gains[t] = [paired_gain(runs, t, ("S11", f"fromednet_n{s.replace(',', '')}_src_n3000"),
                                scratch, SIX) for s in SIZES[:-1]]
        gains[t].append(paired_gain(runs, t, ("N3000P", "fromednet_n3000"), scratch, SIX))
        for size, g in zip(SIZES[1:4], gains[t][1:4], strict=True):
            n = size.replace(",", "")
            draws = [g, *(paired_gain(runs, t, ("S11", f"fromednet_n{n}{d}_src_n3000"), scratch,
                                      SIX) for d in ("d1", "d2"))]
            if row(s11, size)[col] != sg(mean(draws)):
                abort(f"section 11 {size} {t} is {row(s11, size)[col]}, not {sg(mean(draws))}")
        for size, g in zip(SIZES[-2:], gains[t][-2:], strict=True):
            line = f"Per-draw gains at {size}, {t}: {sg(g)} / "
            if s11.count(line) != 1:
                abort(f"section 11 does not hold {line!r}")
        stem = f"edubert_{t}_kt_{SHORT[t]}_"
        base = round_half_up(mean(cell(runs, "N3000P", stem + "scratch_n3000", SIX)))
        shown[t] = [round_half_up(mean(cell(runs, "S11", f"{stem}fromednet_n{n}_src_n3000", SIX)))
                    - base for n in ("1366", "15000")]
    out += [f"| {s} | {x} | {sg(a, 5)} | {sg(j, 5)} |"
            for s, x, a, j in zip(SIZES, loss, gains["assist2017"], gains["junyi"], strict=True)]
    out.append("")
    for t, g in gains.items():
        out.append(f"- {t}: Spearman of loss with gain {sg(spearman(loss, g))} on the six sizes, "
                   f"{sg(spearman(loss[1:], g[1:]))} without 1,366; gain at 15,000 minus gain at "
                   f"1,366 {sg(g[2] - g[0])}. As differences of means rounded to 4 dp, the gain "
                   f"is {shown[t][0]:+f} at 1,366 and {shown[t][1]:+f} at 15,000.")
    share = 100 * (loss[0] - loss[2]) / (loss[0] - loss[-1])
    out.append(f"- Loss: ({loss[0]} - {loss[2]}) / ({loss[0]} - {loss[-1]}) = "
               f"{round_half_up(share, 1)}%.")
    return out


def pooled(runs: dict, s21: str) -> list[str]:
    src = {"assist2017": ("assist2017", "ednet", "junyi"), "ednet": ("ednet", "junyi", "assist2017"),
           "junyi": ("junyi", "ednet", "assist2017")}
    probe, g3, g6 = [], [], []
    for t, sources in src.items():
        cells = row(s21, t)
        for s in sources:
            cond = "indomain" if s == t else f"from{SHORT[s]}"
            probe.append(probe_mean(runs, t, cond) - probe_mean(runs, t, "scratch"))
            g3.append(paired_gain(runs, t, ("W6", f"{cond}_n3000"), ("W6", "scratch_n3000"),
                                  SIX[:3]))
            g6.append(paired_gain(runs, t, ("N3000P", f"{cond}_n3000"),
                                  ("N3000P", "scratch_n3000"), SIX))
            col = 2 + ("indomain", "fromednet", "fromjunyi", "fromassist").index(cond)
            if f"({sg(g6[-1])} " not in cells[col]:
                abort(f"section 2.1 {t} {cond} does not hold {sg(g6[-1])}")
    p = [float(x) for x in probe]
    return ["", "## 4. Section 6, pooled r", "",
            "- Probe gain over scratch against KT gain at N=3000, 9 source-target pairs: Pearson "
            f"{sg(pearson(p, [float(x) for x in g3]))} on the 3-seed KT runs, "
            f"{sg(pearson(p, [float(x) for x in g6]))} on the 6-seed runs of section 2.1. With the "
            "3-seed KT gains first rounded to 3 dp: "
            f"{sg(pearson(p, [float(round_half_up(x, 3)) for x in g3]))}."]


def crosscheck(runs: dict, s1: str) -> list[str]:
    out = ["", "## 5. Section 1, the earlier cross-check", "",
           "| dataset | model | seeds | earlier mean | section 1 mean | absolute difference |",
           "|---|---|---|---|---|---|"]
    worst, same = Decimal(0), 0
    for d in NEW4:
        cells = row(s1, NAMES[d][1])
        for model, col in (("DKT", 1), ("AKT", 2), ("scratch", 4)):
            if model == "scratch":
                old = new = cell(runs, "W8", f"edubert_{d}_scratch_{d}", SIX)
            else:
                m = model.lower()
                old = cell(runs, "W8", f"{m}_{d}_base_{m}_{d}", SIX[:3])
                new = cell(runs, "BASE2", f"{m}_{d}_base2_{m}_{d}", SIX)
                same += sum(a == b for a, b in zip(old, new[:3], strict=True))
            if str(round_half_up(mean(new))) != cells[col]:
                abort(f"section 1 {d} {model} is {cells[col]}, not {round_half_up(mean(new))}")
            diff = abs(mean(old) - mean(new))
            worst = max(worst, diff)
            out.append(f"| {d} | {model} | {len(old)} | {round_half_up(mean(old))} | {cells[col]} "
                       f"| {round_half_up(diff, 5)} |")
    return [*out, "", f"- Largest absolute difference {round_half_up(worst, 5)}. The scratch rows "
            "are the runs of section 1 themselves. DKT and AKT: "
            f"{same} of 24 runs at seeds 42, 1 and 2 are equal in both campaigns at full "
            "precision."]


def dropout_cell(s82: str, s1522: str) -> list[str]:
    seeds = s1522[s1522.index("#### Per-seed test AUC"):]
    old = row(s82, "indomain", "10")[2:10]
    new = row(seeds, "ednet", "10", "indomain")[3:11]
    if any("*" in x for x in new):
        abort("a 15.22 value of this cell is a reused one")
    pairs = [(a, b) for a, b in zip(old, [*new[1:], new[0]], strict=True) if a != "died"]
    a, b = pairs[-1]
    return ["", "## 6. Section 8.2, EdNet in-domain K=10 seed 42", "",
            f"- 8.2 {a}; new run of 15.22 {b}; {'equal' if a == b else 'different'}. Of the "
            f"{len(pairs)} seeds that 8.2 records for this cell, {sum(x == y for x, y in pairs)} "
            "equal their new run."]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Post hoc: recompute the values that RESULTS.md 15.4, "
                                 "item PO-8, lists without a source. " + USAGE)
    ap.add_argument("--code-root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    root, out = Path(a.code_root), Path(a.out)
    if out.exists():
        abort(f"{out} already exists; use a new --out")
    for rel, want in PINS.items():
        if not (root / rel).is_file() or md5((root / rel).read_bytes()) != want:
            abort(f"{rel} is missing or not {want}")
    text = (root / "RESULTS.md").read_text(encoding="utf-8")
    s = {k: section(text, k) for k in SECTION_PINS}
    if bad := {k: md5(v.encode()) for k, v in s.items() if md5(v.encode()) != SECTION_PINS[k]}:
        abort(f"RESULTS.md sections changed: {bad}")
    raw, matched = (json.loads((root / p).read_text()) for p in list(PINS)[:2])
    runs = load_runs(root / "benchmark_final/executions.tsv")
    lines = ["# Sources for the values of RESULTS.md 15.4, item PO-8", "",
             "Evidence class: post hoc recomputation from recorded files and tables; no run and no "
             "change to a recorded value.", "",
             "Inputs (md5): " + ", ".join(f"{k} {v}" for k, v in PINS.items()) + "; sections of "
             "RESULTS.md: " + ", ".join(f"{k} {v}" for k, v in SECTION_PINS.items()) + ".", "",
             *geometry(raw, matched, s["0.1"], s["6"]), *scale_density(s["0.1"]),
             *ladder(runs, s["11"]), *pooled(runs, s["2.1"]), *crosscheck(runs, s["1"]),
             *dropout_cell(s["8.2"], s["15.22"])]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("md5", md5(out.read_bytes()), out)


if __name__ == "__main__":
    main()
