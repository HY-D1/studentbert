from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import itertools
import math
import sys
from fractions import Fraction
from pathlib import Path

from analysis import regret_compute as rc
from analysis import selective_trust as stl

DESIGN = ("docs/paperB_c2_racing_design.md", "77d97f3fd131f5fe672a4343d8f21731")
AMENDMENT = ("docs/paperB_c2_racing_amendment1.md", "d715fde81afef3e926a3c0bf735d05f1")
MODULES = {"analysis/regret_compute.py": "fd4288700ffd9af74fe92911371935ae",
           "analysis/selective_trust.py": "561f9d471f9df4686c35bf6f5c7129a0"}
PINNED = {"trajectories.tsv": "e93329cbc69ae8a3af843c544d43793b",
          "reversal_pairs.tsv": "8f57558d142869b3e34a35ad18d095f7",
          "tg1_task2_kt_algebra2005.jsonl": "268ff75c4c59a23b2fa4d9bcc85b60aa",
          "tg1_task2_kt_algebra2006.jsonl": "d0f758940ee42bfdd8275e00ff12fe49",
          "tg1_task2_kt_assist2009.jsonl": "5823dd2999f96921409b9cce5272d924",
          "tg1_task2_kt_assist2017.jsonl": "f8a29e8c85e022e3306350ee159e31ff",
          "tg1_task2_kt_bridge2006.jsonl": "38235d16b5d18d72d97bb9d8b9a9a0e0",
          "tg1_task2_kt_ednet.jsonl": "59096f8a8941896c18ca60515ffdd9f2",
          "tg1_task2_kt_junyi.jsonl": "bc1af53d5d042f25d57057952795dad0",
          "nlp_head_pairs.tsv": "d023dd9346eb1020afa11d1dacbaf579",
          "p2_head_pairs.tsv": "9123ad27c17496af7f5f51cdb1987bc1",
          "p3_head_pairs.tsv": "9bad0afce43c426c8105473a6b8f918c",
          "task4_scores.jsonl": "9dfe5d930681ec04d79cb52c149bbc4e",
          "task4_scores_fresh.jsonl": "20c403eb43ade91bac987af41538299e",
          "task4_scores_p3.jsonl": "34ef47d06f1e7d155c585547a51f9220",
          "regret_compute.tsv": "d77242c6243450571be358a5661c5ca6"}
ETA = 3
HB_R = {"studentbert": (3, 5, 10, 20), "nlp": (3,)}
RULE_K = 3
DP = {"studentbert": 4, "nlp": 2}
UNIT = {"studentbert": "test AUC", "nlp": "points"}
REPRO_1230 = {("studentbert", "successive halving", "start 1"): "-0.0006 [-0.0011, -0.0001]"}
RACING = ("early leader", "successive halving", "Hyperband")
HALVING = ("successive halving", "Hyperband")


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def check_pins(files: list[Path], no_pin: bool) -> list[str]:
    for path, want in [DESIGN, AMENDMENT, *MODULES.items()]:
        if md5(Path(path)) != want:
            sys.exit(f"ABORT: {path} md5 {md5(Path(path))}, expected {want}")
    out = []
    for p in files:
        h = md5(p)
        if not no_pin and PINNED.get(p.name) != h:
            sys.exit(f"ABORT: {p} md5 {h}, expected {PINNED.get(p.name)}")
        out.append(f"{p.name} {h}")
    return out


def brackets(R: int, K: int) -> list[tuple[int, list[tuple[int, int]]]]:
    s_max = 0
    while ETA ** (s_max + 1) <= R:
        s_max += 1
    out = []
    for s in range(s_max, -1, -1):
        n = min(K, -(-(s_max + 1) * ETA ** s // (s + 1)))
        rungs: list[tuple[int, int]] = []
        for i in range(s + 1):
            e = max(1, math.floor(Fraction(R * ETA ** i, ETA ** s) + Fraction(1, 2)))
            keep = max(1, n // ETA ** (i + 1))
            if rungs and rungs[-1][0] == e:
                rungs[-1] = (e, keep)
            else:
                rungs.append((e, keep))
        out.append((n, rungs))
    return out


def run_bracket(d: rc.Decision, subset: tuple[str, ...],
                rungs: list[tuple[int, int]]) -> tuple[str, float]:
    alive = [c for c in d.order if c in subset]
    trained = {c: 0 for c in alive}
    for e, keep in rungs:
        e = min(e, d.epochs)
        for c in alive:
            trained[c] = max(trained[c], e)
        alive = sorted(alive, key=lambda c: (-d.val(c, e), d.order.index(c)))[:keep]
    return alive[0], d.ft_cost(trained)


def hyperband(d: rc.Decision, R: int) -> tuple[dict[str, Fraction], Fraction]:
    top = min(R, d.epochs)
    dists, cost = [], Fraction(0)
    for n, rungs in brackets(R, len(d.cands)):
        wins: collections.Counter = collections.Counter()
        subsets = list(itertools.combinations(d.cands, n))
        for sub in subsets:
            w, c = run_bracket(d, sub, rungs)
            wins[w] += 1
            cost += Fraction(c) / len(subsets)
        dists.append({w: Fraction(k, len(subsets)) for w, k in wins.items()})
    choice: dict[str, Fraction] = collections.defaultdict(Fraction)
    for combo in itertools.product(*[list(x.items()) for x in dists]):
        p = math.prod((q for _, q in combo), start=Fraction(1))
        ws = [w for w, _ in combo]
        best = max(d.val(w, top) for w in ws)
        choice[next(c for c in d.order if c in ws and d.val(c, top) == best)] += p
    return dict(choice), cost


def methods(bench: str) -> list[tuple[str, str, object]]:
    out = [("static H-score", "", rc.static)]
    for k in rc.BUDGETS[bench]:
        out += [("early leader", f"epoch {k}", lambda d, k=k: rc.early(d, k)),
                ("override rule", f"epoch {k}", lambda d, k=k: rc.override(d, k)),
                ("warning, abstain", f"epoch {k}", lambda d, k=k: rc.abstain(d, k))]
    for eta in (2, 3):
        name = "successive halving" + ("" if eta == 2 else " (factor 3)")
        if bench == "nlp":
            out.append((name, "rungs 1,2,3", lambda d, eta=eta: rc.halving(d, [1, 2, 3], eta)))
            continue
        for r in rc.SH_START[bench]:
            out.append((name, f"start {r}", lambda d, r=r, eta=eta:
                        rc.halving(d, rc.geometric(r, eta, len(d.cands), d.epochs), eta)))
    if bench == "studentbert":
        out.append(("full fine-tuning", "best validation", rc.full_best_val))
    for R in HB_R[bench]:
        out.append(("Hyperband (factor 3)", f"R {R}", lambda d, R=R: hyperband(d, R)))
    return out


def outcome(d: rc.Decision, res) -> dict:
    choice, cost = res
    if isinstance(choice, dict):
        reg = sum((p * stl.regret(d, c) for c, p in choice.items()), Fraction(0))
        zero = sum((p for c, p in choice.items() if stl.regret(d, c) == 0), Fraction(0))
        return {"chosen": True, "regret": reg, "zero": zero, "cost": Fraction(cost)}
    if choice is None:
        return {"chosen": False, "regret": None, "zero": Fraction(0), "cost": Fraction(cost)}
    reg = stl.regret(d, choice)
    return {"chosen": True, "regret": reg, "zero": Fraction(int(reg == 0)), "cost": Fraction(cost)}


def mean(xs: list[Fraction]) -> Fraction:
    return sum(xs, Fraction(0)) / len(xs)


def ci(ds: list[rc.Decision], vals: list[Fraction]) -> tuple[Fraction, Fraction]:
    lo, hi = rc.boot_ci(ds, [float(v) for v in vals])
    return Fraction(lo), Fraction(hi)


def cell(x: Fraction, c: tuple[Fraction, Fraction], dp: int, sign: bool = False) -> str:
    f = (lambda v: ("+" if v >= 0 else "") + stl.dec(v, dp)) if sign else (lambda v: stl.dec(v, dp))
    return f"{f(x)} [{f(c[0])}, {f(c[1])}]"


def evaluate(bench: str, ds: list[rc.Decision]) -> list[dict]:
    rows = []
    for name, param, fn in methods(bench):
        outs = [outcome(d, fn(d)) for d in ds]
        fol = [(d, o) for d, o in zip(ds, outs, strict=True) if o["chosen"]]
        regs = [o["regret"] for _, o in fol]
        rows.append({"benchmark": bench, "method": name, "param": param, "decisions": len(ds),
                     "chosen": len(fol), "outs": outs,
                     "compute_min": mean([o["cost"] for o in outs]) / 60,
                     "regret": mean(regs) if regs else None,
                     "ci": ci([d for d, _ in fol], regs) if regs else None,
                     "zero": sum((o["zero"] for o in outs), Fraction(0))})
    front = rc.frontier([{"chosen": r["chosen"], "decisions": r["decisions"],
                          "compute_gpu_h": r["compute_min"], "regret": r["regret"]}
                         for r in rows], False)
    for i, r in enumerate(rows):
        r["frontier"] = i in front
    return rows


def check_1227(bench: str, ds: list[rc.Decision], tsv: Path) -> None:
    rows = rc.evaluate(bench, ds)
    front = rc.frontier(rows, False)
    got = [{k: (repr(v) if isinstance(v, float) else str(v)) for k, v in
            {**r, "frontier": i in front}.items()} for i, r in enumerate(rows)]
    want = [r for r in csv.DictReader(tsv.read_text().splitlines(), delimiter="\t")
            if r["benchmark"] == bench]
    if got != want:
        sys.exit(f"ABORT: {bench} does not reproduce regret_compute.tsv (12.27)")


def check_1230(bench: str, ds: list[rc.Decision], rows: list[dict]) -> list[str]:
    static = next(r for r in rows if r["method"] == "static H-score")["outs"]
    done = []
    for (b, m, p), want in REPRO_1230.items():
        if b != bench:
            continue
        r = next(r for r in rows if (r["method"], r["param"]) == (m, p))
        diff = [o["regret"] - s["regret"] for o, s in zip(r["outs"], static, strict=True)]
        got = cell(mean(diff), ci(ds, diff), DP[bench])
        if got != want:
            sys.exit(f"ABORT: {bench} {m} {p} minus static is {got}, 12.30 prints {want}")
        done.append(f"{bench} {m} {p} minus static {got}")
    return done


def paired(ds: list[rc.Decision], a: dict, b: dict) -> tuple[Fraction, tuple]:
    diff = [x["regret"] - y["regret"] for x, y in zip(a["outs"], b["outs"], strict=True)]
    return mean(diff), ci(ds, diff)


def matched(ds: list[rc.Decision], rows: list[dict], k: int) -> tuple[dict, list[dict]]:
    rule = next(r for r in rows if (r["method"], r["param"]) == ("override rule", f"epoch {k}"))
    out = []
    for r in rows:
        if r["method"].startswith(RACING) and r["compute_min"] <= rule["compute_min"]:
            m, c = paired(ds, rule, r)
            out.append({"row": r, "diff": m, "ci": c})
    return rule, out


def verdict(comps: list[dict], family: tuple[str, ...]) -> str:
    beat = [x for x in comps if x["row"]["method"].startswith(family) and x["diff"] > 0]
    if not beat:
        return "the rule matches or beats racing (no comparator has lower mean regret)"
    names = "; ".join(f"{x['row']['method']} {x['row']['param']}"
                      + (" (inconclusive, interval spans zero)" if x["ci"][0] <= 0 else
                         " (interval above zero)") for x in beat)
    return f"racing dominates: lower mean regret than the rule for {names}"


def agreement(bench: str, ds: list[rc.Decision], k: int) -> list[str]:
    dp = DP[bench]
    agree = [d for d in ds if rc.abstain(d, k)[0] is not None]
    dis = [d for d in ds if rc.abstain(d, k)[0] is None]
    a = [stl.regret(d, d.pick) for d in agree]
    cells = [f"{len(agree)}/{len(ds)}", cell(mean(a), ci(agree, a), dp) if a else "n/a"]
    if dis:
        h = [stl.regret(d, d.pick) for d in dis]
        e = [stl.regret(d, rc.early(d, k)[0]) for d in dis]
        diff = [x - y for x, y in zip(h, e, strict=True)]
        cells += [cell(mean(h), ci(dis, h), dp), cell(mean(e), ci(dis, e), dp),
                  cell(mean(diff), ci(dis, diff), dp, sign=True)]
    else:
        cells += ["n/a", "n/a", "n/a"]
    return cells


def figure(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, bench in zip(axes, ("studentbert", "nlp"), strict=True):
        rs = [r for r in rows if r["benchmark"] == bench and r["chosen"] == r["decisions"]]
        for fam in ("static H-score", "early leader", "override rule", "successive halving",
                    "Hyperband", "full fine-tuning"):
            pts = [r for r in rs if r["method"].startswith(fam)]
            if pts:
                ax.scatter([float(r["compute_min"]) for r in pts],
                           [float(r["regret"]) for r in pts], label=fam, s=18)
        fr = sorted((r for r in rs if r["frontier"]), key=lambda r: r["compute_min"])
        ax.plot([float(r["compute_min"]) for r in fr], [float(r["regret"]) for r in fr],
                color="black", linewidth=0.8)
        rule = next(r for r in rs if (r["method"], r["param"]) == ("override rule",
                                                                    f"epoch {RULE_K}"))
        ax.scatter([float(rule["compute_min"])], [float(rule["regret"])], marker="x", s=70,
                   color="red", label=f"override rule, epoch {RULE_K}")
        ax.set_xscale("log")
        ax.set_xlabel("GPU-minutes per decision")
        ax.set_ylabel(f"mean regret ({UNIT[bench]})")
        ax.set_title({"studentbert": "StudentBERT (21 decisions)",
                      "nlp": "NLP (90 decisions)"}[bench])
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})


def write_tsv(path: Path, rows: list[dict]) -> None:
    cols = ["benchmark", "method", "param", "decisions", "chosen", "compute_min", "regret",
            "ci_low", "ci_high", "zero_regret", "frontier"]
    with path.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            c = r["ci"] or (None, None)
            w.writerow([r["benchmark"], r["method"], r["param"], r["decisions"], r["chosen"],
                        str(r["compute_min"]), str(r["regret"]), str(c[0]), str(c[1]),
                        str(r["zero"]), r["frontier"]])


def report(bench: str, ds: list[rc.Decision], rows: list[dict]) -> list[str]:
    dp = DP[bench]
    L = [f"## {bench} ({UNIT[bench]})", "",
         {"studentbert": "21 decisions, 8 candidates (7 encoders and scratch), epochs 1 to 20.",
          "nlp": "90 decisions, 7 encoders; the 12.27 curves stop at epoch 3 (the 10-epoch "
                 "extension of 12.28 is not an input of this design), so every method stops "
                 "there."}[bench], "",
         "| method | setting | GPU-minutes per decision | chosen | mean regret [95% cluster CI] "
         "| zero regret | on the frontier |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        reg = cell(r["regret"], r["ci"], dp) if r["regret"] is not None else "n/a"
        zero = stl.dec(r["zero"], 1) if r["method"].startswith("Hyperband") else str(r["zero"])
        L.append(f"| {r['method']} | {r['param']} | {stl.dec(r['compute_min'], 2)} | "
                 f"{r['chosen']}/{r['decisions']} | {reg} | {zero} | "
                 f"{'yes' if r['frontier'] else ''} |")
    rule, comps = matched(ds, rows, RULE_K)
    L += ["", f"### Matched compute: override rule at epoch {RULE_K} against racing", "",
          f"Rule: {stl.dec(rule['compute_min'], 2)} GPU-minutes, mean regret "
          f"{cell(rule['regret'], rule['ci'], dp)}. Comparators: every racing configuration at "
          "no more compute. Difference: rule minus comparator (positive: the comparator has "
          "lower regret).", "",
          "| comparator | setting | GPU-minutes | comparator regret | rule minus comparator "
          "[95% CI] |", "|---|---|---|---|---|"]
    for x in comps:
        r = x["row"]
        L.append(f"| {r['method']} | {r['param']} | {stl.dec(r['compute_min'], 2)} | "
                 f"{stl.dec(r['regret'], dp)} | {cell(x['diff'], x['ci'], dp, sign=True)} |")
    L += ["", f"- Verdict, all racing: {verdict(comps, RACING)}.",
          f"- Verdict, successive halving and Hyperband (A4 iii): {verdict(comps, HALVING)}.", "",
          "### The rule at its other budgets (secondary)", "",
          "| rule budget | rule regret | comparators at no more compute | with lower mean regret "
          "| largest difference [95% CI] |", "|---|---|---|---|---|"]
    for k in rc.BUDGETS[bench]:
        rule_k, cs = matched(ds, rows, k)
        lower = [x for x in cs if x["diff"] > 0]
        big = max(cs, key=lambda x: x["diff"]) if cs else None
        L.append(f"| epoch {k} | {stl.dec(rule_k['regret'], dp)} | {len(cs)} | {len(lower)} | "
                 + (f"{big['row']['method']} {big['row']['param']}: "
                    f"{cell(big['diff'], big['ci'], dp, sign=True)}" if big else "n/a") + " |")
    L += ["", "### Agreement diagnostic", "",
          "Agree: no other candidate's validation score after k epochs is above H-score's "
          "choice (the rule raises no warning). On agreeing decisions the early leader is "
          "H-score's choice.", "",
          "| epoch | agree | H-score regret, agree | H-score regret, disagree | early leader "
          "regret, disagree | H-score minus early leader, disagree |", "|---|---|---|---|---|---|"]
    for k in rc.BUDGETS[bench]:
        L.append(f"| {k} | " + " | ".join(agreement(bench, ds, k)) + " |")
    return L + [""]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--task2", nargs=7, required=True)
    ap.add_argument("--nlp-heads", nargs=3, required=True)
    ap.add_argument("--nlp-early", nargs=3, required=True)
    ap.add_argument("--nlp-scores", nargs=3, required=True)
    ap.add_argument("--regret-tsv", required=True)
    ap.add_argument("--no-pin", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    paths = {s: out.with_name(out.name + s) for s in ("_report.md", ".tsv", "_figure.pdf")}
    if any(p.exists() for p in paths.values()):
        sys.exit("ABORT: an output already exists; use a new --out")
    files = [Path(a.trajectories), Path(a.pairs), *map(Path, a.task2), *map(Path, a.nlp_heads),
             *map(Path, a.nlp_scores), Path(a.regret_tsv)]
    inputs = check_pins(files, a.no_pin)
    sb = rc.studentbert(Path(a.trajectories), Path(a.pairs), [Path(p) for p in a.task2])
    nl = rc.nlp([Path(p) for p in a.nlp_heads], [Path(p) for p in a.nlp_early],
                [Path(p) for p in a.nlp_scores])
    L = ["# C2: the warning rule against racing at matched compute", "",
         f"Design {DESIGN[0]} ({DESIGN[1]}) and {AMENDMENT[0]} ({AMENDMENT[1]}, which drops "
         "the NLP reproduction from 12.30, built on the 10-epoch reruns of 12.28), both committed "
         "before this script was run on real data. Descriptive and "
         "retrospective (no new runs), with the verdict rule fixed in the design before the "
         "Hyperband and paired-difference numbers existed; the static, early-leader, override, "
         "abstention and successive-halving rows were known from 12.27. Hyperband: factor 3, "
         "uniform draws from the candidate pool, exact expectation over every draw (regret, "
         "compute and zero-regret count are expectations). Regret at full precision, rounded "
         "once (ties half away from zero). Intervals: cluster bootstrap over targets "
         "(StudentBERT) or tasks (NLP), 10,000 resamples, random.Random(0), percentile 95%.", "",
         "Inputs: " + ", ".join(inputs) + ". Code: " + ", ".join(
             f"{Path(p).name} {m}" for p, m in MODULES.items()) + ".", ""]
    rows, repro = [], []
    for bench, ds in (("studentbert", sb), ("nlp", nl)):
        check_1227(bench, ds, Path(a.regret_tsv))
        rs = evaluate(bench, ds)
        repro += check_1230(bench, ds, rs)
        L += report(bench, ds, rs)
        rows += rs
    write_tsv(paths[".tsv"], rows)
    figure(rows, paths["_figure.pdf"])
    if a.no_pin:
        L.insert(2, "UNPINNED TEST RUN: input md5s were not checked.")
        L.insert(3, "")
    L += ["Reproduction checks passed: every StudentBERT and NLP row of regret_compute.tsv "
          "(12.27) at full precision; " + "; ".join(repro) + " (12.30, StudentBERT)."]
    paths["_report.md"].write_text("\n".join(L) + "\n")
    for p in paths.values():
        print(p.name, md5(p))
    print("done: " + ("unpinned test run" if a.no_pin else "pinned run"))


if __name__ == "__main__":
    main()
