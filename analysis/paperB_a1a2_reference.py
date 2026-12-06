from __future__ import annotations

import argparse
import csv
import statistics as st
import sys
from pathlib import Path

try:
    from analysis import evaluate_estimators as ee
    from analysis import frozen_gold_report as fg
    from analysis import paperB_stats as pb
    from analysis import task4_evaluate as t4
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from analysis import evaluate_estimators as ee
    from analysis import frozen_gold_report as fg
    from analysis import paperB_stats as pb
    from analysis import task4_evaluate as t4

DESIGN = ("docs/paperB_a1a2_reference_design.md", "ed0c8d3f34ae06f2c55262bf9a0ff367")
MODULES = {"analysis/paperB_stats.py": "ac3eefdebfc1b37130fc8a3374f6fe49",
           "analysis/evaluate_estimators.py": "932d47edb25ee618c9af0b241e77eb22",
           "analysis/warning_metrics.py": "fb52474862374e4eadc13f2890ac21cb",
           "analysis/frozen_gold_report.py": "4c699da2ebdd7d315c0c0f6e23b31016",
           "analysis/task4_ceiling.py": "b6c823404ae81070a38f398e326753ca",
           "analysis/task4_evaluate.py": "bcb74e0ded1b80212dba8e2a3b9d71b5"}
PINNED = {k: pb.PINNED[k] for k in ("executions", "estimators_cells", "frozen_cells", "scores",
                                    "gold")}
EST = tuple(pb.KT_EST)
SEEDS = fg.SEEDS
BOOTS = 20000
METRICS = (("rho", 1), ("top1", 1), ("tied", 1), ("regret", -1))
F1_REPRO = {("KT seed mean", "hscore", "regret", "total"): "0.0012",
            ("KT seed mean", "hscore", "regret", "shift"): "0.0007",
            ("KT seed mean", "hscore", "regret", "est"): "+0.0006",
            ("KT seed mean", "logme", "regret", "total"): "0.0017",
            ("KT seed mean", "logme", "regret", "shift"): "0.0007",
            ("KT seed mean", "logme", "regret", "est"): "+0.0010",
            ("NLP", "hscore", "regret", "total"): "2.70",
            ("NLP", "hscore", "regret", "shift"): "1.85",
            ("NLP", "hscore", "regret", "est"): "+0.85",
            ("NLP", "logme", "regret", "total"): "2.46",
            ("NLP", "logme", "regret", "shift"): "1.85",
            ("NLP", "logme", "regret", "est"): "+0.61",
            ("NLP", "hscore", "regret_tie0", "shift"): "1.63",
            ("NLP", "hscore", "regret_tie0", "est"): "+1.07",
            ("NLP", "logme", "regret_tie0", "total"): "2.06",
            ("NLP", "logme", "regret_tie0", "est"): "+0.43"}
KT_RAND = "0.0067"


def load_reference(paths: list[str], cells: dict, targets: list[str]) -> dict:
    frozen, _ = fg.load_frozen(paths)
    if sorted(frozen) != targets:
        sys.exit(f"ABORT: frozen records cover {sorted(frozen)}, expected the 7 targets")
    ref = {}
    for t in targets:
        cell = cells[("B", t, "n3000")]
        srcs = sorted(c for c in cell if c.startswith("src:"))
        fz = frozen[t].get(fg.PRIMARY, {})
        missing = [c for c in srcs if set(fz.get(c, {})) != set(SEEDS)]
        if len(srcs) != 7 or missing:
            sys.exit(f"ABORT: {t} lacks the primary readout on seeds {SEEDS} for {missing}")
        full = ee.annotate(cell, pb.KT_MARGIN, BOOTS)
        view = ee.annotate({c: cell[c] for c in srcs}, pb.KT_MARGIN, BOOTS)

        def rec(scores: dict, seed: int | None, t: str = t, view: dict = view,
                full: dict = full) -> dict:
            j = ee.judge(scores, view, full, pb.KT_MARGIN)
            tied = int(j["equivalent"])
            return {"group": t, "seed": seed, "pick": j["choice"], "rho": j["rho"],
                    "top1": int(j["top1"]), "tied": tied, "regret": j["regret"],
                    "regret_tie0": 0.0 if tied else j["regret"]}

        ref[t] = {"seeds": {s: rec({c: fz[c][s] for c in srcs}, s) for s in SEEDS},
                  "mean": rec({c: st.mean(fz[c][s] for s in SEEDS) for c in srcs}, None)}
    return ref


def check_mean(ref: dict, oracle: dict) -> None:
    for t, r in ref.items():
        o, m = oracle[t], r["mean"]
        same = (m["pick"] == o["pick"] and m["top1"] == o["top1"] and m["tied"] == o["tied"]
                and abs(m["rho"] - o["rho"]) <= 1e-12 and abs(m["regret"] - o["regret"]) <= 1e-12)
        if not same:
            sys.exit(f"ABORT: the seed-mean reference on {t} does not reproduce 12.10 "
                     f"(pick {m['pick']} vs {o['pick']}, rho {m['rho']} vs {o['rho']})")


def paired(est: list[dict], ref: list[dict], unit: str) -> list[dict]:
    by = {r[unit]: r for r in ref}
    if sorted(by) != sorted(r[unit] for r in est):
        sys.exit("ABORT: estimator and reference rankings do not pair one to one")
    return [{"group": r["group"], **{f"d_{m}": r[m] - by[r[unit]][m] for m, _ in METRICS}}
            for r in est]


def nlp_settings(recs: list[dict]) -> list[dict]:
    out = []
    for s in sorted({r["setting"] for r in recs}):
        rs = [r for r in recs if r["setting"] == s]
        if len(rs) != 3:
            sys.exit(f"ABORT: NLP setting {s} has {len(rs)} rankings, expected 3")
        out.append({"group": s[0], "setting": s,
                    **{m: st.mean(r[m] for r in rs) for m in ("rho", "top1", "tied", "regret",
                                                               "regret_tie0")}})
    return out


def favors(diff: float, sign: int) -> str:
    v = sign * diff
    return "estimator" if v > 0 else "reference" if v < 0 else "neither"


def fmt(m: str, dom: str, x: float, n: int, sign: bool = False) -> str:
    if m in ("top1", "tied"):
        return pb.q(x * n, "0.01" if dom == "NLP" else "1", sign)
    if m == "regret" and dom == "NLP":
        return pb.q(x, "0.01", sign)
    return pb.q(x, "0.0001", sign or m == "rho")


def count(recs: list[dict], m: str, dom: str) -> str:
    return f"{pb.q(sum(r[m] for r in recs), '0.01' if dom == 'NLP' else '1')}/{len(recs)}"


def f1(tot: dict, shift: dict, rand: dict, groups: dict) -> dict:
    recs = pb.f1_records(tot, shift, rand, groups)
    return {part: (pb.summarize(recs, part), pb.summarize(recs, part, pb.m_ratio(part, "rand")))
            for part in ("total", "shift", "est")}


def write_tsv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows({k: repr(v) if isinstance(v, float) else v for k, v in r.items()}
                    for r in rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    for name in ("executions", "estimators-cells", "frozen-cells", "scores", "out"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--frozen", nargs="+", required=True)
    ap.add_argument("--gold", default=str(t4.GOLD))
    ap.add_argument("--no-pin", action="store_true")
    a = ap.parse_args(argv)
    pin = not a.no_pin

    root = Path(__file__).resolve().parents[1]
    for rel, want in [DESIGN, *MODULES.items()]:
        if pb.md5(root / rel) != want:
            sys.exit(f"ABORT: {rel} md5 differs from the committed {want}")
    paths = {k: getattr(a, k) for k in PINNED}
    seen = {k: pb.md5(p) for k, p in paths.items()}
    bad = [k for k in PINNED if seen[k] != PINNED[k]]
    if pin and bad:
        sys.exit(f"ABORT: inputs differ from the pinned md5s: {bad}")
    out = Path(a.out)
    files = {k: out.with_name(f"{out.name}_{k}") for k in ("report.md", "rankings.tsv",
                                                            "summary.tsv")}
    if any(p.exists() for p in files.values()):
        sys.exit(f"ABORT: {out.name}_* exists; use a new --out")

    kt = pb.load_kt(a, pin)
    nlp = pb.load_nlp(a, pin)
    cells, _ = ee.load_gold(a.executions)
    targets = kt["targets"]
    ref = load_reference(a.frozen, cells, targets)
    check_mean(ref, kt["oracle"])
    ref21 = [ref[t]["seeds"][s] for t in targets for s in SEEDS]
    mean7 = [ref[t]["mean"] for t in targets]
    for r in ref21:
        r["unit"] = (r["group"], r["seed"])
    est = {e: [{**r, "unit": (r["group"], r["seed"])} for r in kt["est"][e]] for e in EST}
    nlp_ref = [{**nlp["oracle"][s], "setting": s} for s in nlp["settings"]]
    nlp_est = {e: nlp_settings(nlp["est"][e]) for e in EST}
    checks: list[str] = []

    def expect(key: tuple, got: str, table: dict = pb.REPRO) -> None:
        if not pin:
            return
        if table[key] != got:
            sys.exit(f"ABORT: {key} gives {got}, RESULTS.md has {table[key]}")
        checks.append(f"{' '.join(key)} {got}")

    for e in EST:
        rs = kt["est"][e]
        expect(("KT", e, "rho_tuned"), pb.q(st.mean(r["rho"] for r in rs), sign=True))
        expect(("KT", e, "top1"), pb.frac(rs, "top1"))
        expect(("KT", e, "tied"), pb.frac(rs, "tied"))
        expect(("KT", e, "regret"), pb.q(st.mean(r["regret"] for r in rs)))
        rs = nlp["est"][e]
        expect(("NLP", e, "rho_tuned"), pb.q(st.mean(r["rho"] for r in rs), sign=True))
        expect(("NLP", e, "top1"), pb.frac(rs, "top1"))
        expect(("NLP", e, "regret"), pb.q(st.mean(r["regret"] for r in rs), "0.01"))
    expect(("KT", "oracle", "rho_tuned"), pb.q(st.mean(r["rho"] for r in mean7), sign=True))
    expect(("KT", "oracle", "top1"), pb.frac(mean7, "top1"))
    expect(("KT", "oracle", "regret"), pb.q(st.mean(r["regret"] for r in mean7)))
    expect(("NLP", "oracle", "rho_tuned"), pb.q(st.mean(r["rho"] for r in nlp_ref), sign=True))
    expect(("NLP", "oracle", "top1"), pb.frac(nlp_ref, "top1"))
    expect(("NLP", "oracle", "regret"), pb.q(st.mean(r["regret"] for r in nlp_ref), "0.01"))

    summary: list[dict] = []

    def put(section: str, dom: str, sel: str, quantity: str, s: dict) -> None:
        summary.append({"section": section, "domain": dom, "selector": sel,
                        "quantity": quantity, **s})

    L = ["# A1/A2: the frozen reference selector on the estimators' rankings, with F1", "",
         f"Design {DESIGN[0]} ({DESIGN[1]}, committed before this script). Descriptive, with the "
         "comparison rule fixed in the design before any per-seed reference number existed. "
         "The frozen reference selector ranks candidates by frozen readout performance on "
         "held-out test labels, so it is not a usable method. KT reference: logistic readout "
         "frozen_linear, L2 penalty 1e-4 (12.10), one ranking per target and estimator seed; NLP "
         "reference: the published frozen result, one ranking per setting. Intervals: cluster "
         "bootstrap over targets (KT) or tasks (NLP), 20,000 resamples, random.Random(0), "
         "percentile 95%, then the leave-one-cluster-out range; cells read value [interval]; "
         "range.", ""]
    if not pin:
        L += ["UNPINNED TEST RUN: input md5s and reproductions not checked.", ""]
    L += ["Inputs: " + ", ".join(f"{Path(paths[k]).name} {seen[k]}" for k in PINNED) + "; "
          + ", ".join(f"{Path(p).name} {pb.md5(p)}" for p in sorted(a.frozen)) + ". Code: "
          + ", ".join(f"{Path(k).name} {v}" for k, v in MODULES.items()) + ".", ""]

    L += ["## Outcome 1: KT, the reference on the same 21 rankings", "",
          "| selector | rankings | rho | top-1 | tied | regret |", "|---|---|---|---|---|---|"]
    rows_kt = [("frozen reference, per seed", ref21), *((e, kt["est"][e]) for e in EST),
               ("frozen reference, seed mean (12.10)", mean7)]
    for sel, rs in rows_kt:
        cs = {}
        for m, _ in METRICS:
            s = pb.summarize(rs, m)
            put("A1", "KT", sel, m, s)
            cs[m] = pb.cell(s, "0.0001", m == "rho")
        L.append(f"| {sel} | {len(rs)} | {cs['rho']} | {pb.frac(rs, 'top1')} | "
                 f"{pb.frac(rs, 'tied')} | {cs['regret']} |")
    L += ["", "| target | reference picks (seeds 42 1 2) | regret per seed | mean regret | "
          "seed-mean pick (12.10) |", "|---|---|---|---|---|"]
    for t in targets:
        rs = [ref[t]["seeds"][s] for s in SEEDS]
        L.append(f"| {t} | {', '.join(r['pick'].removeprefix('src:') for r in rs)} | "
                 f"{' '.join(pb.q(r['regret']) for r in rs)} | "
                 f"{pb.q(st.mean(r['regret'] for r in rs))} | "
                 f"{ref[t]['mean']['pick'].removeprefix('src:')} |")

    verdict: dict = {}

    def compare(dom: str, e: str, est_rs: list[dict], ref_rs: list[dict], unit: str) -> None:
        n = len(est_rs)
        prs = paired(est_rs, ref_rs, unit)
        for m, sign in METRICS:
            s = pb.summarize(prs, f"d_{m}")
            put("A1 paired", dom, e, m, s)
            ev, rv = st.mean(r[m] for r in est_rs), st.mean(r[m] for r in ref_rs)
            who = favors(s["value"], sign)
            verdict.setdefault((dom, e), []).append((m, who, s))
            if m in ("top1", "tied"):
                shown = (count(est_rs, m, dom), count(ref_rs, m, dom))
            else:
                shown = (fmt(m, dom, ev, n), fmt(m, dom, rv, n))
            diff = (f"{fmt(m, dom, s['value'], n, True)} [{fmt(m, dom, s['lo'], n, True)}, "
                    f"{fmt(m, dom, s['hi'], n, True)}]; {fmt(m, dom, s['loo_lo'], n, True)} to "
                    f"{fmt(m, dom, s['loo_hi'], n, True)}")
            L.append(f"| {dom} | {e} | {m} | {shown[0]} | {shown[1]} | {diff} | {who} |")

    L += ["", "## Outcome 2 and 3: estimator minus reference on the same rankings", "",
          "KT: 21 rankings (target by estimator seed), paired by seed. NLP: 10 settings, the "
          "estimator's value is the mean over its 3 seeds (top-1 and tied as settings out of 10), "
          "the reference's is its one ranking. Differences in top-1 and tied are in rankings (KT) "
          "or settings (NLP). Favors: the side with the better value at full precision (rho, "
          "top-1, tied higher; regret lower).", "",
          "| domain | estimator | metric | estimator | reference | estimator minus reference "
          "[95% CI]; range | favors |", "|---|---|---|---|---|---|---|"]
    for e in EST:
        compare("KT", e, est[e], ref21, "unit")
    for e in EST:
        compare("NLP", e, nlp_est[e], nlp_ref, "setting")

    L += ["", "## Comparison rule (design)", ""]
    for (dom, e), vs in verdict.items():
        fav = [(m, s) for m, who, s in vs if who == "estimator"]
        if fav:
            word = {True: "interval excludes zero", False: "inconclusive, interval spans zero"}
            parts = [f"{m} ({word[s['lo'] > 0 or s['hi'] < 0]})" for m, s in fav]
            L.append(f"- {dom}, {e}: favors the estimator on {', '.join(parts)}; the bound claim "
                     "is contradicted by our data.")
        else:
            L.append(f"- {dom}, {e}: no metric favors the estimator; the bound claim is not "
                     "contradicted on these four metrics.")

    L += ["", "## Outcome 4: F1 on the same rankings", "",
          "Shift: the reference's regret on the same ranking. Estimation: total minus shift. "
          "Normalized: divided by the regret of a random pick over the same candidates (gold "
          "best minus gold mean). Parts rounded separately need not add to the rounded total. "
          "KT seed mean and NLP repeat 14.7 as checks.", "",
          "| domain | estimator | variant | part | raw [95% CI]; range | normalized [95% CI]; "
          "range |", "|---|---|---|---|---|---|"]
    gold, best = kt["gold"], kt["best"]
    kt_rand = {t: gold[t][best[t]] - st.mean(gold[t].values()) for t in targets}
    expect(("KT", "random"), pb.q(st.mean(kt_rand.values())), {("KT", "random"): KT_RAND})
    per_rank = []
    byu = {r["unit"]: r for r in ref21}
    for key in ("regret", "regret_tie0"):
        tag = "regret" if key == "regret" else "ties as zero"
        for e in EST:
            parts = {
                "KT per ranking": f1({r["unit"]: r[key] for r in est[e]},
                                     {u: byu[u][key] for u in byu},
                                     {u: kt_rand[u[0]] for u in byu}, {u: u[0] for u in byu}),
                "KT seed mean": f1({t: st.mean(r[key] for r in est[e] if r["group"] == t)
                                    for t in targets},
                                   {t: ref[t]["mean"][key] for t in targets}, kt_rand,
                                   {t: t for t in targets}),
                "NLP": f1({s: st.mean(r[key] for r in nlp["est"][e] if r["setting"] == s)
                           for s in nlp["settings"]},
                          {s: nlp["oracle"][s][key] for s in nlp["settings"]}, nlp["rand"],
                          {s: s[0] for s in nlp["settings"]})}
            for dom, res in parts.items():
                p = "0.01" if dom == "NLP" else "0.0001"
                for part, (sr, sn) in res.items():
                    put("F1", dom, e, f"{key} {part}", sr)
                    put("F1", dom, e, f"{key} {part} normalized", sn)
                    k = (dom, e, key, part)
                    if k in F1_REPRO:
                        expect(k, pb.q(sr["value"], p, part == "est"), F1_REPRO)
                    L.append(f"| {dom} | {e} | {tag} | {part} | {pb.cell(sr, p, part == 'est')} "
                             f"| {pb.cell(sn, '0.01', part == 'est')} |")
        if key == "regret":
            for u in sorted(r["unit"] for r in ref21):
                row = {"target": u[0], "seed": u[1], "shift": byu[u]["regret"]}
                for e in EST:
                    er = next(r for r in est[e] if r["unit"] == u)
                    row[f"{e}_est"] = er["regret"] - byu[u]["regret"]
                per_rank.append(row)
    L += ["", f"Random-pick regret: KT {pb.q(st.mean(kt_rand.values()))} AUC, NLP "
          f"{pb.q(st.mean(nlp['rand'].values()), '0.01')} points (10 settings).", "",
          "| target | seed | shift (reference regret) | hscore estimation | logme estimation |",
          "|---|---|---|---|---|"]
    L += [f"| {r['target']} | {r['seed']} | {pb.q(r['shift'], '0.000001')} | "
          f"{pb.q(r['hscore_est'], '0.000001', True)} | {pb.q(r['logme_est'], '0.000001', True)} |"
          for r in per_rank]

    L += ["", "Reproduction checks passed: the seed-mean reference reproduces 12.10 on every "
          "target (pick, rho, top-1, tied, regret); " + "; ".join(checks) + "." if pin else
          "", "Every target has 7 sources with the primary readout on seeds 42, 1 and 2."]
    write_tsv(files["rankings.tsv"],
              [{k: r[k] for k in ("group", "seed", "pick", "rho", "top1", "tied", "regret")}
               for r in [*ref21, *mean7]])
    write_tsv(files["summary.tsv"], summary)
    files["report.md"].write_text("\n".join(L) + "\n")
    for p in files.values():
        print(f"{p.name} {pb.md5(p)}")
    print("done: " + ("pinned run" if pin else "UNPINNED TEST RUN"))


if __name__ == "__main__":
    main()
