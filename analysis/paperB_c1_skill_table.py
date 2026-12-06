from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics as st
import sys
from decimal import Decimal
from pathlib import Path

try:
    from analysis import evaluate_estimators as ee
    from analysis import finetune_trajectories as ft
    from analysis import paperB_stats as pb
    from analysis import warning_metrics as wm
    from analysis.reversal_table import cand_of
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from analysis import evaluate_estimators as ee
    from analysis import finetune_trajectories as ft
    from analysis import paperB_stats as pb
    from analysis import warning_metrics as wm
    from analysis.reversal_table import cand_of

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ("docs/paperB_c1_skill_table_design.md", "0e124aa5496c3d03376a0d0dbe36e21e")
MODULES = {"analysis/paperB_stats.py": "ac3eefdebfc1b37130fc8a3374f6fe49",
           "analysis/evaluate_estimators.py": "932d47edb25ee618c9af0b241e77eb22",
           "analysis/warning_metrics.py": "fb52474862374e4eadc13f2890ac21cb",
           "analysis/reversal_table.py": "6f56ff64bd2bc6b86637c4a8eb464b51",
           "analysis/finetune_trajectories.py": "07ecf82208ecfe8296952b8fd186b8e2",
           "analysis/build_transfer_benchmark.py": "ca042b4d9df9b9c5ea73bb787ec95314"}
EXECUTIONS_MD5 = "92a3e5250b50727f911fe6f09d4b225b"
EARLY_MD5 = "602d8f8e997384835453edcc45e8e6da"
LAYERS_MD5_PREFIX = {"algebra2005": "ecbbf30f", "algebra2006": "d8cfac6e", "assist2009": "0a61fd7b",
                     "assist2017": "3c9c8916", "bridge2006": "8cc27fea", "ednet": "20320c12",
                     "junyi": "29bb71a8"}
TARGETS = ("assist2017", "ednet", "junyi", "algebra2005", "bridge2006", "assist2009", "algebra2006")
FT_SEEDS = (42, 1, 2, 3, 4, 5)
EST_SEEDS = (42, 1, 2)
EPOCHS = 20
SHOW_EPOCHS = (1, 2, 3, 20)
FINAL = 6
EST = {"hscore": "hscore_kt_causal", "logme": "logme_kt_causal"}
FAILS = ("assist2017", "algebra2006")
MARGIN = Decimal("0.001")
MIN_SEEDS = 5
NEAR_TIE = {"algebra2006": "near tie (12.11: Junyi minus own +0.0017 [-0.0001, +0.0035])"}
REPRO_123 = {(e, k): pb.REPRO[("KT", e, k)] for e in EST for k in ("rho_tuned", "top1", "regret")}
REPRO_129 = {"trained": ("algebra2006, algebra2006, algebra2006", "0.0017", "+0.7262"),
             "reset": ("junyi, junyi, algebra2006", "0.0006", "+0.5952")}
REPRO_128 = {"assist2017": {1: ("-0.0103", 1), 2: ("+0.0039", 5), 3: ("+0.0137", 6),
                            20: ("+0.0022", 5)},
             "algebra2006": {1: ("-0.0113", 0), 2: ("-0.0002", 2), 3: ("+0.0024", 6),
                             20: ("-0.0021", 1)}}


def md5(p: str | Path) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def short(c: str) -> str:
    return c.removeprefix("src:")


def dq(x: Decimal, sign: bool = True) -> str:
    return ft.q(x, sign=sign)


def check_code() -> None:
    for rel, want in (DESIGN, *MODULES.items()):
        if md5(ROOT / rel) != want:
            sys.exit(f"ABORT: {rel} md5 {md5(ROOT / rel)}, expected {want}")


def load_scores(paths: list[str], pinned: bool) -> tuple[dict, dict]:
    scores: dict = {e: {} for e in EST}
    reset: dict = {e: {} for e in EST}
    seen = set()
    for p in paths:
        rows = [json.loads(ln) for ln in Path(p).read_text().splitlines() if ln.strip()]
        ts = {r["target"] for r in rows}
        if len(ts) != 1:
            sys.exit(f"ABORT: {p} holds targets {sorted(ts)}, expected one")
        t = ts.pop()
        if t not in TARGETS or t in seen:
            sys.exit(f"ABORT: {p} is for {t}, unknown or given twice")
        seen.add(t)
        if pinned and not md5(p).startswith(LAYERS_MD5_PREFIX[t]):
            sys.exit(f"ABORT: {p} md5 {md5(p)}, expected {LAYERS_MD5_PREFIX[t]}...")
        for r in rows:
            s, c = int(r["seed"]), cand_of(r["candidate"])
            rand = r["metadata"]["skill_table_randomized"]
            for e, name in EST.items():
                if r["estimator"] != f"{name}_L{FINAL}" + ("_skillrand" if rand else ""):
                    continue
                if rand:
                    if c != f"src:{t}" or s in reset[e].setdefault(t, {}):
                        sys.exit(f"ABORT: unexpected reset row {e} {t} {s} {c}")
                    reset[e][t][s] = float(r["score"])
                else:
                    cell = scores[e].setdefault(t, {}).setdefault(s, {})
                    if c in cell:
                        sys.exit(f"ABORT: two {e} rows for {t} seed {s} {c}")
                    cell[c] = float(r["score"])
    if seen != set(TARGETS):
        sys.exit(f"ABORT: layer files for {sorted(seen)}, expected the 7 targets")
    for e in EST:
        for t in TARGETS:
            for s in EST_SEEDS:
                srcs = [c for c in scores[e].get(t, {}).get(s, {}) if c.startswith("src:")]
                if len(srcs) != 7 or s not in reset[e].get(t, {}):
                    sys.exit(f"ABORT: {e} {t} seed {s} lacks the 7 sources or the reset score")
    return scores, reset


def load_early(path: str, per_seed: dict) -> dict:
    val: dict = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            t, c, s, e = r["target"], r["candidate"], int(r["finetune_seed"]), int(r["epoch"])
            if t not in TARGETS or not c.startswith("src:"):
                continue
            if float(r["test_auc_reference"]) != per_seed[t][c][s]:
                sys.exit(f"ABORT: early file test AUC for {t} {c} {s} differs from executions")
            val.setdefault(t, {}).setdefault(c, {}).setdefault(s, {})[e] = Decimal(r["val_auc"])
    for t in TARGETS:
        if len(val.get(t, {})) != 7 or any(
                sorted(val[t][c]) != sorted(FT_SEEDS) or
                any(sorted(v) != list(range(1, EPOCHS + 1)) for v in val[t][c].values())
                for c in val[t]):
            sys.exit(f"ABORT: early epochs for {t} are not 7 sources x 6 seeds x {EPOCHS}")
    return val


def load_c1(logdir: str) -> dict:
    runs: dict = {}
    for t in TARGETS:
        for s in FT_SEEDS:
            found = sorted(Path(logdir).glob(f"c1_{t}_ownreset_n3000_seed{s}_*.log"))
            if len(found) != 1:
                sys.exit(f"ABORT: {len(found)} C1 logs for {t} seed {s}, expected 1")
            p = found[0]
            try:
                lg = ft.parse_log(p.read_text(errors="ignore"), EPOCHS)
            except ValueError as ex:
                sys.exit(f"ABORT: {p.name}: {ex}")
            if lg["run"] != f"edubert_{t}_c1_{t}_ownreset_n3000_seed{s}":
                sys.exit(f"ABORT: {p.name} ran {lg['run']}")
            runs.setdefault(t, {})[s] = {"val": lg["val"], "test": lg["test_log"],
                                         "log": p.name, "md5": md5(p)}
    return runs


def judge(scores: dict, gold: dict) -> dict:
    keys = sorted(gold)
    sc = {c: scores[c] for c in keys}
    choice = max(keys, key=lambda c: sc[c])
    best = max(keys, key=lambda c: gold[c])
    return {"pick": choice, "top1": int(choice == best), "regret": gold[best] - gold[choice],
            "rho": ee.spearman(sc, gold)}


def rankings(scores: dict, reset: dict, gold: dict, gold_r: dict) -> list[dict]:
    recs = []
    for e in EST:
        for t in TARGETS:
            for s in EST_SEEDS:
                o = judge(scores[e][t][s], gold[t])
                r = judge({**scores[e][t][s], f"src:{t}": reset[e][t][s]}, gold_r[t])
                recs.append({"group": t, "estimator": e, "seed": s,
                             **{f"{k}_orig": v for k, v in o.items()},
                             **{f"{k}_reset": v for k, v in r.items()},
                             **{f"d_{k}": r[k] - o[k] for k in ("rho", "top1", "regret")}})
    return recs


def check_123(recs: list[dict], want: dict) -> None:
    for e in EST:
        rs = [r for r in recs if r["estimator"] == e]
        got = {(e, "rho_tuned"): pb.q(st.mean(r["rho_orig"] for r in rs), sign=True),
               (e, "top1"): f"{sum(r['top1_orig'] for r in rs)}/{len(rs)}",
               (e, "regret"): pb.q(st.mean(r["regret_orig"] for r in rs))}
        for k, v in got.items():
            if want[k] != v:
                sys.exit(f"ABORT: {k} is {v} from the layer files, 12.3 records {want[k]}")


def check_129(scores: dict, reset: dict, gold: dict, want: dict) -> None:
    t = "algebra2006"
    for variant, expected in want.items():
        js = []
        for s in (1, 2, 42):
            sc = dict(scores["hscore"][t][s])
            if variant == "reset":
                sc[f"src:{t}"] = reset["hscore"][t][s]
            js.append(judge(sc, gold[t]))
        got = (", ".join(short(j["pick"]) for j in js), pb.q(st.mean(j["regret"] for j in js)),
               pb.q(st.mean(j["rho"] for j in js), sign=True))
        if got != expected:
            sys.exit(f"ABORT: 12.9 L6 {variant} gives {got}, RESULTS.md records {expected}")


def check_128(val: dict, best: dict, want: dict) -> None:
    for t, rows in want.items():
        own, win = f"src:{t}", best[t]
        for e, expected in rows.items():
            d = [val[t][win][s][e] - val[t][own][s][e] for s in FT_SEEDS]
            got = (dq(ft.mean(d)), sum(x > 0 for x in d))
            if got != expected:
                sys.exit(f"ABORT: 12.8 {t} epoch {e} gives {got}, RESULTS.md records {expected}")


def seed_rows(per_seed: dict, val: dict, c1: dict) -> list[dict]:
    rows = []
    for t in TARGETS:
        own = f"src:{t}"
        foreign = [c for c in sorted(val[t]) if c != own]
        for s in FT_SEEDS:
            rv, ov = c1[t][s]["val"], val[t][own][s]
            bf = {e: max(val[t][c][s][e] for c in foreign) for e in range(1, EPOCHS + 1)}
            row = {"target": t, "seed": s, "log": c1[t][s]["log"], "log_md5": c1[t][s]["md5"],
                   "test_reset": c1[t][s]["test"],
                   "test_own": Decimal(repr(per_seed[t][own][s]))}
            for e in SHOW_EPOCHS:
                row.update({f"val_reset_e{e}": rv[e], f"val_own_e{e}": ov[e],
                            f"val_best_foreign_e{e}": bf[e]})
            row.update({"reset_leads_e1": int(rv[1] > bf[1]), "reset_lost_e3": int(bf[3] > rv[3]),
                        "own_leads_e1": int(ov[1] > bf[1]), "own_lost_e3": int(bf[3] > ov[3])})
            rows.append(row)
    return rows


def outcome1(per_seed: dict, gold: dict, gold_r: dict, rows: list[dict]) -> list[str]:
    L = ["## Outcome 1: fine-tuned test AUC", "",
         "| target | own-reset minus own | seed range | seeds own-reset higher | own-reset rank "
         "(own's rank) among 7 |", "|---|---|---|---|---|"]
    for t in TARGETS:
        own = f"src:{t}"
        d = [r["test_reset"] - r["test_own"] for r in rows if r["target"] == t]
        rk_r = 1 + sum(gold_r[t][c] > gold_r[t][own] for c in gold_r[t] if c != own)
        rk_o = 1 + sum(gold[t][c] > gold[t][own] for c in gold[t] if c != own)
        L.append(f"| {t} | {dq(ft.mean(d))} | {dq(min(d))} to {dq(max(d))} | "
                 f"{sum(x > 0 for x in d)}/6 | {rk_r} ({rk_o}) |")
    L += ["", "| target | best foreign (fine-tuned) | best foreign minus own-reset | seed range | "
          "seeds foreign higher |", "|---|---|---|---|---|"]
    for t in FAILS:
        own = f"src:{t}"
        bf = max((c for c in gold[t] if c != own), key=lambda c: gold[t][c])
        d = [Decimal(repr(per_seed[t][bf][r["seed"]])) - r["test_reset"]
             for r in rows if r["target"] == t]
        L.append(f"| {t} | {short(bf)} | {dq(ft.mean(d))} | {dq(min(d))} to {dq(max(d))} | "
                 f"{sum(x > 0 for x in d)}/6 |")
    return L


def outcome2(rows: list[dict]) -> tuple[list[str], dict]:
    L = ["## Outcome 2: validation trajectory (same seed, 6 seeds)", "",
         "| target | epoch | own-reset minus own | own-reset minus best foreign | seeds own-reset "
         "ahead of every foreign |", "|---|---|---|---|---|"]
    pattern = {}
    for t in TARGETS:
        rs = [r for r in rows if r["target"] == t]
        for e in SHOW_EPOCHS:
            a = [r[f"val_reset_e{e}"] - r[f"val_own_e{e}"] for r in rs]
            b = [r[f"val_reset_e{e}"] - r[f"val_best_foreign_e{e}"] for r in rs]
            L.append(f"| {t} | {e} | {dq(ft.mean(a))} | {dq(ft.mean(b))} | "
                     f"{sum(x > 0 for x in b)}/6 |")
        pattern[t] = (sum(r["reset_leads_e1"] and r["reset_lost_e3"] for r in rs),
                      sum(r["own_leads_e1"] and r["own_lost_e3"] for r in rs))
    L += ["", "| target | seeds: leads at epoch 1 and behind by epoch 3, own-reset | same, own |",
          "|---|---|---|"]
    L += [f"| {t} | {pattern[t][0]}/6 | {pattern[t][1]}/6 |" for t in TARGETS]
    return L, pattern


def outcome3(recs: list[dict]) -> tuple[list[str], dict]:
    L = ["## Outcome 3: estimator side (21 rankings per estimator)", "",
         "| estimator | metric | original | own reset on both sides | change | change 95% CI "
         "(cluster bootstrap over targets) |", "|---|---|---|---|---|---|"]
    for e in EST:
        rs = [r for r in recs if r["estimator"] == e]
        for k, places, sign in (("rho", "0.0001", True), ("top1", None, False),
                                ("regret", "0.0001", False)):
            lo, hi = wm.cluster_ci(rs, f"d_{k}", pb.m_mean)
            if places is None:
                o, r = (f"{sum(x[f'{k}_{v}'] for x in rs)}/{len(rs)}" for v in ("orig", "reset"))
                ch = f"{sum(x[f'd_{k}'] for x in rs):+d}"
                ci = f"[{lo * len(rs):+.0f}, {hi * len(rs):+.0f}] of {len(rs)}"
            else:
                o = pb.q(pb.m_mean(rs, f"{k}_orig"), places, sign)
                r = pb.q(pb.m_mean(rs, f"{k}_reset"), places, sign)
                ch = pb.q(pb.m_mean(rs, f"d_{k}"), places, True)
                ci = f"[{pb.q(lo, places, True)}, {pb.q(hi, places, True)}]"
            L.append(f"| {e} | {k} | {o} | {r} | {ch} | {ci} |")
    L += ["", "| target | estimator | picks with own reset (seeds 42 1 2) | regret per seed | "
          "mean regret |", "|---|---|---|---|---|"]
    verdict = {}
    for t in FAILS:
        for e in EST:
            rs = sorted((r for r in recs if r["estimator"] == e and r["group"] == t),
                        key=lambda r: EST_SEEDS.index(r["seed"]))
            m = st.mean(r["regret_reset"] for r in rs)
            verdict[(t, e)] = Decimal(repr(m)) > MARGIN
            L.append(f"| {t} | {e} | {', '.join(short(r['pick_reset']) for r in rs)} | "
                     f"{' '.join(pb.q(r['regret_reset']) for r in rs)} | {pb.q(m)} |")
    return L, verdict


def survival(verdict: dict, pattern: dict) -> list[str]:
    L = ["## Survival (rules of the design)", ""]
    for t in FAILS:
        tag = f" ({NEAR_TIE[t]})" if t in NEAR_TIE else ""
        est = [e for e in EST if verdict[(t, e)]]
        fail = (f"survives (mean regret above {MARGIN} for {', '.join(est)})" if est
                else f"does not survive (mean regret at most {MARGIN} for both estimators)")
        lead = "survives" if pattern[t][0] >= MIN_SEEDS else "does not survive"
        L.append(f"- {t}{tag}: failure mode {fail}; early-lead pattern {lead} "
                 f"({pattern[t][0]}/6 seeds, needs {MIN_SEEDS}).")
    L += ["", "Reading of the failure rule, fixed before the run: an estimator's three rankings on "
          "the target are summarized by their mean regret against the gold with own-reset in "
          "place of own, as in 12.12; per-seed regrets are listed above."]
    return L


def write_tsv(path: Path, rows: list[dict]) -> str:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    return md5(path)


def header(a, pinned: bool) -> list[str]:
    checks = ("the layer files' trained-table final layer reproduces 12.3 (H-score rho +0.5221, "
              "top-1 11/21, regret 0.0012; LogME +0.4507, 10/21, 0.0017); the reset and trained "
              "L6 rows of 12.9 reproduce; the early epoch file reproduces the 12.8 epoch 1, 2, 3 "
              "and 20 rows; ") if pinned else ""
    return ["# C1: own-encoder skill-table control", "",
            f"Pre-specified in {DESIGN[0]} ({DESIGN[1]}, committed before any C1 code or run). "
            + ("" if pinned else "UNPINNED TEST RUN: input pins and reproductions skipped. ")
            + "Gold: six-seed mean Track B N=3000 test AUC, pretrained view (7 sources), with "
            "own-reset in place of own where stated. Own-reset test and validation AUC are the "
            "4 dp values of its logs (no W&B export read); the other sources' test AUC is the "
            "benchmark value. The 42 C1 runs used scripts/finetune_edubert.py as it was before "
            "bc69195. Estimator scores: final layer of tg1_layerdiag7_kt_<target>.jsonl "
            "(scripts/diagnose_logme.py, 2026-10-08, before the design), reused rather than "
            "rerun; the reset scores of all 7 targets existed then and entered 12.13 as a "
            "feature, while only Algebra 2006 was reported (12.9); the outcome 3 metrics are new.",
            "",
            "Inputs: " + ", ".join(f"{Path(p).name} {md5(p)}" for p in
                                   [a.executions, a.early, *sorted(a.layers)])
            + ". Code: " + ", ".join(f"{Path(k).name} {v}" for k, v in MODULES.items()) + ".",
            "",
            "Checks passed: " + checks + "42 C1 logs, one per target and seed, each with 20 "
            "epochs, a test AUC and the expected run name; early epoch test AUC equals "
            "executions for every run.", ""]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--executions", required=True)
    ap.add_argument("--early", required=True, help="benchmark_final/early_ft_epochs.tsv")
    ap.add_argument("--layers", nargs="+", required=True, help="tg1_layerdiag7_kt_<target>.jsonl")
    ap.add_argument("--c1-logdir", required=True)
    ap.add_argument("--out", required=True,
                    help="stem: <stem>_report.md, <stem>_seeds.tsv, <stem>_rankings.tsv")
    ap.add_argument("--no-pin", action="store_true",
                    help="tests only: skip the input pins and the RESULTS.md reproductions")
    a = ap.parse_args(argv)
    pinned = not a.no_pin
    check_code()
    out = Path(a.out)
    paths = {k: out.with_name(out.name + k) for k in ("_report.md", "_seeds.tsv", "_rankings.tsv")}
    if any(p.exists() for p in paths.values()):
        sys.exit(f"ABORT: an output of {out} exists; give a new --out")
    if pinned:
        for p, want in ((a.executions, EXECUTIONS_MD5), (a.early, EARLY_MD5)):
            if md5(p) != want:
                sys.exit(f"ABORT: {p} md5 {md5(p)}, expected {want}")
    cells, _ = ee.load_gold(a.executions)
    gold, per_seed = pb.kt_gold(cells, list(TARGETS))
    for t in TARGETS:
        if any(sorted(v) != sorted(FT_SEEDS) for v in per_seed[t].values()):
            sys.exit(f"ABORT: {t} gold seeds are not {FT_SEEDS}")
    best = {t: max(gold[t], key=gold[t].get) for t in TARGETS}
    scores, reset = load_scores(a.layers, pinned)
    val = load_early(a.early, per_seed)
    rows = seed_rows(per_seed, val, load_c1(a.c1_logdir))
    gold_r = {t: {**gold[t], f"src:{t}": float(ft.mean(r["test_reset"] for r in rows
                                                       if r["target"] == t))} for t in TARGETS}
    recs = rankings(scores, reset, gold, gold_r)
    if pinned:
        check_123(recs, REPRO_123)
        check_129(scores, reset, gold, REPRO_129)
        check_128(val, best, REPRO_128)
    l2, pattern = outcome2(rows)
    l3, verdict = outcome3(recs)
    L = header(a, pinned) + outcome1(per_seed, gold, gold_r, rows) + [""] + l2 + [""] + l3
    L += [""] + survival(verdict, pattern)
    m_s = write_tsv(paths["_seeds.tsv"], rows)
    m_r = write_tsv(paths["_rankings.tsv"], recs)
    L += ["", f"Files: {paths['_seeds.tsv'].name} {m_s}, {paths['_rankings.tsv'].name} {m_r}"]
    text = "\n".join(L) + "\n"
    if chr(0x2014) in text:
        sys.exit("ABORT: em dash in the report")
    paths["_report.md"].write_text(text)
    print(text)
    print(f"wrote {paths['_report.md'].name} md5 {md5(paths['_report.md'])}")


if __name__ == "__main__":
    main()
