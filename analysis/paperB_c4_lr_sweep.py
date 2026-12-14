from __future__ import annotations

import argparse
import csv
import hashlib
import statistics as st
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path

try:
    from analysis import evaluate_estimators as ee
    from analysis import finetune_trajectories as ft
    from analysis import paperB_c1_skill_table as c1
    from analysis import paperB_stats as pb
    from analysis.build_transfer_benchmark import TRACK_METRIC, kendall_tau_b
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from analysis import evaluate_estimators as ee
    from analysis import finetune_trajectories as ft
    from analysis import paperB_c1_skill_table as c1
    from analysis import paperB_stats as pb
    from analysis.build_transfer_benchmark import TRACK_METRIC, kendall_tau_b

ROOT = Path(__file__).resolve().parents[1]
DESIGN = {"docs/paperB_c4_lr_sweep_design.md": "a1e029c25bdf3a4a241a3759dadced25",
          "docs/paperB_c4_lr_sweep_amendment1.md": "249b04821ec3b829be1256075290d721",
          "docs/paperB_c4_lr_sweep_amendment2.md": "dde0aba96e6f57db0742528f4150f8b6"}
MODULES = {"analysis/paperB_c1_skill_table.py": "8d97cfa3f70ff8be48a2cb68b0410224",
           "analysis/paperB_stats.py": "ac3eefdebfc1b37130fc8a3374f6fe49",
           "analysis/evaluate_estimators.py": "932d47edb25ee618c9af0b241e77eb22",
           "analysis/warning_metrics.py": "fb52474862374e4eadc13f2890ac21cb",
           "analysis/reversal_table.py": "6f56ff64bd2bc6b86637c4a8eb464b51",
           "analysis/finetune_trajectories.py": "07ecf82208ecfe8296952b8fd186b8e2",
           "analysis/build_transfer_benchmark.py": "ca042b4d9df9b9c5ea73bb787ec95314"}
FROZEN_MD5 = "46008bbac2b0e3fba6b62b7f52359d73"
TARGETS = c1.TARGETS
SOURCES = tuple(sorted(f"src:{t}" for t in TARGETS))
REC = "1e-3"
NEW_RATES = ("3e-4", "3e-3")
RATES = ("3e-4", REC, "3e-3")
SEEDS = (42, 1, 2)
HALF2 = (3, 4, 5)
EPOCHS = 20
EST = c1.EST
FAILS = c1.FAILS
WINS_NEEDED = 3
PLACES = "0.0001"
REPRO_142 = {
    ("hscore", "rho_tuned"): "+0.5221 [+0.3605, +0.6735]; +0.4762 to +0.5853",
    ("hscore", "top1"): "0.5238 [0.1429, 0.8571]; 0.4444 to 0.6111",
    ("hscore", "regret"): "0.0012 [0.0003, 0.0023]; 0.0009 to 0.0014",
    ("hscore", "rho_frozen"): "+0.8027 [+0.7415, +0.8656]; +0.7778 to +0.8274",
    ("hscore", "gap"): "+0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313",
    ("logme", "rho_tuned"): "+0.4507 [+0.3044, +0.6071]; +0.3929 to +0.5020",
    ("logme", "top1"): "0.4762 [0.1429, 0.8095]; 0.3889 to 0.5556",
    ("logme", "regret"): "0.0017 [0.0006, 0.0027]; 0.0014 to 0.0020",
    ("logme", "rho_frozen"): "+0.7313 [+0.6139, +0.8401]; +0.6964 to +0.7718",
    ("logme", "gap"): "+0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313"}
SIGNED = {"rho_tuned": True, "top1": False, "regret": False, "rho_frozen": True, "gap": True}


def md5(p: str | Path) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def short(c: str) -> str:
    return c.removeprefix("src:")


def dq(x: Decimal, sign: bool = False) -> str:
    return ft.q(x, sign=sign)


def run_name(t: str, c: str, rate: str, s: int) -> str:
    return f"edubert_{t}_c4_{t}_from{short(c)}_lr{rate}_n3000_seed{s}"


def check_code() -> None:
    for rel, want in (*DESIGN.items(), *MODULES.items()):
        if md5(ROOT / rel) != want:
            sys.exit(f"ABORT: {rel} md5 {md5(ROOT / rel)}, expected {want}")


def load_c4(logdir: str) -> tuple[dict, list[dict]]:
    runs: dict = {}
    failed: list[dict] = []
    matched = set()
    for t in TARGETS:
        for c in SOURCES:
            for rate in NEW_RATES:
                for s in SEEDS:
                    stem = f"c4_{t}_from{short(c)}_lr{rate}_n3000_seed{s}"
                    found = sorted(Path(logdir).glob(f"{stem}_*.log"))
                    if len(found) != 1:
                        sys.exit(f"ABORT: {len(found)} logs for {stem}, expected 1")
                    p = found[0]
                    matched.add(p.name)
                    text = p.read_text(errors="ignore")
                    try:
                        lg = ft.parse_log(text, EPOCHS)
                    except ValueError as ex:
                        failed.append({"target": t, "source": c, "rate": rate, "seed": s,
                                       "log": p.name, "reason": str(ex)})
                        continue
                    if lg["run"] != run_name(t, c, rate, s):
                        sys.exit(f"ABORT: {p.name} ran {lg['run']}")
                    runs.setdefault(t, {}).setdefault(c, {}).setdefault(rate, {})[s] = {
                        "val": max(lg["val"].values()), "test": lg["test_log"], "log": p.name,
                        "md5": md5(p)}
    extra = sorted(p.name for p in Path(logdir).glob("c4_*_n3000_seed*_*.log")
                   if p.name not in matched)
    if extra:
        sys.exit(f"ABORT: {len(extra)} C4 logs outside the design's grid, e.g. {extra[0]}")
    return runs, failed


def table(runs: dict, per_seed: dict, early: dict) -> dict:
    tab: dict = {}
    for t in TARGETS:
        for c in SOURCES:
            cell = tab.setdefault(t, {}).setdefault(c, {})
            cell[REC] = {"test": {s: Decimal(repr(per_seed[t][c][s])) for s in SEEDS},
                         "val": {s: max(early[t][c][s].values()) for s in SEEDS}}
            for rate in NEW_RATES:
                got = runs.get(t, {}).get(c, {}).get(rate, {})
                cell[rate] = {"test": {s: got[s]["test"] for s in SEEDS if s in got},
                              "val": {s: got[s]["val"] for s in SEEDS if s in got}}
    return tab


def complete(entry: dict) -> bool:
    return sorted(entry["test"]) == sorted(SEEDS)


def mean3(d: dict) -> Decimal:
    return ft.mean(d[s] for s in SEEDS)


def tops(v: dict) -> list[str]:
    m = max(v.values())
    return sorted(c for c in v if v[c] == m)


def compare(a: dict, b: dict) -> dict:
    keys = sorted(b)
    ta, tb = tops({c: a[c] for c in keys}), tops(b)
    return {"tau": kendall_tau_b([a[c] for c in keys], [b[c] for c in keys]),
            "rho": ee.spearman({c: a[c] for c in keys}, {c: b[c] for c in keys}),
            "same_top1": int(ta == tb), "top_a": ta, "top_b": tb}


def noise_ref(per_seed: dict) -> dict:
    out = {}
    for t in TARGETS:
        h1 = {c: ft.mean(Decimal(repr(per_seed[t][c][s])) for s in SEEDS) for c in SOURCES}
        h2 = {c: ft.mean(Decimal(repr(per_seed[t][c][s])) for s in HALF2) for c in SOURCES}
        out[t] = compare(h1, h2)
    return out


def changes(cmp_: dict, noise: dict) -> bool:
    return (not cmp_["same_top1"]) or cmp_["tau"] < noise["tau"]


def outcome1(tab: dict, noise: dict) -> tuple[list[str], dict]:
    L = ["## Outcome 1: rankings at each rate against 1e-3 (three-seed means, seeds 42, 1, 2)", "",
         "| target | rate | top-1 at the rate | top-1 at 1e-3 | Kendall tau-b | Spearman | same "
         "top-1 | seed-noise tau-b (42 1 2 vs 3 4 5) | ranking changes |",
         "|---|---|---|---|---|---|---|---|---|"]
    changed: dict = {r: [] for r in NEW_RATES}
    for t in TARGETS:
        ref = {c: mean3(tab[t][c][REC]["test"]) for c in SOURCES}
        for rate in NEW_RATES:
            done = [complete(tab[t][c][rate]) for c in SOURCES]
            if not all(done):
                if any(not tab[t][c][rate]["test"] for c in SOURCES):
                    L.append(f"| {t} | {rate} | not computed: a source failed at every seed | "
                             "| | | | | |")
                    continue
                sys.exit(f"ABORT: {t} at {rate} has a source with some but not all seeds "
                         "failed; the design does not cover outcome 1 for it (amend first)")
            m = compare({c: mean3(tab[t][c][rate]["test"]) for c in SOURCES}, ref)
            ch = changes(m, noise[t])
            if ch:
                changed[rate].append(t)
            L.append(f"| {t} | {rate} | {', '.join(map(short, m['top_a']))} | "
                     f"{', '.join(map(short, m['top_b']))} | {pb.q(m['tau'], sign=True)} | "
                     f"{pb.q(m['rho'], sign=True)} | {'yes' if m['same_top1'] else 'no'} | "
                     f"{pb.q(noise[t]['tau'], sign=True)} | {'yes' if ch else 'no'} |")
    L += ["", "Seed-noise reference per target (recorded 1e-3 gold, seeds 42, 1, 2 against "
          "3, 4, 5):", "", "| target | Kendall tau-b | Spearman | same top-1 |",
          "|---|---|---|---|"]
    L += [f"| {t} | {pb.q(noise[t]['tau'], sign=True)} | {pb.q(noise[t]['rho'], sign=True)} | "
          f"{'yes' if noise[t]['same_top1'] else 'no'} |" for t in TARGETS]
    L.append("")
    for rate in NEW_RATES:
        L.append(f"- Ranking changes at {rate}: {len(changed[rate])} of {len(TARGETS)} targets"
                 + (f" ({', '.join(changed[rate])})." if changed[rate] else "."))
    return L, changed


def pick_rate(cell: dict) -> tuple[str | None, list[str]]:
    ok = [r for r in RATES if complete(cell[r])]
    if not ok:
        return None, []
    val = {r: mean3(cell[r]["val"]) for r in ok}
    top = [r for r in ok if val[r] == max(val.values())]
    if len(top) == 1:
        return top[0], top
    if REC in top:
        return REC, top
    return "3e-4", top


def tuned_gold(tab: dict) -> tuple[dict, dict, list[str]]:
    tuned, rate_of, notes = {}, {}, []
    for t in TARGETS:
        for c in SOURCES:
            r, top = pick_rate(tab[t][c])
            if r is None:
                sys.exit(f"ABORT: {t} {c} has no rate with all three seeds")
            if len(top) > 1:
                notes.append(f"{t} {short(c)}: validation tie between {', '.join(top)}, {r} by "
                             "the amendment 2 rule")
            rate_of.setdefault(t, {})[c] = r
            tuned.setdefault(t, {})[c] = mean3(tab[t][c][r]["test"])
    return tuned, rate_of, notes


def outcome2(tuned: dict, rate_of: dict, per_seed: dict, noise: dict,
             notes: list[str]) -> tuple[list[str], list[str]]:
    L = ["## Outcome 2: tuned gold (rate chosen per source on three-seed mean best-epoch "
         "validation AUC) against the recorded six-seed gold", "",
         "| target | rates chosen (3e-4 / 1e-3 / 3e-3) | top-1 tuned | top-1 recorded | "
         "Kendall tau-b | Spearman | same top-1 | seed-noise tau-b | ranking changes |",
         "|---|---|---|---|---|---|---|---|---|"]
    changed, total = [], Counter()
    for t in TARGETS:
        six = {c: ft.mean(Decimal(repr(per_seed[t][c][s])) for s in (*SEEDS, *HALF2))
               for c in SOURCES}
        m = compare(tuned[t], six)
        n = Counter(rate_of[t].values())
        total.update(n)
        ch = changes(m, noise[t])
        if ch:
            changed.append(t)
        L.append(f"| {t} | {n['3e-4']} / {n[REC]} / {n['3e-3']} | "
                 f"{', '.join(map(short, m['top_a']))} | {', '.join(map(short, m['top_b']))} | "
                 f"{pb.q(m['tau'], sign=True)} | {pb.q(m['rho'], sign=True)} | "
                 f"{'yes' if m['same_top1'] else 'no'} | {pb.q(noise[t]['tau'], sign=True)} | "
                 f"{'yes' if ch else 'no'} |")
    L += ["", f"- Sources per rate chosen, all 49: 3e-4 {total['3e-4']}, 1e-3 {total[REC]}, "
          f"3e-3 {total['3e-3']}.",
          f"- Tuned ranking changes: {len(changed)} of {len(TARGETS)} targets"
          + (f" ({', '.join(changed)})." if changed else "."),
          "- Validation ties: " + ("; ".join(notes) if notes else "none") + "."]
    return L, changed


def frozen_rhos(path: str) -> dict:
    rows = [r for r in pb.read_tsv(path)
            if r["readout"] == "frozen_linear" and float(r["lam"]) == 1e-4]
    if sorted(r["target"] for r in rows) != sorted(TARGETS):
        sys.exit("ABORT: the frozen gold does not cover the 7 targets once each")
    return {r["target"]: {e: {g: float(r[f"{e}_rho_{g}"]) for g in ("frozen", "tuned")}
                          for e in EST} for r in rows}


def rank_recs(scores: dict, gold: dict) -> list[dict]:
    recs = []
    for e in EST:
        for t in TARGETS:
            for s in SEEDS:
                j = c1.judge(scores[e][t][s], gold[t])
                recs.append({"group": t, "estimator": e, "seed": s, "pick": j["pick"],
                             "top1": j["top1"], "regret": j["regret"], "rho": j["rho"]})
    return recs


def headline(recs: list[dict], frozen: dict) -> dict:
    out = {}
    for e in EST:
        rs = [r for r in recs if r["estimator"] == e]
        per_t = {t: st.mean(r["rho"] for r in rs if r["group"] == t) for t in TARGETS}
        orecs = [{"group": t, "rf": frozen[t][e]["frozen"],
                  "gap": frozen[t][e]["frozen"] - per_t[t]} for t in sorted(TARGETS)]
        out[e] = {"per_t": per_t, "top1_count": f"{sum(r['top1'] for r in rs)}/{len(rs)}",
                  "rho_tuned": pb.summarize(rs, "rho"), "top1": pb.summarize(rs, "top1"),
                  "regret": pb.summarize(rs, "regret"), "rho_frozen": pb.summarize(orecs, "rf"),
                  "gap": pb.summarize(orecs, "gap")}
    return out


def check_recorded(recs: list[dict], head: dict, frozen: dict) -> None:
    c1.check_123([{**r, "rho_orig": r["rho"], "top1_orig": r["top1"], "regret_orig": r["regret"]}
                  for r in recs], c1.REPRO_123)
    for e in EST:
        for t in TARGETS:
            if abs(head[e]["per_t"][t] - frozen[t][e]["tuned"]) > 1e-9:
                sys.exit(f"ABORT: {e} {t} fine-tuned rank correlation "
                         f"{head[e]['per_t'][t]!r}, frozen_gold_cells {frozen[t][e]['tuned']!r}")
        for k in SIGNED:
            got = pb.cell(head[e][k], PLACES, SIGNED[k])
            if got != REPRO_142[(e, k)]:
                sys.exit(f"ABORT: {e} {k} is {got} on the recorded gold, 14.2 has "
                         f"{REPRO_142[(e, k)]}")


def excludes_zero(s: dict) -> bool:
    return s["lo"] > 0 or s["hi"] < 0


def outcome3(rec: dict, tun: dict) -> tuple[list[str], bool]:
    L = ["## Outcome 3: Paper B headline numbers on the tuned gold (21 rankings per estimator; "
         "rank-correlation gap per target, 7)", "",
         "Each cell: value [95% cluster-bootstrap interval over targets, 20,000 resamples]; "
         "leave-one-target-out range (the 14.2 path).", "",
         "| estimator | quantity | recorded gold | tuned gold | tuned interval |",
         "|---|---|---|---|---|"]
    for e in EST:
        for k in ("rho_tuned", "top1", "regret", "gap"):
            a, b = pb.cell(rec[e][k], PLACES, SIGNED[k]), pb.cell(tun[e][k], PLACES, SIGNED[k])
            if k == "top1":
                a, b = f"{rec[e]['top1_count']}: {a}", f"{tun[e]['top1_count']}: {b}"
            word = ""
            if SIGNED[k]:
                word = "excludes zero" if excludes_zero(tun[e][k]) else \
                    "includes zero: inconclusive"
            L.append(f"| {e} | {k} | {a} | {b} | {word} |")
    keeps = excludes_zero(tun["hscore"]["gap"])
    L += ["", "- Frozen side (unchanged under any fine-tuned gold): H-score "
          f"{pb.cell(rec['hscore']['rho_frozen'], PLACES, True)}, LogME "
          f"{pb.cell(rec['logme']['rho_frozen'], PLACES, True)}.",
          "- Reading rule: " + (
              "the H-score gap on the tuned gold keeps an interval that excludes zero, so the "
              "fixed recipe is not driving the Paper B result." if keeps else
              "the H-score gap on the tuned gold has an interval that includes zero, so the gap "
              "depends on the recipe.")]
    return L, keeps


def outcome4(recs: list[dict], tuned: dict, rate_of: dict, tab: dict) -> tuple[list[str], list]:
    L = ["## Outcome 4: the two failure targets under the tuned gold (D3 rule, three seeds)", "",
         "| target | H-score picks (seeds 42, 1, 2) | tuned best (rate) | status |",
         "|---|---|---|---|"]
    pairs = []
    for t in FAILS:
        rs = sorted((r for r in recs if r["estimator"] == "hscore" and r["group"] == t),
                    key=lambda r: SEEDS.index(r["seed"]))
        best_set = tops(tuned[t])
        best = best_set[0]
        picks = [r["pick"] for r in rs]
        tie = f" (tied with {', '.join(map(short, best_set[1:]))})" if len(best_set) > 1 else ""
        head = (f"| {t} | {', '.join(map(short, picks))} | {short(best)} "
                f"({rate_of[t][best]}){tie} | ")
        if all(p == best for p in picks):
            L.append(head + "not a failure under the tuned gold |")
            continue
        cnt = Counter(p for p in picks if p != best)
        top_n = max(cnt.values())
        modal = sorted(c for c in cnt if cnt[c] == top_n)
        note = "" if len(modal) == 1 else " (no single modal pick: each wrong pick listed)"
        L.append(head + "pick differs; learner bootstrap pending" + note + " |")
        for p in modal:
            bt, pt = tab[t][best][rate_of[t][best]]["test"], tab[t][p][rate_of[t][p]]["test"]
            d = [bt[s] - pt[s] for s in SEEDS]
            wins = sum(x > 0 for x in d)
            pairs.append({"target": t, "best": best, "best_rate": rate_of[t][best], "pick": p,
                          "pick_rate": rate_of[t][p], "seeds": " ".join(map(str, SEEDS)),
                          "wins": wins, "mean_diff": ft.mean(d),
                          **{f"diff_seed{s}": x for s, x in zip(SEEDS, d, strict=True)}})
    if pairs:
        L += ["", "| target | best (rate) | pick (rate) | best minus pick, three-seed mean | per "
              "seed (42, 1, 2) | best ahead | label |", "|---|---|---|---|---|---|---|"]
        for p in pairs:
            per = " ".join(dq(p[f"diff_seed{s}"], True) for s in SEEDS)
            lab = ("open: robust failure needs the learner-bootstrap interval to exclude zero "
                   f"and {WINS_NEEDED}/{WINS_NEEDED} seeds" if p["wins"] >= WINS_NEEDED else
                   f"near-tie by the seed count alone (best ahead on only {p['wins']}/3 seeds); "
                   "the interval is still to be run")
            L.append(f"| {p['target']} | {short(p['best'])} ({p['best_rate']}) | "
                     f"{short(p['pick'])} ({p['pick_rate']}) | {dq(p['mean_diff'], True)} | "
                     f"{per} | {p['wins']}/3 | {lab} |")
    return L, pairs


def gpu_note(executions: str) -> str:
    with open(executions, newline="") as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        cols = [c for c in (rd.fieldnames or []) if "gpu" in c.lower()]
        if not cols:
            return "executions.tsv records no GPU type for the reused 1e-3 runs."
        seen: Counter = Counter()
        for r in rd:
            if (r["track"] == "B" and r["budget"] == "n3000" and r["metric"] == TRACK_METRIC["B"]
                    and r["candidate"] in SOURCES and r["target_dataset"] in TARGETS
                    and r["valid_for_primary_analysis"] == "yes" and r["finetune_seed"]
                    and int(r["finetune_seed"]) in SEEDS):
                seen[" / ".join(r[c] or "blank" for c in cols)] += 1
    return (f"GPU type of the reused 1e-3 runs (executions.tsv {', '.join(cols)}): "
            + ", ".join(f"{k} {v}" for k, v in sorted(seen.items())) + ".")


def value_rows(tab: dict, runs: dict, rate_of: dict) -> list[dict]:
    rows = []
    for t in TARGETS:
        for c in SOURCES:
            for rate in RATES:
                for s in SEEDS:
                    e = tab[t][c][rate]
                    info = runs.get(t, {}).get(c, {}).get(rate, {}).get(s, {})
                    rows.append({"target": t, "source": short(c), "rate": rate, "seed": s,
                                 "test_auc": e["test"].get(s, ""),
                                 "best_val_auc": e["val"].get(s, ""),
                                 "tuned_rate": int(rate_of[t][c] == rate),
                                 "log": info.get("log", "executions.tsv" if rate == REC else ""),
                                 "log_md5": info.get("md5", "")})
    return rows


def write_tsv(path: Path, rows: list[dict], fields: list[str] | None = None) -> str:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields or list(rows[0]), delimiter="\t",
                           lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    return md5(path)


def header(a, pinned: bool, failed: list[dict], gpu: str) -> list[str]:
    checks = ("the layer files reproduce 12.3 (H-score +0.5221, 11/21, 0.0012; LogME +0.4507, "
              "10/21, 0.0017); each target's fine-tuned rank correlation equals "
              "frozen_gold_cells.tsv for both estimators; the recorded gold reproduces the 14.2 KT "
              "cells (rho_tuned, top1, regret, rho_frozen and the gap +0.2806 [+0.1412, +0.4388], "
              "both estimators); ") if pinned else ""
    fail = (f"{len(failed)} C4 runs failed (listed below)." if failed else
            "No C4 run failed (every log has 20 epochs and a test AUC).")
    return ["# C4: learning-rate sweep for the StudentBERT fine-tuned gold", "",
            "Pre-specified in " + ", ".join(f"{k} ({v})" for k, v in DESIGN.items())
            + ", committed before any C4 analysis code; no C4 test or validation AUC was read "
            "before amendment 2. "
            + ("" if pinned else "UNPINNED TEST RUN: input pins and reproductions skipped. ")
            + "Gold: Track B N=3000 test AUC, pretrained view (7 sources). New runs: 3e-4 and 3e-3 "
            "at seeds 42, 1, 2 (294 runs, slurm/generators/gen_c4_lr_jobs.sh, v100-sxm2 "
            "requested), scripts/finetune_edubert.py after bc69195; their test AUC is the 4 dp "
            "log value and the best-epoch validation AUC the largest of the 20 epoch values "
            "(4 dp). 1e-3: the recorded runs, test AUC from executions.tsv at full precision "
            "and validation AUC from early_ft_epochs.tsv, so a mean mixes 4 dp and full "
            "precision values (at most 0.00005 per value). Means in Decimal, rounded once for "
            "display. Top-1 counts as the same only when the sets of sources tied at the top "
            "are equal; tied tops are listed. " + gpu, "",
            "Inputs: " + ", ".join(f"{Path(p).name} {md5(p)}" for p in
                                   [a.executions, a.early, a.frozen_cells, *sorted(a.layers)])
            + ". Code: " + ", ".join(f"{Path(k).name} {v}" for k, v in MODULES.items()) + ".",
            "", "Checks passed: " + checks + "294 C4 logs, one per run of the grid, none outside "
            "it, each naming its run; early epoch test AUC equals executions for every run. "
            + fail, ""]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--executions", required=True)
    ap.add_argument("--early", required=True, help="benchmark_final/early_ft_epochs.tsv")
    ap.add_argument("--frozen-cells", required=True, help="benchmark_final/frozen_gold_cells.tsv")
    ap.add_argument("--layers", nargs="+", required=True, help="tg1_layerdiag7_kt_<target>.jsonl")
    ap.add_argument("--c4-logdir", required=True)
    ap.add_argument("--out", required=True, help="stem: <stem>_report.md, _values.tsv, "
                                                 "_rankings.tsv, _pairs.tsv")
    ap.add_argument("--no-pin", action="store_true",
                    help="tests only: skip the input pins and the RESULTS.md reproductions")
    a = ap.parse_args(argv)
    pinned = not a.no_pin
    check_code()
    out = Path(a.out)
    paths = {k: out.with_name(out.name + k)
             for k in ("_report.md", "_values.tsv", "_rankings.tsv", "_pairs.tsv")}
    if any(p.exists() for p in paths.values()):
        sys.exit(f"ABORT: an output of {out} exists; give a new --out")
    if pinned:
        for p, want in ((a.executions, c1.EXECUTIONS_MD5), (a.early, c1.EARLY_MD5),
                        (a.frozen_cells, FROZEN_MD5)):
            if md5(p) != want:
                sys.exit(f"ABORT: {p} md5 {md5(p)}, expected {want}")
    cells, _ = ee.load_gold(a.executions)
    gold, per_seed = pb.kt_gold(cells, list(TARGETS))
    for t in TARGETS:
        if sorted(gold[t]) != list(SOURCES) or any(
                sorted(v) != sorted((*SEEDS, *HALF2)) for v in per_seed[t].values()):
            sys.exit(f"ABORT: {t} gold is not the 7 sources at seeds {(*SEEDS, *HALF2)}")
    scores, _ = c1.load_scores(a.layers, pinned)
    early = c1.load_early(a.early, per_seed)
    frozen = frozen_rhos(a.frozen_cells)
    runs, failed = load_c4(a.c4_logdir)
    tab = table(runs, per_seed, early)

    rec_recs = rank_recs(scores, gold)
    rec_head = headline(rec_recs, frozen)
    if pinned:
        check_recorded(rec_recs, rec_head, frozen)

    noise = noise_ref(per_seed)
    l1, _ = outcome1(tab, noise)
    tuned, rate_of, notes = tuned_gold(tab)
    l2, _ = outcome2(tuned, rate_of, per_seed, noise, notes)
    tun_recs = rank_recs(scores, {t: {c: float(v) for c, v in tuned[t].items()} for t in TARGETS})
    tun_head = headline(tun_recs, frozen)
    l3, _ = outcome3(rec_head, tun_head)
    l4, pairs = outcome4(tun_recs, tuned, rate_of, tab)

    L = header(a, pinned, failed, gpu_note(a.executions)) + l1 + [""] + l2 + [""] + l3
    L += [""] + l4
    if failed:
        L += ["", "## Failed runs", ""] + [f"- {f['log']}: {f['reason']}" for f in failed]
    m_v = write_tsv(paths["_values.tsv"], value_rows(tab, runs, rate_of))
    m_r = write_tsv(paths["_rankings.tsv"],
                    [{"gold": "recorded", **r} for r in rec_recs]
                    + [{"gold": "tuned", **r} for r in tun_recs])
    pair_fields = ["target", "best", "best_rate", "pick", "pick_rate", "seeds", "wins",
                   "mean_diff", *(f"diff_seed{s}" for s in SEEDS)]
    m_p = write_tsv(paths["_pairs.tsv"], pairs, pair_fields)
    L += ["", f"Files: {paths['_values.tsv'].name} {m_v}, {paths['_rankings.tsv'].name} {m_r}, "
          f"{paths['_pairs.tsv'].name} {m_p}"]
    text = "\n".join(L) + "\n"
    if chr(0x2014) in text:
        sys.exit("ABORT: em dash in the report")
    paths["_report.md"].write_text(text)
    print(text)
    print(f"wrote {paths['_report.md'].name} md5 {md5(paths['_report.md'])}")


if __name__ == "__main__":
    main()
