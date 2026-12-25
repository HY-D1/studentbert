from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path

import torch

from analysis import evaluate_estimators as ee
from analysis import intervals as iv
from analysis import paperB_b9_nlp_lr_sweep as b9
from analysis import paperB_b9_pilot_gate as pg
from analysis import paperB_c1_skill_table as c1
from analysis import paperB_c4_lr_sweep as c4
from analysis import paperB_c4x_pilot_gate as gx
from analysis import paperB_stats as pb
from analysis import paperB_stats_b9 as d1
from analysis import paperB_stats_new as sn
from analysis import task4_evaluate as t4e
from analysis import warning_metrics as wm
from tools import c4_pilot_gate as kt
from tools.ft_rerun_gap_s2 import correct, q

PINNED = d1.PINNED | c4.DESIGN | gx.PINNED | {
    "analysis/paperB_c4x_pilot_gate.py": "c0191ed83f5c9796035b5937e314d0ed",
    "analysis/paperB_stats_b9.py": "97d489dc473349c5d55e04ed43124160"}
SECTIONS = {"14.11": "4cfe3495d34fa06ac6576fc927da1657", "14.20": "9efeae0c4d4339381e52226cd4246809",
            "14.25": "f404168c33784577fa355e4e0dda78eb", "14.26": "264af03fc4b81eb7a78768bf30bfb52b",
            "15.9": "423a647e68b29b72dd9e05ea3ad10a50"}
CORRECTED = "- c4_lr_sweep_v2_report.md: `"
NLP_RATES = (gx.NLP_NEW, *pg.RATES)
KT_RATES = (gx.KT_NEW, *c4.RATES)
EST = b9.EST
HEADLINE = ("rho_tuned", "top1", "regret", "gap")
RECORDED_PAIR = ("algebra2006", "src:junyi", "3e-4", "src:algebra2006", "3e-4")
SUMMARY_ROW = re.compile(r"\| .*tuned.* \| (?:hscore|logme) \| (?:21|30) \| .*")
OUT = "benchmark_final/paperB_c4x"
TITLE = "# Paper B C4 lower edge: {} (docs/paperB_c4_lower_edge_design.md)"


def section(results: str, number: str) -> list[str]:
    text = re.split(r"\n#{2,3} ", results.partition(f"\n### {number} ")[2])[0].rstrip()
    got = hashlib.md5(text.encode()).hexdigest()
    if got != SECTIONS[number]:
        sys.exit(f"ABORT: RESULTS.md {number} has md5 {got}, pinned {SECTIONS[number]}")
    return text.splitlines()


def corrected(recorded: list[str], later: list[str]) -> list[str]:
    new = [x.removeprefix(CORRECTED).removesuffix("`") for x in later if x.startswith(CORRECTED)]
    if not new:
        sys.exit("ABORT: RESULTS.md 15.9 has no corrected 14.11 row")
    replaced = [x.split(" | ")[:2] for x in new]
    return [x for x in recorded if x.split(" | ")[:2] not in replaced] + new


def reproduce(lines: list[str], recorded: list[str], where: str) -> str:
    rows = [x for x in lines if x.startswith(("| ", "- "))]
    missing = [x for x in rows if x not in recorded]
    if missing or not rows:
        sys.exit(f"ABORT: {len(missing)} of {len(rows)} three-rate lines are not in RESULTS.md {where}: {missing[:2]}")
    return f"{len(rows)} three-rate lines equal RESULTS.md {where}"


def settle(name: str, stops: list[pg.Stop], finished: bool) -> tuple[str, list[str]]:
    why, note = gx.history(name, stops, finished)
    if finished and why:
        sys.exit(f"ABORT: {name} finished after a script error that allows no rerun: {'; '.join(why)}")
    return "; ".join(why), note


def edge_reading(at_edge: int, total: int, rate: str) -> str:
    text = f"- Edge rule: {at_edge} of {total} choices are at {rate}, the new lowest rate, "
    if 2 * at_edge < total:
        return text + ("below one half: most choices lie inside the grid; the best rate may lie below it only for "
                       f"the {at_edge} at the edge.")
    return text + "one half or more: the best rate may still lie below the grid."


def gap_change(before: list[dict], after: list[dict]) -> dict[str, dict]:
    old = {(r["estimator"], r["setting"], r["seed"]): r[b9.GAP] for r in before}
    return {e: b9.summarize([{"group": r["group"], b9.GAP: r[b9.GAP] - old[(e, r["setting"], r["seed"])]}
                             for r in b9.of(after, e)], b9.GAP) for e in EST}


def change_table(change: dict[str, dict]) -> list[str]:
    return ["", "Change caused by the new rate: gap on the four-rate minus gap on the three-rate tuned gold.", "",
            "| estimator | four-rate minus three-rate gap | interval |", "|---|---|---|",
            *(f"| {e} | {pb.cell(s, '0.0001', True)} | {b9.spans(s)} |" for e, s in change.items())]


def reversed_gaps(gaps: dict[str, dict]) -> str:
    below = [e for e, s in gaps.items() if s["hi"] < 0]
    return f"- Reversed gaps on the four-rate gold (interval wholly below zero): {', '.join(below) or 'none'}."


def three_rate_rows(lines: list[str], tag: str) -> list[str]:
    return ["", "The three-rate rows of the summary table, recomputed:", "",
            *(x.replace(tag, "three-rate", 1) for x in lines if SUMMARY_ROW.fullmatch(x))]


def health(rate: str, failed: list[str], notes: list[str], seconds: float) -> list[str]:
    return [f"- Failed runs at {rate}: {len(failed)}{': ' + '; '.join(failed) if failed else ''}.",
            *(notes or ["- Runs finished on a resubmission after an OSError before training: none."]),
            f"- GPU time of the finished runs at {rate}: {q(seconds / 3600, 2)} hours."]


def kt_recorded(path: Path) -> dict:
    tab: dict = {t: {c: {r: {"test": {}, "val": {}, "log": {}} for r in KT_RATES} for c in c4.SOURCES}
                 for t in c4.TARGETS}
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    for r in rows:
        cell, s = tab[r["target"]][f"src:{r['source']}"][r["rate"]], int(r["seed"])
        cell["test"][s], cell["val"][s] = Decimal(r["test_auc"]), Decimal(r["best_val_auc"])
        cell["log"][s] = (r["log"], r["log_md5"])
    want = len(c4.TARGETS) * len(c4.SOURCES) * len(c4.RATES) * len(c4.SEEDS)
    if len(rows) != want or not all(c4.complete(x[r]) for by in tab.values() for x in by.values() for r in c4.RATES):
        sys.exit(f"ABORT: {path} holds {len(rows)} runs, not the {want} of the three-rate grid")
    return tab


def kt_problems(text: str, name: str, config: dict, target: str, source: str, seed: int) -> list[str]:
    log = kt.parse_log(text)
    out = []
    if f"run={name} " not in text:
        out.append(f"the log does not name {name}")
    if log["epochs"] != list(range(1, kt.EPOCHS + 1)) or not log["finite"] or log["traceback"]:
        out.append(f"not {kt.EPOCHS} epochs with finite values and no traceback")
    if gx.GPU not in text:
        out.append(f"the log does not name a {gx.GPU.partition('=')[2]}")
    got = (Path(str(config.get("processed_dir"))).name, config.get("seed"))
    if got != (target, seed):
        out.append(f"the checkpoint has target and seed {got}")
    return out + kt.config_fails(config | {"processed_dir": kt.TARGET, "seed": kt.SEED}, source, gx.KT_NEW)


def load_kt(logs: Path, ckpt_dir: Path, tab: dict) -> tuple[list[str], list[str], int]:
    names = {gx.kt_run_type(t, c4.short(c), s): (t, c, s) for t in c4.TARGETS for c in c4.SOURCES for s in c4.SEEDS}
    known = names.keys() | {gx.kt_rerun_type(x) for x in kt.SOURCES}
    extra = sorted(p.name for p in logs.glob("c4x_*.log") if p.stem.rpartition("_")[0] not in known)
    if extra:
        sys.exit(f"ABORT: {len(extra)} logs outside the grid, e.g. {extra[0]}")
    failed, notes, seconds = [], [], 0
    for run_type, (t, c, s) in names.items():
        log, stops = gx.kt_logs(logs, run_type)
        why, note = settle(run_type, stops, log is not None)
        notes += note
        text = log.read_text(errors="replace") if log else ""
        test = kt.parse_log(text)["test_auc"]
        if test is None or test != test:
            failed.append(f"{run_type} ({why or 'no test AUC'})")
            continue
        name = f"edubert_{t}_{run_type}"
        config = torch.load(ckpt_dir / f"{name}_best.pt", map_location="cpu", weights_only=True)["config"]
        bad = kt_problems(text, name, config, t, c4.short(c), s)
        if bad:
            sys.exit(f"ABORT: {run_type}: {'; '.join(bad)}")
        got, cell = gx.kt_values(text), tab[t][c][gx.KT_NEW]
        cell["test"][s], cell["val"][s] = got["test AUC"], got["best validation AUC"]
        cell["log"][s] = (log.name, pg.md5(log))
        seconds += int(gx.SECONDS.search(text)[1])
    return failed, notes, seconds


def kt_choose(val: dict[str, Decimal]) -> tuple[str, list[str]]:
    top = [r for r in KT_RATES if r in val and val[r] == max(val.values())]
    return (c4.REC if c4.REC in top else top[0]), top


def kt_tune(tab: dict) -> tuple[dict, dict, list[str]]:
    gold: dict = {t: {} for t in c4.TARGETS}
    rate_of: dict = {t: {} for t in c4.TARGETS}
    ties = []
    for t in c4.TARGETS:
        for c in c4.SOURCES:
            cells = tab[t][c]
            rate, top = kt_choose({r: c4.mean3(cells[r]["val"]) for r in KT_RATES if c4.complete(cells[r])})
            rate_of[t][c], gold[t][c] = rate, c4.mean3(cells[rate]["test"])
            if len(top) > 1:
                ties.append(f"{t} {c4.short(c)}: {', '.join(top)}, {rate} chosen")
    return gold, rate_of, ties


def kt_row(first: str, found: dict, noise: dict) -> str:
    tops = " | ".join(", ".join(map(c4.short, found[k])) for k in ("top_a", "top_b"))
    return (f"| {first} | {tops} | {b9.stats_cells(found)} | {pb.q(noise['tau'], sign=True)} | "
            f"{b9.yes(c4.changes(found, noise))} |")


def kt_changed(what: str, state: dict[str, bool]) -> str:
    hit = [t for t, x in state.items() if x]
    return f"- Ranking changes {what}: {len(hit)} of {len(state)} targets ({', '.join(hit) or 'none'})."


def kt_outcome1(tab: dict, noise: dict) -> list[str]:
    out = [f"## Outcome 1: rankings at {gx.KT_NEW} against {c4.REC} (three-seed means, seeds 42, 1, 2)", "",
           f"| target | top-1 at {gx.KT_NEW} | top-1 at {c4.REC} | Kendall tau-b | Spearman | same top-1 | "
           "seed-noise tau-b (42 1 2 vs 3 4 5) | ranking changes |", "|---|---|---|---|---|---|---|---|"]
    state = {}
    for t in c4.TARGETS:
        if not all(c4.complete(tab[t][c][gx.KT_NEW]) for c in c4.SOURCES):
            out.append(f"| {t} | not computed, a failed seed | | | | | | |")
            continue
        new, ref = ({c: c4.mean3(tab[t][c][r]["test"]) for c in c4.SOURCES} for r in (gx.KT_NEW, c4.REC))
        found = c4.compare(new, ref)
        state[t] = c4.changes(found, noise[t])
        out.append(kt_row(t, found, noise[t]))
    return [*out, "", kt_changed(f"at {gx.KT_NEW}", state), ""]


def kt_outcome2(gold: dict, rate_of: dict, ties: list[str], three: dict, six: dict, noise: dict) -> list[str]:
    out = ["## Outcome 2: four-rate tuned gold (rate chosen per source on three-seed mean best-epoch validation AUC) "
           "against the recorded six-seed gold", "",
           f"| target | rates chosen ({' / '.join(KT_RATES)}) | top-1 tuned | top-1 recorded | Kendall tau-b | "
           "Spearman | same top-1 | seed-noise tau-b | ranking changes |", "|---|---|---|---|---|---|---|---|---|"]
    state, total = {}, Counter()
    for t in c4.TARGETS:
        found, n = c4.compare(gold[t], six[t]), Counter(rate_of[t].values())
        total.update(n)
        state[t] = c4.changes(found, noise[t])
        out.append(kt_row(f"{t} | {' / '.join(str(n[r]) for r in KT_RATES)}", found, noise[t]))
    out += ["", f"- Choices, all {total.total()}: {', '.join(f'{r} {total[r]}' for r in KT_RATES)}.",
            kt_changed("for the four-rate tuned gold", state), f"- Validation ties: {'; '.join(ties) or 'none'}.",
            edge_reading(total[gx.KT_NEW], total.total(), gx.KT_NEW), "",
            "Four-rate against three-rate tuned ranking (the change rule is not applied):", "",
            "| target | top-1 four-rate | top-1 three-rate | Kendall tau-b | Spearman | same top-1 |",
            "|---|---|---|---|---|---|"]
    for t in c4.TARGETS:
        found = c4.compare(gold[t], three[t])
        tops = " | ".join(", ".join(map(c4.short, found[k])) for k in ("top_a", "top_b"))
        out.append(f"| {t} | {tops} | {b9.stats_cells(found)} |")
    return [*out, ""]


def kt_gap_reading(four: dict, change: dict) -> str:
    if four["lo"] > 0:
        text = "the fixed recipe does not drive the gap on the longer grid either"
    else:
        text = "the gap depends on the rate" if c4.excludes_zero(change) else "not settled"
    return text + ("; reversed gap (interval wholly below zero)." if four["hi"] < 0 else ".")


def kt_gaps(head: dict, frozen: dict) -> list[dict]:
    return [{"estimator": e, "setting": t, "seed": 0, "group": t, b9.GAP: frozen[t][e]["frozen"] - head[e]["per_t"][t]}
            for e in EST for t in c4.TARGETS]


def kt_outcome3(rec: dict, three: dict, four: dict, frozen: dict) -> list[str]:
    out = ["## Outcome 3: headline numbers (21 rankings per estimator; rank-correlation gap per target, 7)", "",
           "Each cell: value [95% equal-tail cluster-bootstrap interval over targets]; leave-one-target-out range. "
           "The last column reads the four-rate interval.", "",
           "| estimator | quantity | recorded gold | three-rate tuned | four-rate tuned | interval |",
           "|---|---|---|---|---|---|"]
    for e in EST:
        for k in HEADLINE:
            cells = [(f"{h[e]['top1_count']}: " if k == "top1" else "") + pb.cell(h[e][k], c4.PLACES, c4.SIGNED[k])
                     for h in (rec, three, four)]
            out.append(f"| {e} | {k} | {' | '.join(cells)} | {b9.spans(four[e][k]) if c4.SIGNED[k] else ''} |")
    change = gap_change(kt_gaps(three, frozen), kt_gaps(four, frozen))
    return [*out, *change_table(change), "", reversed_gaps({e: four[e]["gap"] for e in EST}),
            f"- Gap rule (H-score): {kt_gap_reading(four['hscore']['gap'], change['hscore'])}",
            f"- What the C4 design's rule gives: {c4.outcome3(rec, four)[0][-1].partition(': ')[2]}", ""]


def kt_d1(unit: str, tab: dict, rate_of: dict, recs: list[dict]) -> list[str]:
    ranked = [{**r, "seed": str(r["seed"]), "gold": "tuned"} for r in recs]
    per_seed = {t: {c4.short(c): {str(s): float(v) for s, v in tab[t][c][rate_of[t][c]]["test"].items()}
                    for c in c4.SOURCES} for t in c4.TARGETS}
    rows = [{**r, "regret": 0.0} if r["regret"] <= sn.TOL["KT"] else r
            for r in sn.kt_d1("C4", unit, per_seed, sn.kt_picks(ranked))]
    sn.c4_check(rows, ranked)
    summary = sn.d1_summary(rows, {("C4", unit): per_seed})
    return sn.report(rows, summary, [], []).partition("\n### D3 context")[0].strip().splitlines()


def kt_outcome5(recs: list[dict], gold: dict, rate_of: dict, tab: dict) -> list[str]:
    lines, pairs = c4.outcome4(recs, gold, rate_of, tab)
    out = ["## Outcome 5: the two failure targets on the four-rate tuned gold", "",
           "| target | H-score picks (seeds 42, 1, 2) | tuned best (rate) | pick (rate) | best minus pick | per seed "
           "(42, 1, 2) | best ahead | label |", "|---|---|---|---|---|---|---|---|"]
    for t in c4.FAILS:
        first = " | ".join(next(x for x in lines if x.startswith(f"| {t} | ")).split(" | ")[:3])
        mine = [p for p in pairs if p["target"] == t]
        if not mine:
            out.append(f"{first} | | | | | not a failure: every pick equals the tuned best |")
        for p in mine:
            if tuple(p[k] for k in ("target", "best", "best_rate", "pick", "pick_rate")) == RECORDED_PAIR:
                label = "near-tie, the label of 14.11 (learner bootstrap [-0.0001, +0.0040])"
            elif p["wins"] < c4.WINS_NEEDED:
                label = "near-tie"
            else:
                label = "open: a learner bootstrap would be needed, and this design has none"
            per = " ".join(c4.dq(p[f"diff_seed{s}"], True) for s in c4.SEEDS)
            out.append(f"{first} | {c4.short(p['pick'])} ({p['pick_rate']}) | {c4.dq(p['mean_diff'], True)} | {per} | "
                       f"{p['wins']}/{len(c4.SEEDS)} | {label} |")
    return [*out, ""]


def kt_values(tab: dict, three: dict, four: dict) -> list[dict]:
    return [{"target": t, "source": c4.short(c), "rate": r, "seed": s, "test_auc": tab[t][c][r]["test"].get(s, ""),
             "best_val_auc": tab[t][c][r]["val"].get(s, ""), "three_rate_choice": int(three[t][c] == r),
             "four_rate_choice": int(four[t][c] == r),
             **dict(zip(("log", "log_md5"), tab[t][c][r]["log"].get(s, ("", "")), strict=True))}
            for t in c4.TARGETS for c in c4.SOURCES for r in KT_RATES for s in c4.SEEDS]


def knowledge_tracing(a: argparse.Namespace, results: str) -> tuple[list[str], list[str], list[dict]]:
    wm.cluster_ci = lambda recs, key, metric: iv.cluster_ci(recs, key, metric, wm.BOOTS)[:2]
    gold, per_seed = pb.kt_gold(ee.load_gold(a.executions)[0], list(c4.TARGETS))
    scores, _ = c1.load_scores(a.layers, True)
    frozen = c4.frozen_rhos(a.frozen_cells)
    tab = kt_recorded(Path(a.values))
    if any(tab[t][c][c4.REC]["test"][s] != Decimal(repr(per_seed[t][c][s])) for t in c4.TARGETS for c in c4.SOURCES
           for s in c4.SEEDS):
        sys.exit(f"ABORT: the {c4.REC} test AUCs of {a.values} are not those of {a.executions}")
    noise = c4.noise_ref(per_seed)

    def ranked(by_target: dict) -> tuple[list[dict], dict]:
        recs = c4.rank_recs(scores, {t: {c: float(v) for c, v in x.items()} for t, x in by_target.items()})
        return recs, c4.headline(recs, frozen)

    rec_head = ranked(gold)[1]
    gold3, rate3, ties3 = c4.tuned_gold(tab)
    recs3, head3 = ranked(gold3)
    lines3 = [*c4.outcome2(gold3, rate3, per_seed, noise, ties3)[0], *c4.outcome3(rec_head, head3)[0]]
    d1_3 = kt_d1("tuned gold", tab, rate3, recs3)
    checks = [reproduce(lines3, corrected(section(results, "14.11"), section(results, "15.9")),
                        "14.11 with the 15.9 intervals"), reproduce(d1_3, section(results, "14.20"), "14.20")]
    failed, notes, seconds = load_kt(Path(a.logs), Path(a.ckpt_dir), tab)
    gold4, rate4, ties4 = kt_tune(tab)
    recs4, head4 = ranked(gold4)
    six = {t: {c: c4.ft.mean(Decimal(repr(v)) for v in x.values()) for c, x in by.items()} for t, by in per_seed.items()}
    lines = [f"{len(c4.TARGETS)} targets x {len(c4.SOURCES)} sources x seeds 42, 1, 2 at {gx.KT_NEW}, beside the "
             "recorded rates. Test AUC and best-epoch validation AUC of the new runs are the 4 dp log values. "
             f"Intervals: {wm.BOOTS} resamples of the targets, random.Random(0), equal-tail 95%.", "",
             *kt_outcome1(tab, noise), *kt_outcome2(gold4, rate4, ties4, gold3, six, noise),
             *kt_outcome3(rec_head, head3, head4, frozen), "## Outcome 4: failure size on the four-rate tuned gold", "",
             *kt_d1("four-rate tuned gold", tab, rate4, recs4), *three_rate_rows(d1_3, "tuned gold"), "",
             *kt_outcome5(recs4, gold4, rate4, tab), "## Outcome 6: run health", "",
             *health(gx.KT_NEW, failed, notes, seconds), ""]
    return lines, checks, kt_values(tab, rate3, rate4)


def load_nlp(t4: Path) -> tuple[dict, list[str], list[str]]:
    known = gx.NLP_GRID.keys() | gx.NLP_RERUNS.keys()
    extra = sorted(x for p in t4.glob("b9x_*/*/*.json") if (x := p.relative_to(t4).as_posix()) not in known)
    if extra:
        sys.exit(f"ABORT: {len(extra)} runs outside the grid, e.g. {extra[0]}")
    stops = gx.read_stops(t4)
    for name, found in stops.items():
        if any(x.kind == "determinism error" for x in found):
            sys.exit(f"ABORT: {name}: determinism error; the campaign needs an amendment")
    runs = pg.load_runs(t4, gx.NLP_GRID, stops)
    done, failed, notes = {}, [], []
    for name, c in gx.NLP_GRID.items():
        finished = not isinstance(runs[name], pg.Stop)
        why, note = settle(name, stops.get(name, []), finished)
        notes += note
        if not finished:
            failed.append(f"{name} ({why})")
            continue
        bad = gx.nlp_problems(runs[name], gx.recorded_run(t4, c), c)
        if bad:
            sys.exit(f"ABORT: {name}: {'; '.join(bad)}")
        done[c] = runs[name]
    return done, failed, notes


def nlp_golds(values: dict, collapsed: set, rates: tuple[str, ...], scores: dict, published: dict, results: Path) -> dict:
    b9.RATES = rates
    fixed = b9.at_rate(values, b9.REF, b9.SEEDS)
    noise = b9.compare_all(fixed, b9.at_rate(values, b9.REF, b9.NOISE_SEEDS))
    recs_a = b9.rankings(scores, published, {s: {m: published[s][m]["tuned"] for m in b9.MODELS} for s in b9.SETTINGS})
    tuned = {s: {m: b9.tune(values[s][m]) for m in b9.MODELS} for s in b9.SETTINGS}
    gold = b9.tuned_gold(tuned)
    cells, _ = d1.golds(values)
    rows = [r for g in d1.GOLDS for r in d1.d1_rows(g, cells[g], scores, collapsed)]
    return {"fixed": fixed, "noise": noise, "tuned": tuned, "gold": gold,
            "recs": b9.rankings(scores, published, b9.run_gold(gold)),
            "outcome2": b9.outcome2(values, tuned, gold, fixed, noise),
            "outcome3": b9.outcome3(scores, published, recs_a, fixed, gold),
            "d1": d1.report(rows, d1.summaries(rows, cells), d1.rows_141(results))}


def nlp_choices(tuned: dict, three: dict, four: dict) -> list[str]:
    out = ["| task | leave-one-seed-out choices | in-sample choices |", "|---|---|---|"]
    for t in pg.TASKS:
        done = [x for s in b9.SETTINGS if s[0] == t for x in tuned[s].values()]
        out.append(f"| {t} | {b9.rate_counts([r for x in done for r in x.picks])} | "
                   f"{b9.rate_counts([x.in_sample for x in done])} |")
    picks = [r for by in tuned.values() for x in by.values() for r in x.picks]
    out += ["", edge_reading(picks.count(gx.NLP_NEW), len(picks), gx.NLP_NEW), "",
            "Four-rate against three-rate tuned ranking (the change rule is not applied):", "",
            "| setting | top-1 four-rate | top-1 three-rate | Kendall tau-b | Spearman | same top-1 |",
            "|---|---|---|---|---|---|"]
    for s, found in b9.compare_all(four, three).items():
        out.append(f"| {b9.label(s)} | {b9.names(found['top_a'])} | {b9.names(found['top_b'])} | "
                   f"{b9.stats_cells(found)} |")
    return [*out, ""]


def nlp_health(done: dict, failed: list[str], notes: list[str]) -> list[str]:
    def share(settings: tuple) -> str:
        hit = [b9.collapsed(x) for c, x in done.items() if (c.task, c.pooling) in settings]
        return f"{sum(hit)} of {len(hit)}"

    return ["## Outcome 6: run health", "",
            f"Runs at {gx.NLP_NEW} with a validation accuracy after epoch {pg.EPOCHS} at or below val_majority. At a low "
            "rate such a run may be undertrained rather than collapsed. They stay in every outcome.", "",
            "| setting | at or below the majority class |", "|---|---|",
            *(f"| {b9.label(s)} | {share((s,))} |" for s in b9.SETTINGS), f"| all | {share(b9.SETTINGS)} |", "",
            *health(gx.NLP_NEW, failed, notes, sum(x["total_s"] for x in done.values())), ""]


def nlp_values(done: dict) -> list[dict]:
    return [{**c._asdict(), **(
        {"correct": correct(x, x["epochs"][pg.EPOCHS - 1]), "n_val": x["n_val"], "val_majority": x["val_majority"],
         "collapsed": int(b9.collapsed(x)), "status": "finished"} if (x := done.get(c)) else
        dict.fromkeys(("correct", "n_val", "val_majority", "collapsed"), "") | {"status": "failed"})}
        for c in gx.NLP_GRID.values()]


def nlp(a: argparse.Namespace, results: str) -> tuple[list[str], list[str], list[dict]]:
    b9.RATES = pg.RATES
    values, collapsed = d1.load_values(Path(a.values))
    scores, published = t4e.load_scores(a.scores), t4e.load_gold(Path(a.gold))
    three = nlp_golds(values, collapsed, pg.RATES, scores, published, Path(a.results))
    checks = [reproduce([*three["outcome2"], *three["outcome3"]], section(results, "14.25"), "14.25"),
              reproduce(three["d1"], section(results, "14.26"), "14.26")]
    done, failed, notes = load_nlp(Path(a.t4))
    longer = {s: {m: {gx.NLP_NEW: {}} | by for m, by in x.items()} for s, x in values.items()}
    for c, x in done.items():
        longer[(c.task, c.pooling)][c.model][c.rate][c.seed] = b9.value(x, str(c))
    four = nlp_golds(longer, collapsed | {c for c, x in done.items() if b9.collapsed(x)}, NLP_RATES, scores, published,
                     Path(a.results))
    found = b9.compare_all(b9.at_rate(longer, gx.NLP_NEW, b9.SEEDS), four["fixed"])
    lines = [f"7 encoders x 10 settings x seeds 42, 1, 2 at {gx.NLP_NEW}, beside the recorded rates. Value: validation "
             f"accuracy after epoch {pg.EPOCHS} in points. Intervals: {b9.BOOTS} resamples of the tasks, "
             "random.Random(0), equal-tail 95%. \"tuned\" and \"(c)\" below are the four-rate gold unless a row says "
             "three-rate.", "", f"## Outcome 1: rankings at {gx.NLP_NEW} against {b9.REF} (three-seed means, seeds 42, "
             "1, 2)", "", *b9.CHANGE_HEAD, *b9.change_rows(gx.NLP_NEW, found, four["noise"]), "",
             b9.change_count(f"at {gx.NLP_NEW}", found, four["noise"]), "",
             *four["outcome2"], *nlp_choices(four["tuned"], three["gold"], four["gold"]), *four["outcome3"],
             "The three-rate rows of the headline table, recomputed:", "",
             *(x.replace("(c) tuned", "three-rate", 1) for x in three["outcome3"] if x.startswith("| (c) tuned |")),
             *change_table(gap_change(three["recs"], four["recs"])), "",
             reversed_gaps({e: b9.summarize(b9.of(four["recs"], e), b9.GAP) for e in EST}), "",
             "## Outcome 4: failure size on the four-rate tuned gold", "", *four["d1"],
             *three_rate_rows(three["d1"], "(c) tuned"), "", *nlp_health(done, failed, notes)]
    return lines, checks, nlp_values(done)


def gate_lines(path: Path) -> list[str]:
    lines = path.read_text().splitlines()
    if not any(x.startswith("GATE: pass") for x in lines):
        sys.exit(f"ABORT: {path} has no line \"GATE: pass\"")
    return [f"Pilot gate ({path.name} {pg.md5(path)}):", "",
            *(f"- {x.removeprefix('- ')}" for x in lines if x.startswith(("- Rerun minus recorded", "GATE: ")))]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="C4 lower-edge report (docs/paperB_c4_lower_edge_design.md)")
    ap.add_argument("benchmark", choices=("nlp", "kt"))
    ap.add_argument("--values", help="recorded three-rate values; default: the file of 14.11 or 14.25")
    ap.add_argument("--t4", default=pg.T4)
    ap.add_argument("--scores", default=f"{pg.T4}/task4_scores.jsonl")
    ap.add_argument("--gold", default=str(t4e.GOLD))
    ap.add_argument("--logs", default="c4x_logs")
    ap.add_argument("--ckpt_dir", default="../checkpoints")
    ap.add_argument("--executions", default="benchmark_final/executions.tsv")
    ap.add_argument("--frozen_cells", default="benchmark_final/frozen_gold_cells.tsv")
    ap.add_argument("--layers", nargs="+", default=[f"tg1_layerdiag7_kt_{t}.jsonl" for t in c4.TARGETS])
    ap.add_argument("--results", default="RESULTS.md")
    ap.add_argument("--gate", help=f"default {OUT}/pilot_gate_<benchmark>.md")
    ap.add_argument("--out", help=f"default {OUT}/lower_edge_<benchmark>.md")
    ap.add_argument("--code_root", default=".")
    a = ap.parse_args(argv)
    out = Path(a.out or f"{OUT}/lower_edge_{a.benchmark}.md")
    tsv = out.with_name(out.stem + "_values.tsv")
    for p in (out, tsv):
        if p.exists():
            sys.exit(f"ABORT: {p} exists; write to a new --out")
    if a.benchmark == "nlp":
        a.values = a.values or "benchmark_final/paperB_b9/nlp_lr_sweep_values.tsv"
        title, run = "NLP", nlp
        inputs = {Path(a.values): d1.VALUES_MD5, Path(a.scores): b9.SCORES_MD5, Path(a.gold): b9.GOLD_MD5}
    else:
        a.values = a.values or "benchmark_final/c4_lr_sweep_values.tsv"
        title, run = "knowledge tracing", knowledge_tracing
        inputs = {Path(a.values): gx.KT_VALUES_MD5, Path(a.executions): c1.EXECUTIONS_MD5,
                  Path(a.frozen_cells): c4.FROZEN_MD5}
    pg.check_pins({Path(a.code_root) / k: v for k, v in PINNED.items()} | inputs)
    gate = gate_lines(Path(a.gate or f"{OUT}/pilot_gate_{a.benchmark}.md"))
    lines, checks, rows = run(a, Path(a.results).read_text())
    if a.benchmark == "kt":
        inputs |= {Path(p): pg.md5(Path(p)) for p in a.layers}
    out.parent.mkdir(parents=True, exist_ok=True)
    pins = {p.name: v for p, v in inputs.items()} | {f"RESULTS.md {k}": v for k, v in SECTIONS.items()} | PINNED
    text = "\n".join([TITLE.format(title), "", "Inputs and code (md5): " + ", ".join(f"{k} {v}" for k, v in pins.items())
                      + ".", "", f"Checks passed: {'; '.join(checks)}; every finished new run has its rate, settings and "
                      "GPU type.", "", *gate, "", *lines, f"Files: {tsv.name} {c4.write_tsv(tsv, rows)}", ""])
    out.write_text(text)
    print(text)
    print(f"wrote {out} md5 {pg.md5(out)}")


if __name__ == "__main__":
    main()
