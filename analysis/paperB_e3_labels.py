from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

try:
    from analysis.paperB_stats import check_quotes, md5
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from analysis.paperB_stats import check_quotes, md5

CLASSES = ("pre-specified", "designed before the run", "descriptive", "retrospective", "post hoc")
FIRST = 8
CORRECTIONS = ("15.1", "15.6", "15.9")
E3_SECTIONS = ("14.6", "14.17")
HEADER = "| section | part | class | pre-specified | evidence in RESULTS.md |"

ROWS = [
    ("14.8", "own-reset fine-tunes, outcomes 1 to 3 and survival rules", "pre-specified",
     "5c09bde) fixed the treatment, the pilot gate, the three outcomes and both survival rules "
     "before any"),
    ("14.8", "estimator-side reset scores (runs of 2026-10-08)", "retrospective",
     "that predate the design; they were reused rather than rerun, had entered 12.13 as a "
     "feature, and had"),
    ("14.8", "failure-rule and lead readings left open by the design",
     "designed before the run (fixed in the script, no docs/ file)",
     "script before the run and are stated in the report: the failure rule uses an estimator's "
     "mean regret"),
    ("14.8", "corrections to the section 14 test md5 and the 12.20 rounding", "descriptive",
     "No count, rule or decision changes; 14.4 already prints the values by the rule, and text "
     "quoting the"),
    ("14.9", "frozen reference and F1 on the estimators' rankings (outcomes 1 to 4)",
     "descriptive",
     "then the analysis. Evidence class: descriptive (no new data, compute or tuned threshold), "
     "with the"),
    ("14.9", "comparison rule verdict on the bound claim",
     "retrospective (rule fixed in the docs/ design before any per-seed reference number)",
     "comparison rule fixed before any per-seed reference number existed. The 7 frozen_gold_kt "
     "jsonl files"),
    ("14.10", "rule, early-leader, successive-halving, override and abstention rows (from 12.27)",
     "descriptive",
     "including the point values of the rule and the early leader at epoch 3, were known from "
     "12.27 when"),
    ("14.10", "Hyperband rows, paired differences, agreement diagnostic and verdict",
     "retrospective (verdict rule fixed in the docs/ design before these numbers)",
     "retrospective (no new runs), with the verdict rule fixed before the Hyperband and "
     "paired-difference"),
    ("14.11", "runs with the amendment 1 pilot, outcomes 1 to 4 and reading rule",
     "pre-specified",
     "rule before any C4 code or run existed; docs/paperB_c4_lr_sweep_amendment1.md (commit "
     "a77d781, with"),
    ("14.11", "amendment 2: value sources, tie rule, intervals, outcome 4 rule and bootstrap",
     "pre-specified (amendment after the runs finished, before any C4 AUC was read except the "
     "pilot range)",
     "docs/paperB_c4_lr_sweep_amendment2.md (commit 32d73f4, 2026-12-07, after the 294 runs "
     "finished)"),
    ("14.12", "layer-mean features, outcomes 1 to 5 and reading rule", "pre-specified",
     "Evidence class: pre-specified. Features: knowledge tracing scores the 6 encoder layers of "
     "each"),
    ("14.13", "D6 readouts and E2 MLP reference, outcomes 1 to 5 and reading rule",
     "pre-specified",
     "and the reading rule and was committed before the D6 code (commit 69f8e2e). The readout "
     "script, the"),
    ("14.13", "amendment 1: reproduction tolerances",
     "pre-specified (amendment after the first run stopped, before any outcome was computed; "
     "per-record test AUCs were in the existing job logs)",
     "written after the first run stopped and before any outcome was computed; the readout job "
     "logs, which"),
    ("14.14", "hypotheses H1 and H2, outcomes 1 to 5 and reading", "pre-specified",
     "class: pre-specified for outcomes 1 to 5 and the reading. Definitions in"),
    ("14.14", "BatchNorm momentum amendment",
     "pre-specified (amendment after the 12-run pilot, before the main runs)",
     "fixed implementation details before any fine-tuning run. After the 12-run pilot and before "
     "the main"),
    ("14.14", "post-hoc diagnostics (11-model zoo, seed spread, golds below the frozen reference, "
     "single-seed estimation part)", "post hoc",
     "#### C6 post-hoc diagnostics (not pre-specified)"),
    ("14.15", "five added estimators (amendments 1 and 2 before any score), outcomes 1 to 5 and "
     "reading", "pre-specified",
     "computed; it then ran once on the cluster (job 12715032). Evidence class: pre-specified for "
     "outcomes"),
    ("14.15", "amendment 3: LEAD settings and analysis details",
     "pre-specified (amendment after four estimators' scores existed, before any LEAD score or "
     "correlation with a gold)",
     "and the analysis details; it was written after the SFDA, PED, TransRate and GBC scores "
     "existed"),
    ("14.15", "LEAD diagnostics", "descriptive",
     "1 to 5 and the reading; the LEAD diagnostics are descriptive. Definitions in"),
    ("14.16", "knowledge-tracing regimes, outcomes 1 to 3 and reading rule", "pre-specified",
     "committed before any C5 code or run, fixed the hypothesis (the shift grows with depth: "
     "probe < last"),
    ("14.16", "tolerance fix of the reading rule after the first analysis run",
     "post hoc (correction; changes only the gap_logme verdict)",
     "post hoc: made after the first run's verdicts were seen"),
    ("14.16", "the analysis script's reading of the design (directions, zero, LP-FT minus P)",
     "designed before the run (fixed in the script after the training runs, pilot AUCs seen; no "
     "docs/ file)",
     "Fixed in the analysis script before the analysis was first run (after the C5 training runs "
     "ended;"),
    ("15.1", "cross-check corrections of 12.3 to 14.10 (signs, ties, intervals)",
     "post hoc (correction)",
     "Task: the Paper B items of the cross-check (sections 12.3 to 12.21, 13, 14). Evidence class: "
     "post"),
    ("15.6", "multiple-comparison note on PB-12 (14.10)", "post hoc",
     "Task: the PB-12 question of 15.5. Evidence class: post hoc, read from RESULTS.md 14.10,"),
    ("15.9", "equal-tail interval recompute (14.2, 14.5, 14.11 to 14.13)",
     "post hoc (correction, descriptive)",
     "line 65) does the same. The lower end is unaffected. Evidence class: post hoc correction,"),
]


def base(cls: str) -> str:
    return cls.split(" (")[0]


def key(section: str) -> tuple[int, ...]:
    return tuple(int(x) for x in section.split("."))


def blocks(text: str) -> list[str]:
    return [b for b in re.split(r"^(?=#{2,3} )", text, flags=re.M)
            if not any(b.startswith(f"### {s} E3. ") for s in E3_SECTIONS)]


def sections(text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for block in blocks(text):
        m = re.match(r"### (14\.(\d+)|15\.\d+) ", block)
        if m and (m[1] in CORRECTIONS or (m[2] and int(m[2]) >= FIRST)):
            if m[1] in found:
                sys.exit(f"ABORT: RESULTS.md holds section {m[1]} twice")
            found[m[1]] = block
    return found


def check(text: str, rows: list[tuple[str, str, str, str]]) -> None:
    for s, part, cls, quote in rows:
        if base(cls) not in CLASSES:
            sys.exit(f"ABORT: {s} {part}: class {cls!r} is not one of {CLASSES}")
        if any(c in x for x in (s, part, cls, quote) for c in "|\t\n"):
            sys.exit(f"ABORT: {s} {part}: a field holds | or a tab or a newline")
    check_quotes("".join(blocks(text)), [r[3] for r in rows])
    found = sections(text)
    missing = sorted(set(found) - {r[0] for r in rows}, key=key)
    if missing:
        sys.exit(f"ABORT: Paper B sections without a row: {', '.join(missing)}")
    for s, part, _, quote in rows:
        if quote not in found.get(s, ""):
            sys.exit(f"ABORT: {s} {part}: the quote is not inside section {s} of RESULTS.md")


def summary(rows: list[tuple[str, str, str, str]]) -> str:
    n = {c: sum(base(r[2]) == c for r in rows) for c in CLASSES}
    amended = sum(base(r[2]) == "pre-specified" and "amendment" in r[2] for r in rows)
    return (f"_Read: {len(rows)} rows over {len({r[0] for r in rows})} sections: pre-specified "
            f"{n['pre-specified']} (amendments {amended}, each with its timing in the class), "
            f"designed before the run {n['designed before the run']}, descriptive "
            f"{n['descriptive']}, retrospective {n['retrospective']}, post hoc {n['post hoc']}._")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Paper B task E3 labels for sections 14.8 onward")
    ap.add_argument("--results", required=True, help="RESULTS.md")
    ap.add_argument("--out", required=True, help="prefix: writes <out>_report.md and <out>.tsv")
    a = ap.parse_args(argv)
    out = Path(a.out)
    rp, tp = out.with_name(out.name + "_report.md"), out.with_name(out.name + ".tsv")
    for p in (rp, tp):
        if p.exists():
            sys.exit(f"ABORT: {p} exists; choose a new --out")
    text = Path(a.results).read_text()
    check(text, ROWS)
    table = [(s, part, cls, "yes" if base(cls) == "pre-specified" else "no", quote)
             for s, part, cls, quote in ROWS]
    tp.write_text("\n".join("\t".join(r) for r in
                            [("section", "part", "class", "pre_specified", "evidence"), *table])
                  + "\n")
    secs = sorted({r[0] for r in ROWS}, key=key)
    L = [f"# E3. Pre-specified against exploratory analyses (Paper B sections {', '.join(secs)})",
         "", "Classes of the E3 part of docs/paperB_stats_design.md, as used in RESULTS.md 14.6 and "
         "extended to these sections by docs/paperB_stats_amendment_e3_sections14.md; "
         "each row's evidence occurs exactly once in RESULTS.md outside the E3 tables (14.6, "
         "14.17) and lies inside its section. "
         f"Input: {Path(a.results).name} {md5(a.results)}.", "", HEADER, "|---|---|---|---|---|"]
    L += [f"| {s} | {part} | {cls} | {pre} | \"{quote}\" |" for s, part, cls, pre, quote in table]
    L += ["", summary(ROWS), "", f"Files: {tp.name} {md5(tp)}."]
    rp.write_text("\n".join(L) + "\n")
    print(f"wrote {rp} md5 {md5(rp)}; {tp} md5 {md5(tp)}; {len(ROWS)} rows")


if __name__ == "__main__":
    main()
