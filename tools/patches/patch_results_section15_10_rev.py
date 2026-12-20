from __future__ import annotations

import argparse
import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "cd02961f9106510a4596988719c01f34"
LAST = "### 15.9 Equal-tail bootstrap intervals (sections 14.2, 14.5, 14.11 to 14.13)"
HEAD = ("### 15.10 Older NLP bootstrap intervals rechecked (12.16, 12.18, 12.19, 12.29); two "
        "method notes (1, 6)")
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
FORM = {"nlp_option1_supplement.cluster_boot": "min", "phase2_eval.boot": "min",
        "phase2_supplement.cluster_ci": "boots", "phase3_eval.diff_ci": "boots",
        "nlp_budget_extension.paired_boot": "minus1"}
DIFFER = {"ci_v2_nlp_12739937.log": 1, "ci_v2_p23_12739951.log": 92, "ci_v2_budget_12739907.log": 2}
HOOKS = {
    "ci_v2_nlp_12739937.log": (10, {"nlp_option1_supplement.cluster_boot": 10}, 19766, 20000),
    "ci_v2_p23_12739951.log": (92, {"phase2_eval.boot": 50, "phase2_supplement.cluster_ci": 24,
                                    "phase3_eval.diff_ci": 18}, 20000, 20000),
    "ci_v2_budget_12739907.log": (4, {"nlp_budget_extension.paired_boot": 4}, 9998, 10000),
}
OWN = {"12.16", "12.18", "12.19", "12.29", "15.9", "15.10", "1", "6", "2", "0.025", "0.975",
       "106", "10", "92", "4", "50", "24", "18", "40", "95", "26"}

CODE = [
    (Path("analysis/ci_recompute_v2.py"), "b460b8464e64b9ae8d17d7c61a22074e"),
    (Path("tests/test_ci_recompute_v2.py"), "2e0dc4bbdd27d9ecac15f99f55577437"),
    (Path("analysis/intervals.py"), "967f98569941d0c66223244dd6698543"),
    (Path("src/models/akt.py"), "5752efca3657c8e8cc6be9b0b41e212c"),
    (Path("slurm/w6_probe.sbatch"), "53828d83b8efda57ab8c86c555a68b9a"),
    (Path("slurm/w6_probe2.sbatch"), "79efa2b198a0285e05a15a0baa4e4d77"),
    (Path("analysis/regret_compute.py"), "fd4288700ffd9af74fe92911371935ae"),
]
RC_LINES = ["BOOT = 10000",
            "    return means[int(0.025 * BOOT)], means[int(0.975 * BOOT) - 1]"]
CITED_CODE = [
    (Path("analysis/nlp_option1_supplement.py"), "b6de6a5e5859dfe02fb9b5df9cdc182c",
     "vals[min(len(vals) - 1, int(0.975 * len(vals)))]"),
    (Path("analysis/phase2_eval.py"), "d0ecd67479378b4d3dcbf3457253f5dc",
     "out[min(len(out) - 1, int(0.975 * len(out)))]"),
    (Path("analysis/phase2_supplement.py"), "bf1756e7072fd077aad769a4f452b50c",
     "vals[int(0.975 * BOOTS)]"),
    (Path("analysis/phase3_eval.py"), "a143007d38fe0a72bbd6c80e833bf37b",
     "vals[int(0.975 * BOOTS)]"),
    (Path("analysis/nlp_budget_extension.py"), "39d08a0959e4f99f5c01510912b2b840",
     "diffs[int(0.975 * n) - 1]"),
]
SAME = [
    ("nlp_option1_supplement.tsv", "58b7229abe69d88bb0dea920e77e7c93"),
    ("nlp_option1_supplement_report.md", "d404e124397cd141a82c431874bb0df7"),
    ("p2_eval_choices.tsv", "21df978b07059d31198046609f88e1d0"),
    ("p2_eval_report.md", "205f72d95e20cf2208a51428175a2e86"),
    ("p2_supplement_report.md", "fb051bca22405d4d505d06b46f2b695d"),
    ("p3_eval_choices.tsv", "e92570b7749f3fe4deab19f4250a7670"),
    ("p3_eval_report.md", "0532591f84e64d2b2634b07faa7b0aee"),
    ("nlp_budget_extension.tsv", "adb591aa86fbaed5a606da575b2c288f"),
    ("nlp_budget_extension_references.tsv", "2e655e0112e3d896d70a75f36579b0e0"),
    ("nlp_budget_extension_report.md", "6737d85651b7bedb453967c3674e1333"),
]
LOGS = [
    ("ci_v2_nlp_12739937.log", "b3bf86ee360986e0deba0d7181328eb2"),
    ("ci_v2_p23_12739951.log", "1871773c2002f0940c5cfa609e593bf9"),
    ("ci_v2_budget_12739907.log", "9ba59ba3e337e0b14651b7d63d1eddf8"),
]

CHECKS = [
    ("ci_v2_nlp_12739937.log",
     "wrote nlp_option1_supplement.tsv and nlp_option1_supplement_report.md md5 "
     "d404e124397cd141a82c431874bb0df7"),
    ("ci_v2_p23_12739951.log",
     "full framework, epoch 1: mean regret 1.95 against 2.37 for H-score; wrote "
     "p2_eval_choices.tsv and p2_eval_report.md md5 205f72d95e20cf2208a51428175a2e86"),
    ("ci_v2_p23_12739951.log",
     "wrote p2_supplement_report.md md5 fb051bca22405d4d505d06b46f2b695d"),
    ("ci_v2_p23_12739951.log",
     "primary: full framework at epoch 3 minus H-score -1.09 [-3.02, +0.00], does not hold; "
     "wrote p3_eval_choices.tsv and p3_eval_report.md md5 0532591f84e64d2b2634b07faa7b0aee"),
    ("ci_v2_budget_12739907.log",
     "wrote nlp_budget_extension.tsv, nlp_budget_extension_references.tsv and "
     "nlp_budget_extension_report.md md5 6737d85651b7bedb453967c3674e1333"),
    ("ci_v2_budget_12739907.log",
     "ci_v2 nlp_budget_extension.paired_boot n=9998 lo=-0.020482615733857817 "
     "hi_old=0.4103130442169644 hi_new=0.4103130442169644"),
    ("ci_v2_budget_12739907.log",
     "ci_v2 nlp_budget_extension.paired_boot n=9998 lo=-0.010241307866928923 "
     "hi_old=0.34947510120597747 hi_new=0.34947510120597747"),
]

TASK = (
    "Task: 15.9 left open the upper end of the bootstrap intervals in the older NLP scripts that "
    "12.16, 12.18 and 12.19 rest on, and a recheck on 2026-12-19 found a related index in the "
    "script of 12.29. Evidence class: post hoc check, descriptive; the two notes are read from "
    "the code and the git history. The five expressions, each in a file whose md5 RESULTS.md "
    "cites: analysis/nlp_option1_supplement.py line 71 (cluster_boot, 12.16) and "
    "analysis/phase2_eval.py line 170 (boot, 12.18, and 12.19 through phase3_eval) take sorted "
    "index min(n - 1, int(0.975 n)) of the n kept resamples, one above the equal-tail index (n "
    "minus 1 minus int(0.025 n)) when 0.025 n is a whole number; analysis/phase2_supplement.py "
    "line 64 (cluster_ci, the 12.18 supplement) and analysis/phase3_eval.py line 73 (diff_ci, "
    "12.19) take index int(0.975 BOOTS), 19500 of 20000 resamples (neither function drops one), "
    "one above the equal-tail index 19499; analysis/nlp_budget_extension.py line 141 "
    "(paired_boot, 12.29) takes index int(0.975 n) - 1, one below the equal-tail index when "
    "0.025 n is not a whole number. Lower ends are unaffected. The other bootstrap intervals of "
    "12.29 come from analysis/regret_compute.py boot_ci (line 319; its md5 is cited in 12.29), "
    "which takes index int(0.975 BOOT) - 1 = 9749 of 10000 resamples with none dropped, the "
    "equal-tail index; this check does not patch it. The Wilson intervals of 12.16, 12.18 and "
    "12.19 are not bootstrap intervals and are outside this check. analysis/ci_recompute_v2.py "
    "checks each script's cited md5, replaces only that one expression by a call that prints the "
    "kept count n, the equal-tail lower end, the old upper end and the equal-tail upper end "
    "(analysis/intervals.py, equal_tail) and returns the equal-tail value, and runs the script's "
    "own main on its recorded inputs; for 12.19 it loads the patched phase2_eval first, since "
    "phase3_eval imports it. The recomputes ran on the cluster at commit 1c3446e (the clone's "
    "HEAD after the pull; the logs print no commit, and the wrapper checks the five script md5s "
    "itself): job 12739937 (12.16), job 12739951 (12.18 with its supplement, and 12.19) and job "
    "12739907 (12.29).")

RESULT = (
    "Result: in all 106 printed interval computations (some repeat a recorded interval) the old "
    "and the equal-tail upper ends are the same value: 10 of 10 for 12.16 (kept counts 19766 to "
    "20000), 92 of 92 for 12.18 with its supplement and 12.19 (hook labels phase2_eval.boot 50, "
    "of which 26 in the 12.18 run and 24 in the 12.19 run; phase2_supplement.cluster_ci 24; "
    "phase3_eval.diff_ci 18; 20000 kept each) and 4 of 4 for 12.29 (kept counts 9998 and "
    "10000). The two indices differ in 95 of the 106 (1 of 10 for 12.16, 92 of 92 for 12.18 and "
    "12.19, 2 of 4 for 12.29), and there the sorted resamples hold the same value at both "
    "positions. Every table and report the recomputes wrote has the md5 that RESULTS.md cites "
    "for it, so equal-tail upper ends in the five expressions change no recorded number of "
    "12.16, 12.18, 12.19 or 12.29.")

NOTES = [
    ("W6 probe script (section 6). slurm/w6_probe.sbatch calls scripts/probe_edubert.py, a path "
     "no commit holds; the v1 probe was committed as scripts/probe_edubert_v1_DEPRECATED.py "
     "(added 6637dce, removed bc69195), and its line 185 prints the header `=== probe "
     "(skill-identity)`. The sbatch output name (w6_probe_%j.log) matches the w6_probe_*.log "
     "pattern that the section 6 parsing caveat identifies by that header as the deprecated v1 "
     "probe and excludes; no log of this sbatch is pinned, and whether the committed v1 file is "
     "the one that ran is not checked. slurm/w6_probe2.sbatch with scripts/probe_edubert_v2.py "
     "replaced it. No reported result rests on it; section 6 quotes its accuracies (0.96 to "
     "0.9996) only in the parsing caveat that excludes them."),
    ("AKT input (section 1). src/models/akt.py (_rasch_interaction, lines 134 to 143) builds "
     "the response stream as a start token (id 2) at position 0 and correct[t-1] at position "
     "t and adds it to the embedding of skill[t], so position t pairs skill[t] with "
     "correct[t-1], as the SAINT+ decoder stream checked in section 1; the input at step t "
     "never holds its own answer, and the attention class that every block and the retriever "
     "use (MonotonicAttention, lines 46 to 47) masks later positions. Section 1 did not state "
     "this input choice. How it compares with the original AKT input is not checked here. The "
     "section 1 numbers are unchanged; this is a statement of method."),
]
READ = (
    "_Read: the 106 bootstrap interval computations of the five expressions for 12.16, 12.18, "
    "12.19 and 12.29 keep their upper ends under the equal-tail index (106 of 106), and the "
    "other bootstrap intervals of 12.29 already take the equal-tail index, so the bootstrap "
    "intervals of these sections stand as recorded; the two notes change no number._")


def md5b(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def pinned(p: Path, want: str) -> None:
    if not p.is_file():
        sys.exit(f"ABORT: {p} is missing; nothing written")
    got = md5b(p.read_bytes())
    if got != want:
        sys.exit(f"ABORT: {p} md5 {got}, expected {want}; nothing written")


def wrap(text: str, first: str = "", rest: str = "") -> list[str]:
    return textwrap.wrap(text, width=100, initial_indent=first, subsequent_indent=rest,
                         break_long_words=False, break_on_hyphens=False)


def hooks(text: str) -> tuple[int, int, dict[str, int], int, int]:
    rows = [ln for ln in text.split("\n") if ln.startswith("ci_v2 ")]
    pat = re.compile(r"^ci_v2 (\S+) n=(\d+) lo=\S+ hi_old=(\S+) hi_new=(\S+)$")
    parsed = [pat.match(ln) for ln in rows]
    if not parsed or any(m is None for m in parsed):
        sys.exit("ABORT: no hook lines, or a hook line does not parse; nothing written")
    labels: dict[str, int] = {}
    for m in parsed:
        labels[m.group(1)] = labels.get(m.group(1), 0) + 1
    same = sum(m.group(3) == m.group(4) for m in parsed)
    ns = [int(m.group(2)) for m in parsed]
    return len(rows), same, labels, min(ns), max(ns)


def old_index(form: str, n: int) -> int:
    if form == "min":
        return min(n - 1, int(0.975 * n))
    return int(0.975 * n) - (form == "minus1")


def differing(text: str) -> int:
    pat = re.compile(r"^ci_v2 (\S+) n=(\d+) ")
    ms = [pat.match(ln) for ln in text.split("\n")]
    return sum(old_index(FORM[m.group(1)], int(m.group(2))) != int(m.group(2)) - 1
               - int(0.025 * int(m.group(2))) for m in ms if m)


def check_all(reports: Path, src: str) -> str:
    for p, m in CODE:
        pinned(p, m)
    recompute = Path("analysis/ci_recompute_v2.py").read_text(encoding="utf-8")
    for p, m, expr in CITED_CODE:
        pinned(p, m)
        if m not in src:
            sys.exit(f"ABORT: {p} {m} is not cited in RESULTS.md; nothing written")
        if p.read_text(encoding="utf-8").count(expr) != 1 or expr not in recompute:
            sys.exit(f"ABORT: {expr!r} not once in {p} or not in the recompute; nothing written")
    for name, m in SAME + LOGS:
        pinned(reports / name, m)
    for name, m in SAME:
        if m not in src:
            sys.exit(f"ABORT: {name} {m} is not cited in RESULTS.md; nothing written")
    texts = {name: (reports / name).read_text(encoding="utf-8") for name, _ in LOGS}
    for name, (count, labels, lo, hi) in HOOKS.items():
        got = hooks(texts[name])
        if got != (count, count, labels, lo, hi):
            sys.exit(f"ABORT: hook lines of {name} are {got}, expected "
                     f"{(count, count, labels, lo, hi)}; nothing written")
        if re.search(r"ABORT|Traceback", texts[name]):
            sys.exit(f"ABORT: {name} holds an abort or a traceback; nothing written")
    differ = {name: differing(texts[name]) for name in HOOKS}
    if differ != DIFFER or sum(differ.values()) != 95:
        sys.exit(f"ABORT: differing indices {differ}, expected {DIFFER}; nothing written")
    p23 = texts["ci_v2_p23_12739951.log"].split("\n")
    first = next(i for i, ln in enumerate(p23) if ln.startswith("full framework, epoch 1"))
    if sum(ln.startswith("ci_v2 phase2_eval.boot ") for ln in p23[:first]) != 26:
        sys.exit("ABORT: the 12.18 run does not hold 26 phase2_eval.boot lines; nothing written")
    rc = Path("analysis/regret_compute.py")
    if CODE[-1][1] not in src or any(rc.read_text(encoding="utf-8").split("\n").count(ln) != 1
                                     for ln in RC_LINES):
        sys.exit(f"ABORT: {rc} is not cited or its index lines differ; nothing written")
    if sum(c for c, _, _, _ in HOOKS.values()) != 106:
        sys.exit("ABORT: the hook counts do not sum to 106; nothing written")
    for name, line in CHECKS:
        if line not in texts[name].split("\n"):
            sys.exit(f"ABORT: check line not in {name}: {line!r}; nothing written")
    return "\n".join(texts.values())


def build(reports_text: str) -> str:
    L = ["", HEAD, ""] + wrap(TASK) + [""] + wrap(RESULT)
    files = [f"{p.as_posix()} {m}" for p, m in CODE]
    files += [f"{p.as_posix()} {m}" for p, m, _ in CITED_CODE]
    files += [f"{n} {m}" for n, m in SAME + LOGS]
    L += [""] + wrap("Files (md5): " + ", ".join(files) + "; the recompute outputs and logs are "
                     "kept on the cluster in /home/dai.hany/ci_r3_2026-12-19.zip.")
    L += ["", "Check lines, verbatim from the recompute logs:", ""]
    L += [f"- {name}: `{line}`" for name, line in CHECKS]
    L += ["", "Notes:", ""]
    for text in NOTES:
        L += wrap(text, "- ", "  ")
    for text in (RESULT, READ):
        extra = sorted(set(NUM.findall(text)) - set(NUM.findall(reports_text)) - OWN)
        if extra:
            sys.exit(f"ABORT: numbers not in the logs: {extra}; nothing written")
    return "\n".join(L + [""] + wrap(READ)) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default="/projects/algl/dai.hany/ci_r3_20261219",
                    help="folder holding the unpacked ci_r3_2026-12-19.zip")
    a = ap.parse_args()
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        for p, m in CODE:
            pinned(p, m)
        for name, m in SAME + LOGS:
            pinned(Path(a.reports) / name, m)
        print("skip (already applied): 15.10")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### ")]
    if not heads or heads[-1] != LAST or src.count(LAST) != 1 or not src.endswith("\n"):
        sys.exit("ABORT: RESULTS.md does not end with 15.9; nothing written")
    reports_text = check_all(Path(a.reports), src)
    out = src + build(reports_text)
    if chr(0x2014) in out:
        sys.exit("ABORT: an em dash in the new text; nothing written")
    TARGET.write_text(out, encoding="utf-8")
    print("ok: 15.10")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
