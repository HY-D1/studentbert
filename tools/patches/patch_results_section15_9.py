from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "185c3bc7e2f9cc3178b6877d2e83b492"
LAST = "### 15.8 Follow-up: other papers (section 11; 15.4)"
HEAD = "### 15.9 Equal-tail bootstrap intervals (sections 14.2, 14.5, 14.11 to 14.13)"
NUM = re.compile(r"\d+(?:\.\d+)?")
OWN = {"14.2", "14.5", "14.7", "14.8", "14.9", "14.11", "14.12", "14.13", "12.20", "15.9",
       "0.025", "0.975", "19499", "19500", "40", "1", "2"}

CODE = [
    (Path("analysis/intervals.py"), "967f98569941d0c66223244dd6698543"),
    (Path("analysis/cluster_ci_recompute.py"), "a725ceab70953618c04158f224fdf818"),
    (Path("tests/test_intervals.py"), "37a38c1c1d78b20bde1143cb12a01337"),
    (Path("analysis/warning_metrics.py"), "fb52474862374e4eadc13f2890ac21cb"),
    (Path("analysis/paired_bootstrap_lak.py"), "890722874f807c9174e47775ab271714"),
]
AT_76AE079 = [
    ("analysis/cluster_ci_recompute.py", "12b26fac8b0af827233ab4d15f8cead4"),
    ("tests/test_intervals.py", "57c7a750ff71bb770936ed74fe62fe1f"),
]
CHANGED = [
    ("paperB_stats_report.md", "6ff97dd4a452c982484a8051b2341fe0"),
    ("paperB_stats.tsv", "6937e9dd92db300243626d6497edeecd"),
    ("paperB_c3_layer_mean_report.md", "92845553688c9f4760f0b61d0b65d94d"),
    ("paperB_c3_layer_mean_summary.tsv", "3a2e1d68b14be0465c459ad32bc696b3"),
    ("c4_lr_sweep_v2_report.md", "47f1372862d058bdc3d54983e14512d6"),
    ("paperB_d6_readout_report.md", "73cdf379d7d380ee00edae5d93942b11"),
    ("paperB_d6_readout_summary.tsv", "03a3145d3b011e55094ddbed0f7c5235"),
    ("a1a2_reference_summary.tsv", "8fe7cba39f8fe76e03abfb05d91f4af3"),
]
SAME = [
    ("warning_metrics_report.md", "bd6d07d9a0ea2c604bed8a0030167f8c"),
    ("c1_skill_table_report.md", "32a0bf30092d1962d01e26b731e2cf5e"),
    ("a1a2_reference_report.md", "f7daa55575f7a2d0697e887952d64673"),
    ("paperB_c3_layer_mean_rankings.tsv", "fc901dd3c2a5196c8b34611c1e5453c6"),
    ("paperB_d6_readout_rankings.tsv", "687c7ef05eec2736519dff12479ee79f"),
    ("c4_lr_sweep_v2_values.tsv", "65b306fe583090d1ee44b51dddacf2db"),
    ("c4_lr_sweep_v2_rankings.tsv", "d6063f00aa8b2e056a9a70e396158a79"),
    ("c4_lr_sweep_v2_pairs.tsv", "f6e4a212aeeea1f37433cc7f694a5481"),
]
OTHER = [
    ("lak_12727660.log", "4b22e97eb4240b843fc1ca9c03126e7f"),
    ("RESULTS_before_6c65d7b.md", "3700313c02db18d4488df1ae282c023e"),
]

CHECKS = [
    ("paperB_stats_report.md",
     "| KT | hscore | gap_frozen_minus_tuned |  | +0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313 "
     "| 7 | 7 |"),
    ("paperB_stats_report.md",
     "| KT | logme | gap_frozen_minus_tuned |  | +0.2806 [+0.1412, +0.4371]; +0.2143 to +0.3313 "
     "| 7 | 7 |"),
    ("paperB_stats_report.md",
     "| validation, epoch 2 | +0.5153 [+0.2840, +0.7245]; +0.4603 to +0.5873 | 13/21 | 0.0010 "
     "[0.0002, 0.0025]; 0.0003 to 0.0012 |"),
    ("paperB_stats_report.md",
     "| KT | logme, ties as zero | est | +0.0009 [+0.0000, +0.0022]; +0.0005 to +0.0011 | +0.14 "
     "[+0.00, +0.35]; +0.08 to +0.21 |"),
    ("c4_lr_sweep_v2_report.md",
     "| hscore | gap | +0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313 | +0.3163 [+0.1259, "
     "+0.5272]; +0.2361 to +0.3730 | excludes zero |"),
    ("c4_lr_sweep_v2_report.md",
     "| logme | gap | +0.2806 [+0.1412, +0.4371]; +0.2143 to +0.3313 | +0.3061 [+0.1276, "
     "+0.5034]; +0.2302 to +0.3611 | excludes zero |"),
    ("paperB_c3_layer_mean_report.md",
     "| KT | hscore | last | +0.8027 [+0.7415, +0.8656]; +0.7778 to +0.8274 | +0.2806 [+0.1412, "
     "+0.4388]; +0.2143 to +0.3313 | +0.2806 |  |"),
    ("paperB_c3_layer_mean_report.md",
     "| KT | hscore | lmean | +0.7908 [+0.7041, +0.8707]; +0.7679 to +0.8194 | +0.2653 [+0.0714, "
     "+0.4694]; +0.1845 to +0.3254 | +0.2806 | 0.01 |"),
    ("paperB_c3_layer_mean_report.md",
     "| KT | logme | last | +0.7313 [+0.6139, +0.8401]; +0.6964 to +0.7718 | +0.2806 [+0.1412, "
     "+0.4371]; +0.2143 to +0.3313 | +0.2806 |  |"),
    ("paperB_d6_readout_report.md",
     "| R0 logistic, L2 1e-4 (12.10) | hscore | +0.5221 | +0.8027 [+0.7415, +0.8656]; +0.7778 "
     "to +0.8274 | +0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313 |"),
    ("paperB_d6_readout_report.md",
     "| R0 logistic, L2 1e-4 (12.10) | logme | +0.4507 | +0.7313 [+0.6139, +0.8401]; +0.6964 "
     "to +0.7718 | +0.2806 [+0.1412, +0.4371]; +0.2143 to +0.3313 |"),
]

TASK = (
    "Task: Harry (2026-12-18) asked that the items of the whole-repository audit of that day be "
    "fixed. One item: the cluster-bootstrap intervals of analysis/warning_metrics.py "
    "(cluster_ci, line 114) take the upper end at sorted index int(0.975 n) of the n kept "
    "resamples, one above the equal-tail index (n minus 1 minus int(0.025 n)) whenever 0.025 n "
    "is a whole number (n a multiple of 40; with 20,000 resamples and none dropped, index 19500 "
    "against 19499); analysis/paired_bootstrap_lak.py (boot_ci, line 65) does the same. The "
    "lower end is unaffected. Evidence class: post hoc correction, descriptive. "
    "analysis/intervals.py (equal_tail, cluster_ci, boot_ci) keeps the same resamples "
    "(random.Random(0), 20,000) and counts the resamples dropped as undefined; "
    "analysis/cluster_ci_recompute.py reruns a recorded script with these functions in place of "
    "the old ones. The recomputes ran on the cluster with the recorded arguments, except that "
    "each wrote under a new output name (the wrapper refuses an existing output) and paperB_stats "
    "skipped its F1 figure (--no-figure; figure() in paperB_stats.py plots point values only). "
    "They ran at 76ae079 (cluster_ci_recompute.py 12b26fac8b0af827233ab4d15f8cead4, "
    "test_intervals.py 57c7a750ff71bb770936ed74fe62fe1f), C4 at ab40d5e (the md5s below, which "
    "add use_equal_tail_142; the interval code is the same); the logs print no commit, and the "
    "cluster test logs show 6 and then 7 tests, as in those two versions. paperB_stats.py was "
    "given RESULTS.md as it stood before 14.1 to 14.7 were added (git show "
    "6c65d7b^:RESULTS.md), since its quote check needs each quoted line once and 14.6 repeats 24 "
    "of the 26 lines the script quotes. paperB_c4_lr_sweep.py checks its recorded gold against the 14.2 cells, so the "
    "recompute set its LogME gap check to the equal-tail value (cluster_ci_recompute.py, "
    "use_equal_tail_142); every other check ran as recorded. Unchanged, md5 equal to the cited "
    "files: 12.20 warning_metrics_report.md (each of the 40 intervals of that recompute dropped some resamples as "
    "undefined, and no kept count, 19610 to 19992, is a multiple of 40), 14.8 c1_skill_table_report.md, 14.9 a1a2_reference_report.md, the 14.12 and "
    "14.13 rankings, and the C4 values, rankings and pairs of 14.11; each of the 18 table rows "
    "of the paired_bootstrap_lak.py recompute (lak_12727660.log) is found in RESULTS.md as "
    "printed. Not covered here: the same upper index in analysis/phase2_eval.py, "
    "phase2_supplement.py, phase3_eval.py and nlp_option1_supplement.py (12.16); their recorded "
    "intervals are not rechecked.")

ITEMS = [
    ("PB-15 (14.2, 14.11, 14.12, 14.13). The knowledge-tracing LogME gap (rank correlation with "
     "frozen performance minus that with the fine-tuned gold, recorded gold) is +0.2806 [+0.1412, "
     "+0.4371]; +0.2143 to +0.3313, not +0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313, in the "
     "LogME row of the 14.2 table, the recorded-gold column of the 14.11 LogME gap row, the 14.12 "
     "KT LogME last-layer row and the 14.13 R0 LogME row. The H-score gap keeps +0.2806 [+0.1412, "
     "+0.4388] everywhere, including 14.2's text, which quotes the H-score interval.",
     ["| KT | logme | gap_frozen_minus_tuned |  | +0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313 "
      "| 7 | 7 |",
      "| logme | gap | +0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313 | +0.3061 [+0.1276, "
      "+0.5034]; +0.2302 to +0.3611 | excludes zero |",
      "| KT | logme | last | +0.7313 [+0.6139, +0.8401]; +0.6964 to +0.7718 | +0.2806 [+0.1412, "
      "+0.4388]; +0.2143 to +0.3313 | +0.2806 |  |",
      "| R0 logistic, L2 1e-4 (12.10) | logme | +0.4507 | +0.7313 [+0.6139, +0.8401]; +0.6964 "
      "to +0.7718 | +0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313 |",
      "H-score's rank correlation with frozen performance exceeds that with the fine-tuned gold "
      "by +0.2806 [+0.1412, +0.4388] on KT"]),
    ("PB-16 (14.5). The KT fine-tuned rank correlation of the validation proxy at epoch 2 is "
     "+0.5153 [+0.2840, +0.7245]; +0.4603 to +0.5873, not +0.5153 [+0.2840, +0.7262].",
     ["| validation, epoch 2 | +0.5153 [+0.2840, +0.7262]; +0.4603 to +0.5873 | 13/21 | 0.0010 "
      "[0.0002, 0.0025]; 0.0003 to 0.0012 |"]),
    ("PB-17 (14.12). The KT H-score gap on layer-mean scores is +0.2653 [+0.0714, +0.4694]; "
     "+0.1845 to +0.3254, not +0.2653 [+0.0714, +0.4711], in the table and in the reading; it "
     "still lies above zero.",
     ["| KT | hscore | lmean | +0.7908 [+0.7041, +0.8707]; +0.7679 to +0.8194 | +0.2653 [+0.0714, "
      "+0.4711]; +0.1845 to +0.3254 | +0.2806 | 0.01 |",
      "knowledge tracing +0.2653 [+0.0714, +0.4711] for H-score"]),
    ("PB-18 (14.11). The C4 report's check line says the recorded gold reproduces \"the gap "
     "+0.2806 [+0.1412, +0.4388], both estimators\"; with equal-tail intervals that holds for "
     "H-score, and LogME's is +0.2806 [+0.1412, +0.4371] (PB-15). The C4 recompute writes the "
     "same sentence because the text is fixed in paperB_c4_lr_sweep.py.",
     ["the gap +0.2806 [+0.1412, +0.4388], both estimators"]),
    ("PB-19 (14.7, 14.9, 14.13). Upper ends that move only below the displayed precision, so "
     "their displayed values stay: the KT LogME ties-as-zero estimation share of 14.7 and 14.9 "
     "(+0.35), the "
     "KT F1 shift share of 14.9 and of the 14.13 R0 rows (0.31), the 14.13 readout AUC of R0 "
     "(0.7264) and R1 (0.7270), and the 14.13 R2 H-score estimation part (+0.0008).",
     ["+0.14 [+0.00, +0.35]; +0.08 to +0.21",
      "0.16 [0.03, 0.31]; 0.10 to 0.19",
      "| R0 logistic, L2 1e-4 (12.10) | 0.6824 [0.6494, 0.7264]; 0.6625 to 0.6915 |",
      "| R1 tuned logistic | 0.6832 [0.6504, 0.7270]; 0.6634 to 0.6923 |",
      "-0.0002 [-0.0013, +0.0008]; -0.0005 to +0.0003"]),
]
READ = (
    "_Read: with equal-tail intervals the upper ends in six table cells of 14.2, 14.5 and "
    "14.11 to 14.13 move to the next lower resample (the KT LogME gap to +0.4371, the epoch 2 "
    "validation proxy to +0.7245, the KT H-score layer-mean gap to +0.4694); no point value, "
    "lower end or leave-one-out range changes, no reading's conclusion changes, and every "
    "interval said to exclude zero still does._")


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


def flat(s: str) -> str:
    return " ".join(s.split())


def check_all(reports: Path, src: str) -> str:
    for p, m in CODE:
        pinned(p, m)
    for rel, m in AT_76AE079:
        got = md5b(subprocess.run(["git", "show", f"76ae079:{rel}"], capture_output=True,
                                  check=True).stdout)
        if got != m or m not in TASK:
            sys.exit(f"ABORT: {rel} at 76ae079 md5 {got}, expected {m}; nothing written")
    for name, m in CHANGED + SAME + OTHER:
        pinned(reports / name, m)
    for name, m in SAME:
        if m not in src:
            sys.exit(f"ABORT: {name} {m} is not cited in RESULTS.md; nothing written")
    for name, m in CHANGED:
        if m in src:
            sys.exit(f"ABORT: {name} {m} is already cited in RESULTS.md; nothing written")
    lak = [ln for ln in (reports / "lak_12727660.log").read_text(encoding="utf-8").split("\n")
           if re.match(r"\| \d+ \|", ln)]
    if len(lak) != 18 or any(ln not in src for ln in lak):
        sys.exit("ABORT: the 18 LAK rows are not all in RESULTS.md as printed; nothing written")
    texts = {}
    for name, line in CHECKS:
        if name not in texts:
            texts[name] = (reports / name).read_text(encoding="utf-8")
        if line not in texts[name].split("\n"):
            sys.exit(f"ABORT: check line not in {name}: {line!r}; nothing written")
    return "\n".join(texts.values())


def build(src: str, reports_text: str) -> str:
    known = set(NUM.findall(src)) | set(NUM.findall(reports_text)) | OWN
    L = ["", HEAD, ""] + wrap(TASK)
    files = [f"{p.as_posix()} {m}" for p, m in CODE[:3]]
    files += [f"{n} {m}" for n, m in CHANGED + OTHER]
    L += [""] + wrap("Files (md5): " + ", ".join(files) + "; the recomputed files are written "
                     "to /projects/algl/dai.hany/cici_20261219 on the cluster.")
    L += ["", "Check lines, verbatim from the recomputed reports:", ""]
    L += [f"- {name}: `{line}`" for name, line in CHECKS]
    L += ["", "Corrections:", ""]
    sflat = flat(src)
    for text, quotes in ITEMS:
        for q in quotes:
            if flat(q) not in sflat:
                sys.exit(f"ABORT: quoted text not in RESULTS.md: {q!r}; nothing written")
        extra = sorted(set(NUM.findall(text)) - known)
        if extra:
            sys.exit(f"ABORT: numbers in an item that neither a report nor RESULTS.md holds: "
                     f"{extra}; nothing written")
        L += wrap(text, "- ", "  ")
    extra = sorted(set(NUM.findall(READ)) - set(NUM.findall(reports_text)) - OWN)
    if extra:
        sys.exit(f"ABORT: the reading has numbers not in the reports: {extra}; nothing written")
    return "\n".join(L + [""] + wrap(READ)) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default="/projects/algl/dai.hany/cici_20261219",
                    help="folder holding the recomputed reports")
    a = ap.parse_args()
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        for p, m in CODE:
            pinned(p, m)
        for name, m in CHANGED + SAME + OTHER:
            pinned(Path(a.reports) / name, m)
        print("skip (already applied): 15.9")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### ")]
    if not heads or heads[-1] != LAST or src.count(LAST) != 1 or not src.endswith("\n"):
        sys.exit("ABORT: RESULTS.md does not end with 15.8; nothing written")
    reports_text = check_all(Path(a.reports), src)
    out = src + build(src, reports_text)
    if chr(0x2014) in out:
        sys.exit("ABORT: an em dash in the new text; nothing written")
    TARGET.write_text(out, encoding="utf-8")
    print("ok: 15.9")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
