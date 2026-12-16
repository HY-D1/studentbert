from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "7355ced4fd9a5dc615f19b735413687d"
BF = Path("benchmark_final")
FG = Path("/projects/algl/dai.hany/frozen_gold")
C3 = Path("/projects/algl/dai.hany/c3_layer_mean")
REPORT = BF / "paperB_c3_layer_mean_report.md"
PINNED = {
    Path("docs/paperB_c3_layer_mean_design.md"): "40bdded33e5dc3668e06eec02248294a",
    Path("scripts/c3_layer_mean_kt.py"): "cc951c881c80bf12b5659d5d98d9c29c",
    Path("scripts/c3_layer_mean_nlp_extract.py"): "d589b9358d2594afc69f4d62c74fe824",
    Path("scripts/c3_layer_mean_nlp_score.py"): "a8e29c239790e4068d5f02b6068f45b1",
    Path("analysis/paperB_c3_layer_mean.py"): "57d9c6ff99f8941d0fd286dde38c7085",
    Path("tests/test_c3_layer_mean_kt.py"): "5013d11a47bafb3bee3492058f86de76",
    Path("tests/test_c3_layer_mean_nlp.py"): "a5031f1b366038e329956df81b6f0ed4",
    Path("tests/test_paperB_c3_layer_mean.py"): "6e09471990d2ffb8b6b3d5d987e2d4f7",
    BF / "executions.tsv": "92a3e5250b50727f911fe6f09d4b225b",
    BF / "frozen_gold_cells.tsv": "46008bbac2b0e3fba6b62b7f52359d73",
    Path("configs/task4/bassignana2022_table2.tsv"): "62dee49cdd471e280430885e28d6dd9d",
    Path("/projects/algl/dai.hany/task4/task4_scores.jsonl"): "9dfe5d930681ec04d79cb52c149bbc4e",
    FG / "frozen_gold_kt_algebra2005.jsonl": "d2b9dff9d51114b5232304cafddab7c6",
    FG / "frozen_gold_kt_algebra2006.jsonl": "c11120a2e80b69d6e030e4e5ceefd2e9",
    FG / "frozen_gold_kt_assist2009.jsonl": "27fb1091d9a0994b938fbb1e148c9ae6",
    FG / "frozen_gold_kt_assist2017.jsonl": "5c1d61f903a88adb7bd35aff2e997246",
    FG / "frozen_gold_kt_bridge2006.jsonl": "01b7cd3d047132267f764a4a61a788da",
    FG / "frozen_gold_kt_ednet.jsonl": "8e45b3dd341e4ea416532968d8fd01d5",
    FG / "frozen_gold_kt_junyi.jsonl": "90b0fcd329daad8938041bc272c10fc3",
    Path("tg1_layerdiag7_kt_algebra2005.jsonl"): "ecbbf30f57b56f161db30f9c821d8a8f",
    Path("tg1_layerdiag7_kt_algebra2006.jsonl"): "d8cfac6ef74cdf7d0490dff70d263e94",
    Path("tg1_layerdiag7_kt_assist2009.jsonl"): "0a61fd7bc75c508e7dceb64ba404457c",
    Path("tg1_layerdiag7_kt_assist2017.jsonl"): "3c9c8916de6c7d903b4d4cec7cb5b668",
    Path("tg1_layerdiag7_kt_bridge2006.jsonl"): "8cc27fea6b99bced665e313fc9515a16",
    Path("tg1_layerdiag7_kt_ednet.jsonl"): "20320c12174d9dc7e90f707665518caf",
    Path("tg1_layerdiag7_kt_junyi.jsonl"): "29bb71a86174307385c52fbf50bbcefd",
    C3 / "c3_kt_algebra2005.jsonl": "23f10860e38ce8e654b42841dc86e20a",
    C3 / "c3_kt_algebra2006.jsonl": "ea1f12ec607bb5d85e4ff53154790b2d",
    C3 / "c3_kt_assist2009.jsonl": "4680103ee44dac58934155e11c0ff905",
    C3 / "c3_kt_assist2017.jsonl": "1ed7e04213f4c4bf71c666cea7ce2739",
    C3 / "c3_kt_bridge2006.jsonl": "f6e0cfe9c7e3b97d15d09ccebe64e524",
    C3 / "c3_kt_ednet.jsonl": "bd36c694eca45af08f0c4de83bf0d8e3",
    C3 / "c3_kt_junyi.jsonl": "e3458ee48152eb0729e53b3392dc4497",
    C3 / "c3_nlp_scores.jsonl": "88f90e80dedc755b72d4c52db989fb43",
    REPORT: "fb7a740ea06e9c3185b44653895bd068",
    BF / "paperB_c3_layer_mean_rankings.tsv": "fc901dd3c2a5196c8b34611c1e5453c6",
    BF / "paperB_c3_layer_mean_summary.tsv": "ce5e65d9e0ff7675477c80b83f330882",
}
HEAD = "### 14.12 C3. Layer-mean features for H-score and LogME"
LAST = "### 14.11 C4. Learning-rate sweep for the StudentBERT fine-tuned gold"
ANCHOR = "\n\n## 15. Corrections"
TITLE = "# C3: layer-mean features for H-score and LogME"
CHECKS = [
    "Last layer against the recorded scores, largest relative difference: KT hscore 4.72e-08, KT "
    "logme 3.41e-09, NLP hscore 1.49e-06, NLP logme 2.53e-06, NLP hscore_shrunk 4.36e-07 "
    "(tolerance 0.0001).",
    "| KT | hscore | last | +0.5221 [+0.3605, +0.6735]; +0.4762 to +0.5853 | 11/21 | 0.0012 "
    "[0.0003, 0.0023]; 0.0009 to 0.0014 |  |",
    "| KT | hscore | lmean | +0.5255 [+0.3401, +0.6888]; +0.4881 to +0.5992 | 12/21 | 0.0017 "
    "[0.0007, 0.0026]; 0.0014 to 0.0019 | +0.0034 [-0.0935, +0.1105]; -0.0397 to +0.0337 |",
    "| KT | logme | lmean | +0.4609 [+0.1429, +0.7007]; +0.4067 to +0.6071 | 9/21 | 0.0042 "
    "[0.0011, 0.0095]; 0.0017 to 0.0049 | +0.0102 [-0.2177, +0.2092]; -0.0536 to +0.1052 |",
    "| NLP | hscore | last | +0.3429 [+0.1655, +0.6286]; +0.2098 to +0.3973 | 10/30 | 2.70 "
    "[1.04, 4.15]; 2.16 to 3.37 |  |",
    "| NLP | hscore | lmean | +0.5298 [+0.3512, +0.7262]; +0.4435 to +0.5997 | 18/30 | 1.82 "
    "[0.70, 2.89]; 1.41 to 2.27 | +0.1869 [+0.0536, +0.3286]; +0.1295 to +0.2336 |",
    "| NLP | logme | lmean | +0.4214 [+0.2750, +0.6500]; +0.3080 to +0.4643 | 18/30 | 1.52 "
    "[0.59, 2.33]; 1.22 to 1.90 | +0.0810 [-0.0131, +0.1821]; +0.0387 to +0.1161 |",
    "| KT | hscore | lmean | +0.7908 [+0.7041, +0.8707]; +0.7679 to +0.8194 | +0.2653 [+0.0714, "
    "+0.4711]; +0.1845 to +0.3254 | +0.2806 | 0.01 |",
    "| KT | logme | lmean | +0.7228 [+0.6276, +0.8248]; +0.6865 to +0.7520 | +0.2619 [+0.0238, "
    "+0.5357]; +0.1448 to +0.3373 | +0.2806 | 0.04 |",
    "| NLP | hscore | lmean | +0.8310 [+0.7571, +0.9024]; +0.8021 to +0.8646 | +0.3012 [+0.1381, "
    "+0.4988]; +0.2202 to +0.3586 | +0.4583 | 0.41 |",
    "| NLP | logme | lmean | +0.8226 [+0.7595, +0.8905]; +0.7917 to +0.8438 | +0.4012 [+0.2226, "
    "+0.5548]; +0.3452 to +0.4836 | +0.4440 | 0.18 |",
    "- KT, hscore: no clear change (inconclusive) (increase +0.0034, recorded gap +0.2806).",
    "- KT, logme: no clear change (inconclusive) (increase +0.0102, recorded gap +0.2806).",
    "- NLP, hscore: improves, but closes less than half of the gap (increase +0.1869, recorded gap "
    "+0.4583).",
    "- NLP, logme: no clear change (inconclusive) (increase +0.0810, recorded gap +0.4440).",
    "| NLP | hscore_shrunk | lmean | +0.8155 [+0.7095, +0.9036]; +0.7827 to +0.8676 | +0.2655 "
    "[+0.0667, +0.4774]; +0.1756 to +0.3318 | +0.4524 | 0.45 |",
    "| KT | hscore | +0.6522 | +0.6093 | +0.5730 |",
    "| NLP | hscore | +0.3406 | +0.5057 | +0.5056 |",
    "| KT | logme | +0.4963 | +0.5707 | +0.5228 |",
    "| NLP | logme | +0.3045 | +0.4230 | +0.4211 |",
]
INTRO = (
    "Task: Prof. Hazra (task list of 2026-11-30, Paper B, C3): a published comparison reports that "
    "averaging representations over layers raised the correlation of LogME and H-score with "
    "fine-tuned ranks; if this closes much of the frozen-to-fine-tuned gap, the story changes, so "
    "it must be known before writing. Design: docs/paperB_c3_layer_mean_design.md (commit "
    "318cda0, 2026-12-14) fixed the features, the reproductions, the five outcomes and the reading "
    "rule and was committed before any C3 code was committed or run; it also records how the cited paper's quantity "
    "differs from this one (Pearson over 20 language models per dataset there, Spearman over 7 "
    "candidates per ranking here). The scorers, the NLP extractor, the analysis and their tests "
    "(commit 5cf1bd6, 2026-12-14) were tested only on synthetic fixtures before the cluster jobs: "
    "7 KT scoring jobs (12664944 to 12664950), 7 NLP extraction jobs, one per encoder (12665055 "
    "to 12665061), one NLP scoring job (12665062), the tests (job 12666767: 4 analysis tests "
    "passed) and the analysis (job 12666824, code at b432840). Evidence class: pre-specified. "
    "Features: knowledge tracing scores the 6 encoder layers of each candidate, last = layer 6, "
    "lmean = the mean of layers 1 to 6, lmean0 = the mean of layers 0 to 6 including the embedding "
    "output (scripts/c3_layer_mean_kt.py, line 52); NLP pools each hidden state with the cls and "
    "mean poolings of task4_extract, then averages them in float64 the same way "
    "(scripts/c3_layer_mean_nlp_extract.py, lines 42 to 47). The paired difference is layer mean "
    "minus last layer per ranking (paired(), analysis/paperB_c3_layer_mean.py line 227); the "
    "share of the recorded gap closed is that difference divided by the gap on the new last-layer "
    "scores (gap_rows(), lines 317 to 320), which equals the recorded 14.2 gap to 4 decimals for "
    "the primary rows; the reading rule is verdict() (lines 238 to 247): an interval above zero and at least half "
    "the gap closes much of the gap, an interval above zero but below half improves, an interval "
    "below zero is worse, an interval including zero is no clear change. The rankings, gold and "
    "frozen references are those of 14.2.")
READ = (
    "_Read: by the design's reading rule, no domain and estimator reaches closes much of the gap; "
    "three of the four verdicts are inconclusive. On knowledge tracing the change in fine-tuned "
    "Spearman is +0.0034 [-0.0935, +0.1105] for H-score and +0.0102 [-0.2177, +0.2092] for LogME, "
    "both no clear change, and for LogME top-1 falls from 10/21 to 9/21 and regret rises from "
    "0.0017 to 0.0042 (point values, not tested). On NLP, H-score improves by +0.1869 [+0.0536, +0.3286], which is 0.41 of the "
    "recorded +0.4583 gap, so it closes less than half of it; LogME changes by +0.0810 [-0.0131, "
    "+0.1821], no clear change. On lmean scores every gap (6 of 6, shrunk H-score included) still has an interval above zero: "
    "knowledge tracing +0.2653 [+0.0714, +0.4711] for H-score and +0.2619 [+0.0238, +0.5357] for "
    "LogME, NLP +0.3012 [+0.1381, +0.4988] and +0.4012 [+0.2226, +0.5548]. The secondary rows "
    "carry no verdict: shrunk H-score on NLP closes 0.45 of its last-layer gap (+0.4524, not a recorded gap), and "
    "adding the embedding output on knowledge tracing gives an H-score difference of -0.0578 "
    "[-0.2364, +0.1105], inconclusive. On the Pearson correlation (descriptive, the cited paper's metric) H-score moves "
    "from +0.6522 to +0.6093 on knowledge tracing and from +0.3406 to +0.5057 on NLP, and LogME "
    "from +0.4963 to +0.5707 and from +0.3045 to +0.4230, so on this metric LogME rises on "
    "knowledge tracing while H-score falls. The last-layer "
    "scores recomputed by the new code reproduce the recorded ones (largest relative difference "
    "2.53e-06), so the last-layer side reproduces the recorded pipeline. Limits: the frozen-side "
    "correlation also changes with the feature (NLP H-score +0.8012 to +0.8310, Outcome 2), so the "
    "share counts only the fine-tuned side; the NLP encoders have 6 or 12 layers, so the layer mean "
    "averages different depths; the NLP intervals rest on 5 task "
    "clusters and the knowledge-tracing ones on 7 targets; NLP is scored against the published "
    "fine-tuned results, as recorded; only plain averaging over layers is tested, not a best layer "
    "or an average of per-layer scores._")
NUM = re.compile(r"\d+(?:\.\d+)?")
HEADING = re.compile(r"^(#+) ")


def md5b(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def pinned(p: Path, want: str) -> None:
    if not p.is_file():
        sys.exit(f"ABORT: {p} is missing; nothing written")
    got = md5b(p.read_bytes())
    if got != want:
        sys.exit(f"ABORT: {p} md5 {got}, expected {want}; nothing written")


def wrap(text: str) -> list[str]:
    return textwrap.wrap(text, width=100, break_long_words=False, break_on_hyphens=False)


def lower(ln: str) -> str:
    m = HEADING.match(ln)
    if not m:
        return ln
    if len(m.group(1)) != 2:
        sys.exit("ABORT: an unexpected heading level in the report; nothing written")
    return "##" + ln


def build() -> str:
    for p, m in PINNED.items():
        pinned(p, m)
    text = REPORT.read_text()
    flat = " ".join(text.split())
    missing = [c for c in CHECKS if " ".join(c.split()) not in flat]
    if missing:
        sys.exit("ABORT, the report does not support the prose; nothing written:\n  "
                 + "\n  ".join(missing))
    extra = sorted(set(NUM.findall(READ)) - set(NUM.findall(text)))
    if extra:
        sys.exit(f"ABORT: the reading has numbers not in the report: {extra}; nothing written")
    lines = text.rstrip("\n").split("\n")
    if lines[0] != TITLE or lines[1] != "":
        sys.exit(f"ABORT: {REPORT} does not start with its title; nothing written")
    body = [lower(ln) for ln in lines[2:]]
    L = ["", HEAD, ""] + wrap(INTRO)
    L += [""] + wrap("Files (md5): " + ", ".join(f"{p.name} {m}" for p, m in PINNED.items())
                     + ".")
    L += [""] + wrap("Report as written by analysis/paperB_c3_layer_mean.py, its title replaced "
                     "by this heading and its headings lowered two levels:")
    L += [""] + body + [""] + wrap(READ)
    return "\n".join(L) + "\n"


def main() -> None:
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 14.12")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if not heads or heads[-1] != LAST or src.count(LAST) != 1:
        sys.exit("ABORT: the last 14.x section is not 14.11; nothing written")
    if src.count(ANCHOR) != 1 or src.index(ANCHOR) < src.index(LAST):
        sys.exit("ABORT: the section 15 anchor is not found exactly once after 14.11; "
                 "nothing written")
    i = src.index(ANCHOR)
    out = src[:i] + "\n" + build().rstrip("\n") + src[i:]
    if chr(0x2014) in out:
        sys.exit("ABORT: an em dash in the new text; nothing written")
    TARGET.write_text(out, encoding="utf-8")
    print("ok: 14.12")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
