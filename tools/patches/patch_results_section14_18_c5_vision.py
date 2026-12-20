from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "aff1b1ae3cd6cd4e08b10bf2559cae62"
CODE = {
    Path("docs/paperB_c5_adaptation_regimes_design.md"): "eb8f232fc096b22c42421839869e5788",
    Path("docs/paperB_c5_vision_amendment1.md"): "ff689d52efd9864e0a9dca4d2d96abcd",
    Path("scripts/c5_vision.py"): "ac64e41ecab1e4ee8db98ed67ffdf608",
    Path("slurm/generators/gen_c5_vision.sh"): "8f6b66e4e125ff964185b0c9baa0b694",
    Path("analysis/paperB_c5_vision.py"): "ee6c71a2d4e48d1d9ce9b75c58d01a3a",
    Path("analysis/paperB_c6_vision.py"): "78e40705383c134c0124ff3aef0dcf02",
    Path("tests/test_c5_vision.py"): "2f7b32c30105a1f41b88ab97efbee97e",
    Path("tests/test_paperB_c5_vision.py"): "be20bf14de26111f830939c3f46c0d72",
    Path("tests/test_c5_vision_generator.py"): "c3b09af7c0233f4345b519e0a3f42a06",
}
REPORT = "paperB_c5_vision_report.md"
TABLE = "paperB_c5_vision.tsv"
OUTS = {REPORT: "b20308549791fe233798794ebb5e2eeb", TABLE: "fce72b34a21d94d983a19a297bf84d47"}
ANALYSIS_LOG = ("c5v_analysis_12755223.log", "10b868598b95f886bd9a928a44d04bf2")
READOUT_LOG = ("/projects/algl/dai.hany/c5v_readouts/readout_log.jsonl",
               "04061e6b933b4db0fcf0570b0685e1f2")
HEAD = "### 14.18 C5. Adaptation regimes on the vision subset: last block and LP-FT"
LAST = "### 14.17 E3. Pre-specified against exploratory analyses (Paper B task sections 14.8 to 14.16)"
ANCHOR = "\n\n## 15. Corrections"
TITLE = "# C5 vision subset: adaptation regimes on the heterogeneous zoo"
CHECKS = [
    "C5 vision records: 144, accuracy recomputed from the saved predictions and equal in all, rate "
    "equal to the C6 gold's in all, LP-FT readout md5 equal to the log in all.",
    "F rows reproduce RESULTS.md 14.14: cifar100 rho_ref 0.8741, eurosat rho_ref 0.7123, cifar100 "
    "hscore_gap +0.0350, eurosat hscore_gap +0.4110, cifar100 logme_gap -0.0140, eurosat logme_gap "
    "+0.3516.",
    "| cifar100 | P (frozen reference) | 1.0000 | +0.0000 | +0.0000 | 0.00 | 3.35 | 3.35 |",
    "| cifar100 | B (last block) | 0.9580 | -0.0839 | -0.0629 | 0.00 | 0.62 | 0.62 |",
    "| cifar100 | LP-FT | 0.9650 | +0.0629 | +0.0420 | 0.00 | 1.44 | 1.44 |",
    "| eurosat | P (frozen reference) | 1.0000 | +0.0000 | +0.0000 | 0.00 | 0.33 | 0.33 |",
    "| eurosat | B (last block) | 0.8322 | +0.2238 | +0.2098 | 0.40 | 0.00 | 0.00 |",
    "| eurosat | LP-FT | 0.6084 | +0.4126 | +0.2937 | 0.12 | 0.12 | 0.12 |",
    "| B minus P | shift | cifar100 | -0.0420 | yes | 3 | -0.0280, -0.0280, -0.0420 |",
    "| B minus P | shift | eurosat | -0.1678 | yes | 3 | -0.2098, -0.1329, -0.1678 |",
    "| B minus P | gap hscore | cifar100 | -0.0839 | opposite | 0 |",
    "| B minus P | gap logme | cifar100 | -0.0629 | opposite | 0 |",
    "| F minus B | shift | eurosat | -0.1199 | yes | 3 |",
    "| F minus LP-FT | shift | eurosat | +0.1039 | no prediction |  | -0.1157, +0.0443, +0.1729 |",
    "| F minus LP-FT | gap hscore | eurosat | -0.0015 | no prediction |  | +0.0854, +0.0816, "
    "+0.0577 |",
    "- B minus P, shift: predicted direction on 2 of 2 targets.",
    "- B minus P, gap hscore: predicted direction on 1 of 2 targets.",
    "- B minus P, gap logme: predicted direction on 1 of 2 targets.",
    "- F minus B, gap hscore: predicted direction on 2 of 2 targets.",
    "- F minus B, gap logme: predicted direction on 2 of 2 targets.",
    "| cifar100 | LP-FT | 84.07 | vit_base_patch14_dinov2.lvd142m | no |",
    "| eurosat | F (C6 gold) | 98.30 | vit_base_patch16_224.augreg_in21k_ft_in1k | yes |",
    "- C5 vision runs: 144; with a non-finite loss: 0; LP-FT start accuracy within 0.10 points of "
    "the frozen reference validation accuracy (largest of 72); last-block runs with frozen tensors "
    "checked unchanged: 72.",
]
INTRO = (
    "Task: Prof. Hazra (task list of 2026-11-30, Paper B): C5, the frozen-to-fine-tuned gap as "
    "adaptation deepens; this section is the vision subset (the knowledge-tracing part is 14.16). "
    "Design: docs/paperB_c5_adaptation_regimes_design.md (commit 318cda0, 2026-12-14, before any C5 "
    "code or run) fixed the vision subset (the 12-model heterogeneous zoo of 14.14 on CIFAR-100 and "
    "EuroSAT; P the C6 frozen logistic reference, F the C6 gold, B the last ViT block or ConvNeXt "
    "stage plus a new head, LP-FT a head started from the C6 logistic readout followed by full "
    "fine-tuning; B and LP-FT at the rate C6 chose for F; seeds 42, 1, 2) and its reading (whether "
    "the predicted order holds on k of 2 targets, descriptive). docs/paperB_c5_vision_amendment1.md (commit edda36d, "
    "2026-12-20) fixed the implementation choices after 14.14 and 14.16 were recorded and before "
    "any B or LP-FT run (the C6 golds, rates and frozen side were known; the B and LP-FT golds were "
    "new) and split the reading into per-pair counts on the mean gold and k of 3 single-seed golds; "
    "the F reproduction gate was checked on the Mac from the recorded C6 tables before that commit "
    "(no B or LP-FT data existed); the code and tests followed in commit 2a16d29. Evidence class: the regimes and the "
    "reading are pre-specified; with 2 targets and no interval the result is descriptive. "
    "Readouts: the LP-FT head is the C6 reference refit (StandardScaler and LogisticRegression at "
    "the recorded C) folded into the linear layer, accepted only if it reproduces the recorded "
    "reference accuracies exactly. The refit is node and thread dependent: a 4-CPU job on c0614 "
    "(12749834) missed deit_base_patch16_224.fb_in1k on CIFAR-100 by one validation image, and an "
    "8-CPU job on c0689 (12749917) missed vit_base_patch16_224.mae on EuroSAT by one test image; "
    "the readouts used come from d0147 for CIFAR-100 (job 12750083, the node that scored C6's "
    "CIFAR-100 frozen side; log md5 76bb03d4cebc7dfad855d78c95958964) and d0038 for EuroSAT (job "
    "12750547, a cascadelake node like d0031, which scored C6's EuroSAT side; log md5 "
    "ac7771119ae90cd222fe5a79299cc9c9), 24 of 24 equal to the frozen table; merged log md5 "
    "04061e6b933b4db0fcf0570b0685e1f2. The features were read from "
    "/projects/algl/dai.hany/c6_features/hetero (the amendment writes c6_features/<target>). "
    "Pilot: seed 42, both regimes, vit_base_patch16_224.augreg_in21k_ft_in1k and "
    "convnext_base.fb_in1k on CIFAR-100 (jobs 12750462 and 12750463); its slowest run, 429 s, "
    "projected about 17 GPU-hours for 144 runs, under the amendment's 40, so the seeds stayed 42, 1, 2 and the 4 pilot runs count as main "
    "runs. The other 140 runs came from slurm/generators/gen_c5_vision.sh (48 jobs, all COMPLETED "
    "0:0). Analysis: analysis/paperB_c5_vision.py (job 12755223), which stops unless the F rows "
    "reproduce 14.14. Definitions: golds per golds(), line 83 (P the frozen reference accuracy, F "
    "the C6 gold of analysis/paperB_c6_vision.py gold_cell(), line 150, B and LP-FT the mean test "
    "accuracy over seeds 42, 1, 2); shift = Spearman correlation between the frozen reference and "
    "a regime's gold (rho_ref), gap = rho_frozen minus rho_tuned per estimator and regret in "
    "accuracy points, per paperB_c6_vision.outcomes(), line 173; a difference within 1e-12 of zero "
    "counts as equal (direction(), line 111); the direction rows per directions(), line 115; the B "
    "trainable set per scripts/c5_vision.py set_trainable(), line 148.")
READ = (
    "_Read: descriptive (2 targets, no interval). The design's predicted order (P, B, F) holds on "
    "2 of 2 targets for the shift and on 1 of 2 for each gap. Per pair (amendment 1), for the "
    "shift, B minus P and F minus B are in the predicted direction (a lower correlation with the frozen reference "
    "for the deeper regime) on 2 of 2 targets on the mean gold and on 3 of 3 single-seed golds per "
    "target (B minus P -0.0420 on cifar100 and -0.1678 on eurosat; F minus B -0.0839 and -0.1199); "
    "since P's correlation is 1 by construction, B minus P could only fail if B's ranking equalled "
    "the reference's. Gaps: F minus B is in the predicted direction (a larger gap for the deeper "
    "regime) for both estimators on 2 of 2 targets, 3 of 3 seeds each (H-score +0.1189 and "
    "+0.1873, LogME +0.0490 and +0.1418; the smallest single-seed difference, +0.0070 for LogME on "
    "cifar100, equals the change one adjacent rank swap makes among 12 models). B minus P is in the predicted direction on eurosat "
    "(H-score +0.2238, LogME +0.2098, 3 of 3 seeds) and opposite on cifar100 (H-score -0.0839, "
    "LogME -0.0629, 0 of 3 seeds), so 1 of 2 targets per estimator; P's gap is 0 by construction, "
    "so B minus P is B's own gap, and on cifar100 both estimators correlate more with B's gold than "
    "with the frozen reference. Knowledge tracing (14.16) supported none of the three quantities "
    "under a different rule (intervals over targets there, a 2-target direction count here); the "
    "two are not pooled. LP-FT (no reading rule; the design's hypothesis placed it between P and F, "
    "which holds for the shift on cifar100, 0.9650, and not on eurosat): on eurosat its mean gold "
    "has the lowest correlation with the frozen reference of the four regimes (0.6084, against "
    "0.8322 for B and 0.7123 for F; lowest in 2 of 3 single-seed golds) and "
    "gaps of +0.4126 (H-score) and +0.2937 (LogME). F minus "
    "LP-FT changes sign across single seeds for the eurosat shift (-0.1157, +0.0443, +0.1729), and "
    "for the eurosat H-score gap the mean-gold difference (-0.0015) has the opposite sign to all 3 "
    "single-seed differences (the mean gold is ranked after averaging over seeds). Accuracy "
    "(descriptive): the mean test accuracy over the 12 models is 76.81 (P), 76.83 (B), 84.07 "
    "(LP-FT) and 81.59 (F) on cifar100, and 96.15, 96.79, 97.86 and 98.30 on eurosat; B uses F's "
    "rate and a new head, and no other rate was run. H-score and LogME have equal regrets in every "
    "row of Outcome 1 and 2; their largest regret is against P on both targets (3.35 and 0.33 "
    "points; checked here on the table). Run checks: 144 runs, 0 with a non-finite loss, every "
    "LP-FT start within 0.10 points of the frozen reference validation accuracy, 72 last-block runs "
    "with their frozen tensors unchanged. Limits: 2 targets; P is degenerate by construction; F "
    "comes from the C6 runs and B and LP-FT from these runs (two campaigns, as the design fixes); "
    "one rate per model, F's, so the B and LP-FT comparisons hold for that rate only; "
    "convnextv2_base.fcmae stays in although unstable under F on "
    "cifar100 (14.14); the readout refit reproduces C6 only on some nodes and thread settings._")
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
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


def check_data(d: Path) -> None:
    with (d / TABLE).open(newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if len(rows) != 32:
        sys.exit(f"ABORT: {TABLE} has {len(rows)} rows, expected 32; nothing written")
    mean = {(r["target"], r["regime"]): r for r in rows if r["gold"] == "mean"}
    if any(r["hscore_regret"] != r["logme_regret"] for r in mean.values()):
        sys.exit("ABORT: H-score and LogME regrets differ in a mean-gold row; nothing written")
    for t in ("cifar100", "eurosat"):
        reg = {g: float(mean[(t, g)]["hscore_regret"]) for g in ("probe", "block", "lpft", "full")}
        if max(reg, key=reg.get) != "probe" or sorted(reg.values())[-2] >= reg["probe"]:
            sys.exit(f"ABORT: {t} largest regret is not P's alone; nothing written")
    rho = {g: float(mean[("eurosat", g)]["rho_ref"]) for g in ("probe", "block", "lpft", "full")}
    if min(rho, key=rho.get) != "lpft" or sorted(rho.values())[1] <= rho["lpft"]:
        sys.exit("ABORT: LP-FT is not alone lowest in eurosat rho_ref; nothing written")
    gap = {(r["regime"], r["gold"]): float(r["hscore_gap"]) for r in rows
           if r["target"] == "eurosat"}
    diffs = {g: gap[("full", g)] - gap[("lpft", g)] for g in ("mean", "42", "1", "2")}
    if not (diffs["mean"] < 0 and all(diffs[s] > 0 for s in ("42", "1", "2"))):
        sys.exit("ABORT: eurosat F minus LP-FT H-score gap signs differ from the reading; "
                 "nothing written")


def build(d: Path) -> str:
    text = (d / REPORT).read_text()
    flat = " ".join(text.split())
    missing = [c for c in CHECKS if " ".join(c.split()) not in flat]
    if missing:
        sys.exit("ABORT, the report does not support the prose; nothing written:\n  "
                 + "\n  ".join(missing))
    extra = sorted(set(NUM.findall(READ)) - set(NUM.findall(text)))
    if extra:
        sys.exit(f"ABORT: the reading has numbers not in the report: {extra}; nothing written")
    check_data(d)
    lines = text.rstrip("\n").split("\n")
    if lines[0] != TITLE or lines[1] != "":
        sys.exit(f"ABORT: {REPORT} does not start with its title; nothing written")
    files = ([f"{p} {m}" for p, m in CODE.items()]
             + [f"benchmark_final/{n} {m}" for n, m in OUTS.items()] + [" ".join(READOUT_LOG)]
             + [" ".join(ANALYSIS_LOG)])
    L = ["", HEAD, ""] + wrap(INTRO)
    L += [""] + wrap("Files (md5): " + ", ".join(files) + ".")
    L += [""] + wrap("Report as written by analysis/paperB_c5_vision.py, its title replaced by "
                     "this heading and its headings lowered two levels:")
    L += [""] + [lower(ln) for ln in lines[2:]]
    L += [""] + wrap(READ)
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default="benchmark_final",
                    help="folder holding the outputs of job 12755223")
    ap.add_argument("--readout-log", default=READOUT_LOG[0])
    ap.add_argument("--analysis-log", default=ANALYSIS_LOG[0])
    a = ap.parse_args()
    d = Path(a.reports)
    for p, m in CODE.items():
        pinned(p, m)
    for n, m in OUTS.items():
        pinned(d / n, m)
    pinned(Path(a.readout_log), READOUT_LOG[1])
    pinned(Path(a.analysis_log), ANALYSIS_LOG[1])
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 14.18")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if not heads or heads[-1] != LAST or src.count(LAST) != 1:
        sys.exit("ABORT: the last 14.x section is not 14.17; nothing written")
    if src.count(ANCHOR) != 1 or src.index(ANCHOR) < src.index(LAST):
        sys.exit("ABORT: the section 15 anchor is not found exactly once after 14.17; "
                 "nothing written")
    i = src.index(ANCHOR)
    out = src[:i] + "\n" + build(d).rstrip("\n") + src[i:]
    if chr(0x2014) in out:
        sys.exit("ABORT: an em dash in the new text; nothing written")
    TARGET.write_text(out, encoding="utf-8")
    print("ok: 14.18")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
