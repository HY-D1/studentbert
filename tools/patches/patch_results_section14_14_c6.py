from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "96ca79e0023c90186d184586696ccbce"
BF = Path("benchmark_final")
REPORT = BF / "paperB_c6_vision_report.md"
POSTHOC = BF / "paperB_c6_posthoc_report.md"
PINNED = {
    Path("docs/paperB_c6_vision_design.md"): "1dfd7a9a1e64637f21b9ac53f50b0c19",
    Path("docs/paperB_c6_finetune_protocol.md"): "85992c3e3c7bc74ba9cf0392f0cb5455",
    Path("docs/paperB_c6_amendment_bn_momentum.md"): "f6142a4bf7299375d033ce56158830a7",
    Path("scripts/c6_setup_data.py"): "7e4104542242c9b427d720d00029560c",
    Path("scripts/c6_extract.py"): "f7f34fdfe323a4ad196ef53c1873a63a",
    Path("scripts/c6_score.py"): "4da39bbcda099dbc8bf311ba2658363c",
    Path("scripts/c6_finetune.py"): "fb6e5c78eaef09be8754e08b8274d887",
    Path("scripts/c6_pilot_report.py"): "02434e14223488920b8277d52cf786d9",
    Path("slurm/generators/gen_c6_gold.sh"): "2585978beb4baccbac2bd4030e22209b",
    Path("analysis/paperB_c6_vision.py"): "78e40705383c134c0124ff3aef0dcf02",
    Path("tests/test_paperB_c6_vision.py"): "bdff15dcc3d0d495485a1ebca29c1ff5",
    Path("analysis/paperB_c6_posthoc.py"): "d258ffae6ac0d66e91ee71e32465dc2e",
    Path("tests/test_paperB_c6_posthoc.py"): "7bc2fa1d3715a456acdad742afa0087f",
    Path("configs/c6/logme2021_table5.tsv"): "9ed0efc5cc9c381bb906638eb4d26618",
    BF / "c6_frozen_standard_cifar100.tsv": "063858014bc8df2df6a09d70fba9f771",
    BF / "c6_frozen_standard_pets.tsv": "92c15817d886738b49dfe55dd0bf493a",
    BF / "c6_frozen_standard_eurosat.tsv": "2591fd9eaacf8c762120c4e4124941fb",
    BF / "c6_frozen_standard_bloodmnist.tsv": "8d48b66eb30503d6d5efd8a1276cb654",
    BF / "c6_frozen_hetero_cifar100.tsv": "f7d4074df8557e8a090776718d64b23b",
    BF / "c6_frozen_hetero_pets.tsv": "2a4f91876ccbd5cb7b42aa1c259852c3",
    BF / "c6_frozen_hetero_eurosat.tsv": "2034d18e144a23cd6bcae116e5b4922d",
    BF / "c6_frozen_hetero_bloodmnist.tsv": "75afefa37463cabd26800046b3b62fb6",
    REPORT: "2d7515b799b4b4e83690275a2e8f8cd1",
    BF / "paperB_c6_vision.tsv": "3428cf54656de1aa72feeb2f663dfbcf",
    BF / "paperB_c6_vision_gold.tsv": "b5bdd82cc27c71dd81628bf9d213e63d",
    POSTHOC: "b6c8aec11f284ba00d302a341a9e0fe3",
}
HEAD = "### 14.14 C6. Vision benchmark with two zoos and domain-shifted targets"
LAST = "### 14.13 D6 and E2. Tuned logistic and MLP frozen readouts on knowledge tracing"
ANCHOR = "\n\n## 15. Corrections"
TITLE = "# C6 vision benchmark: fine-tuned gold, shift and estimator gaps"
POST_TITLE = "# C6 post-hoc diagnostics (not pre-specified)"
POST_HEAD = "#### C6 post-hoc diagnostics (not pre-specified)"
CHECKS = [
    "- Run records: 828; accuracy recomputed from the saved predictions and equal in all; "
    "prediction md5s equal the records; script md5 fb6e5c78eaef09be8754e08b8274d887 in 819, none "
    "in the 9 kept pilot runs (amendment); runs with a non-finite loss: 0.",
    "| standard | pets | 0.0001 x8, 0.0003 x2, 0.001 x1 | 9 of 11 |",
    "| standard | cifar100 | 0.7455 | 0.7091 to 0.7727 | densenet201 | no | 1.58 | 3.24 |",
    "| standard | pets | 0.8364 | 0.7517 to 0.8383 | inception_v3 | yes | 0.00 | 1.23 |",
    "| standard | eurosat | 0.4749 | 0.4406 to 0.6849 | densenet201 | no | 0.18 | 0.19 |",
    "| standard | bloodmnist | 0.2273 | -0.0961 to 0.1007 | densenet201 | no | 0.06 | 0.06 |",
    "| hetero | cifar100 | 0.8741 | 0.8531 to 0.9021 | vit_base_patch14_dinov2.lvd142m | no | 0.16 "
    "| 9.49 |",
    "| hetero | pets | 0.7692 | 0.6970 to 0.7762 | vit_base_patch14_dinov2.lvd142m | no | 0.10 | "
    "1.57 |",
    "| hetero | eurosat | 0.7123 | 0.5385 to 0.7671 | vit_base_patch16_224.dino | no | 0.12 | 0.37 |",
    "| hetero | bloodmnist | -0.1333 | -0.6277 to 0.2772 | vit_base_patch16_224.dino | no | 0.19 | "
    "0.15 |",
    "### H1: Mixed (shift 1/4, gap 7/8, opposite shift 2/4)",
    "### H2 standard: Supported (shift 4/4, gap 6/8, opposite shift 0/4)",
    "### H2 hetero: Supported (shift 4/4, gap 8/8, opposite shift 0/4)",
    "| cifar100 | 9 | +0.8333 | You et al. 2021 (LogME, arXiv 2102.11005 v3) Table 5 p. 13 |",
    "| pets | 9 | +0.3889 | You et al. 2021 (LogME, arXiv 2102.11005 v3) Table 5 p. 13 |",
    "- H1, 11 models: Mixed (shift 2/4, gap 7/8, opposite shift 2/4).",
    "- H2 hetero, 11 models: Supported (shift 4/4, gap 8/8, opposite shift 0/4).",
    "| standard | cifar100 | 72.32 | 79.07 | 6.75 | 2.19 | 0.72 | 0.30 | 0.14 |",
    "| standard | pets | 89.25 | 92.77 | 3.52 | 1.20 | 0.02 | 0.28 | 0.24 |",
    "| standard | eurosat | 98.09 | 98.55 | 0.46 | 0.17 | 0.02 | 0.10 | 0.58 |",
    "| standard | bloodmnist | 99.01 | 99.15 | 0.15 | 0.05 | 0.01 | 0.09 | 1.85 |",
    "| hetero | cifar100 | 31.65 | 91.08 | 59.43 | 15.52 | 0.04 | 3.48 | 0.22 |",
    "| hetero | pets | 90.02 | 94.86 | 4.83 | 1.42 | 0.10 | 0.26 | 0.18 |",
    "| hetero | eurosat | 95.93 | 98.68 | 2.75 | 0.73 | 0.05 | 0.31 | 0.43 |",
    "| hetero | bloodmnist | 98.97 | 99.21 | 0.24 | 0.08 | 0.02 | 0.09 | 1.19 |",
    "mnasnet1_0 89.25 against 90.90",
    "Single-seed rows with a positive estimation part: 8 of 48:",
    "| hetero | cifar100 | convnextv2_base.fcmae 31.65 against 44.21 |",
    "Models below their frozen reference: 10 of 92.",
]
INTRO = (
    "Task: Prof. Hazra (task list of 2026-11-30, Paper B): C6, on a homogeneous supervised zoo "
    "frozen and fine-tuned rankings may largely agree, so the standard 11-model zoo alone could "
    "show a small gap; she asked for the hypothesis written down before running, two zoos, one or "
    "two domain-shifted 2D targets and a reduced grid of 3 learning rates and 3 seeds, reusing "
    "published per-model results for the standard zoo where possible. Design: "
    "docs/paperB_c6_vision_design.md (commit 318cda0, 2026-12-14), committed before any C6 code "
    "or run, fixed the hypotheses (H1: on the same targets the frozen-to-fine-tuned shift is larger "
    "in the heterogeneous zoo; H2: within each zoo it is larger on the domain-shifted targets), "
    "the candidates (standard: 11 torchvision ImageNet models; heterogeneous: 12 timm ViT-B and "
    "ConvNeXt-B models, supervised, self-supervised and CLIP-style), the targets (natural: "
    "CIFAR-100, Pets; shifted: EuroSAT, BloodMNIST), the recipe, outcomes 1 to 5 and the reading "
    "rule. The protocol docs/paperB_c6_finetune_protocol.md (commit b5947cd, 2026-12-17) fixed "
    "implementation details before any fine-tuning run. After the 12-run pilot and before the "
    "main runs, the amendment docs/paperB_c6_amendment_bn_momentum.md (commit b5d51b1, 2026-12-17) "
    "set BatchNorm momentum to 0.1 in every network: only mnasnet1_0 changes, its 3 pilot runs "
    "were rerun and the other 9 pilot runs count as main runs. Superseded pilot finding (from the "
    "amendment): mnasnet1_0 on CIFAR-100, seed 42, reached a fine-tuned validation accuracy of "
    "49.20, 52.10 and 22.00 at rates 1e-4, 3e-4 and 1e-3 against 65.90 for its frozen logistic "
    "reference, with BatchNorm momentum 1 - 0.9997 in torchvision's MNASNet. Runs: frozen features and scores from scripts/c6_extract.py and "
    "scripts/c6_score.py (92 rows); 828 fine-tuning runs of scripts/c6_finetune.py: 816 from 276 jobs of "
    "slurm/generators/gen_c6_gold.sh (all COMPLETED, no error files; the 12 pilot cells skip seed "
    "42), the 3 mnasnet1_0 pilot reruns and the 9 kept pilot runs. The analysis "
    "(analysis/paperB_c6_vision.py and its test, commit fc1ae79) was tested on synthetic fixtures "
    "and on the md5 pins of the real inputs only, then run once on the cluster (test job 12709309, "
    "analysis job 12709327). Evidence class: pre-specified for outcomes 1 to 5 and the reading. "
    "Definitions in analysis/paperB_c6_vision.py: the gold of a model and target is the rate with "
    "the highest mean validation accuracy over seeds 42, 1, 2 (smaller rate on a tie), scored by "
    "the mean test accuracy at that rate, and single-seed golds take seed s at the same rate "
    "(gold_cell(), line 150); rho_ref is the Spearman correlation between the frozen logistic "
    "reference test accuracy and the gold, the gap is rho_frozen minus rho_tuned per estimator, "
    "regrets are in accuracy points against the best gold, and the F1 parts are divided by the "
    "mean regret of a random pick (outcomes(), line 173); a rank-1 tie in any selector stops the "
    "script (pick(), line 158; none occurred); a comparison holds when the predicted direction "
    "holds on the mean gold and in at least 2 of the 3 single-seed golds (holds(), line 196), a "
    "larger shift being a lower rho_ref (comparisons(), line 203); Supported needs 4 of 4 shift and "
    "at least 6 of 8 gap comparisons, Contradicted the opposite direction in 4 of 4 shift "
    "comparisons, and Mixed is anything else (reading(), line 222). Outcome 5 uses "
    "configs/c6/logme2021_table5.tsv, the fine-tuned accuracies of You et al. (2021, LogME, arXiv "
    "2102.11005 v3, Table 5), which cover 9 of the 11 standard models (their zoo lacks resnet34 and "
    "mnasnet1_0) and only CIFAR-100 and Pets; the design's descriptive standard-zoo table on the "
    "published natural targets (frozen side only) is not produced here. The post-hoc diagnostics "
    "(analysis/paperB_c6_posthoc.py and its test) were written after the C6 report was read; they "
    "change no rule and no result and are descriptive: the heterogeneous zoo without "
    "convnextv2_base.fcmae (results(), line 34), the seed spread (sample SD over the 3 seeds) "
    "against the spread of the mean gold across models (population SD; spread(), line 41), the "
    "golds below their frozen reference, and the estimation part on single-seed golds.")
READ = (
    "_Read: by the design's reading rule, H2 is Supported in both zoos (standard: shift 4/4, gap "
    "6/8; heterogeneous: shift 4/4, gap 8/8), so within each zoo the frozen-to-fine-tuned shift is "
    "larger on the domain-shifted targets than on the natural ones. H1 is Mixed (shift 1/4, gap "
    "7/8, opposite shift 2/4): the estimators' gap is larger in the heterogeneous zoo in 7 of 8 "
    "comparisons, but the estimator-free shift is larger there only on Pets (on the mean gold and in "
    "2 of 3 seeds), smaller on CIFAR-100 (rho_ref 0.8741 against 0.7455) and EuroSAT (0.7123 against "
    "0.4749), and on BloodMNIST larger on the mean gold (-0.1333 against 0.2273) but in only 1 of 3 "
    "seeds. The reading is a direction count over 4 targets, not a significance claim. On the "
    "expected baseline, the standard zoo on natural targets, rho_ref is 0.7455 (CIFAR-100) and "
    "0.8364 (Pets). The shifted targets are near the accuracy ceiling, which limits what the H2 "
    "result shows. Post hoc: the mean golds on EuroSAT and BloodMNIST lie between 95.93 and 99.21 "
    "points; on BloodMNIST they span 0.15 points (standard) and 0.24 (heterogeneous) across models, "
    "and the mean seed SD is larger than the SD across models (ratio 1.85 and 1.19; EuroSAT 0.58 and "
    "0.43; natural targets 0.14 to 0.24), so seed noise is comparable to the spread of the golds "
    "being ranked and the larger shift on BloodMNIST is in part a reordering of models whose golds "
    "are nearly equal (single-seed rho_ref -0.6277 to 0.2772 in the heterogeneous zoo). On the "
    "shifted targets a random pick loses 0.06 to 0.37 points and the frozen reference pick 0.06 to "
    "0.19 (more than a random pick on heterogeneous BloodMNIST, 0.19 against 0.15). Post hoc, "
    "removing convnextv2_base.fcmae (chosen after its result was seen; its CIFAR-100 gold is 31.65 "
    "against a frozen reference of 44.21) leaves H1 Mixed (shift 2/4, gap 7/8, opposite shift 2/4) "
    "and H2 Supported in the heterogeneous zoo (shift 4/4, gap 8/8). After the BatchNorm amendment "
    "no standard-zoo CIFAR-100 gold is below its frozen reference, mnasnet1_0 included (its Pets "
    "gold is, 89.25 against 90.90). On the mean gold the estimation part of the F1 table is at or "
    "below zero in every row, so there the estimators' picks lose no more than the frozen reference "
    "pick; post hoc, it is positive in 8 of 48 single-seed rows, all in the heterogeneous zoo. "
    "Outcome 5 (descriptive; recipes differ): Kendall tau-b between the standard-zoo gold and the "
    "published accuracies is +0.8333 on CIFAR-100 and +0.3889 on Pets over 9 models. Limits: 10 of "
    "92 golds are below their frozen reference, 9 of them on Pets; the gold rate is at a grid edge "
    "for 5 to 9 of the 11 or 12 models in each cell (standard Pets 9 of 11), and the design does not "
    "extend the grid; zoo type is not a single controlled variable (the heterogeneous zoo also "
    "differs in era, size and pretraining data); domain shift rests on two datasets; one recipe per "
    "zoo, with training caps and 10 epochs below published recipes; the 9 kept pilot runs predate "
    "the record's script md5._")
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


def lower(ln: str, add: str, levels: tuple[int, ...]) -> str:
    m = HEADING.match(ln)
    if not m:
        return ln
    if len(m.group(1)) not in levels:
        sys.exit("ABORT: an unexpected heading level in a report; nothing written")
    return add + ln


def body(path: Path, title: str, add: str, levels: tuple[int, ...]) -> list[str]:
    lines = path.read_text().rstrip("\n").split("\n")
    if lines[0] != title or lines[1] != "":
        sys.exit(f"ABORT: {path} does not start with its title; nothing written")
    return [lower(ln, add, levels) for ln in lines[2:]]


def build() -> str:
    for p, m in PINNED.items():
        pinned(p, m)
    text = REPORT.read_text() + "\n" + POSTHOC.read_text()
    flat = " ".join(text.split())
    missing = [c for c in CHECKS if " ".join(c.split()) not in flat]
    if missing:
        sys.exit("ABORT, the reports do not support the prose; nothing written:\n  "
                 + "\n  ".join(missing))
    extra = sorted(set(NUM.findall(READ)) - set(NUM.findall(text)))
    if extra:
        sys.exit(f"ABORT: the reading has numbers not in the reports: {extra}; nothing written")
    L = ["", HEAD, ""] + wrap(INTRO)
    L += [""] + wrap("Files (md5): " + ", ".join(f"{p} {m}" for p, m in PINNED.items()) + ".")
    L += [""] + wrap("Report as written by analysis/paperB_c6_vision.py, its title replaced by "
                     "this heading and its headings lowered two levels:")
    L += [""] + body(REPORT, TITLE, "##", (2, 3))
    L += ["", POST_HEAD, ""] + wrap("Post-hoc report as written by analysis/paperB_c6_posthoc.py, "
                                    "its title replaced by this heading and its headings lowered "
                                    "three levels:")
    L += [""] + body(POSTHOC, POST_TITLE, "###", (2,))
    L += [""] + wrap(READ)
    return "\n".join(L) + "\n"


def main() -> None:
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 14.14")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if not heads or heads[-1] != LAST or src.count(LAST) != 1:
        sys.exit("ABORT: the last 14.x section is not 14.13; nothing written")
    if src.count(ANCHOR) != 1 or src.index(ANCHOR) < src.index(LAST):
        sys.exit("ABORT: the section 15 anchor is not found exactly once after 14.13; "
                 "nothing written")
    i = src.index(ANCHOR)
    out = src[:i] + "\n" + build().rstrip("\n") + src[i:]
    if chr(0x2014) in out:
        sys.exit("ABORT: an em dash in the new text; nothing written")
    TARGET.write_text(out, encoding="utf-8")
    print("ok: 14.14")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
