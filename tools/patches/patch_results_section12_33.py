from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "b5bf7e74c328cf25a65c3e099f3d8475"
BF = Path("benchmark_final")
PINNED = {
    Path("tools/ft_rerun_gap.py"): "efcf95e7f1350328ae1edbc62eeb0f94",
    Path("tests/test_ft_rerun_gap.py"): "6532d43f6177f0f599285e9f4277f1dc",
    Path("tools/compare_ft_epochs.py"): "16fbc8a6b27de3bec529729e1dec032e",
    Path("scripts/task4_early_ft.py"): "9c87a401c955fc90aca772e5c17cbf08",
    BF / "ft_rerun_gap_report.md": "1513125648f667bb43330dff34ad796f",
    BF / "ft_rerun_gap.tsv": "cf318c68a1ae06a1f72739fda71cc5ee",
}
REPORT = BF / "ft_rerun_gap_report.md"
HEAD = ("### 12.33 NLP rerun gap, stage 1: what differs between the recorded 3-epoch runs and the "
        "10-epoch reruns (tools/ft_rerun_gap.py, commit 47b36cc, job 12284986)")
ANCHOR = "\n\n## 13. Cross-domain check"
CHECKS = [
    "Pairs: 630.",
    "- torch: differs in 0 of 630; old ['2.5.1+cu121']; new ['2.5.1+cu121']",
    "- transformers: differs in 0 of 630; old ['4.46.3']; new ['4.46.3']",
    "- gpu: differs in 0 of 630; old ['Tesla V100-SXM2-32GB']; new ['Tesla V100-SXM2-32GB']",
    "val_majority differs in 0 of 630.",
    "| 1 | 0.0014 | 0.4315 | 246 |",
    "| 3 | 0.0050 | 0.4730 | 142 |",
    ("Pairs with a gap above 0.05: 32; of these, exactly one run collapsed (validation accuracy "
     "equal to val_majority) in 8."),
    "| cardiffnlp/twitter-roberta-base | 90 | 0 | 10 |",
    "| roberta-base | 90 | 6 | 14 |",
    "| rte | 126 | 23 | 25 |",
    "| airline | 126 | 91 | 0 |",
    "| distilbert-base-uncased | 90 | 45 | 0 |",
    "Files: ft_rerun_gap.tsv cf318c68a1ae06a1f72739fda71cc5ee",
]
INTRO = (
    "Task: Prof. Hazra's third ask of 2026-11-25, to understand why the earlier and the newer NLP "
    "runs differ so much (12.29: 44, 40 and 42 of 210 runs identical in epochs 1 to 3 per seed "
    "group; largest difference 0.4730). Her paper plan of the same day lists resolving the NLP "
    "reproduction issues for Paper B, while the reruns belong to Paper C, so this section is filed "
    "with the shared results. Design: context/designs/nlp_rerun_gap_design.md (md5 "
    "e84a7ffa848407765a2d31e7caa39621), written on 2026-11-29 before the tool ran on the real runs "
    "and kept outside the repository (Harry, 2026-11-24), so this is designed before the run, not "
    "pre-specified by commit; the read-outs are descriptive. Run: job 12284986 on 2026-12-01 at "
    "commit 0a68255 (the tool unchanged since 47b36cc), tests 3 passed, 0 failed. Each of the 630 "
    "10-epoch reruns (/projects/algl/dai.hany/task4/early_ft10, early_ft10_fresh, early_ft10_p3; "
    "210 each, 7 encoders x 5 tasks x 2 poolings x 3 seeds) is paired with the recorded run at the "
    "same path in early_ft, early_ft_fresh and early_ft_p3, after the validity checks of "
    "tools/compare_ft_epochs.py (same data indices and settings, epochs present). Gaps are "
    "absolute differences in validation accuracy as a fraction (0.4730 is 47.30 points); a run "
    "counts as collapsed when its validation accuracy equals its val_majority (the share of the "
    "most common validation label) at any of epochs 1 to 3. The NLP results of 12.15, 12.16 and "
    "12.18 to 12.20 use the recorded runs and are not rescored here.")
READ = (
    "_Read: library versions, GPU type and the validation label shares are the same in all 630 "
    "pairs, so the gap between the recorded runs and the reruns is not a change of software, "
    "hardware type or validation labels. The runs already differ after the first epoch (246 of "
    "630 pairs equal at epoch 1, 142 at epoch 3; median gap 0.0014 at epoch 1 and 0.0050 at epoch "
    "3) and differ most on RTE (25 of the 32 pairs above 0.05) and on roberta-base and "
    "twitter-roberta (14 and 10). This fits nondeterministic GPU arithmetic (the fine-tune sets no "
    "determinism flags) pushed apart by unstable fine-tuning, but this stage does not test it: "
    "only 8 of the 32 large gaps have exactly one run collapsed, and the run files record row "
    "indices, not the dataset text, so a change of dataset content with the same label shares is "
    "not ruled out. The design's stage 2 (repeat runs with and without determinism flags) is the "
    "test._")
NUM = re.compile(r"\d+(?:\.\d+)?")


def pinned(p: Path) -> None:
    if not p.is_file():
        sys.exit(f"ABORT: {p} is missing; nothing written")
    got = hashlib.md5(p.read_bytes()).hexdigest()
    if got != PINNED[p]:
        sys.exit(f"ABORT: {p} md5 {got}, expected {PINNED[p]}; nothing written")


def wrap(text: str) -> list[str]:
    return textwrap.wrap(text, width=100, break_long_words=False, break_on_hyphens=False)


def build() -> str:
    for p in PINNED:
        pinned(p)
    report = REPORT.read_text()
    flat = " ".join(report.split())
    missing = [c for c in CHECKS if " ".join(c.split()) not in flat]
    if missing:
        sys.exit("ABORT, the report does not support the prose; nothing written:\n  "
                 + "\n  ".join(missing))
    extra = sorted(set(NUM.findall(READ)) - set(NUM.findall(report)))
    if extra:
        sys.exit(f"ABORT: the reading has numbers not in the report: {extra}")
    if any(ln.startswith("#") for ln in report.splitlines()):
        sys.exit("ABORT: the report has headings; this patcher expects none; nothing written")
    L = [HEAD, ""] + wrap(INTRO)
    L += [""] + wrap("Files (md5): " + ", ".join(f"{p} {m}" for p, m in PINNED.items()) + ".")
    L += [""] + wrap("Report as written by tools/ft_rerun_gap.py:") + [""]
    L += report.rstrip("\n").split("\n")
    L += [""] + wrap(READ)
    return "\n".join(L)


def main() -> None:
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 12.33")
        print("md5", hashlib.md5(TARGET.read_bytes()).hexdigest(), TARGET)
        return
    if hashlib.md5(src.encode()).hexdigest() != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    if src.count(ANCHOR) != 1:
        sys.exit(f"ABORT: anchor {ANCHOR.strip()!r} found {src.count(ANCHOR)} times; nothing "
                 "written")
    new = build()
    if chr(0x2014) in new:
        sys.exit("ABORT: an em dash in the new text; nothing written")
    out = src.replace(ANCHOR, "\n\n" + new + ANCHOR, 1)
    print("ok: 12.33")
    TARGET.write_text(out, encoding="utf-8")
    print("md5", hashlib.md5(TARGET.read_bytes()).hexdigest(), TARGET)


if __name__ == "__main__":
    main()
