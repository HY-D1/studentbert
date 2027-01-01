from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "dff00b83e0406220735f312af182b634"
LAST = "### 15.28 Paper C: 12.27 with separate selection and reference runs and every cost counted"
HEAD = ("### 15.29 Papers B and C: saved models, one-class runs among the NLP reruns (12.33), and a "
        "correction of 12.22")
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
REFERENCES = re.compile(r"\b1[245]\.\d\d?\b")
CODE = {
    "docs/paperC_saved_run_checks_design.md": "50eea629c3e93be81943f590825fa1a4",
    "analysis/paperC_saved_run_checks.py": "fa8f55501a4fa7fda10dd5383be190f7",
    "tests/test_paperC_saved_run_checks.py": "dfc3fba4d477f9e33b78f7d04f316946",
    "docs/paperC_evaluation_split_design.md": "da3b8505857d65ccb7dec07f32a90c2a",
    "tools/ft_rerun_top.py": "329e8408ce51947497f88effcf061793",
    "tests/test_ft_rerun_top.py": "25fb0689422861b235f57b72dc3f3f29",
    "scripts/finetune_edubert.py": "6e2f70315b430e873c2e94f032309aed",
    "scripts/task4_early_ft.py": "9c87a401c955fc90aca772e5c17cbf08",
    "analysis/regret_compute.py": "fd4288700ffd9af74fe92911371935ae",
    "analysis/kt_finetune_cost.py": "f0470c7cd0b60990e8955bb9439d846d",
}
LINES = {
    ("scripts/finetune_edubert.py", 275): "val_AUC=",
    ("scripts/finetune_edubert.py", 278): "if val_auc > best_val:",
    ("scripts/finetune_edubert.py", 281): "torch.save(",
    ("scripts/task4_early_ft.py", 173): 'record["epochs"].append(',
    ("scripts/task4_early_ft.py", 175): '"epoch_s"',
    ("analysis/regret_compute.py", 177): 'r["feature_extraction_time"] + r["scoring_time"]',
    ("analysis/regret_compute.py", 211): 'r["extract_s"] + r["scoring_s"]',
    ("analysis/kt_finetune_cost.py", 7): "was run twice",
}
CHECK_REPORT = (Path("benchmark_final/paperC_saved_run_checks_report.md"),
                "292632c6c5119560cd3143b39cc8a103", "# Saved StudentBERT models and one-class NLP runs")
LIST_REPORT = (Path("benchmark_final/paperC_ft_rerun_top20.md"), "197f79284ff2b93291ffc4fd03650516",
               "# The 20 runs with the largest differences between the two NLP campaigns")
CHECKS = [
    "- Jobs per run: 1 (336 runs).",
    "- Campaign: TG1 (264 runs), N3000P (72 runs).",
    "- Runs with an older, excluded copy under the same name: 36 (campaign W6 36).",
    "- Model files that exist and are not empty: 336 of 336. Their contents were not checked.",
    "- GPU hours with each job counted once equal the recorded table of 12.22 on all 7 targets; total 32.8.",
    "Exactly one of the two runs is one-class in 12 of 20, both in 0. Of these runs, 2 match the largest class and "
    "10 a smaller one.",
    "| the 20 largest | 20 | 8 | 12 | 0 |",
    "| the others | 610 | 598 | 5 | 7 |",
    "| agnews | 126 | 126 | 0 | 0 |",
    "| airline | 126 | 126 | 0 | 0 |",
    "| mnli | 126 | 121 | 4 | 1 |",
    "| qnli | 126 | 125 | 1 | 0 |",
    "| rte | 126 | 108 | 12 | 6 |",
    "- task: rte 14, mnli 4, qnli 2",
    "- model: roberta-base 11, cardiffnlp/twitter-roberta-base 7, dmis-lab/biobert-v1.1 2",
    "- at_epoch: neither 18, earlier run 2",
    "Pairs that differ in torch, transformers, gpu: 0 of 20.",
]
QUOTES = [
    "whole training split). Every target, candidate and seed was run twice (campaigns TG1 and N3000P); a",
    "| ednet | 48 | 19.83 | 3.30 | 23.3 to 35.9 | v100-sxm2 | 2 |",
    "fine-tuning, but this stage does not test it: only 8 of the 32 large gaps have exactly one run",
]
OWN = [
    "Task: Prof. Hazra (document \"Paper C: First Four Tasks\", received 2027-01-01), Task 1 (what was saved, and whether "
    "the scoring times include feature extraction) and Task 4 (the 20 NLP pairs of 12.33 with the largest "
    "differences, and whether a run predicts only one class). The sentence of 12.22 on reruns was found wrong on the way "
    "and is corrected here. No model was trained or run.",
    "Evidence class: descriptive. The list of the 20 pairs has its design in docs/paperC_evaluation_split_design.md "
    "(commit d1acf67, script f1527be) and ran in job 13189010, the job of 15.28. The second check has its own design, "
    "docs/paperC_saved_run_checks_design.md (commit 0cb5c63), one commit before the script and its test (1d4dfa2), which were "
    "already written by then. That design states what was known: the 336 model files, the list, the 12 of 20 read from it, and, "
    "from a trial of part A on the Mac, one job per run, 36 older copies and equal hours. The any-epoch column of the list had been "
    "read before too. The class counts and the numbers for all 630 pairs were not. Run: job 13190207 (CPU, "
    "2027-01-01, COMPLETED 0:0, 19 s), once, after its 4 tests passed. Both reports were rebuilt on the Mac from "
    "the printed output with the same md5, and the two agree on the 20 pairs, their accuracies and largest class shares.",
]
NOTE = (
    "Sources for what was saved: scripts/finetune_edubert.py prints the training loss and validation AUC of "
    "every epoch (line 275) and saves the model when the validation AUC is above every earlier one (lines 278 "
    "to 283), one file per run name (the versions used for the 336 runs are older and save by the same rule); "
    "scripts/task4_early_ft.py records training loss, validation accuracy, validation loss and times per epoch "
    "(lines 173 to 175) and saves no model. Scoring time is extraction plus scoring in "
    "analysis/regret_compute.py, line 177 for StudentBERT and line 211 for NLP.")
READ = (
    "_Read: saved files. No prediction per example was saved at any epoch for the 336 StudentBERT runs of 12.22 "
    "or the NLP runs of 12.33. All 336 StudentBERT runs have a model file, from the epoch with the best "
    "validation AUC; the NLP runs have none. The contents of the files were not checked. For the 36 runs with "
    "an older copy of campaign W6 under the same name, one file is left, and which run wrote it was not "
    "checked. The scoring cost in 12.27 includes feature extraction on both benchmarks. Correction of 12.22: "
    "the sentence \"Every target, candidate and seed was run twice (campaigns TG1 and N3000P)\" is wrong. Each "
    "of the 336 runs is one job, 264 in TG1 and 72 in N3000P, listed once for test AUC and once for calibration "
    "error; the 2 in the column \"copies per run\" of 12.22 counts these rows, and the docstring of "
    "analysis/kt_finetune_cost.py has the same error. The median of its copies in 12.22 is the time of that one "
    "job. The costs of 12.22 stand: with each job counted once the hours are equal on all 7 targets (total "
    "32.8). NLP reruns: the 20 largest differences are between 47.30 and 8.30 points. 14 are on rte, 4 on mnli "
    "and 2 on qnli; 11 are roberta-base, 7 twitter-roberta-base and 2 biobert. In 12 of the 20, the six largest "
    "included, exactly one of the two runs has the accuracy of a run that predicts one class at that epoch; in "
    "the other 610 pairs this is so in 5, and both runs have it in 7. In 10 of the 12 the class is a smaller "
    "one. With the largest class only, as in 12.33, 2 of the 20 show it at that epoch and 8 at any of epochs 1 "
    "to 3, the rule of 12.33; these 8 are the pairs of its \"only 8 of the 32 large gaps\", which leaves out 4 "
    "of the 12 pairs here (rows 9, 11, 12 and 14). The other pairs of those 32 are not listed separately here. "
    "No agnews or airline pair shows the sign at that epoch. Limits: equal accuracy is a sign and not a proof, "
    "and a normal run can hit a class count by chance, most easily on rte (146 and 131 rows). The 20 were "
    "chosen by the size of the difference, which favors pairs with one poor run, and taking the epoch of the "
    "largest difference can add to this. 126 of the 610 have no difference at epochs 1 to 3 (12.29); they are "
    "taken at epoch 1 and cannot have exactly one. This describes the differences and does not show their "
    "cause; 15.17 (4 of the 630 settings) shows that GPU nondeterminism alone can give large gaps, not that it "
    "gave these, and a change of data or encoder files between the campaigns is still not ruled out._")


def md5b(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def pinned(p: Path, want: str) -> str:
    if not p.is_file() or md5b(p.read_bytes()) != want:
        sys.exit(f"ABORT: {p} is missing or not {want}; nothing written")
    return p.read_text(encoding="utf-8")


def wrap(text: str) -> list[str]:
    return textwrap.wrap(text, width=100, break_long_words=False, break_on_hyphens=False)


def numbers(text: str) -> set[str]:
    return set(NUM.findall(REFERENCES.sub("", text)))


def main() -> None:
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 15.29")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    if [ln for ln in src.split("\n") if ln.startswith("### ")][-1] != LAST or src[-1] != "\n":
        sys.exit("ABORT: RESULTS.md does not end with 15.28; nothing written")
    code = {p: pinned(Path(p), m).split("\n") for p, m in CODE.items()}
    for (p, n), want in LINES.items():
        if want not in code[p][n - 1]:
            sys.exit(f"ABORT: {p} line {n} does not hold {want!r}; nothing written")
    reports = []
    for path, want, title in (CHECK_REPORT, LIST_REPORT):
        text = pinned(path, want)
        if not text.startswith(title + "\n"):
            sys.exit(f"ABORT: unexpected title in {path}; nothing written")
        reports.append(text)
    both = "\n".join(reports).split("\n")
    for c in CHECKS:
        if both.count(c) != 1:
            sys.exit(f"ABORT: check line not once in the reports: {c!r}; nothing written")
    for q in QUOTES:
        if src.count(q) != 1:
            sys.exit(f"ABORT: quoted line not once in RESULTS.md: {q!r}; nothing written")
    if extra := sorted(numbers(READ) - numbers("\n".join([*both, *QUOTES]))):
        sys.exit(f"ABORT: numbers in the reading not in the reports: {extra}; nothing written")
    files = "Files (md5): " + ", ".join(f"{p} {m}" for p, m in CODE.items())
    files += "".join(f", {p.name} {m}" for p, m, _ in (CHECK_REPORT, LIST_REPORT))
    files += ". The data files are listed in the reports."
    out = ["", HEAD]
    for part in (*OWN, files, NOTE):
        out += ["", *wrap(part)]
    for (path, _, _), text, script in zip((CHECK_REPORT, LIST_REPORT), reports,
                                          ("analysis/paperC_saved_run_checks.py",
                                           "tools/ft_rerun_top.py"), strict=True):
        body = re.sub(r"(?m)^#", "####", text).strip("\n")
        out += ["", f"{path.name} as written by {script} (headings lowered three levels):", "", body]
    out += ["", *wrap(READ)]
    new = "\n".join(out) + "\n"
    if chr(0x2014) in new or chr(0x2013) in new:
        sys.exit("ABORT: an em or en dash in the new text; nothing written")
    TARGET.write_text(src + new, encoding="utf-8")
    print("ok: 15.29")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
