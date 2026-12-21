from __future__ import annotations

import hashlib
import re
import subprocess
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "422a37a4443fb030c2135b1bafb07838"
LAST = ("### 15.10 Older NLP bootstrap intervals rechecked (12.16, 12.18, 12.19, 12.29); two "
        "method notes (1, 6)")
HEAD = "### 15.11 Correction: section 5 truncation below K = 512 lost the pretrained positional table"
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
REPORT = (Path("benchmark_final/section5_trunc/section5_trunc_check.md"),
          "504d1e4a33524221b84569fcb3feeeff")
CODE = [
    (Path("docs/section5_truncation_check_design.md"), "578d61dbe745158eb6854b513350f2e9"),
    (Path("analysis/section5_truncation_check.py"), "193d146d48dbd4b35598bf1c3d9fcdbe"),
    (Path("tests/test_section5_truncation_check.py"), "fcdb0558bb72f1f7eab83e3671a381fe"),
    (Path("slurm/generators/gen_task1_truncation.sh"), "6df84d864f46e42cd30eea36a16211ad"),
    (Path("slurm/generators/gen_task1_anchor.sh"), "d6b3cb9ef35c50efbc426759f0fc5369"),
    (Path("scripts/pretrain_edubert.py"), "cb61e9ae6b9d8814311cac75d202dd7e"),
    (Path("scripts/finetune_edubert.py"), "6e2f70315b430e873c2e94f032309aed"),
    (Path("src/models/edubert.py"), "3c3f4ea6f150a642f3d4557499585b3b"),
]
RUN_REV = "bc69195^:scripts/finetune_edubert.py"
RUN_MD5 = "07ccdf17174827b58b2a28154d5f4335"
LINES = [
    (RUN_REV, "                         max_len=args.max_seq_len).to(device)"),
    (RUN_REV, "                        if k in tgt and v.shape == tgt[k].shape}"),
    ("scripts/finetune_edubert.py",
     "                         max_len=args.model_max_len or args.max_seq_len).to(device)"),
    ("src/models/edubert.py", "        self.pos_emb = nn.Embedding(max_len, d_model)"),
    ("slurm/generators/gen_task1_truncation.sh", "for K in 10 20 40 80 160 320; do"),
    ("slurm/generators/gen_task1_anchor.sh",
     "PYTHONPATH=. python scripts/finetune_edubert.py --processed_dir ../processed/assist2017 "
     "--init pretrained --encoder_ckpt ${CK} --max_seq_len 512 --seed ${S} --epochs 30 "
     "--run_type trunc_${OBJ}_k512_seed${S} --wandb"),
    ("scripts/pretrain_edubert.py", '    ap.add_argument("--max_seq_len", type=int, default=512)'),
    ("scripts/pretrain_edubert.py", "                    max_len=args.max_seq_len).to(device)"),
]
SUBS = [("slurm/generators/gen_task1_truncation.sh", "--max_seq_len ${K} --seed ${S}", 2)]
CHECKS = [
    "| full K=10 | 6 | edubert_ednet_pretrain_full_encoder.pt | 6 | none |",
    "| full K=320 | 6 | edubert_ednet_pretrain_full_encoder.pt | 6 | none |",
    "| full K=512 | 6 | edubert_ednet_pretrain_full_encoder.pt | 0 | none |",
    "| skill_only K=512 | 6 | edubert_ednet_pretrain_ednet_skill_only_encoder.pt | 0 | none |",
    "| correct_only K=512 | 6 | edubert_ednet_pretrain_ednet_correct_only_encoder.pt | 0 | none |",
    "- pretrained K < 512 cells with pos_emb.weight skipped in 6 of 6 logs: 18 of 18",
    "- pretrained K = 512 cells with pos_emb.weight skipped in 0 of 6 logs: 3 of 3",
    "- pretrained cells with another shared tensor skipped: 0 of 21",
    "- scratch cells with no tensor loaded: 7 of 7",
]
QUOTES = [
    ("5", "A generic data-quantity explanation is therefore ruled out"),
    ("5", "regime FLIPPED holding skills+students fixed"),
    ("5", "the sign change is bracketed between pps 3.14 and 4.32, NOT near 1.5"),
    ("9", "the causal claim rests on the single ASSIST2017 truncation manipulation"),
]
TASK = (
    "Task: the code audit of 2026-12-01 (item 1) found that the section 5 truncation fine-tunes "
    "could not load the encoders' pretrained positional table below K = 512; a correction was "
    "recorded as due after the Paper B experiments (decisions_log, 2026-12-08). Section 5 is an "
    "Other-papers section (TLT range). Design: docs/section5_truncation_check_design.md (commit "
    "4965e60, 2026-12-21), committed before the check ran on any log; the script and its tests "
    "(commit e74af2b) were tested on synthetic fixtures only before that run. Evidence class: "
    "descriptive (a code and log audit); no AUC in section 5 is recomputed or changed. Method: the "
    "fine-tunes ran scripts/finetune_edubert.py as it was before commit bc69195 (md5 "
    "07ccdf17174827b58b2a28154d5f4335), which built the model's positional table with "
    "--max_seq_len rows and loaded only the encoder tensors whose shape matched; "
    "slurm/generators/gen_task1_truncation.sh passes --max_seq_len K for K = 10 to 320 and "
    "slurm/generators/gen_task1_anchor.sh passes --max_seq_len 512 for the pretrained K = 512 "
    "cells. scripts/pretrain_edubert.py builds the encoder's table with --max_seq_len rows "
    "(default 512); which command built these three checkpoints is not checked here, but their "
    "table fits the K = 512 models. Since bc69195 the fine-tune script stops when a shared tensor "
    "does not fit and takes --model_max_len for the table size. "
    "analysis/section5_truncation_check.py (job 12769340, 2026-12-21) read the 168 logs of the 28 "
    "cells named in section 5's provenance line (6 seeds each) and counted, per cell, the logs "
    "whose skipped-tensor list holds pos_emb.weight; a log without a skipped-tensor line counts as "
    "not skipping it. The result equals the expectation the design stated before the run.")
NOTE = (
    "Scope: the provenance line's statement that the pretrained cells load the three encoders "
    "holds below K = 512 for every shared tensor except pos_emb.weight. The scratch curve is not "
    "affected (scratch never loads a table). Comparisons among the pretrained cells of one K below "
    "512 compare encoders that all lack the pretrained table: no table difference separates them, "
    "but they measure the encoders without it. Pretrained against scratch at one K below 512 "
    "compares an encoder without its own positional table with a scratch model and is not tested "
    "here. The practice-per-skill table and the LODO rows use no truncation cell, and the K = 512 "
    "comparisons set cells against each other in which no pretrained log lists the table as "
    "skipped. Not tested here: whether the readings hold with the table kept, which needs the "
    "pretrained cells below 512 rerun with --model_max_len 512; reruns are Prof. Hazra's call.")
READ = (
    "_Read: in all 18 pretrained truncation cells below K = 512 the pretrained positional table "
    "was skipped at load in 6 of 6 logs (so, from the code, it started from random and was "
    "trained), while no log of the 3 pretrained K = 512 cells lists it as skipped (0 of 6 each); "
    "no other shared tensor was skipped (0 of 21 cells), and the 7 scratch cells loaded nothing. "
    "So each reading that sets a pretrained cell below K = 512 against one at K = 512 compares "
    "encoders with and without their pretrained positional table as well as different K: the K = "
    "320 to 512 gains of the three pretrained cells against scratch and the conclusion that a "
    "generic data-quantity explanation is ruled out, the regime flip between K = 10 and K = 512 "
    "and the quoted causal claim that rests on it, and the skill_only minus correct_only sign "
    "change bracketed between K = 320 and 512. These readings are confounded with the table and "
    "are not supported by these runs as stated; the AUC values stand as measured._")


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


def run_version() -> str:
    got = subprocess.run(["git", "show", RUN_REV], capture_output=True, check=False)
    if got.returncode != 0 or md5b(got.stdout) != RUN_MD5:
        sys.exit(f"ABORT: {RUN_REV} is not md5 {RUN_MD5}; nothing written")
    return got.stdout.decode()


def check_all(src: str) -> str:
    for p, m in CODE:
        pinned(p, m)
    pinned(*REPORT)
    texts = {RUN_REV: run_version()}
    for name, line in LINES:
        text = texts.get(name) or Path(name).read_text(encoding="utf-8")
        if text.split("\n").count(line) != 1:
            sys.exit(f"ABORT: line not once in {name}: {line!r}; nothing written")
    report = REPORT[0].read_text(encoding="utf-8")
    for line in CHECKS:
        if line not in report.split("\n"):
            sys.exit(f"ABORT: check line not in the report: {line!r}; nothing written")
    for name, sub, n in SUBS:
        if Path(name).read_text(encoding="utf-8").count(sub) != n:
            sys.exit(f"ABORT: {sub!r} not {n} times in {name}; nothing written")
    for sec, q in QUOTES:
        start = src.index(f"\n## {sec}. ")
        part = src[start:src.index("\n## ", start + 1)]
        if src.count(q) != 1 or q not in part:
            sys.exit(f"ABORT: quote not once in RESULTS.md section {sec}: {q!r}; nothing written")
    return report


def build(report: str) -> str:
    title, *body = report.rstrip("\n").split("\n")
    L = ["", HEAD, ""] + wrap(TASK)
    files = [f"{p.as_posix()} {m}" for p, m in CODE] + [f"report {REPORT[0].name} {REPORT[1]}"]
    L += [""] + wrap("Files (md5): " + ", ".join(files) + ".")
    L += ["", "Readings this concerns, quoted (section in brackets):", ""]
    L += [f'- ({sec}) "{q}"' for sec, q in QUOTES]
    L += ["", "Report as written by analysis/section5_truncation_check.py, its title replaced by "
          "this heading:", "", "#### " + title.lstrip("# ")] + body
    L += [""] + wrap(NOTE)
    extra = sorted(set(NUM.findall(READ)) - set(NUM.findall(report)))
    if extra:
        sys.exit(f"ABORT: numbers in the reading not in the report: {extra}; nothing written")
    return "\n".join(L + [""] + wrap(READ)) + "\n"


def main() -> None:
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        for p, m in CODE:
            pinned(p, m)
        pinned(*REPORT)
        print("skip (already applied): 15.11")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### ")]
    if not heads or heads[-1] != LAST or src.count(LAST) != 1 or not src.endswith("\n"):
        sys.exit("ABORT: RESULTS.md does not end with 15.10; nothing written")
    new = build(check_all(src))
    if chr(0x2014) in new or chr(0x2013) in new:
        sys.exit("ABORT: an em or en dash in the new text; nothing written")
    TARGET.write_text(src + new, encoding="utf-8")
    print("ok: 15.11")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
