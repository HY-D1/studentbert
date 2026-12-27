from __future__ import annotations

import argparse
import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "f3e1341cc18b2323338513360d6a301c"
LAST = "### 15.24 Text corrections from a second read: section 12.18"
HEAD = "### 15.25 Source check for the values of 15.4, PO-8 (sections 1, 6, 7, 8.2 and 11)"
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
CODE = (Path("analysis/po8_sources.py"), "3e18ca39b9c6b6d68410dd20652b05ea")
TESTS = (Path("tests/test_po8_sources.py"), "49088a44b66ac0857159ccabb90c2292")
REPORT = ("po8_sources.md", "4770f72ae3eebc3cf757473bbb5b9631",
          "# Sources for the values of RESULTS.md 15.4, item PO-8")
LOGS = [
    ("kt_assist_fromednet_n1366_src_n3000_seed1_10351523.log", "6a63fc52e771c96d8acdc537d2ec9c7e"),
    ("kt_assist_fromednet_n1366_src_n3000_seed2_10351524.log", "1f7b018de0d63e8fe73ad3acc392f363"),
    ("kt_assist_fromednet_n1366_src_n3000_seed3_10351525.log", "c7b36d05a17531bca70ee507c2b41199"),
    ("kt_assist_fromednet_n1366_src_n3000_seed4_10351527.log", "0a8cbbfe91476acda9ffafc6339aeae9"),
    ("kt_assist_fromednet_n1366_src_n3000_seed42_10351526.log", "3aa013e8ae79d82e7c3c2a71d13300df"),
    ("kt_assist_fromednet_n1366_src_n3000_seed5_10351528.log", "67ad56fd53f8805ed0aa5a3298fd983c"),
    ("kt_junyi_fromednet_n1366_src_n3000_seed1_10351825.log", "2bd3091f1c109141e4fafcbf6c922590"),
    ("kt_junyi_fromednet_n1366_src_n3000_seed2_10351826.log", "585f97782cc004173ee89702269f057a"),
    ("kt_junyi_fromednet_n1366_src_n3000_seed3_10351863.log", "f04a05b1eccda9ba338a5c435cfc663d"),
    ("kt_junyi_fromednet_n1366_src_n3000_seed4_10351865.log", "e90182c8fa7bae99bd9c2a30c6bd6b4b"),
    ("kt_junyi_fromednet_n1366_src_n3000_seed42_10351864.log", "78d78fff77c1bdaac03ebe48a83234e9"),
    ("kt_junyi_fromednet_n1366_src_n3000_seed5_10351879.log", "3d8b49cb484810e9b943efe7ce9c8e79"),
]
LOADED = ("loaded 79/82 tensors from ../checkpoints/edubert_ednet_pretrain_ednet_n1366_encoder.pt "
          "(epoch 10, mlm 4.5344)")
CHECKS = [
    "| top-100 skills | co-occurring | +0.8657 | +0.8571 | -0.8214 | -0.4643 |",
    "| raw | co-occurring | +0.7181 | +0.8571 | -0.6786 | -0.3214 |",
    "- raw: lowest correctness-driven ednet +0.0341, highest skill-driven bridge2006 +0.0055; the "
    "regimes separate.",
    "- top-100 skills: lowest correctness-driven ednet +0.0471, highest skill-driven algebra2006 "
    "+0.0497; the regimes overlap.",
    "Pearson -0.8299, Spearman -0.8571.",
    "- assist2017: Spearman of loss with gain -0.8286 on the six sizes, -1.0000 without 1,366; gain "
    "at 15,000 minus gain at 1,366 -0.0004.",
    "- junyi: Spearman of loss with gain -0.8286 on the six sizes, -1.0000 without 1,366; gain at "
    "15,000 minus gain at 1,366 -0.0003.",
    "the gain is -0.0001 at 1,366 and -0.0004 at 15,000.",
    "(4.5344 - 3.6959) / (4.5344 - 2.8784) = 50.6%.",
    "Pearson +0.2540 on the 3-seed KT runs, +0.2710 on the 6-seed runs of section 2.1.",
    "- Largest absolute difference 0.00085.",
    "24 of 24 runs at seeds 42, 1 and 2 are equal in both campaigns at full precision.",
    "With the 3-seed KT gains first rounded to 3 dp: +0.2600.",
    "- 8.2 0.7261; new run of 15.22 0.7261; equal. Of the 7 seeds that 8.2 records for this cell, 6 "
    "equal their new run.",
]
TASK = (
    "Task: 15.4, PO-8 marks a list of printed values as unsupported because the cross-check of "
    "2026-12-08 found \"no log, output or pinned input\" that holds them. On 2026-12-26 two files "
    "behind the section 7 values were found on the cluster, and every other value of the list was "
    "traced again; on 2026-12-27 the logs that hold the loss 4.5344 were read there. Evidence "
    "class: post hoc. analysis/po8_sources.py recomputes from recorded "
    "files and tables what can be recomputed, stops unless it reproduces the section 1, 2.1 and "
    "11 values it overlaps, and changes no rule and no recorded value. The earlier sections are "
    "not edited. Where the record does not define a value, the definition is inferred from the "
    "match and marked so; a match is weaker evidence than a source.")
ITEMS = [
    ([("7", "confound persisted r=+0.87"), ("7", "raw rho=-0.68 is a vocab-size artifact"),
      ("7", "clean coherence-vs-probe-gain rho=-0.32 n.s.")],
     "Source found: the two outputs of scripts/analyze_skill_embeddings.py, raw and restricted to "
     "the 100 most frequent skills, in the git-ignored folders embedding_analysis/ and "
     "embedding_analysis_matched/ on the cluster. The values below use their co-occurring pairs. "
     "r=+0.87 is the Pearson correlation of the top-100 coherence with the number of skills, "
     "+0.8657; analysis/make_appendix_tables.py (commit dfaee1d, removed in 3032547) computed that "
     "quantity. rho=-0.68 and rho=-0.32 are the Spearman correlations of the raw coherence with "
     "the probe accuracy, -0.6786 (exact permutation p = 0.1095), and with the probe gain, -0.3214 "
     "(p = 0.4976), of section 6 (inferred). \"Clean\" therefore does not seem to mean the top-100 "
     "file, where the two are -0.8214 (p = 0.0341) and -0.4643 (p = 0.3024); these are four tests "
     "on seven datasets, without a correction. The regimes separate on the raw file and overlap on "
     "the top-100 file, as section 7 says. The top-100 coherence still tracks the number of "
     "skills, so these files neither confirm nor refute the reading of sections 7 and 9 that "
     "the link with probe accuracy is a vocabulary-size artifact."),
    ([("11", "confound r -0.83 (section 5)")],
     "Section 5 records no such value. The Pearson correlation of log(students) with log(pps) over "
     "the seven datasets of 0.1 is -0.8299 (inferred)."),
    ([("11", "Spearman -0.83 on both targets")],
     "Matched, -0.8286 on both targets, by the draw-42 encoders of the six sizes (inferred). This "
     "includes the 1,366 rung, which section 11 says is never a point estimate; on the other five "
     "sizes it is -1.0000 on both targets."),
    ([("11", "with 50.6% of the total loss improvement (4.5344 to 3.6959) buying a transfer change "
             "of -0.0001 to -0.0004")],
     "50.6% is arithmetic on the losses of the ladder; the one that PO-8 marks, 4.5344, has a "
     "source (next item). "
     "-0.0001 and -0.0004 do not seem to be changes: they match the assist2017 gains of draw 42 "
     "at 1,366 and at 15,000 students, taken as differences of means rounded to 4 dp (inferred); "
     "at full precision the first is -0.00003. The change between the two sizes is -0.0004 on "
     "assist2017 and -0.0003 on junyi, for draw 42 only and with the 1,366 rung in it."),
    ([("11", "Its loss of 4.5344 is recorded from the terminal session.")],
     "Source found: scripts/pretrain_edubert.py stores the loss in the encoder checkpoint, and "
     "scripts/finetune_edubert.py prints it when it loads the encoder. The logs of the 12 transfer "
     "runs of this encoder (campaign S11 in executions.tsv) all print epoch 10, mlm 4.5344; they "
     "are listed after the report. For this section the checkpoint was not opened, and "
     "encoder_configs.tsv, to which analysis/dump_encoder_configs.py writes the stored loss of each "
     "encoder, was not read. The pretraining run still has no job log and no W&B run, as section 11 "
     "says."),
    ([("8.2", "indomain k10 seed42 = 0.7261 recovered from the W&B run output.log")],
     "Reproduced: the new run of this cell in 15.22 gives 0.7261. Of the 7 seeds that 8.2 records "
     "for the cell, 6 equal their new run; seed 1 does not. The W&B output.log was not read again."),
    ([("1", "reproduce here to within 0.0009")],
     "Source found: the table is in the RESULTS.md of the commits before bb02ac7 (2026-09-07), and "
     "its runs are in executions.tsv (campaign W8). It has 3 seeds for DKT and AKT but 6 for "
     "scratch, so there are no 3-seed scratch cells to find. The largest difference is 0.00085. "
     "The agreement says less than it seems to: the scratch cells are the runs of section 1 "
     "themselves, and the 24 DKT and AKT runs at seeds 42, 1 and 2 give the same value in both "
     "campaigns, so the differences come from the three added seeds."),
    ([("6", "pooled r=0.26")],
     "Not reproduced at full precision: the Pearson correlation of probe gain with KT gain over "
     "the 9 pairs is +0.2540 on the 3-seed KT runs and +0.2710 on the 6-seed runs. With the 3-seed "
     "KT gains first rounded to 3 dp it is +0.2600, but the record does not say that this was "
     "done, and it is one match among several variants tried. Section 6 already says never to "
     "report a pooled r."),
    ([("15", "and values with no surviving source"), ("15.4", "and values with no surviving source"),
      ("15.5", "and the values of 15.4, PO-8 have no surviving source")],
     "After this section, r=+0.87, the loss 4.5344 with the 50.6%, and the section 1 cells have a "
     "source; 0.7261 is reproduced by a new run; the two rho values of section 7, both -0.83 values "
     "and the \"-0.0001 to -0.0004\" are only matched by an inferred definition; the pooled r is "
     "not reproduced at full precision. The section 7 values trace to files and the loss 4.5344 to "
     "the logs of other runs (its pretraining run has no W&B run), so they stay exceptions to the "
     "W&B line of section 0."),
]
COMMITS_AND_DATES = re.compile(r"dfaee1d|3032547|bb02ac7|\d{4}-\d\d-\d\d")
OTHER_NUMBERS = {"12", "100"}
READ = (
    "_Read: of the values that 15.4, PO-8 marks unsupported, r=+0.87 (section 7), the loss 4.5344 "
    "(section 11), with it the 50.6%, and the earlier cross-check cells (section 1) now have a "
    "source, 0.7261 (8.2) is reproduced by a new run, and rho=-0.68 and rho=-0.32 (section 7), "
    "both -0.83 values and the \"-0.0001 to -0.0004\" of section 11 are matched by an inferred "
    "definition. One stays open, not reproduced at full precision: the pooled r = 0.26 of section "
    "6. The regime overlap of section 7 is confirmed on its files; its reading as a "
    "vocabulary-size artifact is not settled by them. In section 11 the Spearman -0.83 depends on "
    "the 1,366 rung (-1.0000 without it), and \"-0.0001 to -0.0004\" reads as two gains, not as a "
    "change (inferred)._")


def md5b(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def wrap(text: str, indent: str = "") -> list[str]:
    return textwrap.wrap(text, width=100, break_long_words=False, break_on_hyphens=False,
                         subsequent_indent=indent)


def section(src: str, sec: str) -> str:
    start = src.index(f"\n### {sec} " if "." in sec else f"\n## {sec}. ")
    ends = [i for s in ("\n## ", "\n### ") if (i := src.find(s, start + 1)) != -1]
    return src[start:min(ends) if ends else len(src)]


def flat(text: str) -> str:
    return " ".join(text.split())


def read_pinned(path: Path, want: str) -> str:
    if not path.is_file() or md5b(path.read_bytes()) != want:
        sys.exit(f"ABORT: {path} is missing or not {want}; nothing written")
    return path.read_text(encoding="utf-8")


def build(src: str, report: str) -> str:
    for c in CHECKS:
        if report.count(c) != 1:
            sys.exit(f"ABORT: check line not once in the report: {c!r}; nothing written")
    body = report.split("\n", 1)[1].strip("\n")
    body = re.sub(r"^(#+) ", r"##\1 ", body, flags=re.M)
    files = ("Files (md5): " + ", ".join(f"{p} {m}" for p, m in (CODE, TESTS))
             + f", report {REPORT[0]} {REPORT[1]}, written to benchmark_final/ on the cluster.")
    out = ["", HEAD, "", *wrap(TASK), "", *wrap(files), "", "Corrections to 15.4, PO-8:", ""]
    known = set(NUM.findall(report))
    for wrong, text in ITEMS:
        for sec, q in wrong:
            if flat(section(src, sec)).count(q) != 1:
                sys.exit(f"ABORT: quote not once in {sec}: {q!r}; nothing written")
        quoted = "; ".join(f'({sec}) "{q}"' for sec, q in wrong)
        known |= set(NUM.findall(quoted))
        body_numbers = set(NUM.findall(COMMITS_AND_DATES.sub("", text)))
        if extra := sorted(body_numbers - known - OTHER_NUMBERS):
            sys.exit(f"ABORT: numbers in an item not in the report: {extra}; nothing written")
        item = f"{quoted}: {text}"
        out += wrap("- " + item, "  ")
    if extra := sorted(set(NUM.findall(READ)) - known):
        sys.exit(f"ABORT: numbers in the reading not in the report or items: {extra}")
    return "\n".join([*out, "", "Report by analysis/po8_sources.py, its title replaced by this "
                      "heading and its headings", "lowered two levels:", "", body, "",
                      "Logs read for the loss 4.5344 (md5), in the code root on the cluster; each "
                      "holds this line once:", "", f"`{LOADED}`", "",
                      *(f"- {name} {m}" for name, m in LOGS), "", *wrap(READ)]) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default="benchmark_final", help="folder holding po8_sources.md")
    a = ap.parse_args()
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 15.25")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### ")]
    if heads[-1] != LAST or not src.endswith("\n"):
        sys.exit("ABORT: RESULTS.md does not end with 15.24; nothing written")
    for path, want in (CODE, TESTS):
        read_pinned(path, want)
    report = read_pinned(Path(a.reports) / REPORT[0], REPORT[1])
    if not report.startswith(REPORT[2] + "\n"):
        sys.exit("ABORT: unexpected report title; nothing written")
    new = build(src, report)
    if chr(0x2014) in new or chr(0x2013) in new:
        sys.exit("ABORT: an em or en dash in the new text; nothing written")
    TARGET.write_text(src + new, encoding="utf-8")
    print("ok: 15.25")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
