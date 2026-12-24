from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "242867eaefbeb209a092d580666848d1"
LAST = ("### 15.20 Paper C: shrunk H-score against the regularized H-score, Quick-Tune (12.25 to "
        "12.31, 12.34, 15.2)")
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
MD5 = re.compile(r"\b[0-9a-f]{32}\b")
SECTIONS = [
    {
        "num": "15.21",
        "head": ("### 15.21 Section 5 truncation rerun with the pretrained positional table kept "
                 "(5, 9, 15.11)"),
        "report": (Path("benchmark_final/section5_rerun/section5_rerun.md"),
                   "77b8b14ad01a51c2734da7f3196eaa15"),
        "by": "analysis/section5_rerun.py",
        "code": [
            ("docs/section5_truncation_rerun_design.md", "6c00fd60f28eef9726544b971180bbc6"),
            ("analysis/section5_rerun.py", "d8f5812405770915c1bfc90806d3376f"),
            ("tests/test_section5_rerun.py", "28f6427c1da24c8b096d2bb050dcb18f"),
            ("scripts/finetune_edubert_det.py", "87d4d09036e5c0727002756d3dbbdfbf"),
            ("tests/test_finetune_edubert_det.py", "5ec5a864a3b72583711ad46c3eb47b96"),
            ("scripts/finetune_edubert.py", "6e2f70315b430e873c2e94f032309aed"),
            ("slurm/generators/gen_section5_rerun.sh", "8938b92160a78ffe0f1aaa0ce61f1d73"),
            ("analysis/intervals.py", "967f98569941d0c66223244dd6698543"),
        ],
        "task": (
            "Task: RESULTS.md 15.11 found that the 18 pretrained cells below K = 512 in section 5 "
            "dropped the encoder's pretrained positional table at load, and named the missing "
            "test: the same cells with --model_max_len 512. Harry decided on 2026-12-23 to run "
            "it. Design: docs/section5_truncation_rerun_design.md (commit da06606, 2026-12-23), "
            "committed before the wrapper, the generator, the analysis and their tests (commit "
            "c1bb744); commit 189876a then filled in the md5s of the skill_only and correct_only "
            "encoders, before any run. The tests use synthetic logs. Evidence class: "
            "pre-specified (outcome 6 and the difference rows of outcome 5 descriptive); the "
            "section 5 values were known when the rules were written. Runs: 218 GPU runs in 40 "
            "jobs (4 pilot jobs, 12856598 to 12856601, and 36 jobs of one condition and size "
            "each), started 2026-12-23, one v100-sxm2 per job; each run's log ends with "
            "run_exit=0. The report was written in CPU job 12887639, 2026-12-24, COMPLETED 0:0 in "
            "sacct."),
        "checks": [
            "- Outcome 1: pass, both pairs identical.",
            "| D(K = 10) | +0.0159 | [+0.0098, +0.0216] | 6 of 6 | wholly above zero |",
            "| D(K = 512) | -0.0270 | [-0.0291, -0.0252] | 0 of 6 | wholly below zero |",
            "- Outcome 2: Holds with the table kept.",
            "| 20 | +0.0053 | [-0.0003, +0.0131] | 5 of 6 | spans zero (inconclusive) |",
            "| 80 | +0.0017 | [-0.0008, +0.0040] | 5 of 6 | spans zero (inconclusive) |",
            "| 160 | -0.0108 | [-0.0133, -0.0086] | 0 of 6 | wholly below zero |",
            "| 320 | -0.0220 | [-0.0241, -0.0206] | 0 of 6 | wholly below zero |",
            "- Outcome 3: the recorded bracket (between K = 320 and 512) does not hold; the sign "
            "change lies between K = 10 and 160.",
            "| full | +0.0033 | [+0.0015, +0.0052] | 6 of 6 | wholly above zero | holds |",
            "| skill_only | +0.0030 | [+0.0019, +0.0044] | 6 of 6 | wholly above zero | holds |",
            "| 36 | +0.0480 | [+0.0428, +0.0529] | 6 of 6 | wholly above zero | K = 10: wholly "
            "above zero | this reduction also gives the correctness-driven order; the order at K "
            "= 10 cannot be credited to sequence length alone |",
            "| 144 | +0.0163 | [+0.0126, +0.0198] | 6 of 6 | wholly above zero | K = 40: spans "
            "zero (inconclusive) | no reading (Part A's D at K = 40 is not wholly above zero) |",
            "| 320 | +0.0229 | +0.0235 | +0.0005 | +0.0016 |",
            "| 512 | +0.0002 | +0.0002 | -0.0003 | +0.0005 |",
        ],
        "quotes": [
            ("5", "truncating ASSIST2017 sequence length while holding skill count (102) and "
             "#students (1708) FIXED flips the regime"),
            ("5", "A generic data-quantity explanation is therefore ruled out"),
            ("5", "the sign change is bracketed between pps 3.14 and 4.32, NOT near 1.5"),
            ("9", "the causal claim rests on the single ASSIST2017 truncation manipulation."),
            ("15.11", "confounded with the table and are not supported by these runs as stated"),
        ],
        "note": (
            "Definitions. D is the test AUC of correct_only minus skill_only at the same "
            "seed. Every model has a 512-row positional table (--model_max_len 512), so each "
            "pretrained cell loads the encoder's whole table; the report stops on any log "
            "that lists a skipped shared tensor (analysis/section5_rerun.py lines 156 to "
            "162). Interval: analysis/intervals.py boot_ci over the six seeds. What each "
            "quoted line of section 5 becomes. The flip between K = 10 and 512 is found again "
            "with the table kept. The bracket is not: in the practice-per-skill units of "
            "section 5 (K / 102) the new bracket runs from about 0.10 to 1.57, and no K "
            "between 10 and 160 has an interval that excludes zero, so the runs do not place "
            "the change more closely. By the same rule the recorded runs bracket the change "
            "only between K = 40 and 512 (design); the recorded 320 to 512 rests on means. "
            "The gains from K = 320 to 512 of full and skill_only still exceed that of "
            "scratch, but they are smaller than recorded: section 5 gives +0.0327, +0.0331 "
            "and +0.0078 (scratch), while the new means rise from 0.6843 to 0.6943, 0.6824 to "
            "0.6922 and 0.6613 to 0.6680. At K = 320 the new means are above the recorded "
            "ones by +0.0229 (full), +0.0235 (skill_only), +0.0005 (correct_only) and +0.0016 "
            "(scratch); at K = 512, where no table was lost, all four conditions are within "
            "0.0005. These differences are descriptive and are not a measurement of the "
            "table: below 512 they also mix the deterministic kernels, the GPU type and the "
            "random stream, correct_only regained its table too and hardly moved at K = 320, "
            "and scratch, which never had one, moved by +0.0082 at K = 10 and -0.0070 at K = "
            "20. The line that a data-quantity explanation is ruled out rests on the scratch "
            "curve; Part B tests quantity on D itself, and with 36 learners at the full "
            "window the order is correct_only above skill_only, as at K = 10, so for that "
            "order these runs do not support ruling out training quantity. The causal claim "
            "quoted from section 9 rests on the truncation; these runs do not isolate "
            "sequence length as the cause. Part B does not shorten sequences below the "
            "512-step window. It matches the optimizer steps (660) but changes the number of "
            "learners, the passes over the data (660 and 220 epochs against 30), the "
            "validation checks from which the best checkpoint is kept (as many as the epochs) "
            "and the tokens per step together with the training interactions, so it does not "
            "show which of these produces the order. The design records that 1,000 learners "
            "at the full window (about 380,000 interactions, section 4 runs) keep the "
            "skill-driven order, D = -0.0240 [-0.0262, -0.0222], 0 of 6, so the 36-learner "
            "result does not extend to that size. Its test sequences are the full-window "
            "ones, so its AUC levels are not comparable with K < 512; only the sign of D is "
            "read across. Limits (design): one target, one source, one model size; at K = 10 "
            "the test set gives 1,548 predictions; the intervals cover seeds and, in Part B, "
            "the draw of learners, not test learners; six seeds make a percentile interval "
            "narrow; no multiplicity correction. Truncation still lowers horizon, skill "
            "composition and evaluation length together. Sections 5 and 9 are not edited. "
            "Claims and framing are Prof. Hazra's."),
        "read": (
            "_Read: with the pretrained positional table kept in every cell, the order of the "
            "two single-objective encoders still changes with K (outcome 2 holds): "
            "correct_only minus skill_only is +0.0159 [+0.0098, +0.0216] at K = 10 (6 of 6 "
            "seeds positive) and -0.0270 [-0.0291, -0.0252] at K = 512 (0 of 6). The recorded "
            "place of the change does not hold: the difference is already wholly below zero "
            "at K = 160 (-0.0108 [-0.0133, -0.0086]) and K = 320 (-0.0220 [-0.0241, -0.0206]) "
            "and spans zero at K = 20, 40 and 80, so the change lies between K = 10 and 160, "
            "not between 320 and 512. The order at K = 10 cannot be credited to sequence "
            "length alone: 36 learners at the full window, with about as many training "
            "interactions as all learners at K = 10 (13709.7 on average against 13660), also "
            "give correct_only above skill_only, +0.0480 [+0.0428, +0.0529], 6 of 6. With 144 "
            "learners the difference is +0.0163 [+0.0126, +0.0198], 6 of 6, but by the design "
            "it gets no reading, because the difference at K = 40 spans zero. From K = 320 to "
            "512 full and skill_only gain more than scratch by +0.0033 [+0.0015, +0.0052] and "
            "+0.0030 [+0.0019, +0.0044], 6 of 6 each, so that recorded reading holds in sign, "
            "with smaller gains than recorded. One target, one source and six seeds._"),
    },
    {
        "num": "15.22",
        "head": ("### 15.22 Paper E: matched dropout grid and cross-task consistency (2.1, 2.2, 8, "
                 "15.13)"),
        "report": (Path("benchmark_final/paperE_cross_task/paperE_cross_task.md"),
                   "8e9ccb559bb7cb1d9196611e25c8e336"),
        "by": "analysis/paperE_cross_task.py",
        "code": [
            ("docs/paperE_dropout_matched_design.md", "d0f0bfa76f787014fc18d79af4971bd3"),
            ("analysis/paperE_cross_task.py", "52254a17cb8aeca8c0b2d37900a42ec6"),
            ("tests/test_paperE_cross_task.py", "d2952a7baa204789e419c799a336f7fc"),
            ("slurm/generators/gen_paperE_dropout_grid.sh", "e42b9955b28d1b6aaf6bfcaa9a17da6d"),
            ("scripts/downstream_edubert_det.py", "a3590ea0f75a23b797d81b51b6ba4f37"),
            ("scripts/downstream_edubert.py", "c0c5e229037a045ae1e056510f204923"),
            ("analysis/paperE_dropout_det.py", "ab37637a65812a0a25e8ac907dfa756c"),
            ("analysis/section5_rerun.py", "d8f5812405770915c1bfc90806d3376f"),
            ("analysis/intervals.py", "967f98569941d0c66223244dd6698543"),
        ],
        "task": (
            "Task: Paper E asks whether pretraining transfers across educational prediction "
            "tasks. Knowledge tracing (2.1) and next-skill (2.2) are recorded on three targets "
            "with six seeds; dropout was not, and no section compared the three tasks. Harry "
            "decided on 2026-12-23 to complete the dropout grid. Design: "
            "docs/paperE_dropout_matched_design.md (commit da06606, 2026-12-23), committed before "
            "the generator, the analysis and the tests (commit e943b3e), which came before any "
            "run. The run logs in the tests are synthetic. Evidence class: pre-specified for "
            "outcomes 1 to 3, descriptive for outcomes 4 to 6, retrospective for outcome 7, whose "
            "runs were finished before the design. The design lists what was known: the reused "
            "values, most EdNet values and three Junyi seeds. While the code was checked, before "
            "its commit, the outcome 7 contrasts of 6 of the 9 pairs were printed; no rule was "
            "changed after that. Runs: 106 GPU runs in 34 jobs (2 reuse checks and 104 new runs), "
            "2026-12-23 to 2026-12-24, one v100-sxm2 per job; each run's log ends with "
            "run_exit=0. The reuse check passed before the grid was submitted. The report was "
            "written in CPU job 12887681, 2026-12-24, COMPLETED 0:0 in sacct."),
        "checks": [
            "- Reuse check: pass, both runs identical; the 15.13 runs are reused.",
            "| junyi to assist2017 | 10 | -0.0345 | [-0.0548, -0.0203] | 0 of 6 | wholly below "
            "zero |",
            "| assist2017 to assist2017 (in-domain) | 5 | -0.0333 | [-0.0430, -0.0243] | 0 of 6 | "
            "wholly below zero |",
            "| assist2017 to assist2017 (in-domain) | 10 | -0.0264 | [-0.0455, -0.0048] | 1 of 6 "
            "| wholly below zero |",
            "| ednet to ednet (in-domain) | 10 | +0.1367 | [+0.0569, +0.1985] | 5 of 6 | wholly "
            "above zero |",
            "| junyi to ednet | 10 | +0.1052 | [+0.0547, +0.1496] | 6 of 6 | wholly above zero |",
            "| junyi to junyi (in-domain) | 5 | +0.0345 | [+0.0309, +0.0387] | 6 of 6 | wholly "
            "above zero |",
            "| junyi to junyi (in-domain) | 10 | +0.0398 | [+0.0343, +0.0448] | 6 of 6 | wholly "
            "above zero |",
            "- Outcome 1: of 18 contrasts, 6 wholly above zero, 3 wholly below, 9 inconclusive, 0 "
            "not read.",
            "- Strict count (interval excludes zero and all seeds share the sign): 6 of 18.",
            "| assist2017 to assist2017 (in-domain) | + | + | - | - | - | opposite |",
            "| junyi to junyi (in-domain) | + | + | + | + | + | same direction |",
            "| assist2017 to junyi | - | + | 0 | + | 0 | opposite |",
            "- Of 9 pairs: 1 same direction, 2 opposite, 6 not settled.",
            "| ednet | junyi - assist2017 | 5 | +0.0540 | [+0.0013, +0.1072] | 4 of 6 | carries |",
            "- Equal at 4 dp: 24 of 24; largest absolute difference 0.0000.",
            "- Of 9 pairs: 1 same direction, 1 opposite, 7 not settled.",
        ],
        "quotes": [
            ("8", "ASSIST2017 in-domain pretraining is WORSE than scratch at every clean K, not "
             "merely unhelpful."),
            ("8", "Junyi is clean with in-domain best: +0.0371 [+0.0335,+0.0440] at K=5 and "
             "+0.0389 [+0.0326,+0.0428] at K=10, both 3/3."),
            ("8", "EdNet is mostly inconclusive at 8 seeds; only two of six cells clear"),
            ("8.2", "indomain k10 (n=7 paired): mean +0.0750, per-seed range -0.094 to +0.201 - "
             "high variance, NO claim."),
            ("2.2", "THE SCALE ORDERING OF 2.1 DOES NOT CARRY TO THIS TASK."),
        ],
        "note": (
            "Definitions. A gain is the test AUC of the pretrained condition minus scratch at "
            "the same seed. The sign of a pair on dropout is + or - only when K = 5 and K = "
            "10 both have it, else 0; KT and next-skill signs are read from the intervals "
            "printed in 2.1 and 2.2. \"Same direction\" needs three + or three -, \"opposite\" "
            "needs one + and one -, the rest is \"not settled\" (design, outcome 2). Interval: "
            "analysis/intervals.py boot_ci over seeds. Against section 8. In-domain "
            "pretraining stays below scratch on ASSIST2017 at K = 5 and 10 with six seeds (0 "
            "of 6 and 1 of 6 positive; 15.13 had 0 of 3 at both). The in-domain gain on Junyi "
            "stays above zero at both K with six seeds. On EdNet the in-domain reading "
            "depends on the seeds: on the six primary seeds it spans zero at K = 5 and is "
            "above zero at K = 10, on all eight it is above zero at K = 5 and spans zero at K "
            "= 10; on eight seeds the two cells that clear are the two of section 8. The "
            "outcome 5 table counts 13 of the 64 EdNet runs with test AUC at or below 0.5200 "
            "and none on the other two targets. By best validation AUC it counts 11. A failed "
            "scratch run inflates the gain at its seed: at K = 10 these are seeds 1 and 3, "
            "inside the primary six, and at K = 5 seeds 6 and 7, the only two seeds added "
            "when the in-domain interval moves from spanning zero to above zero. In the one "
            "outcome 3 cell where the KT order carries, 5 of the 12 pretrained runs are at or "
            "below 0.5200. Outcome 6 repeats 24 recorded Junyi runs that had no determinism "
            "flags, and all are equal at 4 dp. Post hoc, not a design outcome: of the 31 "
            "values that the 8.2 table holds for the four EdNet cells rerun here, 25 are "
            "equal; the other six are fromassist K = 5 seeds 3 and 5, fromassist K = 10 seeds "
            "4, 5 and 7, and indomain K = 10 seed 1, with absolute differences from 0.0093 to "
            "0.1630; five of the six (all but fromassist K = 5 seed 3) are not among the "
            "disagreeing copies listed in 8.2. Known in advance (design): two of the 18 "
            "contrasts (EdNet in-domain K = 5 and Junyi to EdNet K = 10, reused runs) and the "
            "readings of two of the 9 pairs (ASSIST2017 to Junyi, opposite; EdNet in-domain, "
            "not settled) were fixed by recorded values before the runs and are not new "
            "evidence. Also post hoc: with next-skill read on top-1, which the design does "
            "not do, the rule of outcome 2 gives 0 pairs in the same direction, 3 opposite "
            "and 6 not settled. Limits (design): 18 intervals without a multiplicity "
            "correction on six seeds, hence the strict count. The nine pairs share targets "
            "and sources, so no test is run on the counts. Needing two intervals makes a 0 "
            "more likely on dropout than on the other tasks. The cohorts differ: dropout "
            "trains on the full training split, KT and next-skill on 3,000 learners on EdNet "
            "and Junyi. Attention, input length, batch size, epochs, the checkpoint rule and "
            "determinism differ as well, so a sign difference cannot be assigned to the task "
            "itself. The dropout label is the bottom quartile of total interactions (15.15). "
            "Nothing here explains a negative gain or a failed run. Four other datasets have "
            "no dropout or next-skill runs. Sections 2 and 8 are not edited. Claims and "
            "framing for Paper E are Prof. Hazra's."),
        "read": (
            "_Read: on six matched seeds, 6 of 18 dropout gains are wholly above zero, 3 "
            "wholly below and 9 inconclusive; in 6 of 18 the interval excludes zero and all "
            "seeds agree in sign. In-domain pretraining raises dropout AUC on Junyi (+0.0345 "
            "[+0.0309, +0.0387] at K = 5 and +0.0398 [+0.0343, +0.0448] at K = 10, 6 of 6 "
            "each) and lowers it on ASSIST2017 (-0.0333 [-0.0430, -0.0243], 0 of 6, and "
            "-0.0264 [-0.0455, -0.0048], 1 of 6). By the design's rule the three tasks agree "
            "in direction for 1 of 9 target and source pairs (Junyi in-domain), are opposite "
            "for 2 and are not settled for 6. The two opposite pairs are ASSIST2017 "
            "in-domain, above zero on KT and next-skill and below zero on dropout, and "
            "ASSIST2017 to Junyi, below zero on KT and above zero on next-skill; the second "
            "becomes not settled when next-skill is read on macro-top-1 (1 opposite, 7 not "
            "settled). The one agreement holds on macro-OVR AUC and macro-top-1 but not on "
            "top-1, where the Junyi in-domain next-skill gain is wholly below zero (-0.0013 "
            "[-0.0021, -0.0003], 1 of 6). The readings of ASSIST2017 to Junyi and of EdNet "
            "in-domain were fixed by recorded values before the runs. In all 6 pairs that are "
            "not settled the dropout sign is 0. The KT source order carries to dropout in 1 "
            "of 6 cells (EdNet target, K = 5, +0.0540 [+0.0013, +0.1072], 4 of 6), is "
            "reversed in 0 and is inconclusive in 5. Runs with test AUC at or below 0.5200 "
            "occur on EdNet only, in 6 of its 8 cells, so the EdNet gains are read with the "
            "outcome 5 table beside them. The tasks also differ in cohort and settings, so a "
            "difference in sign is not evidence about the task alone._"),
    },
]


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


def section(src: str, sec: str) -> str:
    start = src.index(f"\n### {sec} " if "." in sec else f"\n## {sec}. ")
    ends = [i for s in ("\n## ", "\n### ") if (i := src.find(s, start + 1)) != -1]
    return src[start:min(ends) if ends else len(src)]


def body(report: str) -> list[str]:
    title, *lines = report.rstrip("\n").split("\n")
    lowered = ["##" + ln if ln.startswith("## ") else ln for ln in lines]
    return ["#### " + title.lstrip("# ")] + lowered


def build(s: dict, src: str) -> str:
    path, md5 = s["report"]
    report = path.read_text(encoding="utf-8")
    for line in s["checks"]:
        if line not in report.split("\n"):
            sys.exit(f"ABORT: {s['num']} check line not in the report: {line!r}; nothing written")
    for sec, q in s["quotes"]:
        if section(src, sec).count(q) != 1:
            sys.exit(f"ABORT: {s['num']} quote not once in section {sec}: {q!r}; nothing written")
    known = set(NUM.findall(MD5.sub("", report)))
    if extra := sorted(set(NUM.findall(s["read"])) - known):
        sys.exit(f"ABORT: {s['num']} numbers in the reading not in the report: {extra}; "
                 "nothing written")
    out = ["", s["head"], ""] + wrap(s["task"])
    files = [f"{p} {m}" for p, m in s["code"]] + [f"report {path.name} {md5}"]
    out += [""] + wrap("Files (md5): " + ", ".join(files) + ".")
    out += ["", "Recorded lines this concerns, quoted (section in brackets):", ""]
    out += [f'- ({sec}) "{q}"' for sec, q in s["quotes"]]
    out += ["", f"Report by {s['by']}, headings lowered, the title to ####:", ""] + body(report)
    return "\n".join(out + [""] + wrap(s["note"]) + [""] + wrap(s["read"])) + "\n"


def main() -> None:
    src = TARGET.read_text(encoding="utf-8")
    for s in SECTIONS:
        pinned(*s["report"])
        for p, m in s["code"]:
            pinned(Path(p), m)
    done = [s["num"] for s in SECTIONS if s["head"] in src]
    if len(done) == len(SECTIONS):
        print("skip (already applied): " + ", ".join(done))
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if done or md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE} (sections present: {done}); nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### ")]
    if heads[-1] != LAST or not src.endswith("\n"):
        sys.exit("ABORT: RESULTS.md does not end with 15.20; nothing written")
    new = "".join(build(s, src) for s in SECTIONS)
    if chr(0x2014) in new or chr(0x2013) in new:
        sys.exit("ABORT: an em or en dash in the new text; nothing written")
    TARGET.write_text(src + new, encoding="utf-8")
    print("ok: " + ", ".join(s["num"] for s in SECTIONS))
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
