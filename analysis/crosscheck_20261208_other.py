from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Context, Decimal
from fractions import Fraction
from pathlib import Path

from analysis import paired_bootstrap_lak as lak

REPO = Path(__file__).resolve().parents[1]
MODULES = {"analysis/paired_bootstrap_lak.py": ("890722874f807c9174e47775ab271714",
                                                "imported: boot_ci, the section 3.2 bootstrap"),
           "analysis/paired_bootstrap_pair.py": ("a7bcfc4e2af24110e08577b255317f7d",
                                                 "resampling replicated: the section 3 bootstrap")}
PINNED = {"wandb_by_id.jsonl": "5e75c932fc9e133b3283502d9f700623",
          "nextskill_results_long.csv": "463504ed0ac37ea9b5019262267b9b01",
          "benchmark_final/gold_cells.tsv": "3e89bb7b7c644ec0c19d95655214c1a7",
          "processed/assist2017/vocab_stats.md": "aaecb94bdd274b5516fd56c820bbedd5",
          "processed/assist2017/skill_vocab.json": "df1abddb2417981670de288f927a7629",
          "processed/ednet/vocab_stats.md": "2361457ef58f4792c37a6642b219cbe5",
          "processed/ednet/skill_vocab.json": "6517924254a1208307671bb90209d602",
          "processed/junyi/vocab_stats.md": "d92323db6140ea114e89864edc82d9e2",
          "processed/junyi/skill_vocab.json": "1230839d8eaeadace69721e1a4be9c08",
          "processed/bridge2006/vocab_stats.md": "d4ddac94cd1ec3bcbee50f6e62c61715",
          "processed/bridge2006/skill_vocab.json": "e7556d4a2e1fe31bf1ba2f62a2772f3e"}
LOG_GROUPS = {"s3_ktfull": ("w7_ktfull_*.log",),
              "s31_sweep": ("w5_nextskill_sweep_*.log", "w5_nsauc_*.log"),
              "s33_mt1": ("w9_mt1_*.log",),
              "s82_fromassist_k5": ("w6_de_fromassist_k5_*.log", "w6_drop_ednet_k5_*.log",
                                    "w7_de_fromassist_k5_*.log"),
              "s11_n1366": ("kt_assist_fromednet_n1366d[12]_src_n3000_seed*.log",
                            "kt_junyi_fromednet_n1366d[12]_src_n3000_seed*.log")}
MANIFESTS = {"s3_ktfull": "df3e1a1497365768ac11da6dd148979c",
             "s31_sweep": "a9a82c0009f4378c3dc6c9c89e1b3114",
             "s33_mt1": "6319ed4a7174ef661aa65009f20dbac7",
             "s82_fromassist_k5": "201d9dad758f2ac1e7d0dce6bdaa8a64",
             "s11_n1366": "3eac63da7cbb90e26c1a0d5e61c14281"}
RESULTS_MD5 = "9d78685f46477fb34dd6c65d3403d076"
PO1_REFERENCE = ("ednet", "indomain", "+0.0070 [+0.0066, +0.0075] 6/6")
PRINTED_31 = "0.7743"
PRINTED_33 = "0.0007"
PRINTED_82 = "0.5475"
PRINTED_11 = {("assist2017", 1): "0.0198", ("assist2017", 2): "0.0423"}
LISTED_32 = [(25, "junyi", "gap", 42, "+0.0789"), (100, "ednet", "gap", 42, "+0.0064"),
             (200, "ednet", "gap", 1, "+0.0003"), (500, "ednet", "gap", 42, "+0.0104"),
             (500, "junyi", "gap", 2, "+0.0144"), (1000, "junyi", "gap", 42, "+0.0152"),
             (100, "ednet", "upper", None, "+0.0064"), (200, "ednet", "lower", None, "+0.0003"),
             (500, "ednet", "upper", None, "+0.0104"), (500, "junyi", "upper", None, "+0.0144"),
             (1000, "junyi", "upper", None, "+0.0152")]
NS = (25, 50, 100, 200, 500, 1000)
SEEDS3 = (1, 2, 42)
SEEDS6 = (1, 2, 3, 4, 5, 42)
HIGH = Context(prec=60)

VIEW = re.compile(r"View run (\S+) at: https://wandb\.ai/[^/\s]+/[^/\s]+/runs/([a-z0-9]+)")
KT_HEAD = re.compile(r"^=== EduBERT-KT \(([^,\s]+), init=")
DROP_HEAD = re.compile(r"^=== dropout \(([^,\s]+), init=")
AUC_LINE = re.compile(r"^test AUC\s*:\s*([0-9.]+)\s*$")
NS_HEAD = re.compile(r"^=== next_skill \(([^,\s]+), init=")
TOP1_LINE = re.compile(r"^test top-1 acc\s*:\s*([0-9.]+)")
NS_NAME = re.compile(r"^edubert_assist2017_(scratch|indomain|ednet|junyi)_(mt1|nsauc|nextskill)"
                     r"_n(\d+)_seed(\d+)$")
SUM_LINE = re.compile(r"^wandb:\s+(test/\w+)\s+([0-9.]+)\s*$")
NS_VIEW = re.compile(r"View run edubert_assist2017_(\w+?)_(nsauc|nextskill)_n(\d+)_seed(\d+) at")
KTFULL = re.compile(r"^edubert_(ednet|junyi)_ktfull_\1_(scratch|indomain|fromednet|fromjunyi|"
                    r"fromassist)_n(\d+)_seed(\d+)$")
DROP82 = re.compile(r"^edubert_ednet_drop_ednet_fromassist_k5_n3000_seed(\d+)$")
N1366 = re.compile(r"^edubert_(assist2017|junyi)_kt_(assist|junyi)_fromednet_n1366d([12])"
                   r"_src_n3000_seed(\d+)$")


def abort(msg: str) -> None:
    sys.exit(f"ABORT: {msg}")


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def frac(x: object) -> Fraction:
    if isinstance(x, bool) or not isinstance(x, (str, int, float, Decimal, Fraction)):
        abort(f"not a number: {x!r}")
    if isinstance(x, Fraction):
        return x
    if isinstance(x, float):
        return Fraction(Decimal(repr(x)))
    try:
        return Fraction(Decimal(str(x)))
    except ArithmeticError:
        abort(f"not a number: {x!r}")
        raise


def rhu(x: Fraction, places: int) -> Decimal:
    n = math.floor(abs(x) * 10 ** places + Fraction(1, 2))
    d = Decimal(n).scaleb(-places)
    return d.copy_negate() if x < 0 else d


def toward_zero(x: Fraction, places: int) -> Decimal:
    d = Decimal(math.floor(abs(x) * 10 ** places)).scaleb(-places)
    return d.copy_negate() if x < 0 else d


def is_tie(x: Fraction, places: int) -> bool:
    a = abs(x) * 10 ** places
    return a - math.floor(a) == Fraction(1, 2)


def fmt(x: Fraction | Decimal, places: int, sign: bool = False) -> str:
    s = str(rhu(Fraction(x), places))
    return "+" + s if sign and not s.startswith("-") else s


def fmt_tz(x: Fraction, places: int = 4, sign: bool = True) -> str:
    s = str(toward_zero(x, places))
    return "+" + s if sign and not s.startswith("-") else s


def exact_str(x: Fraction, sign: bool = False, places: int = 1) -> str:
    den = x.denominator
    while den % 2 == 0:
        den //= 2
    while den % 5 == 0:
        den //= 5
    if den != 1:
        return fmt(x, 12, sign) + " (12 dp)"
    k = 0
    while (x * 10 ** k).denominator != 1:
        k += 1
    return fmt(x, max(k, places), sign)


def mean(vals: list[Fraction]) -> Fraction:
    return sum(vals, Fraction(0)) / len(vals)


def pstdev(vals: list[Fraction]) -> Fraction:
    m = mean(vals)
    var = sum(((v - m) ** 2 for v in vals), Fraction(0)) / len(vals)
    root = HIGH.sqrt(HIGH.divide(Decimal(var.numerator), Decimal(var.denominator)))
    return Fraction(root)


def ln(x: int) -> Decimal:
    return HIGH.ln(Decimal(x))


def resamples(n: int, reps: int, seed: int) -> list[tuple[int, ...]]:
    rng = random.Random(seed)
    return [tuple(rng.randrange(n) for _ in range(n)) for _ in range(reps)]


def exact_percentiles(vals: list[Fraction], idx: list[tuple[int, ...]], lo: int,
                      hi: int) -> tuple[Fraction, Fraction]:
    means = sorted(sum((vals[i] for i in ix), Fraction(0)) / len(ix) for ix in idx)
    return means[lo], means[hi]


def pair_bootstrap(gaps: list[Fraction], reps: int = 20000,
                   seed: int = 42) -> tuple[tuple[Fraction, Fraction], tuple[float, float]]:
    idx = resamples(len(gaps), reps, seed)
    lo, hi = int(0.025 * reps), int(0.975 * reps) - 1
    fl = [float(g) for g in gaps]
    fm = sorted(sum(fl[i] for i in ix) / len(ix) for ix in idx)
    return exact_percentiles(gaps, idx, lo, hi), (fm[lo], fm[hi])


def lak_bootstrap(gaps: list[Fraction], fgaps: list[float],
                  reps: int = 20000) -> tuple[tuple[Fraction, Fraction], tuple[float, float]]:
    alpha = 0.05
    idx = resamples(len(gaps), reps, 0)
    lo, hi = int((alpha / 2) * reps), min(reps - 1, int((1 - alpha / 2) * reps))
    fm = sorted(sum(fgaps[i] for i in ix) / len(ix) for ix in idx)
    ref = lak.boot_ci(fgaps, reps)
    if (fm[lo], fm[hi]) != ref:
        abort("the replicated resamples differ from paired_bootstrap_lak.boot_ci")
    return exact_percentiles(gaps, idx, lo, hi), ref


def check_modules() -> list[str]:
    out = []
    for rel, (want, role) in MODULES.items():
        p = REPO / rel
        if not p.is_file():
            abort(f"{rel} missing")
        if md5(p) != want:
            abort(f"{rel} md5 {md5(p)}, expected {want}")
        out.append(f"{rel} {want} ({role})")
    return out


def pinned_file(root: Path, rel: str, name: str, no_pin: bool) -> tuple[Path, str]:
    p = root / rel
    if not p.is_file():
        abort(f"{name} missing")
    h = md5(p)
    if not no_pin and PINNED.get(name) != h:
        abort(f"{name} md5 {h}, expected {PINNED.get(name)}")
    return p, h


def manifest_md5(paths: list[Path]) -> str:
    text = "".join(f"{p.name} {md5(p)}\n" for p in sorted(paths, key=lambda p: p.name))
    return hashlib.md5(text.encode()).hexdigest()


def log_group(root: Path, group: str, no_pin: bool) -> tuple[list[Path], str]:
    paths = sorted({p for g in LOG_GROUPS[group] for p in root.glob(g) if p.is_file()},
                   key=lambda p: p.name)
    if not paths:
        abort(f"log group {group} ({', '.join(LOG_GROUPS[group])}): no files")
    h = manifest_md5(paths)
    if not no_pin and MANIFESTS.get(group) != h:
        abort(f"log group {group} manifest md5 {h}, expected {MANIFESTS.get(group)}")
    return paths, h


def load_wandb(p: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for i, line in enumerate(p.read_text().splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        if not isinstance(r.get("id"), str) or not isinstance(r.get("name"), str):
            abort(f"{p.name} line {i}: no id or name")
        if r["id"] in out:
            abort(f"{p.name}: run id {r['id']} twice")
        out[r["id"]] = {"name": r["name"], "summary": r.get("summary") or {}}
    return out


def banners(text: str, head: re.Pattern, value: re.Pattern,
            window: int = 8) -> list[tuple[str, str]]:
    lines = text.splitlines()
    out = []
    for i, line in enumerate(lines):
        m = head.match(line)
        if not m:
            continue
        for nxt in lines[i + 1:i + 1 + window]:
            if head.match(nxt):
                break
            v = value.match(nxt)
            if v:
                out.append((m.group(1), v.group(1)))
                break
    return out


def job_id(name: str) -> int:
    m = re.search(r"_(\d+)\.log$", name)
    if not m:
        abort(f"{name}: no job id in the log name")
    return int(m.group(1))


@dataclass(frozen=True)
class Copy:
    name: str
    log: str
    job: int
    run_id: str
    banner: Fraction
    wandb: Fraction


def join(paths: list[Path], wb: dict[str, dict], head: re.Pattern, value: re.Pattern,
         keep: Callable[[str], bool], key: str = "test/auc") -> list[Copy]:
    out = []
    for p in paths:
        text = p.read_text(errors="replace")
        views = [(n, i) for n, i in VIEW.findall(text) if keep(n)]
        bans = [(n, v) for n, v in banners(text, head, value) if keep(n)]
        for kind, names in (("W&B run", [n for n, _ in views]), ("banner", [n for n, _ in bans])):
            if len(set(names)) != len(names):
                abort(f"{p.name}: a run name has two {kind} lines")
        ids = dict(views)
        for name, v in bans:
            if name not in ids:
                abort(f"{p.name}: {name} has a result banner but no W&B run id")
            rec = wb.get(ids[name])
            if rec is None:
                abort(f"{p.name}: W&B run {ids[name]} is not in the export")
            if rec["name"] != name:
                abort(f"{p.name}: W&B run {ids[name]} is named {rec['name']}, log says {name}")
            if key not in rec["summary"]:
                abort(f"{p.name}: W&B run {ids[name]} has no {key}")
            full, ban = frac(rec["summary"][key]), frac(v)
            if len(v.split(".")[-1]) != 4 or rhu(full, 4) != ban:
                abort(f"{p.name}: {name} banner {v}, W&B {rec['summary'][key]!r}")
            out.append(Copy(name, p.name, job_id(p.name), ids[name], ban, full))
    return out


def po1(copies: list[Copy], wb: dict[str, dict], n_logs: int) -> list[str]:
    by: dict[str, set[Fraction]] = {}
    for c in copies:
        by.setdefault(c.name, set()).add(c.wandb)
    for name, vals in by.items():
        if len(vals) != 1:
            abort(f"PO-1: {name} has disagreeing copies {sorted(map(float, vals))}")
    joined_ids = {c.run_id for c in copies}
    missing = sorted(rid for rid, r in wb.items()
                     if KTFULL.match(r["name"]) and rid not in joined_ids)
    if missing:
        abort(f"PO-1: W&B ktfull runs without a log: {missing}")
    n_wb = sum(1 for r in wb.values() if KTFULL.match(r["name"]))
    L = ["## PO-1. Section 3, full-scale KT (w7_ktfull runs)", "",
         "Basis: W&B summary test/auc at full precision, each run joined to its log by the W&B "
         "run id in the log's View run line; for every joined run the 4 dp log banner equals "
         f"the W&B value rounded to 4 dp. {n_logs} logs; {len(copies)} joined runs, "
         f"{len(by)} run names; {n_wb} ktfull runs in the W&B export, all joined.", "",
         "Mean and population SD over seeds 1, 2, 3, 4, 5, 42. Gain: mean of the per-seed "
         "differences against scratch, paired by seed. Interval: the bootstrap of "
         "analysis/paired_bootstrap_pair.py (random.Random(42), 20,000 resamples of the paired "
         "gaps in sorted seed order, lower end sorted[500], upper end sorted[19499]), with the "
         "resample means computed exactly. k: seeds with a positive gain.", "",
         "| target | source | n | mean ±pstdev | gain | 95% interval | k/n | gain (6 dp) | "
         "interval (6 dp) | interval excludes 0 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    checks, found = [], None
    label = {"indomain": "in-domain", "fromednet": "from EdNet", "fromjunyi": "from Junyi",
             "fromassist": "from ASSIST"}
    for tgt, tname in (("ednet", "EdNet"), ("junyi", "Junyi")):
        cells: dict[str, dict[int, Fraction]] = {}
        sizes = set()
        for name, vals in by.items():
            m = KTFULL.match(name)
            if m and m.group(1) == tgt:
                cells.setdefault(m.group(2), {})[int(m.group(4))] = next(iter(vals))
                sizes.add(m.group(3))
        if len(sizes) != 1 or "scratch" not in cells:
            abort(f"PO-1: {tgt} has target sizes {sorted(sizes)} or no scratch")
        size = sizes.pop()
        base = cells["scratch"]
        if set(base) != set(SEEDS6):
            abort(f"PO-1: {tgt} scratch seeds {sorted(base)}")
        bv = [base[s] for s in SEEDS6]
        L.append(f"| {tname} (n{size}) | scratch | 6 | {fmt(mean(bv), 4)} ±{fmt(pstdev(bv), 4)} "
                 "| - | - | - | - | - | - |")
        for src in ("indomain", "fromednet", "fromjunyi", "fromassist"):
            if src not in cells:
                continue
            v = cells[src]
            if set(v) != set(SEEDS6):
                abort(f"PO-1: {tgt} {src} seeds {sorted(v)}")
            gaps = [v[s] - base[s] for s in sorted(SEEDS6)]
            g = mean(gaps)
            (lo, hi), (flo, fhi) = pair_bootstrap(gaps)
            if (fmt(frac(flo), 4), fmt(frac(fhi), 4)) != (fmt(lo, 4), fmt(hi, 4)):
                abort(f"PO-1: {tgt} {src} float and exact interval differ at 4 dp")
            k = sum(x > 0 for x in gaps)
            vv = [v[s] for s in SEEDS6]
            cell = f"{fmt(g, 4, True)} [{fmt(lo, 4, True)}, {fmt(hi, 4, True)}] {k}/6"
            excl = "yes" if lo > 0 or hi < 0 else "no"
            L.append(f"| {tname} (n{size}) | {label[src]} | 6 | {fmt(mean(vv), 4)} "
                     f"±{fmt(pstdev(vv), 4)} | {fmt(g, 4, True)} | [{fmt(lo, 4, True)}, "
                     f"{fmt(hi, 4, True)}] | {k}/6 | {fmt(g, 6, True)} | [{fmt(lo, 6, True)}, "
                     f"{fmt(hi, 6, True)}] | {excl} |")
            checks.append(f"{tname} {label[src]} {cell}")
            if (tgt, src) == PO1_REFERENCE[:2]:
                found = cell
    if found != PO1_REFERENCE[2]:
        abort(f"PO-1: EdNet in-domain gives {found}, the record has {PO1_REFERENCE[2]}")
    L += ["", f"Reproduction: EdNet in-domain gives {found}, as recorded in section 3.", "",
          "check: PO-1 " + "; ".join(checks), ""]
    return L


def one_match(text: str, pat: str, what: str) -> str:
    ms = re.findall(pat, text, flags=re.M)
    if len(ms) != 1:
        abort(f"{what}: {len(ms)} matches of {pat!r}")
    return ms[0]


def vocab_len(p: Path) -> int:
    v = json.loads(p.read_text())
    if not isinstance(v, dict):
        abort(f"{p.name}: not a skill to index map")
    return len(v)


def po2(stats: Path, vocab: Path) -> list[str]:
    text = stats.read_text()
    med = frac(one_match(text, r"^- median seq len:\s*([0-9.]+)\s*$", "bridge2006 median"))
    k = int(one_match(text, r"^- skills \(first-KC\):\s*(\d+)\s*$", "bridge2006 skills"))
    if vocab_len(vocab) != k:
        abort(f"PO-2: bridge2006 skill_vocab.json has {vocab_len(vocab)} skills, stats {k}")
    pps = med / k
    return ["## PO-2. Section 5, Bridge2006 practice per skill", "",
            "processed/bridge2006/vocab_stats.md: median sequence length "
            f"{exact_str(med)}, skills (first-KC) {k}; skill_vocab.json holds {k}.", "",
            f"- {exact_str(med)} / {k} = {exact_str(pps)}; 5 dp {fmt(pps, 5)}; 3 dp "
            f"{fmt(pps, 3)}", "",
            f"check: PO-2 Bridge2006 {exact_str(med)}/{k} = {fmt(pps, 5)} (5 dp), "
            f"{fmt(pps, 3)} (3 dp)", ""]


def po7(files: dict[str, tuple[Path, Path]]) -> list[str]:
    L = ["## PO-7 (S16). Section 2, chance-level skill loss", "",
         "K from the Distinct skills line of each processed/<dataset>/vocab_stats.md, equal to "
         "the length of its skill_vocab.json. ln at 60 significant digits, rounded once.", "",
         "| dataset | K | ln(K+1) | 2 dp | ln(K+1) + ln 2 | 2 dp |", "|---|---|---|---|---|---|"]
    a, b, ks = [], [], []
    for ds, (stats, vocab) in files.items():
        k = int(one_match(stats.read_text(), r"^Distinct skills.*\bK\)\s*:\s*([\d,]+)",
                          f"{ds} K").replace(",", ""))
        if vocab_len(vocab) != k:
            abort(f"PO-7: {ds} skill_vocab.json has {vocab_len(vocab)} skills, stats {k}")
        x, y = Fraction(ln(k + 1)), Fraction(HIGH.add(ln(k + 1), ln(2)))
        L.append(f"| {ds} | {k} | {fmt(x, 6)} | {fmt(x, 2)} | {fmt(y, 6)} | {fmt(y, 2)} |")
        a.append(fmt(x, 2))
        b.append(fmt(y, 2))
        ks.append(str(k))
    L += ["", f"check: PO-7 ln(K+1) {' / '.join(a)}; with ln 2 {' / '.join(b)} "
          f"(K = {', '.join(ks)}; {', '.join(files)})", ""]
    return L


def load_long_csv(p: Path) -> dict[tuple[str, int, int, str], str]:
    out = {}
    with p.open(newline="") as fh:
        for i, r in enumerate(csv.reader(fh), 1):
            if i == 1 and r and r[0] == "dataset":
                continue
            if len(r) != 6 or not r[2].isdigit() or not r[3].isdigit():
                abort(f"{p.name} line {i}: {r}")
            if r[0] != "assist2017":
                continue
            k = (r[1], int(r[2]), int(r[3]), r[4])
            if k in out:
                abort(f"{p.name}: {k} twice")
            out[k] = r[5]
    return out


def summary_blocks(paths: list[Path]) -> dict[tuple[str, int, int], dict[str, str]]:
    recs: dict[tuple[str, int, int], list[tuple[int, dict[str, str]]]] = {}
    order = sorted(paths, key=lambda p: (0 if p.name.startswith("w5_nextskill_sweep_") else 1,
                                         p.name))
    for p in order:
        cur: dict[str, str] = {}
        insum = False
        for line in p.read_text(errors="replace").splitlines():
            if "Run summary:" in line:
                insum, cur = True, {}
                continue
            m = SUM_LINE.match(line)
            if insum and m:
                cur[m.group(1)] = m.group(2)
            v = NS_VIEW.search(line)
            if v and insum:
                pref = 0 if v.group(2) == "nsauc" else 1
                recs.setdefault((v.group(1), int(v.group(3)), int(v.group(4))), []).append(
                    (pref, dict(cur)))
                insum = False
    out = {}
    for k, lst in recs.items():
        merged: dict[str, str] = {}
        for _, d in sorted(lst, key=lambda r: r[0]):
            for kk, vv in d.items():
                merged.setdefault(kk, vv)
        out[k] = merged
    return out


def ns_banners(paths: list[Path]) -> dict[tuple[str, str, int, int], Fraction]:
    out = {}
    for p in paths:
        for name, v in banners(p.read_text(errors="replace"), NS_HEAD, TOP1_LINE):
            m = NS_NAME.match(name)
            if not m:
                continue
            k = (m.group(1), m.group(2), int(m.group(3)), int(m.group(4)))
            if k in out:
                abort(f"PO-3 3.3: {name} has two result banners")
            out[k] = frac(v)
    return out


@dataclass
class Cell:
    section: str
    label: str
    basis: str
    exact: Fraction
    printed: str
    sign: bool


def cell_row(c: Cell) -> str:
    if not is_tie(c.exact, 4):
        abort(f"PO-3: {c.section} {c.label} = {exact_str(c.exact)} is not an exact tie")
    tz = fmt_tz(c.exact, 4, c.sign)
    if c.printed != tz:
        abort(f"PO-3: {c.section} {c.label} printed {c.printed}, toward zero is {tz}")
    return (f"| {c.section} | {c.label} | {c.basis} | {exact_str(c.exact, c.sign)} | "
            f"{c.printed} | {fmt(c.exact, 4, c.sign)} |")


def part_label(key: tuple) -> str:
    part, s = key[2], key[3]
    if part == "gap":
        return f"per-seed gap, seed {s}"
    return {"mean": "mean gap", "lower": "95% CI lower end", "upper": "95% CI upper end"}[part]


def section32(top1: dict[tuple[str, int, int], str]) -> tuple[list[Cell], list[str]]:
    basis5 = "5 dp W&B summary (nextskill_results_long.csv)"
    val = {k: frac(v) for k, v in top1.items()}
    fval = {k: float(v) for k, v in top1.items()}
    found: dict[tuple, tuple[Fraction, str]] = {}
    for n in NS:
        for cond in ("ednet", "indomain", "junyi"):
            gaps = [val[(cond, n, s)] - val[("scratch", n, s)] for s in SEEDS3]
            fg = [fval[(cond, n, s)] - fval[("scratch", n, s)] for s in SEEDS3]
            (lo, hi), (flo, fhi) = lak_bootstrap(gaps, fg)
            parts = [((n, cond, "gap", s), g, f"{f:+.4f}")
                     for s, g, f in zip(SEEDS3, gaps, fg, strict=True)]
            parts += [((n, cond, "mean", None), mean(gaps), f"{sum(fg) / len(fg):+.4f}"),
                      ((n, cond, "lower", None), lo, f"{flo:+.4f}"),
                      ((n, cond, "upper", None), hi, f"{fhi:+.4f}")]
            for key, x, printed in parts:
                if is_tie(x, 4):
                    found[key] = (x, printed)
    listed = {(n, c, part, s): p for n, c, part, s, p in LISTED_32}
    cells, notes = [], []
    rank = {"gap": 0, "mean": 1, "lower": 2, "upper": 3}
    for key, (x, printed) in sorted(found.items(), key=lambda kv: (
            kv[0][0], kv[0][1], rank[kv[0][2]], kv[0][3] or 0)):
        if key in listed:
            continue
        if printed == fmt_tz(x):
            abort(f"PO-3 3.2: {key} is a tie printed toward zero but not listed")
        notes.append(f"3.2 row N={key[0]} {key[1]}, {part_label(key)}: exact "
                     f"{exact_str(x, True)}, printed {printed}, by the rule")
    for key, printed in listed.items():
        if key not in found:
            abort(f"PO-3 3.2: listed cell {key} is not an exact tie")
        x, fpath = found[key]
        if fpath != printed:
            abort(f"PO-3 3.2: {key} recomputes as {fpath}, the record prints {printed}")
        cells.append(Cell("3.2", f"row N={key[0]} {key[1]}, {part_label(key)}", basis5, x,
                          printed, True))
    return cells, notes


def po3(long_csv: dict, s31_logs: list[Path], mt1_logs: list[Path], drop_copies: list[Copy],
        n1366_copies: list[Copy]) -> list[str]:
    blocks = summary_blocks(s31_logs)
    top1 = {(c, n, s): v for (c, n, s, m), v in long_csv.items() if m == "top1"}
    if len(blocks) != 72 or len(top1) != 72:
        abort(f"PO-3: {len(blocks)} summary records and {len(top1)} csv top-1 rows, expected 72")
    for k, v in top1.items():
        if k not in blocks or "test/top1" not in blocks[k]:
            abort(f"PO-3: csv top-1 {k} has no log summary block")
        if frac(blocks[k]["test/top1"]) != frac(v):
            abort(f"PO-3: csv top-1 {k} {v} differs from the log summary block")
    m31 = mean([frac(top1[("ednet", 200, s)]) for s in SEEDS3])
    cells = [Cell("3.1", "test top-1 table, row ednet, N=200 (mean of 3 seeds)",
                  "5 dp W&B summary (nextskill_results_long.csv)", m31, PRINTED_31, False)]
    c32, notes = section32(top1)
    cells += c32
    ban = ns_banners(s31_logs + mt1_logs)
    deltas = []
    for n in (25, 1000):
        for cond in ("scratch", "indomain", "ednet", "junyi"):
            for s in SEEDS3:
                new = ban.get((cond, "mt1", n, s))
                old = ban.get((cond, "nsauc", n, s), ban.get((cond, "nextskill", n, s)))
                if new is None or old is None:
                    abort(f"PO-3 3.3: no banner for {cond} N={n} seed {s}")
                deltas.append(abs(new - old))
    deltas.sort()
    med33 = (deltas[11] + deltas[12]) / 2
    cells.append(Cell("3.3", "Read, median absolute delta of the mt1 top-1 against 3.1 over the "
                      f"24 cells (max {exact_str(deltas[-1], places=4)})",
                      "4 dp log banners (nsauc run preferred, as in 3.1)", med33, PRINTED_33,
                      False))
    first: dict[int, Copy] = {}
    for c in sorted(drop_copies, key=lambda c: c.job):
        m = DROP82.match(c.name)
        if m:
            first.setdefault(int(m.group(1)), c)
    seeds8 = (1, 2, 3, 4, 5, 6, 7, 42)
    if sorted(first) != sorted(seeds8):
        abort(f"PO-3 8.2: fromassist k5 seeds {sorted(first)}")
    v82 = [first[s].banner for s in seeds8]
    cells.append(Cell("8.2", "row fromassist, K=5, mean (n=8; per seed "
                      + ", ".join(f"s{s} {exact_str(first[s].banner, places=4)}" for s in seeds8) + ")",
                      "4 dp log banners, first copy by job id", mean(v82), PRINTED_82, False))
    notes.append(f"8.2 row fromassist, K=5: pstdev on the same basis {fmt(pstdev(v82), 4)}; "
                 f"mean of the full-precision W&B values of the same copies "
                 f"{fmt(mean([first[s].wandb for s in seeds8]), 4)} (not a tie)")
    pairs: dict[tuple[str, int, int], list[Fraction]] = {}
    for c in n1366_copies:
        m = N1366.match(c.name)
        if m:
            pairs.setdefault((m.group(1), int(m.group(3)), int(m.group(4))), []).append(c.banner)
    meds = {}
    for tgt in ("assist2017", "junyi"):
        for d in (1, 2):
            diffs = []
            for s in SEEDS6:
                v = pairs.get((tgt, d, s), [])
                if len(v) != 2:
                    abort(f"PO-3 11: {tgt} d{d} seed {s} has {len(v)} executions, expected 2")
                diffs.append(abs(v[0] - v[1]))
            diffs.sort()
            meds[(tgt, d)] = ((diffs[2] + diffs[3]) / 2, diffs[-1])
    cells.append(Cell("11", "1,366 row, duplicate executions, assist2017 draw d1, median "
                      "absolute difference over 6 seed pairs (lower end of the printed range)",
                      "4 dp log banners", meds[("assist2017", 1)][0],
                      PRINTED_11[("assist2017", 1)], False))
    for (tgt, d), (mm, top) in meds.items():
        if (tgt, d) == ("assist2017", 1):
            continue
        pr = PRINTED_11.get((tgt, d))
        if pr is not None and pr != fmt(mm, 4):
            abort(f"PO-3 11: {tgt} d{d} median {exact_str(mm)} printed {pr}")
        state = "exact tie" if is_tie(mm, 4) else "not a tie"
        tail = f", printed {pr}, by the rule" if pr else ""
        notes.append(f"11 1,366 duplicates {tgt} d{d}: median {exact_str(mm)} ({state}), 4 dp "
                     f"{fmt(mm, 4)}{tail}; max {exact_str(top, places=4)}")
    notes.append("11 1,366 duplicates: largest absolute difference over the 24 pairs "
                 f"{exact_str(max(t for _, t in meds.values()), places=4)}")
    L = ["## PO-3. Exact decimal ties printed toward zero (sections 3.1, 3.2, 3.3, 8.2, 11)", "",
         "Each value is computed exactly from the values the section used (basis column) and "
         "lies exactly halfway at 4 dp. Printed: the value in RESULTS.md "
         f"({RESULTS_MD5}). Under the rule: ties half away from zero. The 3.1 and 3.2 basis, "
         "nextskill_results_long.csv, equals the W&B summary blocks of the w5 sweep logs for "
         "all 72 runs. For 3.2 the printed values are also recomputed on the float path of "
         "analysis/paired_bootstrap_lak.py (per-seed gaps in seed order 1, 2, 42; bootstrap "
         "random.Random(0), 20,000 resamples; interval ends taken exactly on the same "
         "resamples) and match.", "",
         "| section | cell | basis | exact | printed | under the rule |",
         "|---|---|---|---|---|---|"]
    L += [cell_row(c) for c in cells]
    L += ["", "Other values in the same tables and cells (no change):", ""]
    L += [f"- {n}" for n in notes]
    n32g = sum(1 for c in c32 if "gap" in c.label)
    L += ["", f"check: PO-3 {len(cells)} cells are exact ties on their basis and printed toward "
          f"zero (1 in 3.1, {n32g} gaps and {len(c32) - n32g} interval ends in 3.2, 1 in 3.3, "
          "1 in 8.2, 1 in 11)", ""]
    return L


def po5(p: Path) -> list[str]:
    with p.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh, delimiter="\t")
                if r.get("track") == "A-r128" and r.get("target") == "assist2009"
                and r.get("budget") == "full_split"]
    by = {r["candidate"]: r for r in rows}
    if len(by) != len(rows) or set(by) != {"full", "skill_only", "correct_only", "scratch"}:
        abort(f"PO-5: A-r128 assist2009 candidates {sorted(r['candidate'] for r in rows)}")
    gap = frac(by["full"]["mean"]) - frac(by["skill_only"]["mean"])
    L = ["## PO-5. Section 12.2, assist2009 top-equivalent set", "",
         "benchmark_final/gold_cells.tsv, track A-r128, target assist2009, budget full_split "
         "(the 12.2 recipe-matched comparison):", "",
         "| candidate | mean | 4 dp | top_equivalent | top_equivalent_practical |",
         "|---|---|---|---|---|"]
    for c in ("full", "skill_only", "correct_only", "scratch"):
        r = by[c]
        L.append(f"| {c} | {r['mean']} | {fmt(frac(r['mean']), 4)} | {r['top_equivalent']} | "
                 f"{r['top_equivalent_practical']} |")
    so = by["skill_only"]
    below = "yes" if abs(gap) < Fraction(1, 1000) else "no"
    L += ["", f"- full minus skill_only: exact {exact_str(gap, True)} (decimal values of the "
          f"stored means), 6 dp {fmt(gap, 6, True)}; below 0.001: {below}",
          f"- skill_only: top_equivalent {so['top_equivalent']}, top_equivalent_practical "
          f"{so['top_equivalent_practical']}", "",
          f"check: PO-5 assist2009 A-r128 full minus skill_only {fmt(gap, 6, True)}; skill_only "
          f"top_equivalent {so['top_equivalent']}, top_equivalent_practical "
          f"{so['top_equivalent_practical']}", ""]
    return L


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Values for the 2026-12-08 cross-check corrections "
                                             "to RESULTS.md sections 1 to 11.1 and 12.2.")
    ap.add_argument("--code-root", required=True)
    ap.add_argument("--processed-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip input md5 checks")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        abort(f"{out.name} already exists; use a new --out")
    code, proc = Path(a.code_root), Path(a.processed_root)
    mods = check_modules()
    inputs = []

    def get(rel: str, root: Path = code, name: str | None = None) -> Path:
        p, h = pinned_file(root, rel, name or rel, a.no_pin)
        inputs.append(f"{name or rel} {h}")
        return p

    wb_path = get("wandb_by_id.jsonl")
    csv_path = get("nextskill_results_long.csv")
    gold = get("benchmark_final/gold_cells.tsv")
    vocab = {ds: (get(f"{ds}/vocab_stats.md", proc, f"processed/{ds}/vocab_stats.md"),
                  get(f"{ds}/skill_vocab.json", proc, f"processed/{ds}/skill_vocab.json"))
             for ds in ("assist2017", "ednet", "junyi", "bridge2006")}
    logs = {}
    for g in LOG_GROUPS:
        paths, h = log_group(code, g, a.no_pin)
        logs[g] = paths
        inputs.append(f"log group {g} ({' + '.join(LOG_GROUPS[g])}): {len(paths)} files, "
                      f"manifest md5 {h}")
    wb = load_wandb(wb_path)
    ktfull = join(logs["s3_ktfull"], wb, KT_HEAD, AUC_LINE, lambda n: bool(KTFULL.match(n)))
    drop = join(logs["s82_fromassist_k5"], wb, DROP_HEAD, AUC_LINE,
                lambda n: bool(DROP82.match(n)))
    n1366 = join(logs["s11_n1366"], wb, KT_HEAD, AUC_LINE, lambda n: bool(N1366.match(n)))
    body = (po1(ktfull, wb, len(logs["s3_ktfull"])) + po2(*vocab["bridge2006"])
            + po3(load_long_csv(csv_path), logs["s31_sweep"], logs["s33_mt1"], drop, n1366)
            + po5(gold) + po7({ds: vocab[ds] for ds in ("assist2017", "ednet", "junyi")}))
    L = ["# Cross-check 2026-12-08, other papers: values for the corrections to sections 1 to "
         "11.1 and 12.2", "",
         "Post-hoc diagnostic for the cross-check of 2026-12-08; it changes no rule and no "
         "result.", ""]
    if a.no_pin:
        L += ["UNPINNED TEST RUN: input md5s were not checked.", ""]
    L += ["Inputs (relative to the code root; processed/ relative to the processed root; a log "
          "group manifest is the sorted list of \"name md5\" lines, one per file):", ""]
    L += [f"- {x}" for x in inputs]
    L += ["", "Code:", "", f"- analysis/crosscheck_20261208_other.py {md5(Path(__file__))}"]
    L += [f"- {x}" for x in mods]
    L += ["", "Rounding: exact values (Fraction over the stored decimal text; square roots and "
          "logarithms at 60 significant digits), rounded once, ties half away from zero "
          "(Decimal ROUND_HALF_UP).", ""]
    out.write_text("\n".join(L + body))
    print(out.name, md5(out))
    print("done: " + ("unpinned test run" if a.no_pin else "pinned run"))


if __name__ == "__main__":
    main()
