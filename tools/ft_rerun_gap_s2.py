from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics as st
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from src.rounding import round_half_up
from tools import compare_ft_epochs as cf
from tools import ft_rerun_gap as ftg

ROOT = "/projects/algl/dai.hany/task4"
CONFIGS = {
    "K1": ("roberta-base", "mnli", "mean", 42, "early_ft", "early_ft10"),
    "K2": ("roberta-base", "rte", "cls", 7, "early_ft_p3", "early_ft10_p3"),
    "K3": ("cardiffnlp/twitter-roberta-base", "qnli", "cls", 6, "early_ft_p3", "early_ft10_p3"),
    "K4": ("roberta-base", "rte", "mean", 42, "early_ft", "early_ft10"),
}
ARMS = ("p1", "d1", "p2", "d2", "p3")
PLAIN = ("p1", "p2", "p3")
PAIRS = (("p1", "p2"), ("p1", "p3"), ("p2", "p3"))
FIELDS = ("train_loss", "val_acc", "val_loss")
CUBLAS = ":4096:8"
BIG = Fraction(str(ftg.BIG))
PINNED = {
    "scripts/task4_early_ft.py": "9c87a401c955fc90aca772e5c17cbf08",
    "scripts/task4_early_ft_det.py": "9a6487a5ec294ea2b50b77b6d471fa73",
    "tools/compare_ft_epochs.py": "16fbc8a6b27de3bec529729e1dec032e",
    "tools/ft_rerun_gap.py": "efcf95e7f1350328ae1edbc62eeb0f94",
    "src/rounding.py": "e1e87995288c37c6fe896e7fc2b28085",
}
TSV_MD5 = "cf318c68a1ae06a1f72739fda71cc5ee"
MARK = re.compile(r"^arm (p1|p2|p3|d1|d2) exit (\d+)$")
TITLE = "# NLP rerun gap, stage 2 (docs/nlp_rerun_gap_stage2_design.md)"


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def rel(cfg: tuple) -> Path:
    model, task, pooling, seed = cfg[:4]
    return Path(task) / f"{model.replace('/', '__')}_{pooling}_s{seed}.json"


def arm_of(rec: dict) -> str:
    if "deterministic" not in rec and "cublas_workspace" not in rec:
        return "P"
    if rec.get("deterministic") is True and rec.get("cublas_workspace") == CUBLAS:
        return "D"
    raise ValueError(f"deterministic={rec.get('deterministic')!r} "
                     f"cublas_workspace={rec.get('cublas_workspace')!r}")


def same(a: dict, b: dict) -> bool:
    vals = [(x[k], y[k]) for x, y in zip(a["epochs"][:cf.OVERLAP], b["epochs"][:cf.OVERLAP],
                                         strict=True) for k in FIELDS]
    if any(v != v for p in vals for v in p):
        raise ValueError("NaN in train_loss, val_acc or val_loss at epochs 1 to 3; exact equality "
                         "is undefined")
    return all(u == v for u, v in vals)


def correct(rec: dict, e: dict) -> int:
    c = round(e["val_acc"] * rec["n_val"])
    if c / rec["n_val"] != e["val_acc"]:
        raise ValueError(f"val_acc {e['val_acc']} is not a row count over n_val {rec['n_val']}")
    return c


def gap(a: dict, b: dict) -> Fraction:
    return max(Fraction(abs(correct(a, x) - correct(b, y)), a["n_val"])
               for x, y in zip(a["epochs"][:cf.OVERLAP], b["epochs"][:cf.OVERLAP], strict=True))


def versus(a: dict, b: dict) -> tuple[bool, Fraction]:
    cf.compare(a, b, cf.OVERLAP)
    return same(a, b), gap(a, b)


def q(x: Fraction | float, places: int = 4) -> Decimal:
    if isinstance(x, Fraction):
        return round_half_up(Decimal(x.numerator) / x.denominator, places)
    return round_half_up(x, places)


def read_log(text: str) -> dict:
    host = driver = None
    arms: dict[str, tuple[int, str]] = {}
    last = ""
    for line in text.splitlines():
        s = line.strip()
        m = MARK.match(s)
        if m:
            if m.group(1) in arms:
                raise ValueError(f"arm {m.group(1)} reported twice")
            arms[m.group(1)] = (int(m.group(2)), last)
            continue
        if s.startswith("host: "):
            host = s[6:]
        elif s.startswith("driver: "):
            driver = s[8:]
        if s:
            last = s
    if tuple(arms) != ARMS:
        raise ValueError(f"arms {list(arms)} in the log, expected {list(ARMS)} in that order")
    if not host or not driver:
        raise ValueError("no host or driver line")
    return {"host": host, "driver": driver, "arms": arms}


def load(s2: Path, root: Path, logs: Path) -> tuple[dict, list[Path]]:
    want = {f"{a}/{rel(c).as_posix()}" for a in ARMS for c in CONFIGS.values()}
    extra = sorted({p.relative_to(s2).as_posix() for p in s2.glob("*/*/*.json")} - want)
    if extra:
        sys.exit(f"ABORT: run files outside the design in {s2}: {extra}")
    out, used = {}, []
    for k, cfg in CONFIGS.items():
        files = sorted(logs.glob(f"t4gap2_{k}.sbatch_*.log"))
        if len(files) != 1:
            sys.exit(f"ABORT: {k}: {len(files)} job logs in {logs}, expected 1")
        try:
            log = read_log(files[0].read_text())
        except ValueError as e:
            sys.exit(f"ABORT: {files[0].name}: {e}")
        used.append(files[0])
        recs, stopped = {}, {}
        for a in ARMS:
            p = s2 / a / rel(cfg)
            code, line = log["arms"][a]
            if code != 0:
                if a in PLAIN:
                    sys.exit(f"ABORT: {k} {a}: plain run exited {code}")
                if p.exists():
                    sys.exit(f"ABORT: {k} {a}: exit {code} but {p} exists")
                stopped[a] = line
                continue
            if not p.is_file():
                sys.exit(f"ABORT: {k} {a}: exit 0 but no run file {p}")
            rec = json.loads(p.read_text())
            try:
                kind = arm_of(rec)
            except ValueError as e:
                sys.exit(f"ABORT: {p}: {e}")
            if kind != a[0].upper():
                sys.exit(f"ABORT: {p} is a {kind} run in the {a} folder")
            if (rec["model"], rec["task"], rec["pooling"], rec["seed"]) != cfg[:4]:
                sys.exit(f"ABORT: {p} is not configuration {k}")
            recs[a] = rec
            used.append(p)
        refs = {}
        for name, group in (("old", cfg[4]), ("rerun", cfg[5])):
            p = root / group / rel(cfg)
            if not p.is_file():
                sys.exit(f"ABORT: {k}: no recorded {name} run {p}")
            refs[name] = json.loads(p.read_text())
            used.append(p)
        out[k] = {"recs": recs, "stopped": stopped, "host": log["host"],
                  "driver": log["driver"], **refs}
    return out, used


def readout1(runs: dict) -> tuple[list[str], bool]:
    L = ["## Read-out 1. Determinism check (precondition)", "",
         "| config | D1 and D2 equal | same train_fingerprint | D runs stopped |", "|---|---|---|---|"]
    ok = True
    for k, r in runs.items():
        d = r["recs"]
        if r["stopped"]:
            eq = fp = "n/a"
            ok = False
        else:
            try:
                e, _ = versus(d["d1"], d["d2"])
            except ValueError as err:
                sys.exit(f"ABORT: {k} d1 vs d2: {err}")
            f = d["d1"]["train_fingerprint"] == d["d2"]["train_fingerprint"]
            eq, fp = ("yes" if e else "no"), ("yes" if f else "no")
            ok = ok and e and f
        L.append(f"| {k} | {eq} | {fp} | {', '.join(sorted(r['stopped'])) or 'none'} |")
    L += ["", f"Precondition: {'passes' if ok else 'fails'}.", ""]
    return L, ok


def readout2(runs: dict) -> tuple[list[str], dict]:
    L = ["## Read-out 2. Run-to-run variation without flags", "",
         "| config | P1-P2 equal | P1-P2 gap | P1-P3 equal | P1-P3 gap | P2-P3 equal | P2-P3 gap "
         "| collapsed P | collapsed D |", "|---|---|---|---|---|---|---|---|---|"]
    res = {}
    for k, r in runs.items():
        d = r["recs"]
        cells, res[k] = [], {}
        for a, b in PAIRS:
            try:
                res[k][(a, b)] = versus(d[a], d[b])
            except ValueError as err:
                sys.exit(f"ABORT: {k} {a} vs {b}: {err}")
            e, g = res[k][(a, b)]
            cells += ["yes" if e else "no", str(q(g))]
        dn = [a for a in ("d1", "d2") if a in d]
        cp = sum(ftg.collapsed(d[a]) for a in PLAIN)
        cd = sum(ftg.collapsed(d[a]) for a in dn)
        L.append(f"| {k} | {' | '.join(cells)} | {cp} of 3 | {cd} of {len(dn)} |")
    unequal = [k for k in res if any(not e for e, _ in res[k].values())]
    big = [k for k in res if any(g > BIG for _, g in res[k].values())]
    L += ["", f"Configurations with an unequal plain pair: {len(unequal)} of {len(res)}"
          f"{' (' + ', '.join(unequal) + ')' if unequal else ''}; with a plain gap above "
          f"{ftg.BIG}: {len(big)} of {len(res)}{' (' + ', '.join(big) + ')' if big else ''}.", ""]
    return L, {"unequal": unequal, "big": big}


def readout3(runs: dict) -> list[str]:
    L = ["## Read-out 3. Against the recorded runs (descriptive; D runs listed, not read)", "",
         "| config | run | equal to recorded run | gap to recorded run | equal to recorded rerun "
         "| gap to recorded rerun | differs from a recorded run in |", "|---|---|---|---|---|---|---|"]
    n = moved = 0
    for k, r in runs.items():
        for a in ARMS:
            if a not in r["recs"]:
                continue
            rec, cells = r["recs"][a], []
            for name in ("old", "rerun"):
                try:
                    e, g = versus(rec, r[name])
                except ValueError as err:
                    sys.exit(f"ABORT: {k} {a} vs recorded {name}: {err}")
                cells += ["yes" if e else "no", str(q(g))]
            env = [f for f in ftg.ENV if any(rec.get(f) != r[x].get(f) for x in ("old", "rerun"))]
            n, moved = n + 1, moved + bool(env)
            L.append(f"| {k} | {a.upper()} | {' | '.join(cells)} | {', '.join(env) or 'none'} |")
    return L + ["", f"Runs whose {', '.join(ftg.ENV)} differs from a recorded run: {moved} of {n}.",
                ""]


def readout4(rows: list[dict]) -> tuple[list[str], dict]:
    L = ["## Read-out 4. Inputs between the campaigns (descriptive, from the stage 1 TSV)", "",
         "| config | seed group | (a) pairs with same task and seed, loss1_diff 0 | (b) pairs with "
         "same encoder, loss1_diff 0 |", "|---|---|---|---|"]
    res = {}
    for k, (model, task, _, seed, _, group) in CONFIGS.items():
        a = [r for r in rows if r["group"] == group and r["task"] == task and int(r["seed"]) == seed]
        b = [r for r in rows if r["group"] == group and r["model"] == model]
        za = sum(float(r["loss1_diff"]) == 0.0 for r in a)
        zb = sum(float(r["loss1_diff"]) == 0.0 for r in b)
        res[k] = (za > 0, zb > 0)
        L.append(f"| {k} | {group} | {za} of {len(a)} | {zb} of {len(b)} |")
    L += ["", "One-sided: a pair with loss1_diff 0 shows unchanged inputs; a nonzero difference "
          "shows nothing.", ""]
    return L, res


def readout5(runs: dict) -> list[str]:
    L = ["## Read-out 5. Cost of the deterministic setting (descriptive)", "",
         "| config | mean epoch_s P | mean epoch_s D | D / P | mean peak_gpu_mb P "
         "| mean peak_gpu_mb D | host | driver |", "|---|---|---|---|---|---|---|---|"]
    stops = []
    for k, r in runs.items():
        d = r["recs"]
        dn = [a for a in ("d1", "d2") if a in d]
        sp = st.mean(e["epoch_s"] for a in PLAIN for e in d[a]["epochs"])
        mp = st.mean(d[a]["peak_gpu_mb"] for a in PLAIN)
        if dn:
            sd = st.mean(e["epoch_s"] for a in dn for e in d[a]["epochs"])
            md = st.mean(d[a]["peak_gpu_mb"] for a in dn)
            dcells = [str(q(sd, 1)), str(q(sd / sp, 2)), str(q(mp, 0)), str(q(md, 0))]
        else:
            dcells = ["n/a", "n/a", str(q(mp, 0)), "n/a"]
        L.append(f"| {k} | {q(sp, 1)} | {dcells[0]} | {dcells[1]} | {dcells[2]} | {dcells[3]} "
                 f"| {r['host']} | {r['driver']} |")
        stops += [f"- {k} {a.upper()} stopped: {line}" for a, line in sorted(r["stopped"].items())]
    return L + [""] + (stops or ["No D run stopped."]) + [""]


def reading(ok: bool, r2: dict, r4: dict) -> list[str]:
    L = ["## Reading (rules fixed in the design)", ""]
    if not ok:
        L.append("Rule A: deterministic setting not achieved. Read-out 2 is reported as "
                 "run-to-run variation on fixed inputs, without attributing it to the kernels "
                 "the flags control.")
    if not r2["unequal"]:
        return L + ["Rule D: not explained by run-to-run nondeterminism. Read-out 3 shows which "
                    "recorded run the new runs equal, read-out 4 which inputs were unchanged."]
    if not ok:
        return L
    if not r2["big"]:
        return L + ["Rule C: nondeterminism present and removed by the setting; whether it "
                    "accounts for the large gaps is inconclusive."]
    L.append("Rule B: GPU nondeterminism explains the gap as far as this test shows: it produces "
             "gaps of the recorded size on fixed inputs, and the deterministic setting removes it.")
    for k in r2["big"]:
        held = all(r4[k])
        L.append(f"- {k}: a change of data or encoder between the campaigns is "
                 f"{'ruled out' if held else 'not ruled out'} for this configuration.")
    return L


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="NLP rerun gap stage 2 report")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--s2", default=f"{ROOT}/rerun_gap_s2")
    ap.add_argument("--logs", default=None, help="job logs; default <s2>/logs")
    ap.add_argument("--tsv", default="benchmark_final/ft_rerun_gap.tsv")
    ap.add_argument("--code_root", default=".")
    ap.add_argument("--out", default="benchmark_final/ft_rerun_gap_s2_report.md")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        sys.exit(f"ABORT: {out} exists; write to a new --out")
    for f, h in PINNED.items():
        got = md5(Path(a.code_root) / f)
        if got != h:
            sys.exit(f"ABORT: {f} md5 {got}, pinned {h}")
    tsv = Path(a.tsv)
    if md5(tsv) != TSV_MD5:
        sys.exit(f"ABORT: {tsv} md5 {md5(tsv)}, pinned {TSV_MD5}")
    with tsv.open(newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    s2 = Path(a.s2)
    runs, used = load(s2, Path(a.root), Path(a.logs) if a.logs else s2 / "logs")
    r1, ok = readout1(runs)
    r2, res2 = readout2(runs)
    r4, res4 = readout4(rows)
    L = [TITLE, "",
         f"Settings: configurations {', '.join(f'{k} {c[0]} {c[1]} {c[2]} seed {c[3]}' for k, c in CONFIGS.items())}; "
         f"arms {' '.join(ARMS)} (P plain, D deterministic, cublas_workspace {CUBLAS}); epochs 1 to "
         f"{cf.OVERLAP} compared; equal means {', '.join(FIELDS)} equal as floats at every compared "
         f"epoch; gap = largest val_acc difference in validation rows over n_val; large gap above "
         f"{ftg.BIG}, strictly; collapsed = val_acc within 1e-12 of val_majority at any of epochs 1 "
         f"to {cf.OVERLAP}. A configuration needs 3 P runs and 2 D runs, or a D run whose job log "
         "shows it stopped (rule A). Reading rule D applies whether or not the precondition "
         f"passes, rules B and C only when it passes. Read-out 3 also lists which of "
         f"{', '.join(ftg.ENV)} differ from a recorded run.",
         f"Inputs: {a.s2}, recorded runs under {a.root}, {tsv} {TSV_MD5}, "
         + ", ".join(f"{f} {h}" for f, h in PINNED.items()) + "; data files with md5 in the last "
         "section.", ""]
    L += r1 + r2 + readout3(runs) + r4 + readout5(runs) + reading(ok, res2, res4)
    L += ["", f"## Input files ({len(used)})", ""] + [f"- {p} {md5(p)}" for p in used]
    text = "\n".join(L) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text, end="")
    print(f"wrote {out} md5 {md5(out)}")


if __name__ == "__main__":
    main()
