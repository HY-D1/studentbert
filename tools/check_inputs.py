from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path


def top_ties(pairs: Path) -> list[tuple[str, str]]:
    out = set()
    for r in csv.DictReader(pairs.read_text().splitlines(), delimiter="\t"):
        top = "1" in (r["frozen_rank_a"], r["frozen_rank_b"])
        if top and float(r["hscore_a"]) == float(r["hscore_b"]):
            out.add((r["target"], r["est_seed"]))
    return sorted(out)


def duplicates(path: Path, key: tuple[str, ...], value: tuple[str, ...],
               only: dict | None = None) -> tuple[int, int]:
    count, seen = collections.Counter(), collections.defaultdict(set)
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if only and any(r.get(k) != v for k, v in only.items()):
            continue
        k = tuple(r[f] for f in key)
        count[k] += 1
        seen[k].add(tuple(r.get(f) for f in value))
    return sum(n > 1 for n in count.values()), sum(len(v) > 1 for v in seen.values())


def kt_key(r: dict) -> tuple:
    md = r["metadata"]
    n = md.get("n_students_requested")
    budget = md.get("target_budget") or (f"n{n}" if n else "full_split")
    tag = md.get("score_tag") or (md["score_split"]
                                  if md.get("score_split", "train") != "train" else None)
    est = f"{r['estimator']}@{tag}" if tag else r["estimator"]
    return est, r["target"], budget, r["seed"], r["candidate"]


def kt_duplicates(paths: list[Path]) -> tuple[int, int]:
    count, seen = collections.Counter(), collections.defaultdict(set)
    for p in paths:
        for line in p.read_text().splitlines():
            r = json.loads(line)
            k = kt_key(r)
            count[k] += 1
            seen[k].add(r["score"])
    return sum(n > 1 for n in count.values()), sum(len(v) > 1 for v in seen.values())


def kt_conflicts(paths: list[Path]) -> list[tuple[tuple[str, ...], int, float]]:
    seen = collections.defaultdict(list)
    for p in paths:
        for line in p.read_text().splitlines():
            r = json.loads(line)
            seen[kt_key(r)].append((p.name, r["score"]))
    groups = collections.defaultdict(lambda: [0, 0.0])
    for rows in seen.values():
        scores = [s for _, s in rows]
        if len(set(scores)) > 1:
            g = groups[tuple(sorted({f for f, _ in rows}))]
            g[0] += 1
            g[1] = max(g[1], max(scores) - min(scores))
    return sorted(((f, n, d) for f, (n, d) in groups.items()), key=lambda x: -x[1])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--nlp-scores", nargs="+", required=True)
    ap.add_argument("--qt-scores", required=True)
    ap.add_argument("--qt-extract-log", required=True)
    ap.add_argument("--kt-scores", nargs="*", default=[])
    a = ap.parse_args(argv)
    ties = top_ties(Path(a.pairs))
    print(f"reversal_pairs: (target, seed) with an exact H-score tie at rank 1: {len(ties)} {ties}")
    failed = int(bool(ties))
    checks = [(p, ("task", "pooling", "seed", "model"), ("extract_s", "scoring_s"),
               {"estimator": "hscore"}) for p in a.nlp_scores]
    checks += [(a.qt_scores, ("estimator", "task", "seed", "model"), ("score", "seconds"), None),
               (a.qt_extract_log, ("task", "model"), ("seconds",), None)]
    for p, key, value, only in checks:
        dup, conflict = duplicates(Path(p), key, value, only)
        print(f"{Path(p).name}: duplicate keys {dup}, with differing values {conflict}")
        failed += conflict > 0
    if a.kt_scores:
        dup, conflict = kt_duplicates([Path(p) for p in a.kt_scores])
        print(f"KT score files ({len(a.kt_scores)}): duplicate keys {dup}, with differing "
              f"values {conflict}")
        failed += conflict > 0
        for files, n, diff in kt_conflicts([Path(p) for p in a.kt_scores]):
            print(f"  {n} conflicting keys, largest difference {diff:.6g}: {' + '.join(files)}")
    if failed:
        sys.exit(f"ABORT: {failed} check(s) found ties or duplicate keys with differing values")


if __name__ == "__main__":
    main()
