from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

try:
    from analysis.make_paperB_assets import rows
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from analysis.make_paperB_assets import rows

PINS = {"14.9": ("#### Outcome 4: F1 on the same rankings", "\n### 14.10",
                 "8fec7c326e27088fd056fbdff76a218c"),
        "14.14": ("#### Outcome 4. F1 vision bars (mean gold; definition of RESULTS.md 14.7)",
                  "\n#### Outcome 5.", "cee4d7b38218edd708be1bf20238e795"),
        "14.33": ("##### Final gold: Outcome 4. F1 vision bars (mean gold; definition of "
                  "RESULTS.md 14.7)", "\n##### Final gold: Outcome 5.",
                  "39129b1e3531fd64d8897de0a3fb13ad")}
VISION = ("14.14", "14.33")
ESTIMATORS = {"hscore": "H-score", "logme": "LogME"}
DOMAINS = {"KT per ranking": "KT\n(per ranking)", "NLP": "NLP"}
ZOOS = ("standard", "hetero")
TARGETS = {"cifar100": "CIFAR-100", "pets": "Pets", "eurosat": "EuroSAT",
           "bloodmnist": "BloodMNIST"}
COLUMNS = ("key", "estimator", "group", "part", "value", "row", "column")


def md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def section(results: str, key: str, pins: dict = PINS) -> str:
    head, end, want = pins[key]
    if results.count(head) != 1:
        sys.exit(f"ABORT: RESULTS.md holds the {key} heading {results.count(head)} times, "
                 "expected once")
    i = results.index(head)
    j = results.find(end, i)
    if j < 0:
        sys.exit(f"ABORT: RESULTS.md {key} has no end marker {end!r}")
    text = results[i:j]
    got = md5(text.encode())
    if got != want:
        sys.exit(f"ABORT: RESULTS.md {key} changed (md5 {got}, expected {want}); nothing written")
    return text


def one(found: list[list[str]], key: str, what: str) -> list[str]:
    if len(found) != 1:
        sys.exit(f"ABORT: {len(found)} rows for {what} in RESULTS.md {key}, expected 1")
    return found[0]


def check_verbatim(recs: list[dict], texts: dict[str, str]) -> None:
    for r in recs:
        if r["value"] not in texts[r["key"]]:
            sys.exit(f"ABORT: plotted value {r['value']} ({r['row']}) is not in RESULTS.md "
                     f"{r['key']}")


def parse(results: str, pins: dict = PINS, key: str = "14.14"
          ) -> tuple[list[dict], dict[str, str]]:
    texts = {k: section(results, k, pins) for k in ("14.9", key)}
    kt_nlp, vision = rows(texts["14.9"]), rows(texts[key])
    if sum(len(c) == 7 for c in vision) != 16:
        sys.exit(f"ABORT: RESULTS.md {key} Outcome 4 has {sum(len(c) == 7 for c in vision)} "
                 "rows, expected 16")
    recs = []
    for est in ESTIMATORS:
        for dom in DOMAINS:
            for part, name in (("shift", "shift"), ("est", "estimation")):
                label = [dom, est, "regret", part]
                c = one([c for c in kt_nlp if len(c) == 6 and c[:4] == label], "14.9",
                        " | ".join(label))
                recs.append({"key": "14.9", "estimator": est, "group": dom, "part": name,
                             "value": c[5].split()[0], "row": " | ".join(label),
                             "column": "normalized [95% CI]; range (point value)"})
        for zoo in ZOOS:
            for tgt in TARGETS:
                label = [zoo, tgt, est]
                c = one([c for c in vision if len(c) == 7 and c[:3] == label], key,
                        " | ".join(label))
                for name, col in (("shift", 5), ("estimation", 6)):
                    recs.append({"key": key, "estimator": est, "group": f"{zoo} {tgt}",
                                 "part": name, "value": c[col], "row": " | ".join(label),
                                 "column": f"{name} normalized"})
    check_verbatim(recs, texts)
    return recs, texts


def label(group: str) -> str:
    if group in DOMAINS:
        return DOMAINS[group]
    zoo, tgt = group.split()
    return f"{zoo}\n{TARGETS[tgt]}"


def figure(recs: list[dict], pdf: Path, png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = list(dict.fromkeys(r["group"] for r in recs))
    width = 0.38
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 4.8), sharex=True, sharey=True)
    for ax, est in zip(axes, ESTIMATORS, strict=True):
        for k, part in enumerate(("shift", "estimation")):
            got = {r["group"]: float(r["value"]) for r in recs
                   if r["estimator"] == est and r["part"] == part}
            ax.bar([i + (k - 0.5) * width for i in range(len(groups))], [got[g] for g in groups],
                   width, color=f"C{k}", label=f"{part} part")
        ax.axhline(0.0, color="0.4", linewidth=0.8)
        for x in (len(DOMAINS) - 0.5, len(DOMAINS) + len(TARGETS) - 0.5):
            ax.axvline(x, color="0.6", linewidth=0.6, linestyle=":")
        ax.set_title(ESTIMATORS[est], fontsize=8)
        ax.set_ylabel("regret / random-pick regret", fontsize=8)
        ax.tick_params(labelsize=8)
    axes[-1].set_xticks(range(len(groups)))
    axes[-1].set_xticklabels([label(g) for g in groups], fontsize=7)
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(png, dpi=200)
    plt.close(fig)


def provenance(texts: dict[str, str], pins: dict = PINS) -> str:
    return "; ".join(f"RESULTS.md {k} {pins[k][0]!r} md5 {md5(t.encode())}"
                     for k, t in texts.items())


def caption(texts: dict[str, str], tsv: Path, pins: dict = PINS) -> str:
    key = next(k for k in texts if k in VISION)
    return "\n".join([
        "Generated by analysis/make_paperB_f1_vision.py from RESULTS.md; do not edit by hand.",
        f"Sources: {provenance(texts, pins)}.",
        "Definitions (RESULTS.md 14.7): shift part, the regret of the frozen reference pick; "
        "estimation part, the estimator's regret minus the shift part; normalized, divided by "
        "the regret of a random pick over the same candidates.",
        "Bars: one panel per estimator (hscore, logme); per group the normalized shift part and "
        "the normalized estimation part, each a value printed in RESULTS.md, drawn at its printed "
        "precision. No mean over targets, zoos or domains is drawn.",
        "Rows used, RESULTS.md 14.9: domains 'KT per ranking' and 'NLP', estimators hscore and "
        "logme, variant 'regret', parts 'shift' and 'est'; the point value of the column "
        "'normalized [95% CI]; range' (interval and range not drawn). Not used: the 'KT seed "
        "mean' rows and the 'ties as zero' variant.",
        f"Rows used, RESULTS.md {key}: all 16 rows (zoos standard and hetero; targets cifar100, "
        "pets, eurosat, bloodmnist; estimators hscore and logme); columns 'shift normalized' and "
        "'estimation normalized'.",
        f"Plotted values: {tsv.name}.", ""])


def main(argv: list[str] | None = None, pins: dict = PINS) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True, help="output path prefix, without extension")
    ap.add_argument("--vision", choices=VISION, default="14.14",
                    help="section of the vision bars: 14.14 recorded gold, 14.33 final gold")
    a = ap.parse_args(argv)
    recs, texts = parse(Path(a.results).read_text(encoding="utf-8"), pins, a.vision)
    out = Path(a.out)
    pdf, png, tsv, cap = (out.with_name(out.name + s)
                          for s in (".pdf", ".png", ".tsv", "_caption.txt"))
    there = [str(p) for p in (pdf, png, tsv, cap) if p.exists()]
    if there:
        sys.exit(f"ABORT: {', '.join(there)} already exist; nothing written")
    out.parent.mkdir(parents=True, exist_ok=True)
    figure(recs, pdf, png)
    tsv.write_text("\n".join([
        f"# Generated by analysis/make_paperB_f1_vision.py from {provenance(texts, pins)}; "
        "do not edit by hand.", "\t".join(COLUMNS),
        *("\t".join(r[c] for c in COLUMNS) for r in recs), ""]), encoding="utf-8")
    cap.write_text(caption(texts, tsv, pins), encoding="utf-8")
    for p in (pdf, png, tsv, cap):
        print(f"{md5(p.read_bytes())}  {p}")


if __name__ == "__main__":
    main()
