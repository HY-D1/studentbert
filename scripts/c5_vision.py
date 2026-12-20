from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np

from scripts import c6_extract as ex
from scripts import c6_finetune as ft
from scripts.c6_score import MAX_ITER, logged_md5s, split_labels

CODE = {"docs/paperB_c5_adaptation_regimes_design.md": "eb8f232fc096b22c42421839869e5788",
        "docs/paperB_c5_vision_amendment1.md": "ff689d52efd9864e0a9dca4d2d96abcd",
        "scripts/c6_finetune.py": "fb6e5c78eaef09be8754e08b8274d887",
        "scripts/c6_extract.py": "f7f34fdfe323a4ad196ef53c1873a63a",
        "scripts/c6_score.py": "4da39bbcda099dbc8bf311ba2658363c"}
FROZEN_MD5 = {"cifar100": "f7d4074df8557e8a090776718d64b23b",
              "eurosat": "2034d18e144a23cd6bcae116e5b4922d"}
GOLD_MD5 = "b5bdd82cc27c71dd81628bf9d213e63d"
TARGETS = ("cifar100", "eurosat")
REGIMES = ("block", "lpft")
FOLD_RTOL = 1e-4
INIT_TOL_PTS = 1.0


def check_code() -> None:
    for rel, want in CODE.items():
        got = ex.md5(ex.REPO / rel)
        if got != want:
            sys.exit(f"ABORT: {rel} md5 {got}, expected {want}")


def check_md5(p: Path, want: str) -> None:
    got = ex.md5(p)
    if got != want:
        sys.exit(f"ABORT: {p} md5 {got}, expected {want}")


def read_frozen(folder: Path, t: str, pin: bool) -> dict[str, dict]:
    p = folder / f"c6_frozen_hetero_{t}.tsv"
    if pin:
        check_md5(p, FROZEN_MD5[t])
    rows = {r["model"]: r for r in csv.DictReader(p.read_text().splitlines(), delimiter="\t")}
    if set(rows) != set(ex.HETERO):
        sys.exit(f"ABORT: {p} models differ from the heterogeneous zoo")
    return {m: {"C": float(r["ref_C"]), "val": float(r["ref_val_acc_pts"]),
                "test": float(r["ref_test_acc_pts"])} for m, r in rows.items()}


def read_gold_rates(p: Path, pin: bool) -> dict[tuple[str, str], float]:
    if pin:
        check_md5(p, GOLD_MD5)
    out = {}
    for r in csv.DictReader(p.read_text().splitlines(), delimiter="\t"):
        if r["zoo"] == "hetero" and r["target"] in TARGETS:
            lr = float(r["lr"])
            if lr not in ft.LRS["hetero"]:
                sys.exit(f"ABORT: {p} rate {lr} for {r['target']} {r['model']} is off the grid")
            out[(r["target"], r["model"])] = lr
    want = {(t, m) for t in TARGETS for m in ex.HETERO}
    if set(out) != want:
        sys.exit(f"ABORT: {p} holds {len(out)} heterogeneous rates for the C5 targets, "
                 f"expected {len(want)}")
    return out


def fit_readout(z: dict, c: float) -> dict:
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(z["train_features"])
    X = {s: sc.transform(z[f"{s}_features"]) for s in ex.SPLITS}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        m = LogisticRegression(C=c, max_iter=MAX_ITER).fit(X["train"], z["train_labels"])
    acc = {s: 100 * float((m.predict(X[s]) == z[f"{s}_labels"]).mean()) for s in ("val", "test")}
    k = int(z["train_labels"].max()) + 1
    if m.coef_.shape[0] != k:
        sys.exit(f"ABORT: readout coefficients for {m.coef_.shape[0]} classes, expected {k}")
    W = m.coef_ / sc.scale_
    b = m.intercept_ - W @ sc.mean_
    ref = m.decision_function(X["val"])
    err = float(np.abs(z["val_features"].astype(np.float64) @ W.T + b - ref).max()
                / np.abs(ref).max())
    return {"W": W, "b": b, "val": acc["val"], "test": acc["test"], "fold_err": err,
            "converged": bool(m.n_iter_.max() < MAX_ITER)}


def readout(a: argparse.Namespace) -> None:
    out = Path(a.out)
    if out.exists():
        sys.exit(f"ABORT: {out} exists; choose a new --out")
    feats = Path(a.features)
    logged, labels = logged_md5s(feats), split_labels(Path(a.splits))
    recs = []
    for t in a.targets:
        frozen = read_frozen(Path(a.frozen_dir), t, not a.no_pin)
        for m in a.models:
            f = feats / t / f"{m}.npz"
            if (t, m) not in logged:
                sys.exit(f"ABORT: {f} has no extract_log record")
            check_md5(f, logged[(t, m)])
            with np.load(f) as npz:
                z = {k: npz[k] for k in npz.files}
            for s in ex.SPLITS:
                if not np.array_equal(z[f"{s}_labels"], labels[(t, s)]):
                    sys.exit(f"ABORT: {t} {m} {s} labels differ from the splits file")
            t0 = time.perf_counter()
            r = fit_readout(z, frozen[m]["C"])
            if (r["val"], r["test"]) != (frozen[m]["val"], frozen[m]["test"]):
                sys.exit(f"ABORT: {t} {m} refit accuracy val {r['val']!r} test {r['test']!r}, "
                         f"recorded {frozen[m]['val']!r} {frozen[m]['test']!r}")
            if not r["fold_err"] <= FOLD_RTOL:
                sys.exit(f"ABORT: {t} {m} folded readout differs from sklearn by {r['fold_err']}")
            dst = out / t / f"{m}.npz"
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.savez(dst, W=r["W"], b=r["b"])
            rec = {"target": t, "model": m, "C": frozen[m]["C"], "val_acc_pts": r["val"],
                   "test_acc_pts": r["test"], "fold_rel_err": r["fold_err"],
                   "converged": r["converged"], "features_md5": logged[(t, m)],
                   "seconds": time.perf_counter() - t0, "md5": ex.md5(dst)}
            recs.append(rec)
            print(f"{t} {m}: C {rec['C']:g}, val {r['val']:.2f}, test {r['test']:.2f} (equal to "
                  f"the frozen table), fold error {r['fold_err']:.1e}, md5 {rec['md5']}",
                  flush=True)
    (out / "readout_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    import sklearn

    print(f"readouts: {len(recs)}, all equal to the frozen table; sklearn {sklearn.__version__}, "
          f"numpy {np.__version__}; log md5 {ex.md5(out / 'readout_log.jsonl')}")


def last_unit(net) -> str:
    for attr in ("blocks", "stages"):
        seq = getattr(net, attr, None)
        if seq is not None:
            return f"{attr}.{len(seq) - 1}."
    sys.exit(f"ABORT: {type(net).__name__} has neither blocks nor stages")


def set_trainable(model, regime: str) -> dict:
    net = model[0].inner
    names = [n for n, _ in net.named_parameters()]
    if regime == "block":
        last = last_unit(net)
        first = [i for i, n in enumerate(names) if n.startswith(last)]
        if not first:
            sys.exit(f"ABORT: no parameter under {last}")
        train = set(names[first[0]:])
        unit = last.split(".")[0] + "."
        early = sorted(n for n in train if n.startswith(unit) and not n.startswith(last))
        if early:
            sys.exit(f"ABORT: parameters of an earlier unit follow the last one: {early[:3]}")
    else:
        train = set(names)
    for n, p in net.named_parameters():
        p.requires_grad_(n in train)
    for p in model[1].parameters():
        p.requires_grad_(True)
    prefixes = sorted({".".join(n.split(".")[:2]) if n.split(".")[0] in ("blocks", "stages")
                       else n.split(".")[0] for n in train})
    return {"trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "total_params": sum(p.numel() for p in model.parameters()),
            "trainable_prefixes": prefixes}


def drop_rates(model) -> list[float]:
    import torch

    rates = set()
    for mod in model.modules():
        p = mod.p if isinstance(mod, torch.nn.Dropout) else getattr(mod, "drop_prob", 0.0)
        if p:
            rates.add(float(p))
    return sorted(rates)


def frozen_copy(model) -> dict:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters()
            if not p.requires_grad}


def check_frozen(model, before: dict) -> int:
    import torch

    now = dict(model.named_parameters())
    for n, v in before.items():
        if not torch.equal(now[n].detach().cpu(), v):
            sys.exit(f"ABORT: frozen tensor {n} changed during training")
    return len(before)


def load_head(model, path: Path, want_md5: str) -> None:
    import torch

    check_md5(path, want_md5)
    with np.load(path) as z:
        W, b = z["W"], z["b"]
    head = model[1]
    if tuple(W.shape) != tuple(head.weight.shape) or tuple(b.shape) != tuple(head.bias.shape):
        sys.exit(f"ABORT: readout {path} shape {W.shape}, head {tuple(head.weight.shape)}")
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(W).to(head.weight))
        head.bias.copy_(torch.from_numpy(b).to(head.bias))


def readout_md5s(folder: Path) -> dict[tuple[str, str], str]:
    log = folder / "readout_log.jsonl"
    if not log.is_file():
        sys.exit(f"ABORT: {log} missing")
    return {(r["target"], r["model"]): r["md5"]
            for r in map(json.loads, log.read_text().splitlines())}


def train(a: argparse.Namespace, model_fn, sources_fn) -> None:
    import torch

    from src.utils import set_seed

    pin = not a.no_pin
    rates = read_gold_rates(Path(a.gold), pin)
    frozen = {t: read_frozen(Path(a.frozen_dir), t, pin) for t in a.targets}
    heads = readout_md5s(Path(a.readouts)) if a.regime == "lpft" else {}
    splits, root, out = ex.read_splits(Path(a.splits)), Path(a.root), Path(a.out) / a.regime
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    failed = 0
    for t in a.targets:
        classes = sorted({r[2] for r in splits[t]["train"]})
        if classes != list(range(len(classes))):
            sys.exit(f"ABORT: {t} training labels are not 0 to K-1")
        sources = None
        for name in a.models:
            lr = rates[(t, name)]
            for seed in a.seeds:
                at = {e: out / t / name / f"seed{seed}{e}" for e in
                      (".json", ".npz", ".part.json", ".part.npz", ".error.txt")}
                if at[".json"].is_file():
                    continue
                at[".json"].parent.mkdir(parents=True, exist_ok=True)
                sources = sources or sources_fn(t, root)
                model = None
                try:
                    t0 = time.perf_counter()
                    set_seed(seed)
                    model, train_tf, eval_tf, info = model_fn(name, len(classes))
                    extra = {"ref_val_acc_pts": frozen[t][name]["val"]}
                    if a.regime == "lpft":
                        if (t, name) not in heads:
                            raise RuntimeError(f"no readout logged for {t} {name}")
                        load_head(model, Path(a.readouts) / t / f"{name}.npz", heads[(t, name)])
                        extra["readout_md5"] = heads[(t, name)]
                    trainable = set_trainable(model, a.regime)
                    model = model.to(dev)
                    if a.regime == "lpft":
                        p, y = ft.predict(model, ex.Rows(sources, splits[t]["val"], eval_tf),
                                          a.workers, dev)
                        extra["init_val_acc_pts"] = 100.0 * float((p == y).mean())
                        gap = abs(extra["init_val_acc_pts"] - extra["ref_val_acc_pts"])
                        if not gap <= INIT_TOL_PTS:
                            sys.exit(f"ABORT: {t} {name} LP-FT start accuracy "
                                     f"{extra['init_val_acc_pts']:.2f}, frozen reference "
                                     f"{extra['ref_val_acc_pts']:.2f}")
                    before = frozen_copy(model)
                    if dev == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                    fit = ft.train(model, ex.Rows(sources, splits[t]["train"], train_tf), lr,
                                   seed, a.workers, dev)
                    extra["frozen_checked"] = check_frozen(model, before)
                    before = None
                    acc, arrays = {}, {}
                    for s in ("val", "test"):
                        p, y = ft.predict(model, ex.Rows(sources, splits[t][s], eval_tf),
                                          a.workers, dev)
                        if y.tolist() != [r[2] for r in splits[t][s]]:
                            sys.exit(f"ABORT: {t} {s} labels differ from the splits file")
                        acc[f"{s}_acc_pts"] = 100.0 * float((p == y).mean())
                        arrays[f"{s}_preds"], arrays[f"{s}_labels"] = p, y
                    secs = time.perf_counter() - t0
                    np.savez(at[".part.npz"], **arrays)
                    at[".part.npz"].rename(at[".npz"])
                    rec = {"target": t, "model": name, "regime": a.regime, "lr": lr,
                           "seed": seed, **acc, **fit, **info, **trainable, **extra,
                           "drop_rates": drop_rates(model), "n_classes": len(classes),
                           **{f"n_{s}": len(splits[t][s]) for s in ex.SPLITS},
                           "epochs": ft.EPOCHS, "batch": ft.BATCH,
                           "weight_decay": ft.WEIGHT_DECAY, "seconds": secs, "gpu": gpu,
                           "peak_mem_gb": (torch.cuda.max_memory_allocated() / 2**30
                                           if dev == "cuda" else None),
                           **ft.versions(), "preds_md5": ex.md5(at[".npz"]),
                           "script_md5": ex.md5(Path(__file__))}
                    at[".part.json"].write_text(json.dumps(rec, indent=1) + "\n")
                    at[".part.json"].rename(at[".json"])
                    at[".error.txt"].unlink(missing_ok=True)
                    pre = trainable["trainable_prefixes"]
                    shown = ", ".join(pre[:4]) + (", ..." if len(pre) > 4 else "")
                    start = extra.get("init_val_acc_pts", float("nan"))
                    print(f"{a.regime} {t} {name} lr {lr:g} seed {seed}: "
                          f"val {acc['val_acc_pts']:.2f}, test {acc['test_acc_pts']:.2f}, "
                          f"trainable {trainable['trainable_params']} of "
                          f"{trainable['total_params']} ({shown}), start {start:.2f}, "
                          f"frozen unchanged {extra['frozen_checked']}, "
                          f"nonfinite {fit['nonfinite_losses']}, {secs:.0f} s", flush=True)
                except Exception:
                    failed += 1
                    at[".error.txt"].write_text(traceback.format_exc())
                    print(f"{a.regime} {t} {name} seed {seed}: FAILED, see {at['.error.txt']}",
                          flush=True)
                finally:
                    model = None
                    if dev == "cuda":
                        torch.cuda.empty_cache()
    if failed:
        sys.exit(f"ABORT: {failed} runs failed")


def main(argv: list[str] | None = None, model_fn=ft.build_model,
         sources_fn=ex.open_sources) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    for step in ("readout", "train"):
        p = sub.add_parser(step)
        p.add_argument("--splits", required=True, help="c6_setup_splits.tsv")
        p.add_argument("--frozen-dir", required=True, help="folder of c6_frozen_hetero_*.tsv")
        p.add_argument("--out", required=True)
        p.add_argument("--models", nargs="+", default=list(ex.HETERO), choices=ex.HETERO)
        p.add_argument("--targets", nargs="+", default=list(TARGETS), choices=TARGETS)
        p.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    r, t = sub.choices["readout"], sub.choices["train"]
    r.add_argument("--features", required=True, help="the C6 features folder")
    t.add_argument("--root", required=True, help="the C6 data folder")
    t.add_argument("--gold", required=True, help="paperB_c6_vision_gold.tsv")
    t.add_argument("--readouts", required=True, help="the readout step's --out folder")
    t.add_argument("--regime", required=True, choices=REGIMES)
    t.add_argument("--seeds", nargs="+", type=int, default=list(ft.SEEDS))
    t.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    if a.step == "train" and set(a.seeds) - set(ft.SEEDS):
        sys.exit(f"ABORT: seeds {a.seeds} are not all in {ft.SEEDS}")
    if not a.no_pin:
        check_code()
        if ex.md5(a.splits) != ex.SPLITS_MD5:
            sys.exit(f"ABORT: {a.splits} md5 {ex.md5(a.splits)}, expected {ex.SPLITS_MD5}")
    if a.step == "readout":
        readout(a)
    else:
        train(a, model_fn, sources_fn)


if __name__ == "__main__":
    main()
