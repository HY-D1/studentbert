from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CODE = {"scripts/frozen_gold_kt.py": "f2fdd785e85d9085b8da23f5a3ee94e9",
        "src/estimators/features.py": "a3f9c3d09388dee858712e5b93605484",
        "src/estimators/hscore.py": "a52aeac0e6fe032547ce04535dd3492a",
        "src/eval/metrics.py": "96cb03f51327c33d2afb8965c8f714bd",
        "docs/paperB_d6_readout_design.md": "aebc2b98912cb4abf7509712bae62dc4"}
R0_LAM = 1e-4
LAMS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
WDS = (0.0, 1e-5, 1e-4, 1e-3)
EPOCHS = 30
LR = 1e-3
BATCH = 1024
HIDDEN = 256
VAL_SEED = 0
VAL_DIV = 5


def md5(p: str | Path) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def check_code() -> None:
    for rel, want in CODE.items():
        if md5(REPO / rel) != want:
            sys.exit(f"ABORT: {rel} md5 {md5(REPO / rel)}, expected {want}")


def load_module(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def key(x: float) -> str:
    return f"{x:g}"


def positions_to_learners(counts: np.ndarray, n_positions: int) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.int64)
    if int(counts.sum()) != n_positions:
        sys.exit(f"ABORT: learner position counts sum to {int(counts.sum())}, the features hold "
                 f"{n_positions} positions")
    return np.repeat(np.arange(counts.size), counts)


def val_learners(n_learners: int) -> np.ndarray:
    return np.sort(np.random.default_rng(VAL_SEED).permutation(n_learners)[:n_learners // VAL_DIV])


def choose_lam(val_auc: dict[float, float]) -> float:
    if any(v != v for v in val_auc.values()):
        sys.exit("ABORT: a validation AUC is nan")
    return max(val_auc, key=lambda lam: (val_auc[lam], lam))


def choose_mlp(curves: dict[float, list[float]]) -> tuple[float, int]:
    cands = [(auc, wd, -(e + 1)) for wd, c in curves.items() for e, auc in enumerate(c)]
    if any(c[0] != c[0] for c in cands):
        sys.exit("ABORT: a validation AUC is nan")
    _, wd, neg_e = max(cands)
    return wd, -neg_e


def train_mlp(x: np.ndarray, y: np.ndarray, *, wd: float, epochs: int, seed: int,
              xva: np.ndarray | None = None, yva: np.ndarray | None = None):
    import torch

    from src.eval.metrics import auc

    torch.use_deterministic_algorithms(True)
    X = torch.as_tensor(np.asarray(x, dtype=np.float32))
    Y = torch.as_tensor(np.asarray(y, dtype=np.float32))
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], HIDDEN), torch.nn.ReLU(),
                              torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.ReLU(),
                              torch.nn.Linear(HIDDEN, 1))
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=wd)
    gen = torch.Generator().manual_seed(seed)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    curve = []
    for _ in range(epochs):
        for idx in torch.randperm(len(Y), generator=gen).split(BATCH):
            opt.zero_grad()
            loss_fn(net(X[idx]).squeeze(1), Y[idx]).backward()
            opt.step()
        if xva is not None:
            curve.append(auc(yva, mlp_prob(net, xva)))
    return net, curve


def mlp_prob(net, x: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        z = net(torch.as_tensor(np.asarray(x, dtype=np.float32))).squeeze(1)
    return torch.sigmoid(z).double().numpy()


def fit_readouts(fg, ftr: np.ndarray, ytr: np.ndarray, is_val: np.ndarray, fte: np.ndarray,
                 yte: np.ndarray, seed: int) -> dict:
    from src.eval.metrics import auc

    fit, tune = ~is_val, is_val
    if len(np.unique(ytr[tune])) < 2 or len(np.unique(ytr[fit])) < 2:
        sys.exit("ABORT: the tuning split lacks a label class")
    ztr, zte = fg.standardize(ftr, fte)
    za, zv = fg.standardize(ftr[fit], ftr[tune])

    t0 = time.perf_counter()
    p0, i0 = fg.fit_logistic(ztr, ytr, lam=R0_LAM)
    r0 = {"lam": R0_LAM, "test_auc": auc(yte, fg.predict(p0, zte)),
          "train_auc": auc(ytr, fg.predict(p0, ztr)), "converged": i0["converged"]}

    val_auc, tune_ok = {}, True
    for lam in LAMS:
        p, i = fg.fit_logistic(za, ytr[fit], lam=lam)
        val_auc[lam] = auc(ytr[tune], fg.predict(p, zv))
        tune_ok &= i["converged"]
    lam = choose_lam(val_auc)
    p1, i1 = fg.fit_logistic(ztr, ytr, lam=lam)
    r1 = {"lam": lam, "val_auc": {key(k): v for k, v in val_auc.items()},
          "test_auc": auc(yte, fg.predict(p1, zte)), "converged": i1["converged"],
          "tune_converged": bool(tune_ok)}
    t1 = time.perf_counter()

    curves = {wd: train_mlp(za, ytr[fit], wd=wd, epochs=EPOCHS, seed=seed, xva=zv,
                            yva=ytr[tune])[1] for wd in WDS}
    wd, epochs = choose_mlp(curves)
    net, _ = train_mlp(ztr, ytr, wd=wd, epochs=epochs, seed=seed)
    r2 = {"weight_decay": wd, "epochs": epochs,
          "val_auc": {key(k): v for k, v in curves.items()},
          "test_auc": auc(yte, mlp_prob(net, zte))}
    t2 = time.perf_counter()
    return {"r0": r0, "r1": r1, "r2": r2, "logistic_s": t1 - t0, "mlp_s": t2 - t1}


def done_pairs(path: Path) -> set:
    if not path.exists():
        return set()
    return {(r["candidate"], r["seed"]) for r in
            (json.loads(ln) for ln in path.read_text().splitlines() if ln.strip())}


def make_extractor(a, fg):
    import torch
    from torch.utils.data import DataLoader, Subset

    from src.data.dataset import InteractionDataset, collate_fn
    from src.estimators.features import (
        build_backbone,
        cap_positions,
        kt_features,
        load_candidate,
        sample_target,
        target_num_skills,
    )

    target = Path(a.target_dir).name
    k = target_num_skills(a.target_dir) + 1
    test_ds = InteractionDataset(str(a.target_dir), "test", a.max_seq_len)
    te_idx = fg.test_learners(len(test_ds), a.test_students)
    test_sub = Subset(test_ds, te_idx)
    test_rows = {test_ds.rows[i] for i in te_idx}

    def counts(subset) -> np.ndarray:
        out = []
        for b in DataLoader(subset, batch_size=64, shuffle=False, collate_fn=collate_fn):
            m = b["mask"]
            out.append((m[:, 1:] & m[:, :-1]).sum(1).numpy())
        return np.concatenate(out)

    def extract(c: str, seed: int) -> dict:
        t0 = time.perf_counter()
        bb = build_backbone(k - 1, seed=seed, max_len=a.max_seq_len)
        load = load_candidate(bb, c, target)
        bb.to(a.device)
        sub, rows, fp = sample_target(a.target_dir, a.n_students, seed, a.max_seq_len)
        if test_rows & set(rows):
            sys.exit(f"ABORT: train draw and test learners overlap on {target}")
        with torch.no_grad():
            f, y, _g = kt_features(bb, sub, a.device)
            fte, yte, _gte = kt_features(bb, test_sub, a.device)
        lrn = positions_to_learners(counts(sub), len(y))
        sel = cap_positions(len(y), a.max_positions, seed)
        tsel = cap_positions(len(yte), a.test_max_positions, fg.TEST_SEED)
        return {"ftr": f[sel], "ytr": y[sel], "learner": lrn[sel], "n_learners": len(rows),
                "fte": fte[tsel], "yte": yte[tsel], "fingerprint": fp,
                "load": {kk: load.get(kk) for kk in ("source", "in_domain")},
                "n_test_learners": len(te_idx), "extract_s": time.perf_counter() - t0}

    return extract


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target_dir", required=True)
    ap.add_argument("--candidates", nargs="+", required=True, help="the 7 source encoders")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2])
    ap.add_argument("--n_students", type=int, required=True)
    ap.add_argument("--max_positions", type=int, default=50000)
    ap.add_argument("--test_students", type=int, default=3000)
    ap.add_argument("--test_max_positions", type=int, default=200000)
    ap.add_argument("--max_seq_len", type=int, default=512)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the code pins")
    a = ap.parse_args(argv)
    if not a.no_pin:
        check_code()
    if "scratch" in a.candidates:
        sys.exit("ABORT: D6 reads the 7 source encoders only, not scratch")
    if len(set(a.candidates)) != len(a.candidates):
        sys.exit("ABORT: a candidate is given twice")
    from src.estimators.hscore import hscore

    fg = load_module("frozen_gold_kt", "scripts/frozen_gold_kt.py")
    target = Path(a.target_dir).name
    out = Path(a.out)
    skip = done_pairs(out)
    extract = None
    for seed in a.seeds:
        for c in a.candidates:
            name = Path(c).name
            if (name, seed) in skip:
                print(f"skip (done): {target} {name} seed {seed}", flush=True)
                continue
            if extract is None:
                extract = make_extractor(a, fg)
            x = extract(c, seed)
            is_val = np.isin(x["learner"], val_learners(x["n_learners"]))
            hs, _ = hscore(x["ftr"], x["ytr"])
            res = fit_readouts(fg, x["ftr"], x["ytr"], is_val, x["fte"], x["yte"], seed)
            rec = {"target": target, "candidate": name, "seed": seed, "gold_side": True,
                   "r0": res["r0"], "r1": res["r1"], "r2": res["r2"],
                   "details": {"load": x["load"], "train_fingerprint": x["fingerprint"],
                               "n_students_requested": a.n_students,
                               "n_train_learners": x["n_learners"],
                               "n_val_learners": x["n_learners"] // VAL_DIV,
                               "n_train_positions": int(x["ytr"].size),
                               "n_val_positions": int(is_val.sum()),
                               "n_test_learners": x["n_test_learners"],
                               "n_test_positions": int(x["yte"].size),
                               "hscore_on_train_features": float(hs),
                               "extract_s": x["extract_s"], "logistic_s": res["logistic_s"],
                               "mlp_s": res["mlp_s"]}}
            with out.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"D6 target={target} cand={name} seed={seed} "
                  f"r0={res['r0']['test_auc']:.5f} r1={res['r1']['test_auc']:.5f} "
                  f"(lam {key(res['r1']['lam'])}) r2={res['r2']['test_auc']:.5f} "
                  f"(wd {key(res['r2']['weight_decay'])}, {res['r2']['epochs']} ep) "
                  f"hscore={hs:.6f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
