from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from scripts.finetune_edubert import (
    EduBERTForKT,
    first_n_students,
    infer_num_skills,
    make_lr_lambda,
    run_epoch,
)
from src.data.dataset import InteractionDataset, collate_fn
from src.estimators.features import VOCAB_PREFIXES
from src.eval.metrics import auc, ece
from src.utils import get_device, set_seed

REGIMES = ("probe", "block", "lpft")
LAYERS = 6
LP_EPOCHS = 5


def load_transferable(model: EduBERTForKT, path: str, device) -> dict:
    ck = torch.load(path, map_location=device)
    state = ck["model_state"]
    tgt = model.backbone.state_dict()
    transferable = {k: v for k, v in state.items() if k in tgt and v.shape == tgt[k].shape}
    skipped = sorted(k for k in state if k not in transferable)
    shared = [k for k in skipped if not k.startswith(VOCAB_PREFIXES)]
    if shared:
        sys.exit(f"ABORT: shared tensors do not fit the target model: {shared}")
    missing, _ = model.backbone.load_state_dict(transferable, strict=False)
    absent = [k for k in missing if not k.startswith(VOCAB_PREFIXES)]
    if absent:
        sys.exit(f"ABORT: the encoder lacks shared tensors of the target model: {absent}")
    mlm = ck.get("mlm_loss")
    mlm_s = f"{mlm:.4f}" if isinstance(mlm, int | float) else str(mlm)
    print(f"loaded {len(transferable)}/{len(state)} tensors from {path} "
          f"(epoch {ck.get('epoch')}, mlm {mlm_s})")
    if skipped:
        print(f"  skipped {len(skipped)} vocab-specific tensors (cross-dataset): {skipped}")
    return {k: v.detach().cpu().clone() for k, v in transferable.items()}


def set_trainable(model: EduBERTForKT, loaded: dict, phase: str) -> list[str]:
    if len(model.backbone.encoder.layers) != LAYERS:
        sys.exit(f"ABORT: the backbone holds {len(model.backbone.encoder.layers)} encoder "
                 f"layers, expected {LAYERS}")
    params = dict(model.named_parameters())
    frozen = {f"backbone.{k}" for k in loaded}
    if not frozen <= set(params):
        sys.exit(f"ABORT: loaded tensors that are not parameters: {sorted(frozen - set(params))}")
    last = f"backbone.encoder.layers.{LAYERS - 1}."
    names = []
    for name, p in params.items():
        train = (phase == "full" or name not in frozen
                 or (phase == "block" and name.startswith(last)))
        p.requires_grad_(train)
        if train:
            names.append(name)
    return names


def check_frozen(model: EduBERTForKT, loaded: dict, trained: list[str]) -> int:
    state = model.backbone.state_dict()
    n = 0
    for k, v in loaded.items():
        if f"backbone.{k}" in trained:
            continue
        if not torch.equal(state[k].detach().cpu(), v):
            sys.exit(f"ABORT: frozen tensor {k} changed during training")
        n += 1
    return n


def fit(model, loaders: tuple, device, lr: float, warmup: float, epochs: int,
        tag: str) -> tuple[float, dict, int]:
    train_loader, val_loader = loaders
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    total = epochs * max(1, len(train_loader))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=make_lr_lambda(total, warmup))
    best_val, best_state, best_ep = -1.0, None, 0
    for ep in range(1, epochs + 1):
        tr_loss, *_ = run_epoch(model, train_loader, device, opt, sch)
        _, yt, yp = run_epoch(model, val_loader, device)
        val = auc(yt, yp)
        print(f"{tag} {ep:3d}  train_loss={tr_loss:.4f}  val_AUC={val:.4f}", flush=True)
        if val > best_val:
            best_val, best_state, best_ep = val, copy.deepcopy(model.state_dict()), ep
    if best_state is None:
        sys.exit(f"ABORT: no {tag} had a validation AUC above {best_val}")
    model.load_state_dict(best_state)
    return best_val, best_state, best_ep


def adapt(model, loaded: dict, regime: str, loaders: tuple, device, args) -> dict:
    out = {}
    if regime == "lpft":
        trained = set_trainable(model, loaded, "probe")
        out["lp_trained"] = len(trained)
        out["lp_val"], _, out["lp_best_epoch"] = fit(model, loaders, device, args.lr,
                                                     args.warmup_frac, args.lp_epochs, "lp_epoch")
        out["lp_frozen_checked"] = check_frozen(model, loaded, trained)
        trained = set_trainable(model, loaded, "full")
    else:
        trained = set_trainable(model, loaded, regime)
    out["trained"] = len(trained)
    out["val"], _, out["best_epoch"] = fit(model, loaders, device, args.lr, args.warmup_frac,
                                           args.epochs, "epoch")
    out["frozen_checked"] = check_frozen(model, loaded, trained)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed_dir", required=True)
    ap.add_argument("--encoder_ckpt", required=True)
    ap.add_argument("--regime", choices=REGIMES, required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lp_epochs", type=int, default=LP_EPOCHS)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup_frac", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--max_seq_len", type=int, default=512)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--n_layers", type=int, default=LAYERS)
    ap.add_argument("--n_students", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run_type", required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    set_seed(args.seed)
    device = get_device()
    num_skills = infer_num_skills(args.processed_dir)
    dataset = Path(args.processed_dir).name
    run_name = f"edubert_{dataset}_{args.run_type}"
    train_ds = first_n_students(
        InteractionDataset(args.processed_dir, "train", args.max_seq_len), args.n_students,
        args.seed)
    val_ds = InteractionDataset(args.processed_dir, "val", args.max_seq_len)
    test_ds = InteractionDataset(args.processed_dir, "test", args.max_seq_len)

    def loader(ds, sh):
        return DataLoader(ds, batch_size=args.batch_size, shuffle=sh, collate_fn=collate_fn)

    train_loader, val_loader = loader(train_ds, True), loader(val_ds, False)
    print(f"device={device}  num_skills={num_skills}  run={run_name}  init=pretrained  "
          f"train_students={len(train_ds)}  seed={args.seed}  regime={args.regime}")
    print("c5 settings: " + json.dumps(vars(args), sort_keys=True), flush=True)
    model = EduBERTForKT(num_skills=num_skills, d_model=args.d_model, n_layers=args.n_layers,
                         dropout=args.dropout, max_len=args.max_seq_len).to(device)
    loaded = load_transferable(model, args.encoder_ckpt, device)
    res = adapt(model, loaded, args.regime, (train_loader, val_loader), device, args)
    _, yt, yp = run_epoch(model, loader(test_ds, False), device)
    test_auc, test_ece = auc(yt, yp), ece(yt, yp)
    print(f"\n=== EduBERT-KT C5 ({run_name}, regime={args.regime}) ===")
    print(f"train students : {len(train_ds)}")
    print(f"best val AUC   : {res['val']:.4f}")
    print(f"test AUC       : {test_auc:.4f}")
    print(f"test ECE       : {test_ece:.4f}")
    res.update({"run": run_name, "regime": args.regime, "test_auc": test_auc,
                "test_ece": test_ece, "wall_seconds": round(time.time() - t0, 1)})
    print("c5 result: " + json.dumps(res, sort_keys=True))


if __name__ == "__main__":
    main()
