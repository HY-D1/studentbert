from __future__ import annotations

import sys

from scripts import c5_vision as c5
from scripts import c6_extract as ex
from scripts import c6_finetune as ft
from scripts import c6x_adapt as ad

CODE = {"docs/paperB_vision_extension_amendment3.md": "cca250e4bc3cc02c6ab59802ea490ab8",
        "scripts/c6x_adapt.py": "e84eb59d3cf870967cfec7203cdb0837"}
CASE = ["--regime", "lpft", "--target", "pets", "--model", "densenet121"]


def full_precision(model_fn):
    import torch

    class FullPrecision(torch.nn.Sequential):
        def forward(self, x):
            with torch.autocast(x.device.type, enabled=False):
                return super().forward(x.float())

    def build(name: str, n_classes: int):
        model, train_tf, eval_tf, info = model_fn(name, n_classes)
        return FullPrecision(*model), train_tf, eval_tf, {**info, "precision": "float32"}
    return build


def main(argv: list[str] | None = None, model_fn=ft.build_model, sources_fn=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if "--no-pin" not in argv:
        for rel, want in CODE.items():
            c5.check_md5(ex.REPO / rel, want)
    print(f"c6x_adapt_fp32.py md5 {ex.md5(__file__)}", flush=True)
    ad.main(["train", *argv, *CASE], full_precision(model_fn), sources_fn)


if __name__ == "__main__":
    main()
