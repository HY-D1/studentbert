from __future__ import annotations

import sys
from unittest.mock import patch

from scripts import c5_vision as c5
from scripts import c6_extract as ex
from scripts import c6_finetune as ft
from scripts import c6x_adapt as ad
from scripts import c6x_adapt_fp32 as fp

CODE = {"docs/paperB_final_tasks_design.md": "f1b5433bd120f5895931d41fbf847d29",
        "scripts/c6x_adapt.py": "e84eb59d3cf870967cfec7203cdb0837",
        "scripts/c6x_adapt_fp32.py": "56038d937e6a5664bbe21ba57ceae6de"}
TARGET = "dtd"
CAP = 18
CASE = ["--regime", "lpft", "--target", TARGET]
START = f"ABORT: {TARGET} "


def main(argv: list[str] | None = None, model_fn=ft.build_model, sources_fn=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if "--no-pin" not in argv:
        for rel, want in CODE.items():
            c5.check_md5(ex.REPO / rel, want)
    print(f"c6x_adapt_dtd.py md5 {ex.md5(__file__)}", flush=True)
    args, stopped = ["train", *argv, *CASE], ""
    with patch.object(ad, "MAX_CHECK", CAP):
        try:
            ad.main(args, model_fn, sources_fn)
        except SystemExit as e:
            stopped = str(e)
            if not (stopped.startswith(START) and "LP-FT start accuracy" in stopped):
                raise
        if stopped:
            print(f"16-bit start check: {stopped}; all seeds in float32", flush=True)
            ad.main(args, fp.full_precision(model_fn), sources_fn)


if __name__ == "__main__":
    main()
