from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

from scripts import e1_score as e1
from src.estimators.parc import parc
from src.estimators.parc_scaled import parc_scaled

CODE = {"docs/paperB_vision_extension_design.md": "bec1021f6dab82bc4758ef137861b6a3",
        "scripts/e1_score.py": "1db52561687780762dbf133c0fd6a3ec",
        "src/estimators/parc_scaled.py": "bc44ab07fab6d4ea9589f5e8e31db218"}
FNS = {"parc_ours": parc, "parc_scaled": parc_scaled}


def scorers(repos: Path, names: tuple[str, ...], info: dict) -> dict:
    def wrap(fn):
        def run(X, y, t):
            s, meta = fn(X, y, seed=e1.SEED)
            info.update(meta)
            return s
        return run
    return {n: wrap(FNS[n]) for n in names}


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if "--no-pin" not in argv:
        e1.check_md5s(e1.REPO, CODE)
    print(f"c6x_parc_scaled.py md5 {e1.md5(__file__)}", flush=True)
    with patch.object(e1, "VARIANTS", tuple(FNS)):
        e1.main(argv, scorers_fn=scorers)


if __name__ == "__main__":
    main()
