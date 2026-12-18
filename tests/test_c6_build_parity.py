from __future__ import annotations

import importlib.util
import os
import sys
from contextlib import contextmanager

from scripts import c6_extract as ex
from scripts import c6_finetune as ft

os.environ["HF_HUB_OFFLINE"] = "1"
AUX = ("AuxLogits.", "aux1.", "aux2.")


@contextmanager
def no_weights():
    import timm
    import torch.hub
    import torchvision.models as tvm

    tv_get, timm_create, fetch = tvm.get_model, timm.create_model, torch.hub.load_state_dict_from_url

    def refuse(*a, **k):
        raise RuntimeError(f"weight download attempted: {a[:1]}")

    tvm.get_model = lambda name, weights=None, **kw: tv_get(name, weights=None, **kw)
    timm.create_model = lambda name, pretrained=False, **kw: timm_create(name, pretrained=False,
                                                                          **kw)
    torch.hub.load_state_dict_from_url = refuse
    try:
        yield
    finally:
        tvm.get_model, timm.create_model = tv_get, timm_create
        torch.hub.load_state_dict_from_url = fetch


def net_keys(module) -> set[str]:
    return {k for k in module.state_dict() if not k.startswith(AUX)}


def check(name: str) -> None:
    with no_weights():
        e_net, e_tf, e_meta = ex.load_model(name)
        f_model, _, f_tf, f_meta = ft.build_model(name, n_classes=10, pretrained=False)
    f_net = f_model[0]
    assert repr(e_tf) == repr(f_tf), (repr(e_tf), repr(f_tf))
    assert e_meta["input_size"] == f_meta["input_size"], (e_meta, f_meta)
    assert type(e_net).__name__ == type(f_net).__name__, (type(e_net), type(f_net))
    e_in = getattr(e_net, "net", e_net)
    f_in = getattr(f_net, "inner", f_net)
    assert type(e_in) is type(f_in), (type(e_in), type(f_in))
    assert net_keys(e_in) == net_keys(f_in), net_keys(e_in) ^ net_keys(f_in)


def main() -> None:
    names = [*ex.STANDARD, *ex.HETERO]
    missing = [m for m in ("torchvision", "timm") if importlib.util.find_spec(m) is None]
    if missing:
        print(f"skip: {', '.join(missing)} not installed")
        print(f"0 passed, 0 failed, {len(names)} skipped")
        return
    failed = 0
    for name in names:
        try:
            check(name)
            print(f"ok   {name}")
        except (Exception, SystemExit) as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {e!r}")
    print(f"{len(names) - failed} passed, {failed} failed")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
