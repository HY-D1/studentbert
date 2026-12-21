from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

from src.estimators.nleep import gmm_diag, leep_from_resp, nleep, pca
from src.estimators.parc import DIM, N_PROBE, parc, probe_indices
from src.estimators.parc_scaled import parc_scaled

REPO = Path(__file__).resolve().parents[1]
CODE = {"docs/paperB_e1_nleep_parc_check_design.md": "ecfa8b8a21127b9c2bb1f6fcb828e081",
        "docs/paperB_e1_partA_amendment3.md": "0ad88e172043f03e94ed1f459ae908ff",
        "src/estimators/parc.py": "7a0cc68bd4b9392c70070b31190badc5",
        "src/estimators/parc_scaled.py": "bc44ab07fab6d4ea9589f5e8e31db218",
        "src/estimators/nleep.py": "dd97910f0fc28f03ac70eacbfc339c99"}
REFERENCE = {"methods.py": "fe287d95103c7b47476b2b3816724dad",
             "constants.py": "1c37820cf9cc0433ce93d0052f2f4163"}
NLP_SCORES_MD5 = "5ebda1c51835cba7eca0b45a4b33e6a6"
KS = (4, 8, 16)
N_SYNTH, N_ROWS, N_DIM = 50, 400, 64
TOL_PARC, TOL_LEEP, TOL_RECORDED, MIN_RHO = 1e-6, 1e-9, 1e-6, 0.95
GROUPS = ("synthetic", "nlp")
COLS = ("group", "case", "check", "k", "ours", "reference", "abs_diff")


def md5(p: str | Path) -> str:
    h = hashlib.md5()
    with Path(p).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def pinned(p: Path, want: str, pin: bool) -> Path:
    if not p.is_file():
        sys.exit(f"ABORT: {p} is missing")
    if pin and md5(p) != want:
        sys.exit(f"ABORT: {p} md5 {md5(p)}, expected {want}")
    return p


def load_reference(ref: Path, pin: bool) -> tuple[types.ModuleType, types.ModuleType, str]:
    for name, want in REFERENCE.items():
        pinned(ref / name, want, pin)
    for name in ("methods", "constants", "datasets", "utils"):
        if name in sys.modules:
            sys.exit(f"ABORT: a module named {name} is already imported")
    sys.path.insert(0, str(ref))
    stubbed = ""
    try:
        methods = importlib.import_module("methods")
    except ImportError as e:
        stubbed = f"{type(e).__name__}: {e}"
        for name in ("methods", "datasets", "utils"):
            sys.modules.pop(name, None)
        for name in ("datasets", "utils"):
            sys.modules[name] = types.ModuleType(name)
        try:
            methods = importlib.import_module("methods")
        except ImportError as e2:
            sys.exit(f"ABORT: the reference methods.py does not import ({e2})")
    constants = sys.modules["constants"]
    for mod in (methods, constants):
        if Path(mod.__file__).resolve().parent != ref.resolve():
            sys.exit(f"ABORT: {mod.__name__} came from {mod.__file__}, not {ref}")
    return methods, constants, stubbed


def synthetic(s: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(s)
    c = 2 + s % 4
    labels = rng.permutation(np.arange(N_ROWS) % c)
    means = rng.normal(0, 1, (c, N_DIM)) * 0.25 * (1 + s // 10)
    x = means[labels] + rng.normal(0, 1, (N_ROWS, N_DIM))
    return x, labels


def onehot(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    classes = np.unique(y)
    pos = np.searchsorted(classes, y)
    return np.eye(classes.size)[pos], pos


def official_parc(methods, feats: np.ndarray, labels: np.ndarray, reduce: bool) -> float:
    x = methods.feature_reduce(feats, DIM) if reduce else feats
    return float(methods.PARC().get_parc_correlation(x, labels)) / 100.0


def official_leep(methods, constants, probs: np.ndarray, pos: np.ndarray, n_classes: int,
                  case: str) -> float:
    constants.num_classes[case] = n_classes
    return float(methods.LEEP(src="probs")(features=None, probs=probs, y=pos,
                                           source_dataset="none", target_dataset=case,
                                           architecture="none", cache_path_fn=None))


def parc_case(methods, feats: np.ndarray, y: np.ndarray, seed: int) -> dict:
    ours, _ = parc(feats, y, n_probe=N_PROBE, dim=DIM, seed=seed)
    scaled, info = parc_scaled(feats, y, n_probe=N_PROBE, dim=DIM, seed=seed)
    idx = probe_indices(y, N_PROBE, seed)
    fp = np.asarray(feats, dtype=np.float64)[idx]
    oh, _ = onehot(np.asarray(y)[idx])
    after = official_parc(methods, pca(fp, info["dim"]), oh, reduce=False)
    full = official_parc(methods, fp, oh, reduce=True)
    return {"parc": ours, "parc_scaled": scaled, "after": after, "official": full,
            "n_probe": int(idx.size), "pca_dim": int(info["dim"])}


def nleep_case(methods, constants, feats: np.ndarray, y: np.ndarray, seed: int,
               case: str) -> dict:
    oh, pos = onehot(np.asarray(y))
    x = pca(np.asarray(feats, dtype=np.float64), DIM)
    xs = PCA(n_components=DIM).fit_transform(feats)
    out = {}
    for k in KS:
        resp = gmm_diag(x, k, seed=seed)["resp"]
        step = leep_from_resp(resp, y)
        ref_step = official_leep(methods, constants, resp, pos, oh.shape[1], case)
        ours, _ = nleep(feats, y, k=k, dim=DIM, seed=seed)
        gm = GaussianMixture(n_components=k, covariance_type="diag", random_state=seed).fit(xs)
        ref = official_leep(methods, constants, gm.predict_proba(xs), pos, oh.shape[1], case)
        out[k] = {"step": step, "ref_step": ref_step, "nleep": ours, "reference": ref}
    return out


def nlp_cases(features: Path, scores: Path, pin: bool):
    pinned(scores, NLP_SCORES_MD5, pin)
    rec = {}
    for ln in scores.read_text().splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        key = (r["file"], r["pooling"])
        if key in rec:
            sys.exit(f"ABORT: {key} twice in {scores}")
        rec[key] = float(r["score"])
    files = sorted(p for p in features.glob("*/*.npz") if ".tmp" not in p.name)
    if not files:
        sys.exit(f"ABORT: no feature files under {features}")
    want = len(rec)
    for p in files:
        seed = int(json.loads(p.with_suffix(".json").read_text())["seed"])
        z = np.load(p)
        for pooling in ("cls", "mean"):
            key = (f"{p.parent.name}/{p.name}", pooling)
            if key not in rec:
                sys.exit(f"ABORT: {key} has no recorded score")
            yield f"{key[0]}:{pooling}", z[pooling], z["labels"], seed, rec.pop(key)
    if rec:
        sys.exit(f"ABORT: {len(rec)} of {want} recorded scores have no feature file")


def rho(a: list[float], b: list[float]) -> float:
    return float(spearmanr(a, b)[0])


def run(methods, constants, groups: list[str], n_synth: int, nlp_args) -> tuple[list, dict]:
    rows, info = [], {"recorded_max": None, "recorded_n": 0}
    for g in groups:
        if g == "synthetic":
            cases = ((f"s{s}", *synthetic(s), s, None) for s in range(n_synth))
        else:
            cases = nlp_cases(*nlp_args)
        for case, feats, y, seed, recorded in cases:
            pc = parc_case(methods, feats, y, seed)
            if recorded is not None:
                d = abs(pc["parc"] - recorded)
                if d > TOL_RECORDED:
                    sys.exit(f"ABORT: {case} recomputed parc {pc['parc']!r} differs from the "
                             f"recorded {recorded!r} by {d:.1e}; no comparison made")
                info["recorded_n"] += 1
                info["recorded_max"] = max(d, info["recorded_max"] or 0.0)
                rows.append((g, case, "recorded", "", pc["parc"], recorded))
            rows += [(g, case, "P1", "", pc["parc_scaled"], pc["after"]),
                     (g, case, "P2", "", pc["parc"], pc["official"]),
                     (g, case, "P2_standardization", "", pc["parc"], pc["parc_scaled"]),
                     (g, case, "P2_pca", "", pc["parc_scaled"], pc["official"])]
            info.setdefault(f"probe_{g}", set()).add(pc["n_probe"])
            if g == "synthetic":
                for k, v in nleep_case(methods, constants, feats, y, seed, case).items():
                    rows += [(g, case, "L1", k, v["step"], v["ref_step"]),
                             (g, case, "L2", k, v["nleep"], v["reference"])]
    return [(*r, abs(r[4] - r[5])) for r in rows], info


def summarize(rows: list) -> dict:
    out = {}
    for g in GROUPS:
        gr = [r for r in rows if r[0] == g]
        if not gr:
            continue
        s = {}
        for chk, tol in (("P1", TOL_PARC), ("P2", TOL_PARC), ("L1", TOL_LEEP)):
            for k in ([""] if chk != "L1" else list(KS)):
                sel = [r for r in gr if r[2] == chk and r[3] == k]
                if sel:
                    s[(chk, k)] = (sum(r[6] <= tol for r in sel), len(sel),
                                   max(r[6] for r in sel))
        for part in ("P2_standardization", "P2_pca"):
            s[(part, "")] = max(r[6] for r in gr if r[2] == part)
        by = {c: {r[1]: r for r in gr if r[2] == c} for c in ("P2", "P2_pca")}
        cases = list(by["P2"])
        s[("P3", "parc")] = rho([by["P2"][c][4] for c in cases], [by["P2"][c][5] for c in cases])
        s[("P3", "parc_scaled")] = rho([by["P2_pca"][c][4] for c in cases],
                                       [by["P2_pca"][c][5] for c in cases])
        for k in KS:
            sel = [r for r in gr if r[2] == "L2" and r[3] == k]
            if sel:
                s[("L2", k)] = rho([r[4] for r in sel], [r[5] for r in sel])
        s["cases"] = len(cases)
        out[g] = s
    return out


def verdicts(summ: dict) -> list[str]:
    def all_ok(chk: str, k) -> bool:
        return all(s[(chk, k)][0] == s[(chk, k)][1] for s in summ.values() if (chk, k) in s)

    p1, p2 = all_ok("P1", ""), all_ok("P2", "")
    p3 = all(s[("P3", "parc")] >= MIN_RHO for s in summ.values())
    lines = []
    if p1:
        lines.append("PARC P1 holds on every case of every group: our PARC code computes the "
                     "official distances and rank correlation after the PCA.")
    else:
        lines.append("PARC P1 fails on some cases: an implementation difference after the PCA.")
    if p2:
        lines.append("PARC P2 holds on every case.")
    elif p1:
        lines.append("PARC P2 fails; its two parts are the standardization our recorded PARC "
                     "omits and the PCA solver (largest differences in the table).")
    else:
        lines.append("PARC P2 fails.")
    lines.append(f"PARC P3 (parc against the official) {'holds' if p3 else 'fails'} "
                 f"at the {MIN_RHO} bar.")
    lines.append(f"PARC {'passes' if p1 and p2 and p3 else 'does not pass'} Part A1.")
    if "synthetic" in summ:
        s = summ["synthetic"]
        l1 = all(s[("L1", k)][0] == s[("L1", k)][1] for k in KS)
        l2 = all(s[("L2", k)] >= MIN_RHO for k in KS)
        lines.append("NLEEP L1 " + ("holds on every case for K = 4, 8 and 16: our LEEP step "
                                    "equals the PARC authors' LEEP." if l1 else
                                    "fails on some cases: our LEEP step differs from the PARC "
                                    "authors' LEEP."))
        lines.append(f"NLEEP L2 {'holds' if l2 else 'fails'} at the {MIN_RHO} bar (a reference "
                     "sharing our settings, not the NLEEP authors' code).")
        lines.append(f"NLEEP {'passes' if l1 and l2 else 'does not pass'} Part A1.")
    return lines


def report(summ: dict, info: dict, lines: list[str], head: str) -> str:
    out = ["# E1 Part A1: NLEEP and PARC against reference code", "", head, "",
           "## PARC", "",
           "| group | cases | probe rows | P1 within 1e-6 | P1 largest | P2 within 1e-6 | "
           "P2 largest | standardization part largest | PCA part largest | P3 parc | "
           "P3 parc_scaled |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for g, s in summ.items():
        p1, p2 = s[("P1", "")], s[("P2", "")]
        probe = ", ".join(str(v) for v in sorted(info[f"probe_{g}"]))
        out.append(f"| {g} | {s['cases']} | {probe} | {p1[0]} of {p1[1]} | {p1[2]:.1e} | "
                   f"{p2[0]} of {p2[1]} | {p2[2]:.1e} | {s[('P2_standardization', '')]:.1e} | "
                   f"{s[('P2_pca', '')]:.1e} | {s[('P3', 'parc')]:+.4f} | "
                   f"{s[('P3', 'parc_scaled')]:+.4f} |")
    if "synthetic" in summ:
        s = summ["synthetic"]
        out += ["", "## NLEEP (synthetic)", "",
                "| K | L1 within 1e-9 | L1 largest | L2 Spearman |", "|---|---|---|---|"]
        for k in KS:
            l1 = s[("L1", k)]
            out.append(f"| {k} | {l1[0]} of {l1[1]} | {l1[2]:.1e} | {s[('L2', k)]:+.4f} |")
    out += ["", "## Verdicts", ""] + [f"- {ln}" for ln in lines]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parc-repo", required=True, help="clone of dbolya/parc at ddfca43")
    ap.add_argument("--nlp-features", help="folder of the NLP feature files 12.21 scored")
    ap.add_argument("--nlp-scores", help="task4_parc_scores.jsonl (RESULTS.md 12.21)")
    ap.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    ap.add_argument("--synthetic", type=int, default=N_SYNTH)
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--out", required=True, help="output stem: <out>.md and <out>.tsv")
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    a = ap.parse_args(argv)
    md_out, tsv_out = Path(f"{a.out}.md"), Path(f"{a.out}.tsv")
    if md_out.exists() or tsv_out.exists():
        sys.exit(f"ABORT: {md_out} or {tsv_out} exists; choose a new --out")
    pin = not a.no_pin
    if pin and a.synthetic != N_SYNTH:
        sys.exit(f"ABORT: the amendment fixes {N_SYNTH} synthetic cases")
    if "nlp" in a.groups and not (a.nlp_features and a.nlp_scores):
        sys.exit("ABORT: the nlp group needs --nlp-features and --nlp-scores")
    if pin:
        for rel, want in CODE.items():
            pinned(Path(a.repo) / rel, want, True)
    methods, constants, stubbed = load_reference(Path(a.parc_repo), pin)
    ref_md5 = ", ".join(f"{n} {md5(Path(a.parc_repo) / n)}" for n in REFERENCE)
    imp = "direct" if not stubbed else f"empty datasets and utils modules after {stubbed}"
    nlp_md5 = md5(a.nlp_scores) if "nlp" in a.groups else "not run"
    settings = (f"groups {a.groups}, synthetic {a.synthetic} (n {N_ROWS}, d {N_DIM}), probe "
                f"{N_PROBE}, PCA {DIM}, K {list(KS)}, tolerances P {TOL_PARC} L {TOL_LEEP} "
                f"recorded {TOL_RECORDED}, Spearman bar {MIN_RHO}; reference {ref_md5}; import "
                f"{imp}; numpy {np.__version__}, scipy {scipy.__version__}, scikit-learn "
                f"{sklearn.__version__}; NLP scores {nlp_md5}")
    print(f"settings: {settings}", flush=True)
    nlp_args = (Path(a.nlp_features or "."), Path(a.nlp_scores or "."), pin)
    rows, info = run(methods, constants, a.groups, a.synthetic, nlp_args)
    summ = summarize(rows)
    lines = verdicts(summ)
    rec = ("" if not info["recorded_n"] else
           f" Recomputed NLP parc equals the recorded score within 1e-6 on {info['recorded_n']} "
           f"records (largest difference {info['recorded_max']:.1e}).")
    head = (f"Design docs/paperB_e1_nleep_parc_check_design.md with "
            f"docs/paperB_e1_partA_amendment3.md. Settings: {settings}. P1 reduces the probe rows "
            f"with our PCA at parc_scaled's dimension.{rec}")
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(report(summ, info, lines, head))
    with tsv_out.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(COLS)
        w.writerows([(*r[:4], repr(r[4]), repr(r[5]), repr(r[6])) for r in rows])
    for ln in lines:
        print(ln)
    print(f"wrote {md_out} md5 {md5(md_out)}")
    print(f"wrote {tsv_out} md5 {md5(tsv_out)}")


if __name__ == "__main__":
    main()
