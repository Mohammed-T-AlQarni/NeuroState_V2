"""TUSZ eval window predictions of stage 1 checkpoints, predictions only (PC4/21; DECISIONS 9 Dec, seizure follow-up).

    python -m experiments.epilepsy.stage1_eval_predictions --ckpt <NS_CKPT>/s1_hybrid_s3.pt [...] --out-root <folder>
        [--sha256 <expected SHA-256> ...] [--data <package>] [--device cuda]

For each checkpoint (s1_<model>_s<k>.pt, stage1.save_checkpoint) a NEW folder <out-root>/s1_<model>_s<k>_tusz_eval/:
    window_predictions.csv   pid, window (stored order), start_s, label (the window's seizure label y), prob
    predictions.json         checkpoint file and SHA-256, model, seed, best epoch, maps record, split lock, package,
                             counts, code commit, machine, device, environment
Nothing is computed from the labels: no AUC, no event metric, nothing printed but counts (rule 14a). The folder must
not exist (never overwritten). The checkpoint name must match the model and seed inside it; with --sha256 its
SHA-256 must match too. The TUSZ eval patients come from the locked split (stage1.stage1_sets, lock checked).
"""
from __future__ import annotations

import argparse
import json
import os
import socket
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.epilepsy import jobs as J
from experiments.epilepsy import stage1 as S

SUFFIX = "_tusz_eval"
COLS = ["pid", "window", "start_s", "label", "prob"]
MODELS = J.DEEP_MODELS + J.S1_EXPLORE_MODELS


class Refused(RuntimeError):
    pass


def folder_name(model, seed) -> str:
    return f"s1_{model}_s{seed}{SUFFIX}"


def _info(ck_path: Path, expected_sha=None) -> tuple:
    import torch
    sha = J.sha256(ck_path)
    if expected_sha and sha != expected_sha.lower():
        raise Refused(f"{ck_path.name}: SHA-256 {sha[:12]} is not the expected {expected_sha[:12]}")
    info = torch.load(ck_path, map_location="cpu", weights_only=True)["info"]
    model, seed = info.get("model"), info.get("seed")
    if model not in MODELS or not isinstance(seed, int):
        raise Refused(f"{ck_path.name}: not a stage 1 checkpoint of a known model ({model!r}, seed {seed!r})")
    if ck_path.stem.split("_rerun")[0] != f"s1_{model}_s{seed}":
        raise Refused(f"{ck_path.name}: the file name does not match the checkpoint (model {model}, seed {seed})")
    return sha, info


def predict(ckpt, out_root, data=None, device=None, expected_sha=None, ms_cache=None, sets=None) -> Path:
    """Write <out_root>/s1_<model>_s<k>_tusz_eval/ for one checkpoint; returns the folder."""
    import torch
    from experiments.epilepsy import run_job as R
    ck = Path(ckpt)
    sha, info = _info(ck, expected_sha)
    out = Path(out_root) / folder_name(info["model"], info["seed"])
    if out.exists():
        raise Refused(f"{out} exists: predictions are never overwritten")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    lock = None
    if sets is None:
        sets, _, lock = S.stage1_sets(data, ("eval",), ms_cache)
    ev = sets["eval"]
    model, _ = S.load_stage1(ck, device=device)
    probs = S.window_probs(model, ev, device=device)
    rows = []
    for pid in ev.pids:
        p, y, st = probs[pid], np.asarray(ev.y(pid)), np.asarray(ev.start_s(pid))
        if not (len(p) == len(y) == len(st)):
            raise Refused(f"window counts differ for a patient of {ck.name}")
        rows.append(pd.DataFrame({"pid": pid, "window": np.arange(len(p)), "start_s": st, "label": y.astype(int),
                                  "prob": p}))
    df = pd.concat(rows, ignore_index=True)[COLS]
    if not np.isfinite(df.prob).all():
        raise Refused(f"{ck.name}: non-finite probabilities")
    keep = {k: v for k, v in info.items() if k not in ("best_dev_auc",)}       # no score in the prediction folder
    meta = {"what": "TUSZ eval window predictions, no metric (DECISIONS 9 Dec, seizure follow-up; PC4/21)",
            "checkpoint": {"file": ck.name, "sha256": sha}, "model": info["model"], "seed": info["seed"],
            "checkpoint_info": keep, "split": S.SPLITS["eval"], "split_lock_sha256": lock,
            "n_patients": len(ev.pids), "n_windows": int(len(df)), "n_seizure_windows": int(df.label.sum()),
            "code": R.code_commit(), "machine": os.environ.get("NS_MACHINE") or socket.gethostname(),
            "device": str(device), "environment": R.environment(), "created": R.now()}
    tmp = out.with_name(out.name + f".tmp{os.getpid()}")
    tmp.mkdir(parents=True)
    df.to_csv(tmp / "window_predictions.csv", index=False)
    (tmp / "predictions.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", nargs="+", required=True, help="stage 1 checkpoints s1_<model>_s<k>.pt")
    ap.add_argument("--sha256", nargs="*", default=None, help="expected SHA-256 per checkpoint, same order")
    ap.add_argument("--out-root", required=True, help="folder for the new prediction folders")
    ap.add_argument("--data", default=None, help="package folder (default NS_DATA)")
    ap.add_argument("--ms-cache", default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    if a.sha256 is not None and len(a.sha256) not in (0, len(a.ckpt)):
        ap.error("--sha256 needs one value per --ckpt")
    shas = a.sha256 or [None] * len(a.ckpt)
    status = 0
    for ck, sha in zip(a.ckpt, shas):
        try:
            out = predict(ck, a.out_root, a.data, a.device, sha, a.ms_cache)
            meta = json.loads((out / "predictions.json").read_text(encoding="utf-8"))
            print(f"{Path(ck).name}: {meta['n_patients']} patients, {meta['n_windows']} windows -> {out.name}")
        except Refused as err:
            print(f"REFUSED: {err}")
            status = 2
    return status


if __name__ == "__main__":
    raise SystemExit(main())
