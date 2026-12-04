"""Shortcut check 2: dataset detector (PC4; ops prompt PC4/01, step 6).

Tries to tell apart groups that share a label, so anything it learns is a dataset difference, not epilepsy:
    TUEG Y vs TUEP epilepsy,  TUSZ Y vs TUEP epilepsy,  TUAB normals (train split) vs TUEP controls.
Features: the Level 0 spectral features (level0/spectral.py, all clean minutes). Model: LightGBM (the same
settings as spectral_gbm). Patient-level stratified 5-fold CV (one row per patient, seed 0); pooled
out-of-fold AUC with a stratified bootstrap 95% interval per pair.

Patients that are never trained on anywhere (T2 = TUAB eval, T3 held out) are left out, so the TUAB side uses
the TUAB train normals only.

    python -m experiments.epilepsy.checks.dataset_detector [--data DIR] [--out DIR]

Writes <out>/summary.json (aggregate only) and <out>/oof_dataset_detector.csv (per patient: NEVER in git).
"""
import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from experiments.epilepsy.level0 import common as C
from experiments.epilepsy.level0 import spectral as SP

PAIRS = [("tueg_y", "tuep_epi"), ("tusz_y", "tuep_epi"), ("tuab_train", "tuep_ctrl")]
N_FOLDS, CV_SEED = 5, 0


def run(data, out=None, cache_dir=None, n_boot=2000):
    t0 = time.time()
    _, scoring, api_src = C.job_api()
    data = Path(data)
    lock = C.check_split_lock(data)
    labels = pd.read_csv(data / "labels.csv")
    never = set()
    for name in ("t2", "t3_heldout"):
        never |= set(pd.read_csv(data / "splits" / f"{name}.csv").pid)
    rows, summary = [], {"pairs": {}}
    for g1, g0 in PAIRS:
        sub = labels[labels.group.isin([g1, g0]) & ~labels.pid.isin(never)].sort_values("pid")
        # patients without a windows file (no clean window; 3 tusz_y patients, PC3/02) are dropped and counted,
        # as jobs.assemble does for fit patients
        has = sub.apply(lambda r: (data / "windows19" / r.group / f"{r.pid}.npz").is_file(), axis=1)
        dropped = sub[~has].group.value_counts().to_dict()
        sub = sub[has]
        pids, y = sub.pid.tolist(), (sub.group == g1).astype(int).to_numpy()
        X = SP.spectral_table(data, pids, sub.group.tolist(), cache_dir=cache_dir)["prob"].to_numpy()
        prob = np.zeros(len(y))
        for f, (tr, te) in enumerate(StratifiedKFold(N_FOLDS, shuffle=True, random_state=CV_SEED).split(X, y)):
            m = SP.make_model("spectral_gbm", seed=f).fit(X[tr], y[tr])
            prob[te] = m.predict_proba(X[te])[:, 1]
        auc = scoring.patient_metrics(y, prob)["auc"]
        lo, hi = scoring.bootstrap_ci(y, prob, n=n_boot)
        key = f"{g1}_vs_{g0}"
        summary["pairs"][key] = {"auc": round(auc, 4), "ci95": [round(lo, 4), round(hi, 4)],
                                 f"n_{g1}": int(y.sum()), f"n_{g0}": int((1 - y).sum()),
                                 "dropped_without_windows": {k: int(v) for k, v in dropped.items()}}
        rows += [{"pair": key, "pid": p, "y": int(a), "prob": float(b)} for p, a, b in zip(pids, y, prob)]
    summary.update(features="level0 spectral (179, all clean minutes)", model="LightGBM",
                   model_params=SP.GBM_PARAMS, cv={"folds": N_FOLDS, "seed": CV_SEED, "unit": "patient"},
                   excluded="T2 and T3 held-out patients", package={"fingerprint": C.package_fingerprint(data),
                                                                     "fake": C.is_fake(data), **lock},
                   code_commit=C.code_commit(), job_api=api_src, versions=C.env_versions(),
                   seconds=round(time.time() - t0, 1), finished=datetime.now().isoformat(timespec="seconds"))
    if out:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=False)
        pd.DataFrame(rows).to_csv(out / "oof_dataset_detector.csv", index=False)
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.environ.get("NS_DATA"))
    ap.add_argument("--out")
    ap.add_argument("--cache", help="feature cache folder (default NS_RESULTS/features)")
    a = ap.parse_args()
    res = Path(os.environ.get("NS_RESULTS", "."))
    out = a.out or res / "checks" / f"dataset_detector_{datetime.now():%Y-%m-%d_%H%M}"
    s = run(a.data, out, cache_dir=a.cache or res / "features")
    for k, v in s["pairs"].items():
        print(f"{k}: AUC {v['auc']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]")
    print(f"written: {out}")


if __name__ == "__main__":
    main()
