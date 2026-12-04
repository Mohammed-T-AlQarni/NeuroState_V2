"""Shortcut check 1: can side variables alone (no EEG) tell epilepsy from control? (PC4; ops prompt PC4/01, step 5)

In the 24 Nov test, header facts alone gave AUC 0.70, so this check is required. Features from meta.csv:
age, sex, recording year, montage, original sampling rate, clean minutes / windows (recording duration), plus from
side_variables.csv (30 Nov) the raw duration, number of recordings, photic and flat shares removed, and the mean
`clip_frac` of the patient's clean windows (side_inputs).
Categorical columns are one-hot encoded; missing values stay NaN (LightGBM handles them).

For every training run (A, B, C), repeat (r0-r2) and T1 fold: fit on the fold's training patients (fit + val, as
assembled for a Level 0 job of that run), predict the T1 test patients. Out-of-fold scores are pooled per repeat;
the patient-level AUC is reported per run and repeat, with a stratified bootstrap 95% interval for each repeat
and the mean over repeats.

    python -m experiments.epilepsy.checks.side_variables [--data DIR] [--out DIR]

Writes <out>/summary.json (aggregate only: may be summarised in git) and <out>/oof_side_variables.csv
(per patient: NEVER in git). Default out: NS_RESULTS/checks/side_variables_<date>.
"""
import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.epilepsy.level0 import common as C

NUM_COLS = ["age", "year", "sfreq_orig", "minutes", "n_windows", "duration_min", "n_recordings",
            "photic_removed_frac", "flat_removed_frac", "clip_frac_mean"]
CAT_COLS = ["sex", "montage"]
SIDE_FILE_COLS = ["duration_min", "n_recordings", "photic_removed_frac", "flat_removed_frac"]   # side_variables.csv


def clip_fraction(data, meta: pd.DataFrame) -> pd.Series:
    """Mean `clip_frac` (share of samples clipped at +/- 800 uV) over a patient's clean windows. Reads only the
    small `clip_frac` member of each windows19/<group>/<pid>.npz, never the EEG."""
    out = {}
    for pid, grp in zip(meta.pid, meta.group):
        f = Path(data) / "windows19" / grp / f"{pid}.npz"
        if f.is_file():
            with np.load(f) as z:
                if "clip_frac" in z.files:
                    out[pid] = float(np.asarray(z["clip_frac"], dtype=np.float64).mean())
    return pd.Series(out, name="clip_frac_mean", dtype=float)


def side_inputs(data) -> pd.DataFrame:
    """meta.csv + side_variables.csv (raw duration, recordings, photic / flat shares; 30 Nov) + mean clip_frac."""
    data = Path(data)
    meta = pd.read_csv(data / "meta.csv")
    side = data / "side_variables.csv"
    if side.is_file():
        sv = pd.read_csv(side)
        meta = meta.drop(columns=[c for c in SIDE_FILE_COLS if c in meta.columns and c in sv.columns])
        meta = meta.merge(sv[["pid"] + [c for c in SIDE_FILE_COLS if c in sv.columns]], on="pid", how="left",
                          validate="1:1")
    if "group" in meta.columns:
        meta = meta.merge(clip_fraction(data, meta), left_on="pid", right_index=True, how="left")
    return meta
GBM_PARAMS = {"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 7, "min_child_samples": 5,
              "class_weight": "balanced", "n_jobs": 4, "deterministic": True, "force_row_wise": True, "verbose": -1}


def side_table(meta: pd.DataFrame):
    num = [c for c in NUM_COLS if c in meta.columns]
    cat = [c for c in CAT_COLS if c in meta.columns]
    X = meta.set_index("pid")[num].astype(float)
    if cat:
        X = X.join(pd.get_dummies(meta.set_index("pid")[cat].astype(str), dtype=float))
    return X, num + cat


def run(data, out=None, runs=("A", "B", "C"), repeats=(0, 1, 2), n_folds=5, n_boot=2000):
    from lightgbm import LGBMClassifier
    t0 = time.time()
    jobs, scoring, api_src = C.job_api()
    data = Path(data)
    lock = C.check_split_lock(data)
    X, used = side_table(side_inputs(data))
    rows, summary = [], {"runs": {}}
    for run_ in runs:
        per = {}
        for r in repeats:
            for f in range(n_folds):
                job = jobs.parse_job_id(f"l0_spectral_lr_{run_}_r{r}_f{f}")   # a real L0 ID: same patient sets
                s = jobs.assemble(job, data)
                tr = s["fit"].pids + s["val"].pids
                ytr = np.r_[s["fit"].labels, s["val"].labels]
                m = LGBMClassifier(random_state=100 * r + f, **GBM_PARAMS).fit(X.loc[tr], ytr)
                p = m.predict_proba(X.loc[s["t1"].pids])[:, 1]
                rows += [{"run": run_, "repeat": r, "fold": f, "pid": pid, "y": int(y), "prob": float(q)}
                         for pid, y, q in zip(s["t1"].pids, s["t1"].labels, p)]
            d = pd.DataFrame([x for x in rows if x["run"] == run_ and x["repeat"] == r])
            auc = scoring.patient_metrics(d.y, d.prob)["auc"]
            lo, hi = scoring.bootstrap_ci(d.y.to_numpy(), d.prob.to_numpy(), n=n_boot)
            per[f"r{r}"] = {"auc": round(auc, 4), "ci95": [round(lo, 4), round(hi, 4)],
                            "n_pos": int(d.y.sum()), "n_neg": int((1 - d.y).sum())}
        summary["runs"][run_] = {"per_repeat": per,
                                 "mean_auc": round(float(np.mean([v["auc"] for v in per.values()])), 4)}
    summary.update(features=used, missing_features=[c for c in NUM_COLS + CAT_COLS if c not in used],
                   model="LightGBM", model_params=GBM_PARAMS, package={"fingerprint": C.package_fingerprint(data),
                                                                        "fake": C.is_fake(data), **lock},
                   code_commit=C.code_commit(), job_api=api_src, versions=C.env_versions(),
                   seconds=round(time.time() - t0, 1), finished=datetime.now().isoformat(timespec="seconds"))
    if out:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=False)
        pd.DataFrame(rows).to_csv(out / "oof_side_variables.csv", index=False)
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.environ.get("NS_DATA"))
    ap.add_argument("--out")
    a = ap.parse_args()
    out = a.out or Path(os.environ["NS_RESULTS"]) / "checks" / f"side_variables_{datetime.now():%Y-%m-%d_%H%M}"
    s = run(a.data, out)
    for run_, v in s["runs"].items():
        print(f"run {run_}: mean AUC {v['mean_auc']:.3f}  " +
              "  ".join(f"{k} {x['auc']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]" for k, x in v["per_repeat"].items()))
    print(f"features: {', '.join(s['features'])}; missing: {', '.join(s['missing_features']) or 'none'}")
    print(f"written: {out}")


if __name__ == "__main__":
    main()
