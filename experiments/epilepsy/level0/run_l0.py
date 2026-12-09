"""Level 0 job runner (PC4; ops prompt PC4/01, step 4).

    python -m experiments.epilepsy.level0.run_l0 --job l0_<model>_<run>_r<r>_f<f> [--data DIR] [--results DIR]
    python -m experiments.epilepsy.level0.run_l0 --job conf_<model>_<run>_r<r>_f<f>_s<k> ...   (confirmation)

model: spectral_lr | spectral_gbm | microstates_lr | microstates_koenig_lr;  run: A | B | C;  r: 0-2;  f: 0-4;
k: 0-4. Model seed (LightGBM random_state): fold seed 100 r + f for l0_ jobs; network seed 100 r + f + 1000 k for
confirmation jobs (rule 13; DECISIONS 7 Dec), so seed 0 is the screening fit.
microstates_lr backfits the pinned study template, microstates_koenig_lr the Koenig 2002 maps (secondary); no map
is fitted per fold (PC4/04, 5 Dec).

Assembles the patients like PC3's jobs.py (the local stand-in in tests/_jobs_local.py until it exists), checks the
split lock, fits on the fold's training patients, predicts the validation, T1, T2 and T3 patients, and writes
the standard results folder (shared/INTERFACES.md):

    NS_RESULTS/<job_id>/results.json        settings, seeds, commit, versions, timings   (may be summarised in git)
                        fold_metrics.csv    T1 metrics of this fold                        (aggregate)
                        oof_predictions.csv pid, test, label (1 = epilepsy, 0 = not), prob, prob_1m ... prob_10m   (NEVER in git)
                        val_predictions.csv the same for the validation patients           (NEVER in git; thresholds)
                        log.txt

T4 copy (PC4/23, DECISIONS 10 Dec): `--job t4_spectral_gbm_A_r0_f<f>_s<k>_scratch` fits spectral_gbm on the same
fit patients as conf_spectral_gbm_A_r0_f<f>_s<k> (same model seed) from the 10-channel windows (windows10/, features
from those 10 channels, spectral.CH10), and predicts the validation and T4 patients only: oof_predictions.csv holds
the T4 rows, val_predictions.csv the validation rows; no fold_metrics.csv and no metric (T4 is opened once, PC4/25).

Nothing is printed per patient, and no metric is printed (rule 14a: scores are read only through the merge).
A finished job is never overwritten (rule 15): the folder must not exist yet.
"""
import argparse
import json
import os
import socket
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.epilepsy.level0 import common as C
from experiments.epilepsy.level0 import microstate_lr as MS
from experiments.epilepsy.level0 import spectral as SP

L0_MODELS = ("spectral_lr", "spectral_gbm", "microstates_lr", "microstates_koenig_lr")
MS_MODELS = tuple(MS.MAP_SOURCES)
PRED_COLS = list(C.PREFIXES)


def fold_seed(repeat, fold):
    return 100 * repeat + fold                       # rule 13


def model_seed(job):
    """Fold seed for l0_ jobs (no seed); fold seed + 1000 k for confirmation jobs (rule 13)."""
    base = fold_seed(job["repeat"], job["fold"])
    return base if job["seed"] is None else base + 1000 * job["seed"]


def job_unit(job):
    """l0_r<r>_f<f>, or conf_l0_r<r>_f<f>_s<k> for a confirmation job (jobs.Job.unit)."""
    if job["seed"] is None:
        return f"l0_r{job['repeat']}_f{job['fold']}"
    return f"{job['round']}_l0_r{job['repeat']}_f{job['fold']}_s{job['seed']}"


def _sets_features(model, sets, data, seed, cache_dir, log, channels=SP.CH19):
    """{set name: {prefix: array [n, d]}} plus extra info for results.json."""
    info = {}
    if model.startswith("spectral"):
        allp = sorted({p for s in sets.values() for p in s.pids})
        grp = {p: s.group(p) for s in sets.values() for p in s.pids}
        t = time.time()
        if list(channels) == SP.CH19:
            tab = SP.spectral_table(data, allp, [grp[p] for p in allp], cache_dir=cache_dir, log=log)
        else:
            tab = SP.spectral_table(data, allp, [grp[p] for p in allp], cache_dir=cache_dir, log=log,
                                    channels=channels)
        info["feature_seconds"] = round(time.time() - t, 2)
        info["n_features"] = len(SP.feature_names(channels))
        feats = {k: {p: tab[p].loc[s.pids].to_numpy() for p in PRED_COLS} for k, s in sets.items()}
        return feats, info
    maps, rec = MS.study_maps() if model == "microstates_lr" else MS.koenig_maps(sets["fit"])
    info["map_source"] = rec                         # source, file name, SHA-256: no per-fold fit
    log(f"maps: {rec['source']} ({str(rec['sha256'])[:12]})")
    t = time.time()
    feats = {}
    for k, s in sets.items():
        rows = [MS.patient_features(s.windows(p, band="x_ms"), s.start_s(p), maps) for p in s.pids]
        feats[k] = {p: np.stack([r[p] for r in rows]) if rows else np.zeros((0, len(MS.FEATURE_NAMES)))
                    for p in PRED_COLS}
    info["feature_seconds"] = round(time.time() - t, 2)
    info["n_features"] = len(MS.FEATURE_NAMES)
    info["maps"] = np.round(maps, 6).tolist()        # 4 x 19 map values: no patient information
    return feats, info


def make_model(model, seed):
    return MS.make_model(model, seed) if model in MS_MODELS else SP.make_model(model, seed)


def _pred_frame(test_name, s, feats, fitted):
    df = pd.DataFrame({"pid": s.pids, "test": test_name, "label": np.asarray(s.labels, dtype=int)})
    for p in PRED_COLS:
        df[p] = fitted.predict_proba(feats[p])[:, 1] if len(s) else []
    return df


def run_job(job_id, data, results_root, cache_dir=None, quiet=False, machine=None):
    t0 = time.time()
    jobs, scoring, api_src = C.job_api()
    job = jobs.parse_job_id(job_id)
    t4 = job["round"] == "t4"
    if t4 and job["model"] != "spectral_gbm":
        raise SystemExit(f"{job_id}: the t4 Level 0 job is spectral_gbm only (DECISIONS 10 Dec)")
    if job["round"] not in ("l0", "conf", "t4") or job["model"] not in L0_MODELS:
        raise SystemExit(f"{job_id}: not a Level 0 job (models: {', '.join(L0_MODELS)})")
    data, results_root = Path(data), Path(results_root)
    out = results_root / job_id
    if out.exists():
        raise SystemExit(f"{out} exists: a job is never rerun under the same ID (rule 15); use a _rerun<k> ID")
    lines = []

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        lines.append(line)
        if not quiet:
            print(line, flush=True)

    lock = C.check_split_lock(data)
    log(f"{job_id}: split lock: {lock['lock']}")
    sets = jobs.assemble(job, data)
    counts = {k: {"n": len(s), "n_pos": int(s.labels.sum())} for k, s in sets.items()}
    log("patients: " + ", ".join(f"{k} {v['n']}" for k, v in counts.items()))
    fseed = fold_seed(job["repeat"], job["fold"])
    seed = model_seed(job)

    feats, finfo = _sets_features(job["model"], sets, data, seed, cache_dir, log,
                                  channels=SP.CH10 if t4 else SP.CH19)
    t = time.time()
    fitted = make_model(job["model"], seed).fit(feats["fit"]["prob"], sets["fit"].labels)
    fit_s = round(time.time() - t, 2)
    tests = (("t4", "T4"),) if t4 else (("t1", "T1"), ("t2", "T2"), ("t3", "T3"))
    oof = pd.concat([_pred_frame(name, sets[k], feats[k], fitted) for k, name in tests], ignore_index=True)
    val = _pred_frame("VAL", sets["val"], feats["val"], fitted)

    if not t4:
        m = scoring.patient_metrics(sets["t1"].labels, oof.loc[oof.test == "T1", "prob"].to_numpy())
        fm = pd.DataFrame([{"job_id": job_id, "model": job["model"], "run": job["run"], "repeat": job["repeat"],
                            "fold": job["fold"], **({} if job["seed"] is None else {"seed": job["seed"]}),
                            "test": "T1", **m}])

    out.mkdir(parents=True)
    oof.to_csv(out / "oof_predictions.csv", index=False)
    val.to_csv(out / "val_predictions.csv", index=False)
    if not t4:                                  # T4 rows are written, never scored by the job (DECISIONS 10 Dec (6))
        fm.to_csv(out / "fold_metrics.csv", index=False)
    params = (MS.LR_PARAMS if job["model"] in MS_MODELS else
              SP.LR_PARAMS if job["model"] == "spectral_lr" else SP.GBM_PARAMS)
    commit = C.code_commit()
    res = {"job_id": job_id, "status": "done", **{k: job[k] for k in ("round", "model", "run", "repeat", "fold")},
           "level": 0, "unit": job_unit(job),
           "machine": machine or os.environ.get("NS_MACHINE") or socket.gethostname(),
           "code": {"commit": commit}, "split_lock_sha256": lock.get("lock_sha256"),
           "fold_seed": fseed, **({} if job["seed"] is None else {"seed": job["seed"], "model_seed": seed}),
           "model_params": params,
           "features": ({"bands_hz": SP.BANDS, "coherence_pairs": SP.COH_PAIRS, "nperseg": SP.NPERSEG,
                         "hop": SP.HOP} if job["model"].startswith("spectral") else
                        {"K": MS.K, "band": "x_ms 2-20 Hz", "maps": MS.MAP_SOURCES[job["model"]],
                         "map_sha256": finfo["map_source"]["sha256"], "backfit": MS.BACKFIT_RULE,
                         "n_features": len(MS.FEATURE_NAMES)}),
           "feature_info": finfo, "prefix_windows": C.PREFIXES, "counts": counts, "fit_seconds": fit_s,
           "code_commit": commit, "package": {"fingerprint": C.package_fingerprint(data),
                                                       "fake": C.is_fake(data), **lock},
           "job_api": api_src, "versions": C.env_versions(),
           "finished": datetime.now().isoformat(timespec="seconds")}
    if t4:                 # the full code record of run_job (commit, branch, dirty): t4_analysis refuses a dirty one
        from experiments.epilepsy.run_job import code_commit as code_record
        res.update(arm=job["arm"], seed=job["seed"], model_seed=seed, code=code_record(),
                   t4={"matching_job": sets.extra["matching_job"], "channels": list(SP.CH10), "windows": "windows10",
                       "t4_without_windows": sets.extra["t4_without_windows"], "scored_by_job": False,
                       "coherence_pairs": SP.pairs_for(SP.CH10)})
    res["minutes"] = round((time.time() - t0) / 60, 3)
    log(f"done in {res['minutes'] * 60:.1f} s")
    (out / "results.json").write_text(json.dumps(res, indent=2))
    (out / "log.txt").write_text("\n".join(lines) + "\n")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", required=True, nargs="+", help="one or more Level 0 job IDs")
    ap.add_argument("--data", default=os.environ.get("NS_DATA"))
    ap.add_argument("--results", default=os.environ.get("NS_RESULTS"))
    ap.add_argument("--cache", help="feature cache folder (default <results>/features)")
    ap.add_argument("--machine", default=None, help="machine name for results.json (default NS_MACHINE or host name)")
    a = ap.parse_args()
    if not a.data or not a.results:
        raise SystemExit("set NS_DATA and NS_RESULTS or pass --data / --results")
    for j in a.job:
        print(f"written: {run_job(j, a.data, a.results, a.cache or Path(a.results) / 'features', machine=a.machine)}")


if __name__ == "__main__":
    main()
