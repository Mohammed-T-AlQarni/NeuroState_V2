"""How many CLEAN minutes every diagnosis patient really has, and the proposed cap M (PC1 prompt 05).

Runs the 29 Nov cleaning (preprocess.py defaults: first 60 s skipped, clip +/- 800 uV, flat and photic rules,
1-2 missing electrodes interpolated) WITHOUT a minute cap, each recording read up to 62 minutes, counting only
(no windows are kept or written). Timed seizures +/- 60 s are cut first wherever a .csv_bi file exists (TUEP,
TUSZ Y); TUEG Y has no seizure times yet and is counted as is.

Rule for M (shared/DECISIONS.md, 29 Nov, fixed in advance): the largest whole number of clean minutes from 5 to 20
that at least 90% of the patients in EVERY one of the six diagnosis groups reach.

Reads the locked tables in NS_DATA (labels.csv and splits/LOCK.sha256 are checked against the checkpoint 04
hashes first) and the local recording list in --work. Writes the per-patient counts only to a local file in
--work (patient codes: never commit it); prints and saves an aggregate-only JSON report.

    python -m experiments.epilepsy.minutes_report --data %NS_DATA% --work %NS_WORKSPACE%\\epilepsy\\work [--workers 10]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.epilepsy import package as PK
from experiments.epilepsy import preprocess as P
from experiments.epilepsy import seizure_cut as SC

DIAG = ["tuep_epi", "tuep_ctrl", "tueg_y", "tusz_y", "tuab_train", "tuab_eval"]
M_MIN, M_MAX, SHARE = 5, 20, 0.90
# PC1 checkpoint 04 (28 Nov)
LOCK_SHA = "576f979556c24cf2554b748569f7970df2ae692bf5f3563e8e5efd1b91ae08d9"
LABELS_SHA = "e0e27eb5fc0682a57bab864d308e8c41f52bae808a72bd0743c7b78fba5692d2"
WIN_PER_MIN = int(60 / P.WIN_S)                        # 15
BYTES_19 = 19 * P.WIN * 2                              # one float16 window, 19 channels
BYTES_10 = 10 * P.WIN * 2


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_lock(data, lock_sha=LOCK_SHA, labels_sha=LABELS_SHA):
    """Stop unless LOCK.sha256, every split file it lists, and labels.csv are exactly the locked ones."""
    data = Path(data)
    lock = data / "splits" / "LOCK.sha256"
    if not lock.is_file():
        raise SystemExit("splits/LOCK.sha256 missing: the split files are not locked")
    if lock_sha and sha256(lock) != lock_sha:
        raise SystemExit("splits/LOCK.sha256 differs from checkpoint 04")
    for line in lock.read_text().splitlines():
        if line.strip():
            digest, name = line.split("  ", 1)
            if sha256(data / "splits" / name) != digest:
                raise SystemExit(f"split file changed since the lock: {name}")
    if labels_sha and sha256(data / "labels.csv") != labels_sha:
        raise SystemExit("labels.csv differs from checkpoint 04")


def propose_m(minutes: pd.Series, groups: pd.Series, m_min=M_MIN, m_max=M_MAX, share=SHARE):
    """Largest whole m in [m_min, m_max] with share(minutes >= m) >= `share` in every group; None if not even m_min."""
    for m in range(m_max, m_min - 1, -1):
        if all((minutes[groups == g] >= m).mean() >= share for g in groups.unique()):
            return m
    return None


def _task(task, loader=None):
    st = P.Settings(**task["settings"])
    res = P.process_patient(task["recordings"], st, kind="edf", loader=loader, keep_arrays=False)
    return dict(pid=task["pid"], group=task["group"], n_windows=res.stats["windows_kept"],
                n_seizure_recordings=task["n_seizure_recordings"], stats=res.stats)


def build_tasks(labels, recs, settings: P.Settings):
    d = recs[(recs.role == "diag")]
    by_pid = {p: g for p, g in d.groupby("pid")}
    tasks = []
    for c in labels[labels.group.isin(DIAG)].itertuples():
        rs = by_pid.get(c.pid)
        rows = [] if rs is None else [dict(path=r.path, seizures=SC.intervals_for_edf(r.path)
                                           if str(r.path).lower().endswith(".edf") else [])
                                      for r in rs.sort_values(["ses", "tok"]).itertuples()]
        tasks.append(dict(pid=c.pid, group=c.group, settings=settings.init_args(), recordings=rows,
                          n_seizure_recordings=sum(bool(r["seizures"]) for r in rows)))
    return tasks


def run_tasks(tasks, workers, loader=None):
    out, t0 = [], time.time()
    if workers <= 1 or loader is not None:
        for i, t in enumerate(tasks, 1):
            out.append(_task(t, loader))
            PK._progress(i, len(tasks), t0, "minutes")
        return out
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_task, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            out.append(f.result())
            PK._progress(i, len(tasks), t0, "minutes")
    return out


def report(results, seconds=None, stage1_hours=None, n_external=317, external_windows=None):
    """Aggregate-only report: minutes per group, the proposed M, who falls below it, removals, clipping, cost."""
    df = pd.DataFrame([dict(pid=r["pid"], group=r["group"], n_windows=r["n_windows"]) for r in results])
    df["minutes"] = df.n_windows / WIN_PER_MIN
    m = propose_m(df.minutes, df.group)
    rep = dict(rule=f"largest whole m in {M_MIN}-{M_MAX} reached by >= {SHARE:.0%} of the patients in every group",
               proposed_M=m, groups={})
    for g in DIAG:
        x = df.minutes[df.group == g]
        if not len(x):
            continue
        q = x.quantile([0.1, 0.5, 0.9])
        rep["groups"][g] = dict(
            patients=int(len(x)), patients_without_clean_windows=int((x == 0).sum()),
            clean_minutes=dict(min=round(float(x.min()), 1), p10=round(float(q[0.1]), 1),
                               median=round(float(q[0.5]), 1), p90=round(float(q[0.9]), 1),
                               max=round(float(x.max()), 1)),
            share_reaching={f"{t} min": round(float((x >= t).mean()), 3) for t in (5, 10, 15, 20)},
            share_reaching_each_m={str(t): round(float((x >= t).mean()), 3) for t in range(M_MIN, M_MAX + 1)})
        if m:
            below = x[x < m]
            rep["groups"][g]["below_M"] = dict(patients=int(len(below)),
                                               median_minutes=round(float(below.median()), 1) if len(below) else None)
    agg = PK.aggregate(results)
    keys = ("windows_seen", "windows_start_skip", "windows_flat", "windows_photic", "windows_seizure",
            "windows_clean", "share_windows_start_skip", "share_windows_flat", "share_windows_photic",
            "share_windows_seizure", "samples_clipped", "share_samples_clipped", "recordings_listed",
            "recordings_read", "recordings_interpolated", "skip_under_1_min", "skip_too_many_missing",
            "skip_too_few_electrodes", "skip_error", "recordings_with_photic_channel", "recordings_with_stimulation")
    rep["removals"] = {g: {k: v.get(k, 0) for k in keys} for g, v in agg.items()}
    seiz = pd.Series({r["pid"]: r["n_seizure_recordings"] for r in results})
    rep["patients_with_timed_seizures_cut"] = {g: int((seiz[df.pid[df.group == g]] > 0).sum()) for g in DIAG
                                               if (df.group == g).any()}
    if seconds is not None:
        hours = sum(v.get("windows_seen", 0) for v in agg.values()) * P.WIN_S / 3600
        rep["run"] = dict(seconds=round(seconds), hours_of_eeg_read=round(hours), workers=None)
    if m:
        rep["cost_at_M"] = cost(df, m, seconds, stage1_hours, n_external, external_windows)
    return rep, df


def cost(df, m, seconds=None, stage1_hours=None, n_external=317, external_windows=None):
    """Package size at cap m (uncompressed npz: float16 windows, both bands, 19 + 10 channels; stage 1 x only)."""
    kept = np.minimum(df.n_windows, m * WIN_PER_MIN).sum()
    diag_gb = kept * (2 * BYTES_19 + 2 * BYTES_10 + 4) / 1e9
    ext_w = external_windows if external_windows is not None else n_external * min(m, 4) * WIN_PER_MIN
    ext_gb = ext_w * (2 * BYTES_10 + 4) / 1e9
    s1_gb = (stage1_hours or 0) * 3600 / P.WIN_S * (BYTES_19 + 5) / 1e9
    out = dict(M=m, diagnosis_windows=int(kept), diagnosis_gb=round(diag_gb, 1),
               external_gb_estimate=round(ext_gb, 2), stage1_gb_upper_bound=round(s1_gb, 1),
               package_gb=round(diag_gb + ext_gb + s1_gb, 1),
               note="stage 1 from the header hours after the 60 s skip, before flat removal (upper bound); "
                    "external sets about 5 min each, so at most about 4 clean minutes after the skip")
    if seconds:
        out["build_time_note"] = (f"this count read up to 62 min of every diagnosis recording in {seconds / 3600:.1f} h; "
                                  "a build at M stops reading a patient once M is reached, so the diagnosis part "
                                  "takes at most about as long, plus stage 1")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="NS_DATA (locked labels.csv and splits/)")
    ap.add_argument("--work", required=True, help="local working folder with recordings.csv")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--stage1-hours", type=float, default=None,
                    help="hours of TUSZ stage 1 recordings after the 60 s skip (for the cost estimate)")
    a = ap.parse_args()
    check_lock(a.data)
    labels = pd.read_csv(Path(a.data) / "labels.csv")
    recs = pd.read_csv(Path(a.work) / "recordings.csv")
    tasks = build_tasks(labels, recs, P.Settings(minutes=None))
    print(f"{len(tasks)} diagnosis patients, {sum(len(t['recordings']) for t in tasks)} recordings, "
          f"{a.workers} workers", flush=True)
    t0 = time.time()
    results = run_tasks(tasks, a.workers)
    sec = time.time() - t0
    rep, df = report(results, sec, a.stage1_hours)
    rep["run"]["workers"] = a.workers
    rep["settings"] = P.Settings(minutes=None).as_dict()
    work = Path(a.work)
    df.sort_values(["group", "pid"]).to_csv(work / "clean_minutes_per_patient.csv", index=False)   # local only
    with open(work / "minutes_report.json", "w") as f:
        json.dump(rep, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(rep, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
