"""Build (or verify) the NeuroState epilepsy data package (format: ops repo shared/INTERFACES.md).

Steps, in order: labels.py (labels.csv, meta.csv) -> splits.py (splits/) -> preprocess.py with seizure_cut.py
(windows19/, windows10/, seizure/) -> meta.csv window counts -> PACKAGE_INFO.json -> MANIFEST.sha256.
One recording set (patient) per process, all CPU cores by default.

Build (PC1 only, needs the raw TUH files). Defaults = the team decisions of 28-29 Nov: the first 60 s of every
recording skipped, every sample clipped at +/- 800 uV (no amplitude rejection; diagnosis and stage 1), 1-2 missing /
flat electrodes interpolated (3+ dropped), flat 0.5 uV, photic stimulation +/- 10 s removed, each recording read up
to 62 minutes; the clean minutes per patient (--minutes) is the cap M recorded in shared/DECISIONS.md after PC1/05.
All of them are written into PACKAGE_INFO.json:
    python -m experiments.epilepsy.package --out %NS_DATA% --work %NS_WORKSPACE%\\epilepsy\\work --minutes M ^
        [--groups tuep_epi,tuep_ctrl,seizure] [--workers 10] [--expect]

Build next to the LOCKED tables (PC1/06, decided 28 Nov): --out holds only labels.csv, meta.csv and splits/ from
checkpoint 04; they are checked by hash and left untouched:
    python -m experiments.epilepsy.package --reuse-tables --out %NS_DATA% --work %NS_WORKSPACE%\\epilepsy\\work ^
        --minutes 14 --workers 10
Every windows19 / windows10 file also holds clip_frac (share of each window's samples clipped), and
side_variables.csv gives per patient: raw recorded minutes, number of recordings, photic / flat shares removed.

Verify a copied package (every PC, after unpacking the Drive archives):
    python -m experiments.epilepsy.package --verify <folder>
    python -m experiments.epilepsy.package --verify <folder> --core     # only package_core_<date>.7z unpacked (PC4)
Apply a patch (package_patch_<group>_<date>, unpacked), then verify:
    python -m experiments.epilepsy.package --apply-patch <patch> --to <folder> [--backup <folder>] [--core]
    (--core: a core-only package; seizure/ files of the patch skipped, core verify; PC4/08)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.epilepsy import labels as L
from experiments.epilepsy import preprocess as P
from experiments.epilepsy import seizure_cut as SC
from experiments.epilepsy import splits as S

DIAG_GROUPS = ["tuep_epi", "tuep_ctrl", "tueg_y", "tusz_y", "tuab_train", "tuab_eval", "nigeria", "guinea_bissau"]
ALL_GROUPS = DIAG_GROUPS + ["seizure"]       # "seizure" = stage 1 windows of the TUSZ splits
DEFAULT_SEIZURE_PTP_UV = None                # 29 Nov: no amplitude rejection in stage 1 either (was 1,000 uV)


# ----------------------------------------------------------------------------------------------- manifest
def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def write_manifest(folder):
    folder = Path(folder)
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != "MANIFEST.sha256")
    with open(folder / "MANIFEST.sha256", "w", newline="\n") as f:
        for p in files:
            f.write(f"{sha256(p)}  {p.relative_to(folder).as_posix()}\n")
    return len(files)


CORE_SKIP = "seizure/"   # PC1/07 (decided 30 Nov): the core archive set has everything except the stage 1 windows


def read_manifest(folder) -> dict[str, str]:
    """{relative path: sha256} from folder/MANIFEST.sha256 ({} if it is missing)."""
    man = Path(folder) / "MANIFEST.sha256"
    if not man.is_file():
        return {}
    listed = {}
    for line in man.read_text().splitlines():
        if line.strip():
            digest, rel = line.split("  ", 1)
            listed[rel] = digest
    return listed


def core_skipped(folder) -> int:
    """How many manifest entries `verify(folder, core=True)` leaves out (the seizure/ files)."""
    return sum(rel.startswith(CORE_SKIP) for rel in read_manifest(folder))


def verify(folder, core=False) -> list[str]:
    """Problems found (empty list = the copy matches its manifest exactly). No patient codes in the messages
    beyond relative file names, which the caller should not print into shared files.
    core=True: check only the core set (every entry except seizure/; seizure/ files on disk are ignored too),
    for a PC that downloaded only package_core_<date>.7z. The manifest itself is not changed."""
    folder = Path(folder)
    if not (folder / "MANIFEST.sha256").is_file():
        return ["MANIFEST.sha256 missing"]
    listed = read_manifest(folder)
    on_disk = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file() and p.name != "MANIFEST.sha256"}
    if core:
        listed = {r: d for r, d in listed.items() if not r.startswith(CORE_SKIP)}
        on_disk = {r for r in on_disk if not r.startswith(CORE_SKIP)}
    probs = [f"missing: {r}" for r in sorted(set(listed) - on_disk)]
    probs += [f"not in manifest: {r}" for r in sorted(on_disk - set(listed))]
    for rel in sorted(set(listed) & on_disk):
        if sha256(folder / rel) != listed[rel]:
            probs.append(f"checksum differs: {rel}")
    return probs


# ----------------------------------------------------------------------------------------------- workers
SIDE_COLS = ["pid", "duration_min", "n_recordings", "photic_removed_frac", "flat_removed_frac"]   # 30 Nov


def recording_seconds(path, kind="edf", loader=None):
    """Recorded length of one file in seconds, from its header (EDF) or its rows (Emotiv CSV); NaN if unreadable.
    The whole recording, before any cleaning or reading cap."""
    try:
        if kind == "edf":
            if loader is not None:
                raw = loader(path, None)
            else:
                import mne
                raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
            return raw.n_times / raw.info["sfreq"]
        return len(pd.read_csv(path, compression="infer", usecols=[0])) / P.EMOTIV_SFREQ
    except Exception:
        return float("nan")


def side_row(task, stats, loader=None):
    """side_variables.csv row: raw recorded minutes (all diagnosis recordings, whole length), number of
    recordings, and the shares of the windows looked at that the photic and flat rules removed."""
    secs = [recording_seconds(r["path"], task["kind"], loader) for r in task["recordings"]]
    secs = [s for s in secs if s == s]
    seen = stats.get("windows_seen") or 0
    return dict(pid=task["pid"], duration_min=round(sum(secs) / 60, 2) if secs else None,
                n_recordings=len(task["recordings"]),
                photic_removed_frac=round(stats.get("windows_photic", 0) / seen, 4) if seen else None,
                flat_removed_frac=round(stats.get("windows_flat", 0) / seen, 4) if seen else None)


def _diag_task(task, loader=None):
    """Preprocess one patient and write windows19 / windows10. Returns aggregate stats (no arrays)."""
    st = P.Settings(**task["settings"])
    res = P.process_patient(task["recordings"], st, kind=task["kind"], loader=loader,
                            seizure_fn=task.get("seizure_fn"))
    out = Path(task["out"])
    if res.n_windows:
        if res.x is not None:
            p = out / "windows19" / task["group"] / f"{task['pid']}.npz"
            p.parent.mkdir(parents=True, exist_ok=True)
            np.savez(p, x=res.x, x_ms=res.x_ms, start_s=res.start_s, clip_frac=res.clip_frac)
        p = out / "windows10" / task["group"] / f"{task['pid']}.npz"
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, x=res.x10, x_ms=res.x10_ms, start_s=res.start_s, clip_frac=res.clip_frac10)
    return dict(pid=task["pid"], group=task["group"], n_windows=res.n_windows, sfreq_orig=res.sfreq_orig,
                stats=res.stats, side=side_row(task, res.stats, loader))


def _seizure_task(task, loader=None):
    x, y, start, st = P.seizure_windows(task["recordings"], task["missing"], task["ptp_uv"], loader=loader,
                                        clip_uv=task["clip_uv"], skip_start_s=task["skip_start_s"])
    if x is not None:
        p = Path(task["out"]) / "seizure" / f"{task['pid']}.npz"
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, x=x, y=y, start_s=start)
    return dict(pid=task["pid"], group="seizure", n_windows=0 if x is None else len(y), stats=st)


def _run(fn, tasks, workers, loader=None, label=""):
    results, t0 = [], time.time()
    if workers <= 1 or loader is not None:
        for i, t in enumerate(tasks, 1):
            results.append(fn(t, loader))
            _progress(i, len(tasks), t0, label)
        return results
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fn, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            results.append(f.result())
            _progress(i, len(tasks), t0, label)
    return results


def _progress(i, n, t0, label):
    if i % 25 == 0 or i == n:
        el = time.time() - t0
        print(f"  {label} {i}/{n} patients ({el:.0f} s, ~{el / i * (n - i) / 60:.1f} min left)", flush=True)


# ----------------------------------------------------------------------------------------------- build
def _code_commit():
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20,
                           cwd=Path(__file__).resolve().parent)
        return r.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def build_tasks(cohort, recs, splits, out, settings: P.Settings, groups, intervals=None,
                seizure_ptp_uv=DEFAULT_SEIZURE_PTP_UV):
    intervals = intervals or {}

    def seiz(path):
        if not str(path).lower().endswith(".edf"):
            return []
        return SC.merge(SC.intervals_for_edf(path) + intervals.get(os.path.normcase(str(path)), []))

    diag, stage1 = [], []
    d = recs[recs.role == "diag"]
    by_pid = {p: g for p, g in d.groupby("pid")}
    for c in cohort.itertuples():
        if c.group not in groups or c.group not in DIAG_GROUPS or c.pid not in by_pid:
            continue
        rs = by_pid[c.pid].sort_values(["ses", "tok"])
        diag.append(dict(pid=c.pid, group=c.group, out=str(out), settings=settings.init_args(),
                         kind="emotiv" if c.group in S.EXTERNAL else "edf",
                         recordings=[dict(path=r.path, seizures=seiz(r.path)) for r in rs.itertuples()]))
    if "seizure" in groups:
        keep = set().union(*(set(splits[k].pid) for k in ("tusz_train", "tusz_dev", "tusz_eval")))
        sz = recs[(recs.role == "seizure") & recs.pid.isin(keep)]
        for pid, rs in sz.groupby("pid"):
            rs = rs.sort_values(["ses", "tok"])
            stage1.append(dict(pid=pid, out=str(out), missing=settings.missing, ptp_uv=seizure_ptp_uv,
                               clip_uv=settings.clip_uv, skip_start_s=settings.skip_start_s,
                               recordings=[dict(path=r.path, seizures=seiz(r.path)) for r in rs.itertuples()]))
    return diag, stage1


def aggregate(results, target_windows=None):
    """Per group sums of the per-patient stats, plus patients with fewer than the target clean minutes."""
    agg = defaultdict(Counter)
    for r in results:
        agg[r["group"]]["patients"] += 1
        agg[r["group"]]["patients_with_windows"] += int(r["n_windows"] > 0)
        if target_windows:
            agg[r["group"]]["patients_under_target_minutes"] += int(0 < r["n_windows"] < target_windows)
        for k, v in r["stats"].items():
            agg[r["group"]][k] += v
    out = {g: dict(v) for g, v in sorted(agg.items())}
    for v in out.values():   # shares of the windows looked at, and of the samples clipped
        seen = v.get("windows_seen") or 0
        for k in ("windows_start_skip", "windows_photic", "windows_bad_amplitude", "windows_flat", "windows_seizure"):
            if k in v and seen:
                v[f"share_{k}"] = round(v[k] / seen, 4)
        samples = v.get("samples_clean") or v.get("samples") or 0
        if samples and "samples_clipped" in v:
            v["share_samples_clipped"] = round(v["samples_clipped"] / samples, 6)
    return out


def write_side_variables(res_d, out):
    df = pd.DataFrame([r["side"] for r in res_d], columns=SIDE_COLS).sort_values("pid")
    df.to_csv(Path(out) / "side_variables.csv", index=False)
    return df


# PC1 checkpoint 04 (28 Nov): the locked tables the package reuses
LOCKED = {"labels.csv": "e0e27eb5fc0682a57bab864d308e8c41f52bae808a72bd0743c7b78fba5692d2",
          "meta.csv": "6f42157c4992b405f25445bbce7c1888886adfffb05b7b73b0d62425512c0aa6",
          "splits/LOCK.sha256": "576f979556c24cf2554b748569f7970df2ae692bf5f3563e8e5efd1b91ae08d9"}
TABLE_NAMES = {"labels.csv", "meta.csv", "splits"}


def check_tables(folder, locked=None):
    """Stop unless labels.csv, meta.csv, splits/LOCK.sha256 and every split file it lists are exactly the locked
    ones, and the folder holds nothing else (a package is built once, next to the locked tables only)."""
    folder, locked = Path(folder), LOCKED if locked is None else locked
    extra = sorted(p.name for p in folder.iterdir() if p.name not in TABLE_NAMES) if folder.is_dir() else []
    if extra:
        raise SystemExit(f"{folder} holds more than the locked tables ({len(extra)} other item(s)): build into a "
                         "folder with only labels.csv, meta.csv and splits/")
    for rel, digest in locked.items():
        p = folder / rel
        if not p.is_file():
            raise SystemExit(f"locked table missing: {rel}")
        if sha256(p) != digest:
            raise SystemExit(f"{rel} differs from the locked version (checkpoint 04)")
    names = []
    for line in (folder / "splits" / "LOCK.sha256").read_text().splitlines():
        if line.strip():
            digest, name = line.split("  ", 1)
            if sha256(folder / "splits" / name) != digest:
                raise SystemExit(f"split file changed since the lock: {name}")
            names.append(name)
    listed = set(names) | {"LOCK.sha256"}
    others = sorted(p.name for p in (folder / "splits").iterdir() if p.name not in listed)
    if others:
        raise SystemExit(f"splits/ holds {len(others)} file(s) not in LOCK.sha256")
    return names


def read_splits(folder):
    return {p.stem: pd.read_csv(p) for p in sorted((Path(folder) / "splits").glob("*.csv"))}


def run_reuse(out, work, settings: P.Settings, groups=ALL_GROUPS, workers=None, intervals_csv=None,
              seizure_ptp_uv=DEFAULT_SEIZURE_PTP_UV, locked=None, recs=None, loader=None, seizure_fn=None,
              extra_info=None):
    """Build the windows next to the LOCKED tables (decided 28 Nov): labels.csv, meta.csv and splits/ are checked
    against their checkpoint 04 hashes and left untouched; written are windows19/, windows10/, seizure/,
    side_variables.csv, PACKAGE_INFO.json and MANIFEST.sha256. recs: recordings.csv from --work (or given).
    seizure_fn: the TUEG Y detector (seizure_cut.Detector, amendment 2), called for every recording the diagnosis
    windows read; it runs in this process (one worker: the model stays on one GPU). extra_info: added to
    PACKAGE_INFO.json (e.g. the detector settings)."""
    out, work = Path(out), Path(work)
    check_tables(out, locked)
    t0 = time.time()
    labels = pd.read_csv(out / "labels.csv")
    meta = pd.read_csv(out / "meta.csv")
    splits = read_splits(out)
    if recs is None:
        recs = pd.read_csv(work / "recordings.csv")
    cohort = meta[["pid", "group"]]
    intervals = SC.read_interval_table(intervals_csv) if intervals_csv else {}
    diag, stage1 = build_tasks(cohort, recs, splits, out, settings, groups, intervals, seizure_ptp_uv)
    grp = dict(zip(meta.pid, meta.group))
    have = {t["pid"] for t in diag}
    missing = [p for p in labels.pid if grp.get(p) in DIAG_GROUPS and grp.get(p) in groups and p not in have]
    workers = workers or os.cpu_count() or 1
    if seizure_fn is not None:
        for t in diag:
            t["seizure_fn"] = seizure_fn
        workers = 1
    print(f"{len(diag)} diagnosis / external patients, {len(stage1)} stage 1 patients, {workers} workers"
          f"{f'; {len(missing)} labelled patient(s) without a recording' if missing else ''}", flush=True)
    t1 = time.time()
    res_d = _run(_diag_task, diag, workers, loader, "windows")
    t2 = time.time()
    res_s = _run(_seizure_task, stage1, workers, loader, "seizure")
    t3 = time.time()
    side = write_side_variables(res_d, out)

    stats = dict(windows=aggregate(res_d, settings.n_windows), seizure=aggregate(res_s))
    for g, v in stats["windows"].items():           # minutes per patient with windows, per group
        n = pd.Series([r["n_windows"] for r in res_d if r["group"] == g and r["n_windows"] > 0], dtype=float)
        if len(n):
            v["minutes_per_patient"] = dict(min=round(n.min() * P.WIN_S / 60, 2),
                                            median=round(n.median() * P.WIN_S / 60, 2),
                                            max=round(n.max() * P.WIN_S / 60, 2))
    stage1_split = {}
    for name in ("tusz_train", "tusz_dev", "tusz_eval"):
        ids = set(splits[name].pid)
        rs = [r for r in res_s if r["pid"] in ids]
        stage1_split[name] = dict(patients=len(ids), patients_with_windows=sum(r["n_windows"] > 0 for r in rs),
                                  windows=sum(r["stats"].get("windows", 0) for r in rs),
                                  windows_seizure=sum(r["stats"].get("windows_seizure", 0) for r in rs))
    pinfo = dict(fake=False, code_commit=_code_commit(), date=datetime.now().isoformat(timespec="seconds"),
                 reuse_tables=True, locked_tables=dict(LOCKED if locked is None else locked),
                 groups_built=list(groups), counts_per_group=meta.group.value_counts().to_dict(),
                 preprocessing=settings.as_dict(),
                 seizure_windows=dict(ptp_uv=seizure_ptp_uv, clip_uv=settings.clip_uv,
                                      skip_start_s=settings.skip_start_s, minute_cap=None, min_overlap=0.5,
                                      flat_uv=P.DEFAULT_FLAT_UV),
                 seizure_margin_s=settings.seizure_margin_s, stage1_intervals_file=bool(intervals_csv),
                 window_keys=dict(clip_frac="float16 [n_windows]: share of the window's 1-40 Hz samples beyond "
                                            "+/- clip_uv before clipping (windows10: after its own re-reference)"),
                 side_variables=dict(columns=SIDE_COLS, rows=int(len(side)),
                                     duration_min="all diagnosis recordings of the patient, whole length, from the "
                                                  "file headers, before any cleaning or reading cap",
                                     shares="of the windows looked at (reading stops once the cap is reached)"),
                 meta_note="meta.csv is the locked table: n_windows / minutes stay empty; a patient's window count "
                           "is the length of start_s in its windows file",
                 stats=stats, stage1_splits=stage1_split, workers=workers,
                 labelled_without_recording=len(missing),
                 seconds=dict(windows=round(t2 - t1, 1), seizure=round(t3 - t2, 1), total=round(t3 - t0, 1)))
    if extra_info:
        pinfo.update(extra_info)
    with open(out / "PACKAGE_INFO.json", "w") as f:
        json.dump(pinfo, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    check_tables_unchanged(out, locked)
    n = write_manifest(out)
    print(f"package written: {out} ({n} files in MANIFEST.sha256, {time.time() - t0:.0f} s)")
    return pinfo


def check_tables_unchanged(folder, locked=None):
    for rel, digest in (LOCKED if locked is None else locked).items():
        if sha256(Path(folder) / rel) != digest:
            raise SystemExit(f"{rel} changed during the build")


# ----------------------------------------------------------------------------------------------- patch (one group)
PATCH_DELETED = "PATCH_DELETED.txt"
_TABLES = ("labels.csv", "meta.csv", "splits/LOCK.sha256")


def _manifest_order(rels):
    return sorted(rels, key=lambda r: Path(r))      # the order write_manifest uses


def make_patch(package, stage, patch, group, info=None) -> dict:
    """Patch for one rebuilt group (PC1/15: TUEG Y after the detector cut).
    stage: a run_reuse build of only `group` next to copies of the package's locked tables (checked equal).
    patch (new, empty folder) gets: windows19/<group>/ and windows10/<group>/ from stage; side_variables.csv (the
    package's rows of the other groups + the rebuilt rows); PACKAGE_INFO.json (the package's, with the group's stats
    replaced and a "patches" entry); MANIFEST.sha256 of the whole patched package; PATCH_DELETED.txt (the group's
    files the rebuild no longer has: patients left without a clean window). labels.csv, meta.csv (locked; window
    counts empty) and splits/ do not change. Returns aggregate counts."""
    package, stage, patch = Path(package), Path(stage), Path(patch)
    if patch.exists() and any(patch.iterdir()):
        raise SystemExit(f"{patch} is not empty")
    for rel in _TABLES:
        if sha256(package / rel) != sha256(stage / rel):
            raise SystemExit(f"{rel} differs between the package and the stage build")
    old = read_manifest(package)
    if not old:
        raise SystemExit("the package has no MANIFEST.sha256")
    import shutil
    new = {}
    for sub in ("windows19", "windows10"):
        for p in sorted((stage / sub / group).glob("*.npz")):
            rel = f"{sub}/{group}/{p.name}"
            dst = patch / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            new[rel] = sha256(dst)
    prefixes = (f"windows19/{group}/", f"windows10/{group}/")
    deleted = sorted(r for r in old if r.startswith(prefixes) and r not in new)
    meta = pd.read_csv(package / "meta.csv", dtype={"pid": str})
    gp = set(meta.pid[meta.group == group])
    side_old = pd.read_csv(package / "side_variables.csv", dtype={"pid": str})
    side_new = pd.read_csv(stage / "side_variables.csv", dtype={"pid": str})
    side = pd.concat([side_old[~side_old.pid.isin(gp)], side_new[side_new.pid.isin(gp)]]).sort_values("pid")
    patch.mkdir(parents=True, exist_ok=True)
    side.to_csv(patch / "side_variables.csv", index=False)
    pinfo = json.loads((package / "PACKAGE_INFO.json").read_text())
    sinfo = json.loads((stage / "PACKAGE_INFO.json").read_text())
    pinfo["stats"]["windows"][group] = sinfo["stats"]["windows"][group]
    entry = dict(group=group, date=sinfo.get("date"), code_commit=sinfo.get("code_commit"),
                 files_replaced=len([r for r in new if r in old]), files_added=len([r for r in new if r not in old]),
                 files_deleted=len(deleted), manifest_before_sha256=sha256(package / "MANIFEST.sha256"),
                 preprocessing=sinfo.get("preprocessing"), **(info or {}))
    pinfo.setdefault("patches", []).append(entry)
    with open(patch / "PACKAGE_INFO.json", "w") as f:
        json.dump(pinfo, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    (patch / PATCH_DELETED).write_text("".join(f"{r}\n" for r in deleted), newline="\n")
    man = {r: d for r, d in old.items() if not r.startswith(prefixes)}
    man.update(new)
    man["side_variables.csv"] = sha256(patch / "side_variables.csv")
    man["PACKAGE_INFO.json"] = sha256(patch / "PACKAGE_INFO.json")
    with open(patch / "MANIFEST.sha256", "w", newline="\n") as f:
        for r in _manifest_order(man):
            f.write(f"{man[r]}  {r}\n")
    return dict(group=group, files_replaced=entry["files_replaced"], files_added=entry["files_added"],
                files_deleted=len(deleted), manifest_files=len(man), manifest_sha256=sha256(patch / "MANIFEST.sha256"))


def apply_patch(package, patch, backup=None, core=False) -> list[str]:
    """Copy a make_patch folder over a package (deleting the files in PATCH_DELETED.txt), then verify the result
    against the patch's MANIFEST.sha256. backup: folder that first receives a copy of every file replaced or deleted.
    core=True (a core-only package, PC4; moved from PC1, 5 Dec / PC4/08): seizure/ files of the patch are neither
    copied nor deleted, so the package stays core-only, and the result is verified with verify(core=True).
    Returns verify()'s problems (empty = the patched package matches)."""
    import shutil
    import stat
    package, patch = Path(package), Path(patch)
    rels = [p.relative_to(patch).as_posix() for p in patch.rglob("*") if p.is_file() and p.name != PATCH_DELETED]
    dl = patch / PATCH_DELETED
    deleted = [r for r in dl.read_text().splitlines() if r.strip()] if dl.is_file() else []
    if core:
        rels = [r for r in rels if not r.startswith(CORE_SKIP)]
        deleted = [r for r in deleted if not r.startswith(CORE_SKIP)]
    if backup:
        backup = Path(backup)
        for rel in rels + deleted:
            src = package / rel
            if src.is_file():
                dst = backup / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
    for rel in rels:
        dst = package / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            os.chmod(dst, stat.S_IWRITE | stat.S_IREAD)
        shutil.copyfile(patch / rel, dst)
    for rel in deleted:
        p = package / rel
        if p.exists():
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
            p.unlink()
    return verify(package, core=core)


def run(root, out, work, settings: P.Settings, groups=ALL_GROUPS, workers=None, expect=False,
        intervals_csv=None, seizure_ptp_uv=DEFAULT_SEIZURE_PTP_UV, read_headers=True,
        cohort=None, recs=None, loader=None):
    """Build the package. cohort / recs / loader can be given directly (tests); otherwise labels.py builds them."""
    out, work = Path(out), Path(work)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: a package is written once into an empty folder.")
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if cohort is None:
        cohort, recs, conflicts, info = L.build(root)
        print(L.summary(cohort, recs, info))
    else:
        conflicts, info = pd.DataFrame(columns=["pid", "group", "issue"]), {}
    meta = L.make_meta(cohort, recs, read_headers=read_headers)
    L.write(cohort, recs, conflicts, meta, out, work)
    splits = S.make_splits(cohort)
    S.check(splits, cohort)
    S.write(splits, out)
    found = S.counts(splits, cohort)
    mismatches = S.compare(found) if expect else []
    if expect:
        print(f"--expect: {len(mismatches)} mismatch(es) with shared/PLAN.md")
        for m in mismatches:
            print("  " + m)

    intervals = SC.read_interval_table(intervals_csv) if intervals_csv else {}
    diag, stage1 = build_tasks(cohort, recs, splits, out, settings, groups, intervals, seizure_ptp_uv)
    workers = workers or os.cpu_count() or 1
    t1 = time.time()
    res_d = _run(_diag_task, diag, workers, loader, "windows")
    t2 = time.time()
    res_s = _run(_seizure_task, stage1, workers, loader, "seizure")
    t3 = time.time()

    nwin = {r["pid"]: r["n_windows"] for r in res_d}
    sf = {r["pid"]: r["sfreq_orig"] for r in res_d if r["sfreq_orig"]}
    meta["n_windows"] = meta.pid.map(nwin)
    meta["minutes"] = meta.pid.map(lambda p: round(nwin[p] * P.WIN_S / 60, 2) if p in nwin else None)
    meta["sfreq_orig"] = [sf.get(p, v) for p, v in zip(meta.pid, meta.sfreq_orig)]
    meta.sort_values("pid").to_csv(out / "meta.csv", index=False)
    write_side_variables(res_d, out)

    stats = dict(windows=aggregate(res_d, settings.n_windows), seizure=aggregate(res_s))
    pinfo = dict(fake=False, code_commit=_code_commit(), date=datetime.now().isoformat(timespec="seconds"),
                 groups_built=list(groups), counts_per_group=cohort.group.value_counts().to_dict(),
                 split_counts=found, expect_mismatches=mismatches, preprocessing=settings.as_dict(),
                 seizure_windows=dict(ptp_uv=seizure_ptp_uv, clip_uv=settings.clip_uv,
                                      skip_start_s=settings.skip_start_s, minute_cap=None, min_overlap=0.5,
                                      flat_uv=P.DEFAULT_FLAT_UV),
                 seizure_margin_s=settings.seizure_margin_s, stage1_intervals_file=bool(intervals_csv),
                 stats=stats, workers=workers,
                 seconds=dict(labels_splits=round(t1 - t0, 1), windows=round(t2 - t1, 1), seizure=round(t3 - t2, 1)),
                 n_label_conflicts=int(len(conflicts)),
                 excluded_for_conflicts=info.get("excluded_for_conflicts", {}))
    with open(out / "PACKAGE_INFO.json", "w") as f:
        json.dump(pinfo, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    n = write_manifest(out)
    print(f"package written: {out} ({n} files in MANIFEST.sha256, {time.time() - t0:.0f} s)")
    return pinfo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", metavar="FOLDER", help="check a copied package against its MANIFEST.sha256")
    ap.add_argument("--core", action="store_true",
                    help="with --verify: check only the core set (every manifest entry except seizure/); with "
                         "--apply-patch: a core-only package (seizure/ files of the patch skipped, core verify)")
    ap.add_argument("--root", default=r"G:\NeuroState")
    ap.add_argument("--out", help="new, empty package folder (NS_DATA)")
    ap.add_argument("--work", help="local working folder (cohort, recordings, conflicts)")
    ap.add_argument("--minutes", type=float, required=False, default=None,
                    help="clean minutes per patient: the cap M recorded in shared/DECISIONS.md (required for a build)")
    ap.add_argument("--missing", choices=["drop", "interpolate"], default="interpolate",
                    help="interpolate 1-2 missing / flat electrodes, drop 3+ (default); or drop any")
    ap.add_argument("--max-interp", type=int, default=P.DEFAULT_MAX_INTERP)
    ap.add_argument("--groups", default=",".join(ALL_GROUPS), help=f"comma list of {ALL_GROUPS}")
    ap.add_argument("--ptp-uv", type=float, default=P.DEFAULT_PTP_UV,
                    help="peak-to-peak window rejection in uV (default off, decision 29 Nov)")
    ap.add_argument("--clip-uv", type=float, default=P.DEFAULT_CLIP_UV, help="clip every sample (default 800 uV)")
    ap.add_argument("--skip-start", type=float, default=P.DEFAULT_SKIP_START_S,
                    help="seconds skipped at the start of every recording (default 60)")
    ap.add_argument("--max-load-min", type=float, default=P.DEFAULT_MAX_LOAD_MIN,
                    help="minutes read from each recording (default 62)")
    ap.add_argument("--flat-uv", type=float, default=P.DEFAULT_FLAT_UV)
    ap.add_argument("--no-photic", action="store_true", help="keep photic-stimulation windows (not the decision)")
    ap.add_argument("--photic-margin", type=float, default=P.DEFAULT_PHOTIC_MARGIN_S)
    ap.add_argument("--seizure-ptp-uv", type=float, default=DEFAULT_SEIZURE_PTP_UV,
                    help="stage 1 peak-to-peak rejection in uV (default off, decision 29 Nov)")
    ap.add_argument("--intervals", help="CSV path,start_s,stop_s of extra seizure intervals (stage 1 detector)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--expect", action="store_true")
    ap.add_argument("--reuse-tables", action="store_true",
                    help="--out already holds the locked labels.csv, meta.csv and splits/ (checked against checkpoint "
                         "04); write only the windows, side_variables.csv, PACKAGE_INFO.json and MANIFEST.sha256")
    ap.add_argument("--apply-patch", metavar="PATCH", help="unpacked package_patch_<group>_<date> folder to copy over "
                    "--to (files in PATCH_DELETED.txt are deleted), then verify the result")
    ap.add_argument("--to", metavar="FOLDER", help="with --apply-patch: the package folder (NS_DATA)")
    ap.add_argument("--backup", metavar="FOLDER", help="with --apply-patch: copy replaced / deleted files here first")
    a = ap.parse_args()
    if a.core and not (a.verify or a.apply_patch):
        ap.error("--core only goes with --verify or --apply-patch")
    if a.apply_patch:
        if not a.to:
            ap.error("--apply-patch needs --to")
        probs = apply_patch(a.to, a.apply_patch, a.backup, core=a.core)
        if probs:
            print(f"PATCH APPLIED, VERIFY FAILED: {len(probs)} problem(s){' (core set)' if a.core else ''}")
            for p in probs[:50]:
                print("  " + p)
            sys.exit(1)
        n = len(read_manifest(a.to))
        if a.core:
            skipped = core_skipped(a.to)
            print(f"patch applied, verify OK (core): {n - skipped} files match MANIFEST.sha256; "
                  f"{skipped} {CORE_SKIP} entries skipped")
        else:
            print(f"patch applied, verify OK: {n} files match MANIFEST.sha256")
        return
    if a.verify:
        probs = verify(a.verify, core=a.core)
        if probs:
            print(f"VERIFY FAILED: {len(probs)} problem(s){' (core set)' if a.core else ''}")
            for p in probs[:50]:
                print("  " + p)
            sys.exit(1)
        n = len(read_manifest(a.verify))
        if a.core:
            skipped = core_skipped(a.verify)
            print(f"verify OK (core): {n - skipped} files match MANIFEST.sha256; "
                  f"{skipped} {CORE_SKIP} entries skipped")
        else:
            print(f"verify OK: {n} files match MANIFEST.sha256")
        return
    if not (a.out and a.work and a.minutes):
        ap.error("a build needs --out, --work and --minutes (the cap M from shared/DECISIONS.md)")
    for p in (a.out, a.work):
        L._guard(p, a.root)
    groups = [g.strip() for g in a.groups.split(",") if g.strip()]
    bad = set(groups) - set(ALL_GROUPS)
    if bad:
        ap.error(f"unknown groups: {sorted(bad)}")
    st = P.Settings(minutes=a.minutes, missing=a.missing, ptp_uv=a.ptp_uv, clip_uv=a.clip_uv,
                    skip_start_s=a.skip_start, max_load_min=a.max_load_min, flat_uv=a.flat_uv,
                    max_interp=a.max_interp, photic=not a.no_photic, photic_margin_s=a.photic_margin)
    if a.reuse_tables:
        run_reuse(a.out, a.work, st, groups, a.workers, a.intervals, a.seizure_ptp_uv)
    else:
        run(a.root, a.out, a.work, st, groups, a.workers, a.expect, a.intervals, a.seizure_ptp_uv)


if __name__ == "__main__":
    main()
