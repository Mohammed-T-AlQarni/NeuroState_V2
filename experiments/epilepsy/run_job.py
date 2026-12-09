"""Job runner: job ID -> finished, scored results folder (ops repo shared/INTERFACES.md; PC3 owns this file).

    python -m experiments.epilepsy.run_job --job scr_eegnet_A_r0_f4_s0_scratch
    python -m experiments.epilepsy.run_job --jobs jobs.csv --machine PC3 [--parallel 2] [--pool]

For every job: check the split lock, assemble fit / val / T1 / T2 / T3 (jobs.assemble), fit with train.fit
(PC2), predict every set with train.predict_patients (prob from all clean minutes and prob_1m / 2m / 5m / 10m from
the first 1 / 2 / 5 / 10 clean minutes), fix the T2 / T3 threshold at 90% specificity on the VALIDATION patients,
and write NS_RESULTS/<job_id>/: results.json, fold_metrics.csv, oof_predictions.csv, val_predictions.csv, log.txt,
progress.pt. Nothing metric-like is printed (rule 14a; screening choices use validation data only).

- A finished job (results.json with "status": "done") is skipped, never overwritten (rule 15); an unfinished one
  resumes from progress.pt. A job folder being run by a live process (.running) is skipped.
- --parallel k runs up to k small-model jobs at once as separate processes; foundation-model jobs (labram,
  cbramod) always run alone.
- Jobs are taken unit by unit (jobs.csv is ordered so); --pool then claims unclaimed shared-pool units through the
  ops repo (PCn/units/claims.md: commit, pull --rebase, push, earliest claim wins; shared/INTERFACES.md).
- Stage 1 (s1_<model>_s<k>) jobs are run by PC1's stage1.run_s1_job (3 Dec), which does its own skip / resume,
  .running lock and results folder; pool claims and --parallel work for them as for any other job.
- Level 0 (l0_..., and t4_spectral_gbm_...) jobs are PC4's (level0/run_l0.py) and are refused here.
- T4 (t4_..., DECISIONS 10 Dec; PC4/23): the 10-channel copy of a conf_ job (jobs.matching_job: same fit and val
  patients, same settings and network seed) read from windows10/. It predicts the validation and T4 patients only;
  oof_predictions.csv holds the T4 rows and val_predictions.csv the validation rows. The job computes NO metric on T4
  (no fold_metrics.csv); the validation threshold is fixed as for every job. hybrid uses the study template
  restricted to 10 channels; the pre arm (labram, labram_ms) loads the 19-channel s1_labram_s<k>.pt as it is
  (T4_PRE_START).
- The code commit is read with git (NS_GIT, then git on the PATH) or, without git, straight from .git (4 Dec).
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.epilepsy import jobs as J
from experiments.epilepsy import scoring
from experiments.epilepsy.progress import Progress

FIRST_MINUTES = (1, 2, 5, 10)
PROB_COLS = ["prob"] + [f"prob_{m}m" for m in FIRST_MINUTES]
OOF_COLS = ["pid", "test", "label"] + PROB_COLS
TRAIN_MODULE = "experiments.epilepsy.train"
REPO = Path(__file__).resolve().parents[2]
# cfg keys of shared/INTERFACES.md, used when train.DEFAULTS is missing. pool: gated attention, as in train.DEFAULTS
# (DECISIONS 6 Dec, PC4/08); "mean" only when a job asks for it (--cfg pool=mean)
FALLBACK_CFG = {"pool": "attention", "lr": 1e-3, "head_lr": 1e-3, "finetune_lr": 1e-4, "head_epochs": 5,
                "max_epochs": 40, "patience": 8, "batch": 64, "weight_decay": 1e-3, "dropout": 0.5}


# PC4/23 step 3: what a 10-channel pre arm keeps from the 19-channel stage 1 checkpoint. LaBraM's channel position
# embedding is one table for all 128 electrodes of its list (pos_embed [1, 129, 200], row 0 = the class token); a
# model picks rows by electrode index, so the 10- and 19-channel models have the same parameters and the checkpoint
# loads unchanged (train.load_encoder, strict on names and shapes).
T4_PRE_START = {
    "checkpoint": "19-channel s1_labram_s<k>.pt (labram and labram_ms); no new stage 1 (DECISIONS 10 Dec (2))",
    "kept": "every encoder weight: temporal patch convolution, class token, time embedding, the 12 transformer "
            "blocks, fc_norm, and the position-embedding rows of the 10 channels F7 F3 F4 F8 T3 T4 T5 T6 O1 O2 "
            "(the same rows they had in stage 1) and of the class token",
    "unused": "the position-embedding rows of FP1 FP2 FZ C3 CZ C4 P3 PZ P4 (and of every other electrode): loaded "
              "with the table but never read by a 10-channel model",
    "fresh": "the output layer (head) and the attention pool, as in every pre arm; labram_ms also its microstate "
             "branch (24 features -> 32, independent of the channel count) and the 10-channel maps buffer"}


class Refused(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ small helpers

def now():
    return dt.datetime.now().isoformat(timespec="seconds")


def write_json_atomic(path, obj):
    path = Path(path)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2, default=_jsonable)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def write_csv_atomic(path, df):
    path = Path(path)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def is_done(out: Path) -> bool:
    try:
        return json.loads((out / "results.json").read_text()).get("status") == "done"
    except (OSError, ValueError):
        return False


def git_executables():
    """git commands to try, in order: $NS_GIT (a full path to git.exe), then git on the PATH."""
    return [e for e in (os.environ.get("NS_GIT"), "git") if e]


def read_git_head(repo=REPO) -> tuple:
    """(commit, branch) straight from .git, without running git: HEAD, then the loose ref or packed-refs
    (as level0/common.code_commit). (None, None) if it can't be read."""
    g = Path(repo) / ".git"
    try:
        if g.is_file():                                   # a worktree: ".git" holds "gitdir: <path>"
            g = (Path(repo) / g.read_text().split(":", 1)[1].strip()).resolve()
        head = (g / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head, None                             # detached HEAD
        ref = head.split(" ", 1)[1].strip()
        branch = ref[len("refs/heads/"):] if ref.startswith("refs/heads/") else ref
        common = g
        if (g / "commondir").is_file():                   # worktrees keep refs in the main .git
            common = (g / (g / "commondir").read_text().strip()).resolve()
        for base in (g, common):
            if (base / ref).is_file():
                return (base / ref).read_text().strip(), branch
        for base in (g, common):
            pr = base / "packed-refs"
            if pr.is_file():
                for line in pr.read_text().splitlines():
                    if line.endswith(" " + ref) and not line.startswith(("#", "^")):
                        return line.split(" ")[0], branch
        return None, branch
    except (OSError, IndexError):
        return None, None


def code_commit(repo=REPO) -> dict:
    """{"commit", "branch", "dirty", "source"}: git if it runs, else .git read directly; "unknown" only if both fail."""
    def git(*a):
        for exe in git_executables():
            try:
                r = subprocess.run([exe, *a], cwd=repo, capture_output=True, text=True, timeout=30)
                if r.returncode == 0:
                    return r.stdout.strip()
            except (OSError, subprocess.SubprocessError):
                continue
        return None
    commit = git("rev-parse", "HEAD")
    if commit:
        status = git("status", "--porcelain", "--untracked-files=no")
        return {"commit": commit, "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(status) if status is not None else None, "source": "git"}
    commit, branch = read_git_head(repo)
    return {"commit": commit or "unknown", "branch": branch, "dirty": None,   # dirty needs git: not known here
            "source": ".git (git not found)" if commit else "unknown"}


def environment() -> dict:
    import torch
    from importlib.metadata import version
    env = {"python": platform.python_version(), "platform": platform.platform(), "hostname": socket.gethostname(),
           "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "driver": None,
           "libraries": {}}
    for lib in ("numpy", "pandas", "scipy", "scikit-learn"):
        try:
            env["libraries"][lib] = version(lib)
        except Exception:
            pass
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30)
        if r.returncode == 0 and r.stdout.strip():
            drv, mem = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
            env["driver"], env["gpu_memory"] = drv, mem
    except (OSError, subprocess.SubprocessError):
        pass
    return env


class Log:
    def __init__(self, path, quiet=False):
        self.path, self.quiet = Path(path), quiet

    def __call__(self, *a):
        line = f"{time.strftime('%H:%M:%S')} " + " ".join(str(x) for x in a)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if not self.quiet:
            print(line, flush=True)


# ------------------------------------------------------------------------------------------------ job lock

def _alive(pid: int) -> bool:
    try:
        import psutil
        return psutil.pid_exists(pid)
    except ImportError:  # pragma: no cover
        return True


def acquire(out: Path) -> bool:
    """Create out/.running (pid, host) atomically. False if a live process on this host holds it."""
    lock = out / ".running"
    me = {"pid": os.getpid(), "host": socket.gethostname(), "since": now()}
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w") as fh:
                json.dump(me, fh)
            return True
        except FileExistsError:
            try:
                other = json.loads(lock.read_text())
            except (OSError, ValueError):
                other = {}
            if other.get("host") == me["host"] and other.get("pid") and not _alive(int(other["pid"])):
                lock.unlink(missing_ok=True)           # stale: the process that held it is gone
                continue
            return False
    return False


def release(out: Path):
    (out / ".running").unlink(missing_ok=True)


# ------------------------------------------------------------------------------------------------ prediction

def predict(train, fitted, pset, log=None) -> pd.DataFrame:
    """pid, prob, prob_1m ... prob_10m for every patient of the set."""
    try:
        df = train.predict_patients(fitted, pset, first_minutes=FIRST_MINUTES)
    except TypeError:
        df = None
    if df is None or not set(PROB_COLS) <= set(df.columns):
        base = train.predict_patients(fitted, pset)[["pid", "prob"]] if df is None else df[["pid", "prob"]]
        for m in FIRST_MINUTES:
            part = train.predict_patients(fitted, pset.first_minutes(m))[["pid", "prob"]]
            base = base.merge(part.rename(columns={"prob": f"prob_{m}m"}), on="pid", how="left", validate="1:1")
        df = base
    df = df[["pid"] + PROB_COLS].copy()
    if sorted(df.pid) != sorted(pset.pids) or df.pid.duplicated().any():
        raise RuntimeError(f"predictions for set {pset.name!r} do not cover its patients exactly once")
    for c in PROB_COLS:
        df[c] = df[c].astype(float)
    if not np.isfinite(df.prob).all():
        raise RuntimeError(f"non-finite probabilities for set {pset.name!r}")
    return df


def fold_metrics(job, asm, preds, thr) -> pd.DataFrame:
    base = {"job_id": job.id, "round": job.round, "model": job.model, "level": job.level, "run": job.run,
            "arm": job.arm, "repeat": job.repeat, "fold": job.fold, "seed": job.seed,
            "n_train": len(asm.fit), "n_val": len(asm.val), "thr_val90": thr}
    rows = []
    lab = lambda s: dict(zip(s.pids, s.labels.tolist()))
    for test in ("val", "t1"):
        p, s = preds[test], asm[test]
        y = p.pid.map(lab(s)).to_numpy()
        for col in PROB_COLS:
            ok = p[col].notna().to_numpy()
            m = scoring.patient_metrics(y[ok], p[col].to_numpy()[ok])
            m["bal_acc_at_thr"] = scoring.balanced_accuracy(y[ok], p[col].to_numpy()[ok], thr)
            rows.append({**base, "test": test.upper() if test == "t1" else "val", "score": col,
                         "n_test": int(ok.sum()), **m})
    for test in ("t2", "t3"):
        p = preds[test]
        for col in PROB_COLS:
            v = p[col].dropna().to_numpy()
            fl = scoring.flagged_share(v, thr)
            rows.append({**base, "test": test.upper(), "score": col, "n_test": fl["n"], "flagged": fl["flagged"],
                         "flagged_share": fl["share"]})
    return pd.DataFrame(rows)


def oof_table(asm, preds, tests=("t1", "t2", "t3")) -> pd.DataFrame:
    parts = []
    for t in tests:
        s = asm[t]
        p = preds[t].copy()
        p.insert(1, "test", t.upper() if t != "val" else "val")
        p.insert(2, "label", p.pid.map(dict(zip(s.pids, s.labels.tolist()))).astype(int))
        parts.append(p)
    return pd.concat(parts, ignore_index=True)[OOF_COLS]


# ------------------------------------------------------------------------------------------------ one job

def build_cfg(job, train, device, overrides=None, maps=None) -> dict:
    cfg = dict(getattr(train, "DEFAULTS", None) or FALLBACK_CFG)
    ckpt_dir = Path(os.environ.get("NS_CKPT", "."))
    init = None
    if job.arm == "pre":
        init = ckpt_dir / f"s1_{J.STAGE1_MODEL.get(job.model, job.model)}_s{job.seed}.pt"   # labram_ms -> s1_labram
        if not init.is_file():
            raise Refused(f"pretrained arm needs the stage 1 checkpoint {init.name} in NS_CKPT (not found)")
    # Full 32-bit for every model, the foundation model included (3 Dec: the bf16 check failed; rule 14).
    # No n_chans here: PC2's train.make_cfg accepts only its own keys and reads the channel count from the data.
    cfg.update({"arm": job.arm, "init_ckpt": str(init) if init else None, "seed": job.net_seed, "device": device,
                "amp": False})
    if maps is not None:
        cfg["maps"] = maps
    for k, v in (overrides or {}).items():
        cfg[k] = v
    return cfg


def cfg_record(cfg, maps_rec, fitted=None) -> dict:
    """results.json "cfg": the settings handed to fit (maps as their record). "pool" is the pool the fitted model
    actually used when the train module reports it (train.Fitted.cfg), else the one asked for; merge.py flags every
    deep job whose pool is not "attention" (DECISIONS 6 Dec, PC4/08)."""
    rec = {k: (v if k != "maps" else maps_rec) for k, v in cfg.items()}
    used = getattr(fitted, "cfg", None)
    if isinstance(used, dict) and "pool" in used:
        rec["pool"] = used["pool"]
    return rec


def set_determinism(seed):
    import random
    import torch
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def foundation_record(job, fitted, cfg):
    """Which weights a foundation-model job used (DECISIONS 5 Dec, item 6): None for models without
    `pretrained_info` (PC5's wrapper sets it on LaBraM / CBraMod). For the pre arm, also the stage 1 checkpoint's
    own SHA-256 and the start weights stage1.py recorded in it (PC1/12a)."""
    model = getattr(fitted, "model", None)
    if model is None or not hasattr(model, "pretrained_info"):
        return None
    info = model.pretrained_info
    mcfg = getattr(model, "config", None) or {}
    rec = {"model": job.model, "arm": job.arm, "pretrained": info is not None,
           "weights_file": (info or {}).get("file"), "weights_sha256": (info or {}).get("sha256"),
           "in_uv": mcfg.get("in_uv"), "pretrained_info": info, "stage1_checkpoint": None}
    if job.arm == "pre" and cfg.get("init_ckpt"):
        import torch
        path = Path(cfg["init_ckpt"])
        ck = torch.load(path, map_location="cpu", weights_only=True)
        info1 = ck.get("info") if isinstance(ck, dict) else None
        rec["stage1_checkpoint"] = {"file": path.name, "sha256": J.sha256(path),
                                    "start_weights": (info1 or {}).get("start_weights")}
    return json.loads(json.dumps(rec, default=str))


def check_runnable(job):
    if job.round == "l0" or J.LEVEL.get(job.model) == 0:      # l0_ and conf_<Level 0 model>_ (7 Dec)
        raise Refused("Level 0 jobs are run by PC4's level0/run_l0.py, not here")


def run_one(job_id, data=None, results=None, train_module=TRAIN_MODULE, device=None, machine=None, preload=False,
            cfg_overrides=None, map_fitter=None, quiet=False) -> str:
    """Run one job. Returns 'done', 'skipped' (finished before), 'busy' (another live process runs it),
    'refused' or 'failed'."""
    job = J.parse_job_id(job_id)
    if job.round == "s1":
        # PC1's stage1.run_s1_job does the skip / resume, the .running lock and the results folder itself (3 Dec).
        from experiments.epilepsy import stage1
        return stage1.run_s1_job(job_id, data, results, device, machine, cfg_overrides, quiet=quiet)
    try:
        check_runnable(job)
    except Refused as e:
        print(f"{job_id}: refused: {e}", flush=True)
        return "refused"
    results = Path(results or os.environ["NS_RESULTS"])
    out = results / job.id
    if is_done(out):
        if not quiet:
            print(f"{job.id}: already finished, skipped (never overwritten)", flush=True)
        return "skipped"
    out.mkdir(parents=True, exist_ok=True)
    if not acquire(out):
        print(f"{job.id}: being run by another process, skipped", flush=True)
        return "busy"
    log = Log(out / "log.txt", quiet)
    t0 = time.time()
    started = now()
    try:
        import torch
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        progress = Progress(out / "progress.pt")
        resumed = progress.exists()
        log(f"job {job.id} on {machine or socket.gethostname()} ({'resume' if resumed else 'start'})")
        pkg = J.Package(data)
        log(f"split lock ok ({pkg.lock_sha[:12]})")
        asm = J.assemble(job, pkg)
        log("patients: " + ", ".join(f"{k} {v['n']} ({v['n_epilepsy']} epilepsy)" for k, v in asm.counts().items()))
        if preload:
            bands = J.MODEL_BANDS.get(job.model, ("x",))
            need = sum(s.bytes_needed(bands) for s in (asm.fit, asm.val))
            ok = J.preload_sets([asm.fit, asm.val], bands)
            log(f"preload {'on' if ok else 'skipped (does not fit the RAM budget)'}: {need / 2**30:.2f} GB, bands {bands}")
        train = importlib.import_module(train_module)
        maps, maps_rec = J.fold_maps_with_record(job, asm.fit, fitter=map_fitter) \
            if job.model in J.NEEDS_MAPS else (None, None)
        cfg = build_cfg(job, train, device, cfg_overrides, maps)
        set_determinism(job.net_seed)
        t_fit = time.time()
        fitted = train.fit(job.model, asm.fit, asm.val, cfg, progress)
        fit_min = (time.time() - t_fit) / 60
        log(f"fit finished in {fit_min:.1f} min")
        t4 = job.round == "t4"
        preds = {k: predict(train, fitted, asm[k]) for k in (("val", "t4") if t4 else ("val", "t1", "t2", "t3"))}
        y_val = asm.val.labels[[asm.val.pids.index(p) for p in preds["val"].pid]]
        thr = scoring.threshold_at_specificity(y_val, preds["val"].prob.to_numpy(), scoring.SPEC_TARGET)
        log("threshold fixed on the validation patients (90% specificity)")

        if t4:      # T4 rows written, never scored by the job (DECISIONS 10 Dec (6)); no fold_metrics.csv
            write_csv_atomic(out / "oof_predictions.csv", oof_table(asm, preds, tests=("t4",)))
            log("T4 predictions written (not scored)")
        else:
            write_csv_atomic(out / "oof_predictions.csv", oof_table(asm, preds))
        write_csv_atomic(out / "val_predictions.csv", oof_table(asm, preds, tests=("val",)))
        if not t4:
            write_csv_atomic(out / "fold_metrics.csv", fold_metrics(job, asm, preds, thr))
        read_stats = {k: dict(asm[k].read_stats) for k in asm.keys()}
        res = {"job_id": job.id, "status": "done", "round": job.round, "model": job.model, "level": job.level,
               "run": job.run, "repeat": job.repeat, "fold": job.fold, "seed": job.seed, "arm": job.arm,
               "unit": job.unit, "seeds": {"fold_seed": job.fold_seed, "net_seed": job.net_seed,
                                           "rule": "fold seed 100*r+f; network seed fold seed + 1000*k"},
               "cfg": cfg_record(cfg, maps_rec, fitted), "maps": maps_rec,
               "train_module": train_module, "code": code_commit(), "machine": machine or socket.gethostname(),
               "environment": environment(), "split_lock_sha256": pkg.lock_sha, "package": pkg.info(),
               "counts": asm.counts(), "fit_without_windows": asm.extra.get("fit_without_windows", 0),
               "threshold_val90": thr, "preload": bool(preload and asm.fit.preloaded),
               "read_mode": asm.fit.read_mode, "coalesce_gap": asm.fit.coalesce_gap,
               "read_stats": read_stats, "started": started, "finished": now(),
               "minutes": round((time.time() - t0) / 60, 3), "fit_minutes": round(fit_min, 3),
               "resumed": resumed, "foundation": foundation_record(job, fitted, cfg)}
        if t4:
            res["t4"] = {"matching_job": asm.extra["matching_job"], "channels": list(J.T4_CHANNELS),
                         "windows": job.windows_folder, "t4_without_windows": asm.extra["t4_without_windows"],
                         "scored_by_job": False, "pre_start": T4_PRE_START if job.arm == "pre" else None}
        write_json_atomic(out / "results.json", res)              # written last: marks the job finished
        log(f"done in {res['minutes']:.2f} min")
        return "done"
    except Exception as e:
        log(f"FAILED: {type(e).__name__}: {e}")
        with open(out / "log.txt", "a", encoding="utf-8") as fh:
            fh.write(traceback.format_exc())
        if isinstance(e, (J.LockError, J.LeakError)):
            raise
        return "failed"
    finally:
        release(out)


# ------------------------------------------------------------------------------------------------ job lists, units

def my_jobs(jobs_csv, machine) -> list:
    df = pd.read_csv(jobs_csv, dtype=str)
    return df[df.machine == machine].job_id.tolist()


def pool_units(jobs_csv) -> list:
    df = pd.read_csv(jobs_csv, dtype=str)
    return list(dict.fromkeys(df.unit[df.machine == "pool"]))


def _child_cmd(job_id, args) -> list:
    cmd = [sys.executable, "-m", "experiments.epilepsy.run_job", "--job", job_id, "--quiet"]
    for flag in ("data", "results", "train_module", "device", "machine"):
        v = getattr(args, flag, None)
        if v:
            cmd += [f"--{flag.replace('_', '-')}", str(v)]
    if getattr(args, "preload", False):
        cmd.append("--preload")
    for kv in getattr(args, "cfg", None) or []:
        cmd += ["--cfg", kv]
    return cmd


def run_many(job_ids, args, parallel=1) -> dict:
    """Run jobs in order, up to `parallel` at once as separate processes; foundation-model jobs run alone."""
    status = {}
    if parallel <= 1:
        for jid in job_ids:
            status[jid] = run_one(jid, args.data, args.results, args.train_module, args.device, args.machine,
                                  args.preload, parse_cfg(args.cfg), quiet=args.quiet)
        return status
    running = {}
    queue = list(job_ids)
    env = dict(os.environ)
    while queue or running:
        for jid, p in list(running.items()):
            if p.poll() is not None:
                status[jid] = "done" if p.returncode == 0 else f"exit {p.returncode}"   # 0 = done or skipped
                del running[jid]
        if queue:
            nxt = J.parse_job_id(queue[0])
            alone = nxt.model in J.FOUNDATION_MODELS
            fm_running = any(J.parse_job_id(j).model in J.FOUNDATION_MODELS for j in running)
            if (alone and not running) or (not alone and not fm_running and len(running) < parallel):
                jid = queue.pop(0)
                running[jid] = subprocess.Popen(_child_cmd(jid, args), cwd=REPO, env=env)
                continue
        time.sleep(0.5)
    return status


# --- shared pool claims (shared/INTERFACES.md): PCn/units/claims.md, one line per claim: "- <unit>, <PC>, <time>"

def _git(repo, *a, check=True):
    """Pool claims write to the ops repo (commit, pull, push), so they need a working git ($NS_GIT or the PATH):
    reading .git can't replace that. Without one, stop with a clear message."""
    for exe in git_executables():
        try:
            r = subprocess.run([exe, *a], cwd=repo, capture_output=True, text=True, timeout=300)
        except OSError:
            continue
        if check and r.returncode != 0:
            raise RuntimeError(f"git {' '.join(a)} failed: {r.stderr.strip()[:300]}")
        return r
    raise RuntimeError("pool claims need git: put git on the PATH or set NS_GIT to the full path of git.exe")


def read_claims(ops) -> list:
    """All claims of all PCs: [(time, pc, unit, dropped)]."""
    out = []
    for f in sorted(Path(ops).glob("PC*/units/claims.md")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.startswith("- "):
                continue
            parts = [x.strip() for x in line[2:].split(",")]
            if len(parts) >= 3:
                out.append((parts[2], parts[1], parts[0], len(parts) > 3 and parts[3] == "dropped"))
    return out


def owner(claims, unit):
    """Earliest live claim of a unit (time, then PC name): that PC owns it."""
    dropped = {(t, pc, u) for t, pc, u, d in claims if d}
    live = sorted((t, pc) for t, pc, u, d in claims if u == unit and not d and (t, pc, u) not in dropped)
    return live[0][1] if live else None


def _append_and_push(ops, pc, line, msg, tries=3):
    f = Path(ops) / pc / "units" / "claims.md"
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        f.write_text(f"# {pc} pool claims (unit, PC, time)\n\n", encoding="utf-8")
    with open(f, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    _git(ops, "add", str(f.relative_to(ops)))
    _git(ops, "commit", "-q", "-m", msg)
    for _ in range(tries):
        _git(ops, "pull", "--rebase", "-q")
        if _git(ops, "push", "-q", check=False).returncode == 0:
            return
    raise RuntimeError("could not push the claim; check the ops repo by hand")


def claim_next_unit(ops, pc, units, clock=None):
    """Claim the first pool unit nobody owns. Returns the unit this PC now owns, or None if none is left."""
    clock = clock or (lambda: dt.datetime.now(dt.timezone.utc).isoformat(timespec="microseconds"))
    _git(ops, "pull", "--rebase", "-q")
    for unit in units:
        if owner(read_claims(ops), unit) is not None:
            continue
        t = clock()
        _append_and_push(ops, pc, f"- {unit}, {pc}, {t}", f"{pc}: claim pool unit {unit}")
        _git(ops, "pull", "--rebase", "-q")
        if owner(read_claims(ops), unit) == pc:
            return unit
        _append_and_push(ops, pc, f"- {unit}, {pc}, {t}, dropped", f"{pc}: drop claim {unit} (claimed earlier elsewhere)")
    return None


# ------------------------------------------------------------------------------------------------ CLI

def parse_cfg(items):
    out = {}
    for kv in items or []:
        k, v = kv.split("=", 1)
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--job", help="one job ID")
    g.add_argument("--jobs", help="jobs.csv (jobs.make_job_list)")
    ap.add_argument("--machine", default=os.environ.get("NS_MACHINE"), help="this PC's name in jobs.csv, e.g. PC3")
    ap.add_argument("--parallel", type=int, default=1, help="small-model jobs at once (foundation model: always 1)")
    ap.add_argument("--pool", action="store_true", help="after this PC's own jobs, claim shared-pool units")
    ap.add_argument("--ops-repo", default=None, help="ops repo clone (default NS_WORKSPACE/ops/NeuroState_Epilepsy_Ops)")
    ap.add_argument("--data", default=None, help="package folder (default NS_DATA)")
    ap.add_argument("--results", default=None, help="results folder (default NS_RESULTS)")
    ap.add_argument("--train-module", default=TRAIN_MODULE)
    ap.add_argument("--device", default=None)
    ap.add_argument("--preload", action="store_true",
                    help="keep the fit and validation windows (float16) in RAM if they fit with a safety margin")
    ap.add_argument("--read-mode", choices=("mmap", "file"), default=None,
                    help="how PatientSet reads blocks (default NS_READ_MODE or mmap; 'file' is faster on a hard disk)")
    ap.add_argument("--cfg", action="append", help="key=value override of the training settings (recorded)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    if a.read_mode:
        os.environ["NS_READ_MODE"] = a.read_mode          # child processes (--parallel) inherit it
    if a.job:
        st = run_one(a.job, a.data, a.results, a.train_module, a.device, a.machine, a.preload, parse_cfg(a.cfg),
                     quiet=a.quiet)
        return 0 if st in ("done", "skipped") else 1
    if not a.machine:
        ap.error("--jobs needs --machine (or NS_MACHINE)")
    status = run_many(my_jobs(a.jobs, a.machine), a, a.parallel)
    if a.pool:
        ops = a.ops_repo or str(Path(os.environ.get("NS_WORKSPACE", ".")) / "ops" / "NeuroState_Epilepsy_Ops")
        df = pd.read_csv(a.jobs, dtype=str)
        _git(ops, "pull", "--rebase", "-q")
        claims = read_claims(ops)
        for unit in pool_units(a.jobs):                 # units this PC already owns first (resume after a crash)
            if owner(claims, unit) == a.machine:
                status.update(run_many(df.job_id[df.unit == unit].tolist(), a, a.parallel))
        while (unit := claim_next_unit(ops, a.machine, pool_units(a.jobs))) is not None:
            status.update(run_many(df.job_id[df.unit == unit].tolist(), a, a.parallel))
    bad = {k: v for k, v in status.items() if v not in ("done", "skipped")}
    print(f"{len(status)} job(s): {len(status) - len(bad)} done or skipped, {len(bad)} not: {sorted(bad)[:10]}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
