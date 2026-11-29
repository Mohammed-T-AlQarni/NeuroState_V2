"""Shared helpers for Level 0 and the shortcut checks (PC4): job API, split lock, versions, prefixes.

Nothing here prints or writes patient codes; callers keep per-patient files inside NS_RESULTS only.
"""
import hashlib
import importlib
import importlib.util
import json
import os
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from experiments.epilepsy import minutes_report as MR

REPO = Path(__file__).resolve().parents[3]
SFREQ = 128.0
WIN = 512
WIN_PER_MIN = 15                                   # 4-s windows
# secondary analysis (DECISIONS 29 Nov): scores from the first 1, 2, 5, 10 clean minutes; "prob" = all (M) minutes
PREFIXES = {"prob": None, "prob_1m": 1 * WIN_PER_MIN, "prob_2m": 2 * WIN_PER_MIN,
            "prob_5m": 5 * WIN_PER_MIN, "prob_10m": 10 * WIN_PER_MIN}
CH19 = ["FP1", "FP2", "F7", "F3", "FZ", "F4", "F8", "T3", "C3", "CZ", "C4", "T4", "T5", "P3", "PZ", "P4", "T6", "O1", "O2"]


# ------------------------------------------------------------------------------------------------ job API
_API = None


def job_api():
    """(jobs-like module, scoring-like module, source string). PC3's modules when they exist, else the local
    stand-in in tests/_jobs_local.py (ops prompt PC4/01, step 4)."""
    global _API
    if _API is not None:
        return _API
    try:
        jobs = importlib.import_module("experiments.epilepsy.jobs")
        scoring = importlib.import_module("experiments.epilepsy.scoring")
        _API = (jobs, scoring, "PC3 jobs.py + scoring.py")
    except ImportError:
        p = Path(__file__).resolve().parents[1] / "tests" / "_jobs_local.py"
        spec = importlib.util.spec_from_file_location("_ns_jobs_local", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _API = (mod, mod, "local stand-in tests/_jobs_local.py (PC3 jobs.py / scoring.py not in the repo yet)")
    return _API


# ------------------------------------------------------------------------------------------------ package checks
def sha256(path):
    return MR.sha256(path)


def package_info(data) -> dict:
    p = Path(data) / "PACKAGE_INFO.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def is_fake(data) -> bool:
    return bool(package_info(data).get("fake", False))


def check_split_lock(data) -> dict:
    """Real package: LOCK.sha256, every split file and labels.csv must match PC1 checkpoint 04 (minutes_report).
    Fake package: if a LOCK.sha256 exists, every split file must match it; the checkpoint hashes are not pinned."""
    data = Path(data)
    lock = data / "splits" / "LOCK.sha256"
    if is_fake(data):
        if lock.is_file():
            MR.check_lock(data, lock_sha=None, labels_sha=None)
            return {"lock": "fake package, LOCK.sha256 checked", "lock_sha256": sha256(lock)}
        return {"lock": "fake package without LOCK.sha256 (not checked)", "lock_sha256": None}
    MR.check_lock(data)
    return {"lock": "checked against PC1 checkpoint 04", "lock_sha256": sha256(lock)}


def package_fingerprint(data) -> str:
    man = Path(data) / "MANIFEST.sha256"
    return sha256(man)[:12] if man.is_file() else "nomanifest"


# ------------------------------------------------------------------------------------------------ versions
def _ver(pkg):
    try:
        return version(pkg)
    except PackageNotFoundError:
        return None


def code_commit() -> str:
    """HEAD of the NeuroState_V2 checkout: `git` (or $NS_GIT) if available, else read .git directly."""
    for exe in (os.environ.get("NS_GIT"), "git"):
        if not exe:
            continue
        try:
            out = subprocess.run([exe, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20, cwd=REPO)
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    g = REPO / ".git"
    try:
        head = (g / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head
        ref = head.split(" ", 1)[1]
        if (g / ref).is_file():
            return (g / ref).read_text().strip()
        for line in (g / "packed-refs").read_text().splitlines():
            if line.endswith(" " + ref):
                return line.split(" ")[0]
    except OSError:
        pass
    return "unknown"


def env_versions() -> dict:
    """Rule 16: GPU name, driver, CUDA and PyTorch versions in every results.json (Level 0 itself runs on the CPU)."""
    info = {"python": platform.python_version(), "platform": platform.platform(),
            "cpu": platform.processor(), "cpu_count": os.cpu_count(),
            "libraries": {p: _ver(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm",
                                                 "mne", "pycrostates", "torch")}}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001  torch is optional for Level 0
        info.update(torch=None, cuda=None, gpu=None)
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20)
        info["driver"] = out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else None
    except (OSError, subprocess.SubprocessError):
        info["driver"] = None
    return info


def prefix_lengths(n_windows: int) -> dict:
    """Number of windows used for each score column (all, or the first k; fewer if the patient has fewer)."""
    return {name: n_windows if k is None else min(k, n_windows) for name, k in PREFIXES.items()}


def label01(labels) -> np.ndarray:
    return np.array([1 if lb == "epilepsy" else 0 for lb in labels], dtype=int)
