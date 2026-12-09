"""Job IDs, patient assembly and the memory-mapped PatientSet (ops repo shared/INTERFACES.md; PC3 owns this file).

Job IDs (shared/INTERFACES.md, *Job IDs*):
    <round>_<model>_<run>_r<repeat>_f<fold>_s<seed>_<arm>     round scr | conf | t4
    l0_<model>_<run>_r<repeat>_f<fold>                        Level 0 (PC4's runner)
    conf_<l0 model>_<run>_r<repeat>_f<fold>_s<seed>           Level 0 confirmation (7 Dec, PC4/12): a seed, no arm;
                                                              unit conf_l0_r<r>_f<f>_s<k> (PC4's runner, apart from
                                                              the deep units of the same r, f, k)
    t4_<model>_<run>_r0_f<fold>_s<seed>_<arm>                 T4 10-channel copies (DECISIONS 10 Dec): only the
                                                              five versions of T4_VERSIONS, repeat 0 (Level 0 too
                                                              has the arm, `scratch`); units: Job.unit (T4_VERSIONS)
    s1_<model>_s<seed>                                         stage 1 checkpoint (deep models, and labram_ms:
                                                              exploratory, DECISIONS 9 Dec; never used by Study 2)
    <s2round>_<model>_<run>_r<repeat>_f<fold>_s<seed>_<arm>   Study 2 (6 Dec): s2scr | s2conf, labram | labram_ms,
                                                              arm scratch | pre; Study 1 merges ignore them
  optional suffix _rerun<n> (a rerun never reuses a finished job's ID). Anything else is rejected.

Seeds (shared/RULES.md, rule 13): fold seed = 100 * repeat + fold; network seed = fold seed + 1000 * k for seed k
(stage 1: 1000 * k).

assemble(job, data) -> Assembly with PatientSets fit / val / t1 / t2 / t3 (also as assembly["fit"] ...):
    fit  = T1 training folds of the repeat (fold != f) minus the fold's validation patients, plus run_B_extra or
           run_C_extra for runs B / C
    val  = splits/t1_r{r}_f{f}_val.csv
    t1   = TUEP patients in fold f of t1_r{r}.csv
    t2   = splits/t2.csv
    t3   = splits/t3_heldout.csv plus the t3_tuep.csv patients that are in this T1 test fold (as PC4's Level 0)
assemble(t4 job, data) -> T4Assembly with fit / val / t4 (PC4/23, DECISIONS 10 Dec): fit and val exactly as the
matching conf_ job (matching_job) from windows10/; t4 = every Nigeria and Guinea-Bissau patient of labels.csv that has
a windows10 file (one Nigeria patient has no window, PC1/06: counted in extra, never scored).
Before anything the split files are checked against splits/LOCK.sha256 (and, for the real package, LOCK.sha256
itself against the hash locked in PC1 checkpoint 04); after assembly no test patient may be in fit or val.

PatientSet reads windows from NS_DATA by memory-mapping the members of each uncompressed .npz (float16 on disk,
float32 per call), so several jobs on one PC share the operating system's file cache. Hard-disk friendly reading
(PC3, 1 Dec): windows_at() sorts the requested windows and reads them as contiguous blocks (gaps of up to
`coalesce_gap` windows are read through rather than seeking), never one random window at a time; iter_windows()
and preload() walk the patients in file order. Optional, off by default: read_mode="file" reads each block with one
buffered read of the same bytes instead of page faults on the map (same shared file cache; faster on a cold hard
disk), and preload keeps the float16 windows of one job's patients in RAM when they fit under a safety margin
(otherwise the set stays memory-mapped).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import zipfile
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROUNDS = ("scr", "conf", "t4")
RUNS = ("A", "B", "C")
ARMS = ("scratch", "pre")
# 3 Dec 2026: random-initialised control for the foundation model, screening round only (shared/INTERFACES.md).
RAND_ARM = "rand"
DEEP_MODELS = ("eegnet", "deep4", "shallow", "hybrid", "seqcnn", "labram", "cbramod")
FOUNDATION_MODELS = ("labram", "cbramod", "labram_ms")      # labram_ms: Study 2 only (runs alone like labram)
L0_MODELS = ("spectral_lr", "spectral_gbm", "microstates_lr", "microstates_koenig_lr")   # koenig: secondary (5 Dec)
# Study 2 (6 Dec, its own preregistration): LaBraM-MS vs LaBraM rerun on the same units; separate rounds so that
# Study 1 merges never mix them in. No rand arm.
S2_ROUNDS = ("s2scr", "s2conf")
S2_MODELS = ("labram", "labram_ms")
# the stage 1 checkpoint a pre arm starts from (labram_ms: the LaBraM stage 1 backbone, s1_labram_s<k>.pt)
STAGE1_MODEL = {"labram_ms": "labram"}
# stage 1 jobs of models outside DEEP_MODELS: s1_labram_ms_s<k> (exploratory seizure follow-up, DECISIONS 9 Dec). Their
# checkpoints are never a pre arm's start (STAGE1_MODEL above is unchanged) and the job scores nothing (stage1.py).
S1_EXPLORE_MODELS = ("labram_ms",)
# T4, the 10-channel copies (DECISIONS 10 Dec (1), (2), (5); PC4/23): each level's preregistered final setting and
# Study 2's labram_ms; repeat 0, folds 0-4, seeds 0-4. The matching job (same patients, settings, seeds) is the conf_
# job of the same model / run / fold / seed / arm, for labram_ms the s2conf_ job. Units (rule 11): the Study 2 pair
# labram + labram_ms shares one unit per fold x seed (t4_s2_...); every other model has its own (t4_<model>_... ,
# Level 0 t4_l0_...).
T4_VERSIONS = {"spectral_gbm": ("A", "scratch"), "shallow": ("A", "scratch"), "hybrid": ("B", "scratch"),
               "labram": ("A", "pre"), "labram_ms": ("A", "pre")}
T4_PAIR = ("labram", "labram_ms")
T4_GROUPS = ("nigeria", "guinea_bissau")
T4_CHANNELS = ("F7", "F3", "F4", "F8", "T3", "T4", "T5", "T6", "O1", "O2")
N_REPEATS, N_FOLDS, N_SEEDS = 3, 5, 5
LEVEL = {"spectral_lr": 0, "spectral_gbm": 0, "microstates_lr": 0, "microstates_koenig_lr": 0, "eegnet": 1, "deep4": 1, "shallow": 1,
         "hybrid": 2, "seqcnn": 2, "labram": 3, "cbramod": 3, "labram_ms": 3}
# bands a model reads (for preloading only; the model itself asks for what it needs)
MODEL_BANDS = {"hybrid": ("x", "x_ms"), "seqcnn": ("x_ms",), "labram_ms": ("x", "x_ms")}
NEEDS_MAPS = ("hybrid", "seqcnn", "labram_ms")
# windows read through rather than seeking past, per read mode (set from PC3/01 hard-disk measurements)
# cold-cache fake job, 300 real-size patients on PC3's HDD: mmap gap 0 / 8 / 64 = 421 / 705 / 707 windows/s;
# file mode warm epoch gap 0 / 8 / 64 = 1,295 / 2,250 / 4,024 windows/s
DEFAULT_GAP = {"mmap": 8, "file": 64}
WINDOW_S = 4.0
POSITIVE = "epilepsy"

_D = r"(0|[1-9]\d*)"
_RERUN = r"(?:_(rerun[1-9]\d*))?"
_RE_MAIN = re.compile(rf"^({'|'.join(r for r in ROUNDS if r != 't4')})_({'|'.join(DEEP_MODELS)})_({'|'.join(RUNS)})_r{_D}_f{_D}_s{_D}_"
                      rf"({'|'.join(ARMS + (RAND_ARM,))}){_RERUN}$")
_RE_L0 = re.compile(rf"^l0_({'|'.join(L0_MODELS)})_({'|'.join(RUNS)})_r{_D}_f{_D}{_RERUN}$")
_RE_L0_CONF = re.compile(rf"^conf_({'|'.join(L0_MODELS)})_({'|'.join(RUNS)})_r{_D}_f{_D}_s{_D}{_RERUN}$")
_RE_S1 = re.compile(rf"^s1_({'|'.join(DEEP_MODELS + S1_EXPLORE_MODELS)})_s{_D}{_RERUN}$")
_RE_T4 = re.compile(rf"^t4_({'|'.join(T4_VERSIONS)})_({'|'.join(RUNS)})_r{_D}_f{_D}_s{_D}_({'|'.join(ARMS)}){_RERUN}$")
_RE_S2 = re.compile(rf"^({'|'.join(S2_ROUNDS)})_({'|'.join(S2_MODELS)})_({'|'.join(RUNS)})_r{_D}_f{_D}_s{_D}_"
                    rf"({'|'.join(ARMS)}){_RERUN}$")


class JobIdError(ValueError):
    pass


class LockError(RuntimeError):
    """Split files differ from splits/LOCK.sha256: stop, never train."""


class LeakError(AssertionError):
    pass


class MissingWindowsError(RuntimeError):
    """A validation or test patient has no windows file: a locked set would change, so stop (ask the director)."""


JOB_KEYS = ("round", "model", "run", "repeat", "fold", "seed", "arm", "rerun", "job_id")


@dataclass(frozen=True)
class Job:
    round: str
    model: str
    run: str | None = None
    repeat: int | None = None
    fold: int | None = None
    seed: int | None = None
    arm: str | None = None
    rerun: str | None = None

    @property
    def id(self) -> str:
        return build_job_id(self)

    @property
    def fold_seed(self) -> int | None:
        return None if self.repeat is None else 100 * self.repeat + self.fold

    @property
    def net_seed(self) -> int | None:
        if self.seed is None:
            return None
        return 1000 * self.seed + (self.fold_seed or 0)

    @property
    def unit(self) -> str:
        """Unit = fold x repeat x seed with every compared version (rule 11)."""
        if self.round == "s1":
            return f"s1_s{self.seed}"
        if self.round == "l0":
            return f"l0_r{self.repeat}_f{self.fold}"
        if self.round == "t4" and LEVEL.get(self.model) != 0:      # DECISIONS 10 Dec (5)
            tag = "s2" if self.model in T4_PAIR else self.model
            return f"t4_{tag}_r{self.repeat}_f{self.fold}_s{self.seed}"
        if LEVEL.get(self.model) == 0:                    # Level 0 confirmation: PC4's own unit (7 Dec)
            return f"{self.round}_l0_r{self.repeat}_f{self.fold}_s{self.seed}"
        return f"{self.round}_r{self.repeat}_f{self.fold}_s{self.seed}"

    @property
    def level(self) -> int:
        return LEVEL[self.model]

    @property
    def channels(self) -> int:
        return 10 if self.round == "t4" else 19

    @property
    def windows_folder(self) -> str:
        return "windows10" if self.round == "t4" else "windows19"

    # Read-only mapping access with the keys of the dict that PC4's stand-in returned
    # (tests/_jobs_local.py), so level0/ and checks/ work unchanged: job["model"], job.get("seed").
    def __getitem__(self, key: str):
        if key not in JOB_KEYS:
            raise KeyError(key)
        return self.id if key == "job_id" else getattr(self, key)

    def get(self, key: str, default=None):
        return self[key] if key in JOB_KEYS else default

    def keys(self):
        return list(JOB_KEYS)


def _check_ranges(job: Job, text: str):
    if job.repeat is not None and not 0 <= job.repeat < N_REPEATS:
        raise JobIdError(f"repeat out of range (0-{N_REPEATS - 1}): {text}")
    if job.fold is not None and not 0 <= job.fold < N_FOLDS:
        raise JobIdError(f"fold out of range (0-{N_FOLDS - 1}): {text}")
    if job.seed is not None and not 0 <= job.seed < N_SEEDS:
        raise JobIdError(f"seed out of range (0-{N_SEEDS - 1}): {text}")


def parse_job_id(text: str) -> Job:
    """Job ID -> Job. Raises JobIdError for anything that is not exactly one of the formats above."""
    if not isinstance(text, str):
        raise JobIdError(f"job ID must be a string: {text!r}")
    m = _RE_MAIN.match(text)
    if m:
        rnd, model, run, r, f, s, arm, rerun = m.groups()
        job = Job(rnd, model, run, int(r), int(f), int(s), arm, rerun)
        if arm == RAND_ARM and not (rnd == "scr" and model in FOUNDATION_MODELS):
            raise JobIdError(f"arm 'rand' exists only for {'/'.join(FOUNDATION_MODELS)} in the scr round: {text!r}")
    elif (m := _RE_L0.match(text)):
        model, run, r, f, rerun = m.groups()
        job = Job("l0", model, run, int(r), int(f), rerun=rerun)
    elif (m := _RE_L0_CONF.match(text)):
        model, run, r, f, s, rerun = m.groups()
        job = Job("conf", model, run, int(r), int(f), int(s), rerun=rerun)
    elif (m := _RE_S1.match(text)):
        model, s, rerun = m.groups()
        job = Job("s1", model, seed=int(s), rerun=rerun)
    elif (m := _RE_T4.match(text)):
        model, run, r, f, s, arm, rerun = m.groups()
        job = Job("t4", model, run, int(r), int(f), int(s), arm, rerun)
        if (run, arm) != T4_VERSIONS[model] or job.repeat != 0:
            raise JobIdError(f"t4 has only {model} {' '.join(T4_VERSIONS[model])}, repeat 0 (DECISIONS 10 Dec): {text!r}")
    elif (m := _RE_S2.match(text)):
        rnd, model, run, r, f, s, arm, rerun = m.groups()
        job = Job(rnd, model, run, int(r), int(f), int(s), arm, rerun)
    else:
        raise JobIdError(f"not a valid job ID: {text!r}")
    _check_ranges(job, text)
    return job


def build_job_id(job: Job | None = None, **kw) -> str:
    """Job (or round=, model=, ... keywords) -> job ID; the result always parses back to the same Job."""
    j = job if job is not None else Job(**kw)
    suffix = f"_{j.rerun}" if j.rerun else ""
    if j.round == "s1":
        text = f"s1_{j.model}_s{j.seed}{suffix}"
    elif j.round == "l0":
        text = f"l0_{j.model}_{j.run}_r{j.repeat}_f{j.fold}{suffix}"
    elif LEVEL.get(j.model) == 0 and j.round != "t4":
        text = f"{j.round}_{j.model}_{j.run}_r{j.repeat}_f{j.fold}_s{j.seed}{suffix}"
    else:
        text = f"{j.round}_{j.model}_{j.run}_r{j.repeat}_f{j.fold}_s{j.seed}_{j.arm}{suffix}"
    if parse_job_id(text) != j:
        raise JobIdError(f"job does not round-trip: {j}")
    return text


# ----------------------------------------------------------------------------------------------- package and lock

def sha256(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _locked_lock_hash():
    """Hash of splits/LOCK.sha256 locked in PC1 checkpoint 04 (from package.LOCKED, PC1's file)."""
    try:
        from experiments.epilepsy.package import LOCKED
        return LOCKED.get("splits/LOCK.sha256")
    except Exception:  # pragma: no cover - package.py imports preprocessing libraries
        return "576f979556c24cf2554b748569f7970df2ae692bf5f3563e8e5efd1b91ae08d9"


def verify_split_lock(data, expected_lock_sha=None) -> str:
    """Check every split file against splits/LOCK.sha256 and return the hash of LOCK.sha256.

    expected_lock_sha: the hash LOCK.sha256 itself must have. Default: the hash locked in PC1 checkpoint 04 for the
    real package; not checked for a fake package (PACKAGE_INFO.json "fake": true)."""
    data = Path(data)
    lock = data / "splits" / "LOCK.sha256"
    if not lock.is_file():
        raise LockError(f"missing {lock}: split files must be locked before any job runs")
    lock_sha = sha256(lock)
    if expected_lock_sha is None and not _is_fake(data):
        expected_lock_sha = _locked_lock_hash()
    if expected_lock_sha and lock_sha != expected_lock_sha:
        raise LockError(f"splits/LOCK.sha256 is not the locked version ({lock_sha[:12]} != {expected_lock_sha[:12]})")
    listed = set()
    for line in lock.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        p = data / "splits" / name
        if not p.is_file():
            raise LockError(f"split file listed in LOCK.sha256 is missing: {name}")
        if sha256(p) != digest:
            raise LockError(f"split file changed since the lock: {name}")
        listed.add(name)
    others = sorted(p.name for p in (data / "splits").iterdir() if p.name not in listed | {"LOCK.sha256"})
    if others:
        raise LockError(f"splits/ holds {len(others)} file(s) not in LOCK.sha256: {others[:3]}")
    return lock_sha


def write_lock(splits_dir) -> Path:
    """Write splits/LOCK.sha256 for a FAKE package (tests, timing). The real lock is PC1's (checkpoint 04)."""
    d = Path(splits_dir)
    if (d / "LOCK.sha256").exists():
        raise LockError(f"{d} is already locked")
    if not _is_fake(d.parent):
        raise LockError("write_lock is for fake packages only")
    lines = [f"{sha256(p)}  {p.name}" for p in sorted(d.glob("*.csv"))]
    (d / "LOCK.sha256").write_text("\n".join(lines) + "\n", newline="\n")
    return d / "LOCK.sha256"


def _is_fake(data: Path) -> bool:
    try:
        return bool(json.loads((Path(data) / "PACKAGE_INFO.json").read_text()).get("fake", False))
    except (OSError, ValueError):
        return False


class Package:
    """The data package folder (NS_DATA): labels, groups, split files. Verifies the split lock once."""

    def __init__(self, root=None, verify=True, expected_lock_sha=None):
        root = root or os.environ.get("NS_DATA")
        if not root:
            raise SystemExit("NS_DATA is not set and no data folder given")
        self.root = Path(root)
        self.lock_sha = verify_split_lock(self.root, expected_lock_sha) if verify else None
        lab = pd.read_csv(self.root / "labels.csv", dtype=str)
        self.label = dict(zip(lab.pid, lab.label))
        self.group = dict(zip(lab.pid, lab.group))
        self._splits = {}

    @property
    def fake(self) -> bool:
        return _is_fake(self.root)

    def split(self, name) -> pd.DataFrame:
        if name not in self._splits:
            self._splits[name] = pd.read_csv(self.root / "splits" / f"{name}.csv", dtype={"pid": str})
        return self._splits[name]

    def info(self) -> dict:
        p = self.root / "PACKAGE_INFO.json"
        m = self.root / "MANIFEST.sha256"
        return {"package_info_sha256": sha256(p) if p.is_file() else None,
                "manifest_sha256": sha256(m) if m.is_file() else None, "fake": self.fake}

    def patient_set(self, pids, folder="windows19", name="", **kw) -> "PatientSet":
        pids = list(pids)
        missing = [p for p in pids if p not in self.label]
        if missing:
            raise KeyError(f"{len(missing)} patient(s) not in labels.csv (set {name})")
        return PatientSet(pids, [int(self.label[p] == POSITIVE) for p in pids], [self.group[p] for p in pids],
                          self.root, folder=folder, name=name, label_text=[self.label[p] for p in pids], **kw)


# ----------------------------------------------------------------------------------------------- PatientSet

def _npz_members(path) -> dict:
    """Memory-map every member of an uncompressed .npz (np.savez): {key: np.memmap}. A compressed member is loaded."""
    out = {}
    with zipfile.ZipFile(path) as zf, open(path, "rb") as fh:
        for info in zf.infolist():
            key = info.filename[:-4] if info.filename.endswith(".npy") else info.filename
            if info.compress_type != zipfile.ZIP_STORED:
                out[key] = np.load(path)[key]
                continue
            fh.seek(info.header_offset)
            hdr = fh.read(30)
            if hdr[:4] != b"PK\x03\x04":
                raise ValueError(f"bad zip local header in {path}")
            n_name, n_extra = struct.unpack("<HH", hdr[26:30])
            fh.seek(info.header_offset + 30 + n_name + n_extra)
            version = np.lib.format.read_magic(fh)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(fh)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(fh)
            else:
                raise ValueError(f".npy format {version} not supported for memory mapping: {path}")
            offset = fh.tell()
            if dtype.hasobject:
                raise ValueError(f"object arrays are not allowed: {path}")
            if int(np.prod(shape)) == 0:
                out[key] = np.empty(shape, dtype)
            else:
                out[key] = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape,
                                     order="F" if fortran else "C")
    return out


def _blocks(sorted_idx: np.ndarray, gap: int):
    """Split sorted window indices into contiguous read blocks [(lo, hi_exclusive, positions)]."""
    if len(sorted_idx) == 0:
        return []
    cut = np.flatnonzero(np.diff(sorted_idx) > gap + 1) + 1
    out, start = [], 0
    for end in list(cut) + [len(sorted_idx)]:
        out.append((int(sorted_idx[start]), int(sorted_idx[end - 1]) + 1, slice(start, end)))
        start = end
    return out


def default_ram_budget(margin_gb: float | None = None, max_frac: float = 0.5) -> int:
    """Bytes a job may preload: available RAM minus a safety margin (default max(4 GB, 25% of total RAM)), and never
    more than `max_frac` of total RAM. On PC3 (15.9 GB) that is at most about 7.9 GB, and less when RAM is in use."""
    import psutil
    vm = psutil.virtual_memory()
    margin = int((margin_gb if margin_gb is not None else max(4.0, 0.25 * vm.total / 2**30)) * 2**30)
    return max(0, min(vm.available - margin, int(max_frac * vm.total)))


class PatientSet:
    """A list of patients and a lazy, memory-mapped loader of their windows (shared/INTERFACES.md).

    .pids, .labels (np.int64, 1 = epilepsy), .windows(pid, band) -> float32 [n, C, 512], .group(pid),
    .windows_at(pid, idx, band) -> float32 [len(idx), C, 512] (only those windows, in the order given).
    Extras: n_windows, start_s, clip_frac, label, path, file_order, iter_windows, first_minutes, subset, preload."""

    def __init__(self, pids, labels, groups, root, folder="windows19", name="", max_windows=None,
                 coalesce_gap=None, cache_size=512, preload=False, preload_bands=("x",), ram_budget=None,
                 read_mode=None, label_text=None):
        """read_mode "mmap" (default, shared/INTERFACES.md): blocks are sliced from the memory map.
        "file": each contiguous block is read from the same bytes of the .npz with one buffered read (still the
        operating system's shared file cache; on a cold hard disk much faster than page faults, PC3/01).
        Defaults can be set per PC with NS_READ_MODE and NS_COALESCE_GAP."""
        self.pids = list(pids)
        self.labels = np.asarray(labels, dtype=np.int64)
        if len(self.labels) != len(self.pids):
            raise ValueError("pids and labels differ in length")
        self._group = dict(zip(self.pids, groups))
        self._label = dict(zip(self.pids, self.labels.tolist()))
        # The label as written in labels.csv (e.g. "epilepsy", "no_epilepsy", "normal_eeg"), if given.
        self._label_text = None if label_text is None else dict(zip(self.pids, label_text))
        self.root, self.folder, self.name = Path(root), folder, name
        self.max_windows = max_windows
        self.read_mode = read_mode or os.environ.get("NS_READ_MODE", "mmap")
        if self.read_mode not in ("mmap", "file"):
            raise ValueError(f"read_mode must be 'mmap' or 'file', not {self.read_mode!r}")
        if coalesce_gap is None:
            coalesce_gap = int(os.environ.get("NS_COALESCE_GAP", DEFAULT_GAP[self.read_mode]))
        self.coalesce_gap = int(coalesce_gap)
        self._cache: OrderedDict = OrderedDict()
        self._cache_size = cache_size
        self._ram: dict = {}           # pid -> {band: float16 ndarray} when preloaded
        self.preloaded = False
        self.read_stats = {"calls": 0, "blocks": 0, "windows": 0, "windows_read": 0}
        if preload:
            self.preload(preload_bands, ram_budget)

    def __len__(self):
        return len(self.pids)

    def __repr__(self):
        return f"PatientSet({self.name!r}, {len(self)} patients, {self.folder})"

    def group(self, pid) -> str:
        return self._group[pid]

    def label(self, pid) -> int:
        return self._label[pid]

    def label_str(self, pid) -> str:
        """The labels.csv label of a patient (as PC4's stand-in returned it). Sets built by Package carry it."""
        if self._label_text is None:
            raise ValueError("this PatientSet was built without label text (use Package.patient_set / assemble)")
        return self._label_text[pid]

    def path(self, pid) -> Path:
        return self.root / self.folder / self._group[pid] / f"{pid}.npz"

    def file_order(self, pids=None) -> list:
        """Patients sorted by file path (folder, group, pid): the order to walk them on a hard disk."""
        pids = self.pids if pids is None else pids
        return sorted(pids, key=lambda p: (self._group[p], p))

    # -- raw access
    def _arrays(self, pid) -> dict:
        a = self._cache.get(pid)
        if a is None:
            a = _npz_members(self.path(pid))
            missing = {"x", "x_ms", "start_s", "clip_frac"} - set(a)
            if missing:
                raise KeyError(f"window file of a patient in set {self.name!r} lacks key(s) {sorted(missing)}")
            self._cache[pid] = a
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(pid)
        return a

    def _band(self, pid, band):
        if band not in ("x", "x_ms"):
            raise ValueError(f"band must be 'x' or 'x_ms', not {band!r}")
        ram = self._ram.get(pid)
        if ram is not None and band in ram:
            return ram[band]
        return self._arrays(pid)[band]

    def _block(self, pid, band, lo, hi, force_file=False) -> np.ndarray:
        """Windows lo:hi of one band as stored (float16): one contiguous read."""
        ram = self._ram.get(pid)
        if ram is not None and band in ram:
            return ram[band][lo:hi]
        a = self._band(pid, band)
        if (self.read_mode == "file" or force_file) and isinstance(a, np.memmap) and hi > lo:
            row = int(np.prod(a.shape[1:])) * a.dtype.itemsize
            out = np.empty((hi - lo,) + a.shape[1:], dtype=a.dtype)
            buf = memoryview(out).cast("B")
            with open(a.filename, "rb", buffering=0) as fh:
                fh.seek(a.offset + lo * row)
                got = 0
                while got < len(buf):
                    k = fh.readinto(buf[got:])
                    if not k:
                        raise IOError(f"short read in a window file of set {self.name!r}")
                    got += k
            return out
        return np.asarray(a[lo:hi])

    def n_windows(self, pid) -> int:
        n = len(self._arrays(pid)["start_s"])
        return n if self.max_windows is None else min(n, self.max_windows)

    def start_s(self, pid) -> np.ndarray:
        return np.asarray(self._arrays(pid)["start_s"][: self.n_windows(pid)], dtype=np.float32)

    def clip_frac(self, pid) -> np.ndarray:
        return np.asarray(self._arrays(pid)["clip_frac"][: self.n_windows(pid)], dtype=np.float32)

    def windows(self, pid, band="x") -> np.ndarray:
        """All windows of a patient (up to max_windows), one contiguous read, float32."""
        n = self.n_windows(pid)
        w = self._block(pid, band, 0, n)
        self.read_stats["calls"] += 1
        self.read_stats["blocks"] += 1
        self.read_stats["windows"] += n
        self.read_stats["windows_read"] += n
        return w.astype(np.float32)

    def windows_at(self, pid, idx, band="x") -> np.ndarray:
        """Only the given windows (any order, repeats allowed), float32, in the order given. Reads the sorted
        indices as contiguous blocks; gaps of up to coalesce_gap windows are read through instead of seeking."""
        idx = np.asarray(idx, dtype=np.int64).ravel()
        n = self.n_windows(pid)
        a = self._band(pid, band)
        if len(idx) and (idx.min() < 0 or idx.max() >= n):
            raise IndexError(f"window index out of range (patient has {n} windows in set {self.name!r})")
        order = np.argsort(idx, kind="stable")
        sidx = idx[order]
        out = np.empty((len(idx),) + a.shape[1:], dtype=np.float32)
        blocks = _blocks(sidx, self.coalesce_gap)
        for lo, hi, pos in blocks:
            chunk = self._block(pid, band, lo, hi)         # one contiguous read (float16)
            out[order[pos]] = chunk[sidx[pos] - lo]
            self.read_stats["windows_read"] += hi - lo
        self.read_stats["calls"] += 1
        self.read_stats["blocks"] += len(blocks)
        self.read_stats["windows"] += len(idx)
        return out

    def iter_windows(self, band="x", pids=None, chunk=256):
        """Yield (pid, float32 windows) for every patient in file order, reading each in contiguous chunks."""
        for pid in self.file_order(pids):
            n = self.n_windows(pid)
            parts = [self._block(pid, band, i, min(i + chunk, n)).astype(np.float32) for i in range(0, n, chunk)]
            yield pid, (np.concatenate(parts) if parts else
                        np.empty((0,) + self._band(pid, band).shape[1:], np.float32))

    # -- views
    def subset(self, pids, name=None) -> "PatientSet":
        pids = list(pids)
        s = PatientSet(pids, [self._label[p] for p in pids], [self._group[p] for p in pids], self.root,
                       folder=self.folder, name=name or self.name, max_windows=self.max_windows,
                       coalesce_gap=self.coalesce_gap, cache_size=self._cache_size, read_mode=self.read_mode,
                       label_text=None if self._label_text is None else [self._label_text[p] for p in pids])
        s._ram = {p: self._ram[p] for p in pids if p in self._ram}
        s.preloaded = self.preloaded and len(s._ram) == len(pids)
        return s

    def first_minutes(self, minutes: float) -> "PatientSet":
        """View that sees only each patient's first `minutes` clean minutes (the first minutes*60/4 windows in
        stored order), for prob_1m ... prob_10m (secondary analysis, 29 Nov)."""
        s = self.subset(self.pids, name=f"{self.name}_first{minutes:g}m")
        k = int(round(minutes * 60 / WINDOW_S))
        s.max_windows = k if self.max_windows is None else min(k, self.max_windows)
        return s

    # -- RAM preload (optional, off by default)
    def bytes_needed(self, bands=("x",)) -> int:
        total = 0
        for pid in self.pids:
            arrs = self._arrays(pid)
            for b in bands:
                a = arrs[b]
                total += self.n_windows(pid) * int(np.prod(a.shape[1:])) * a.dtype.itemsize
        return total

    def preload(self, bands=("x",), ram_budget=None) -> bool:
        """Copy this set's float16 windows into RAM (file order, contiguous reads) if they fit in ram_budget bytes
        (default: default_ram_budget()). Returns False and stays memory-mapped if they don't fit."""
        return preload_sets([self], bands, ram_budget)

    def drop_preload(self):
        self._ram.clear()
        self.preloaded = False


def preload_sets(sets, bands=("x",), ram_budget=None) -> bool:
    """Preload several sets of one job together (shared budget). All-or-nothing; False = stays memory-mapped."""
    need = sum(s.bytes_needed(bands) for s in sets if not s.preloaded)
    budget = default_ram_budget() if ram_budget is None else int(ram_budget)
    if need > budget:
        return False
    for s in sets:
        for pid in s.file_order():
            n = s.n_windows(pid)
            # float16 copy, one sequential buffered read per band (faster than page faults on a hard disk)
            s._ram[pid] = {b: s._block(pid, b, 0, n, force_file=True) for b in bands}
        s.preloaded = True
    return True


# ----------------------------------------------------------------------------------------------- assembly

@dataclass
class Assembly:
    job: Job
    fit: PatientSet
    val: PatientSet
    t1: PatientSet
    t2: PatientSet
    t3: PatientSet
    lock_sha: str | None = None
    extra: dict = field(default_factory=dict)

    def __getitem__(self, key):
        return getattr(self, key)

    def keys(self):
        return ["fit", "val", "t1", "t2", "t3"]

    # Mapping-style iteration as in PC4's stand-in (assemble returned a dict of PatientSets).
    def items(self):
        return [(k, self[k]) for k in self.keys()]

    def values(self):
        return [self[k] for k in self.keys()]

    def sets(self) -> dict:
        return {k: self[k] for k in self.keys()}

    def counts(self) -> dict:
        out = {}
        for k in self.keys():
            s = self[k]
            out[k] = {"n": len(s), "n_epilepsy": int(s.labels.sum()), "n_other": int(len(s) - s.labels.sum())}
        return out


@dataclass
class T4Assembly:
    """fit / val / t4 of a t4 job (PC4/23). t4: the external patients with a windows10 file."""
    job: Job
    fit: PatientSet
    val: PatientSet
    t4: PatientSet
    lock_sha: str | None = None
    extra: dict = field(default_factory=dict)

    def __getitem__(self, key):
        return getattr(self, key)

    def keys(self):
        return ["fit", "val", "t4"]

    def items(self):
        return [(k, self[k]) for k in self.keys()]

    def values(self):
        return [self[k] for k in self.keys()]

    def sets(self) -> dict:
        return {k: self[k] for k in self.keys()}

    counts = Assembly.counts


def matching_job(job) -> Job:
    """The job whose patients, settings and seeds a t4 job copies (DECISIONS 10 Dec (2)): conf_ of the same model,
    run, repeat, fold, seed and arm (Level 0: no arm); labram_ms: the Study 2 s2conf_ job."""
    job = parse_job_id(job) if isinstance(job, str) else job
    if job.round != "t4":
        raise ValueError(f"{job.id} is not a t4 job")
    if LEVEL[job.model] == 0:
        return Job("conf", job.model, job.run, job.repeat, job.fold, job.seed)
    return Job("s2conf" if job.model in S2_MODELS and job.model not in DEEP_MODELS else "conf", job.model, job.run,
               job.repeat, job.fold, job.seed, job.arm)


def t4_patients(pkg) -> tuple:
    """(sorted T4 patients with a windows10 file, sorted T4 patients without one): Nigeria and Guinea-Bissau."""
    pkg = pkg if isinstance(pkg, Package) else Package(pkg)
    allp = sorted(p for p, g in pkg.group.items() if g in T4_GROUPS)
    has = [p for p in allp if (pkg.root / "windows10" / pkg.group[p] / f"{p}.npz").is_file()]
    return has, sorted(set(allp) - set(has))


def _fit_val_pids(job, pkg) -> tuple:
    """(fit, val, t1 test-fold) patient lists of a T1 job (fit before dropping patients without windows)."""
    t1all = pkg.split(f"t1_r{job.repeat}")
    val_pids = pkg.split(f"t1_r{job.repeat}_f{job.fold}_val").pid.tolist()
    t1_pids = t1all.pid[t1all.fold == job.fold].tolist()
    train_folds = t1all.pid[t1all.fold != job.fold].tolist()
    vset = set(val_pids)
    fit = [p for p in train_folds if p not in vset]
    if job.run in ("B", "C"):
        fit += pkg.split(f"run_{job.run}_extra").pid.tolist()
    return fit, val_pids, t1_pids


def assemble_t4(job, data, **set_kw) -> T4Assembly:
    """fit / val of the matching conf_ job read from windows10/, plus the T4 set (module docstring)."""
    job = parse_job_id(job) if isinstance(job, str) else job
    pkg = data if isinstance(data, Package) else Package(data)
    fit, val_pids, t1_pids = _fit_val_pids(job, pkg)
    t4, t4_without = t4_patients(pkg)
    t1set = set(t1_pids)          # the T1-T3 test sets of the matching job, as in assemble()
    tests = t1set | set(pkg.split("t2").pid) | set(pkg.split("t3_heldout").pid) |         {p for p in pkg.split("t3_tuep").pid if p in t1set}
    if tests & (set(fit) | set(val_pids)):
        raise LeakError(f"T1-T3 test patient(s) in the fit or val set of {job.id}")
    tuh = set(pkg.split(f"t1_r{job.repeat}").pid) | tests | set(fit) | set(val_pids)
    if set(t4) & tuh:
        raise LeakError(f"T4 patient(s) in a TUH set of {job.id}")
    if set(val_pids) & set(fit) or len(set(fit)) != len(fit):
        raise LeakError(f"validation or duplicate patients in the fit set of {job.id}")
    folder = job.windows_folder
    has_windows = lambda p: (pkg.root / folder / pkg.group[p] / f"{p}.npz").is_file()
    fit_without = [p for p in fit if not has_windows(p)]
    fit = [p for p in fit if has_windows(p)]
    n = sum(not has_windows(p) for p in set(val_pids))
    if n:
        raise MissingWindowsError(f"{n} val patient(s) of {job.id} have no windows file in {folder}/")
    if not t4:
        raise MissingWindowsError(f"no T4 patient has a windows file in {folder}/")
    mk = lambda pids, nm: pkg.patient_set(sorted(pids), folder=folder, name=nm, **set_kw)
    return T4Assembly(job, mk(fit, "fit"), mk(val_pids, "val"), mk(t4, "t4"), lock_sha=pkg.lock_sha,
                      extra={"fit_without_windows": len(fit_without), "t4_without_windows": len(t4_without),
                             "matching_job": matching_job(job).id})


def assemble(job, data, **set_kw) -> Assembly:
    """Job (or job ID) + package (Package or folder) -> fit / val / t1 / t2 / t3 PatientSets. See module docstring.
    A t4 job gets a T4Assembly (fit / val / t4) instead."""
    job = parse_job_id(job) if isinstance(job, str) else job
    if job.round == "s1":
        raise ValueError("stage 1 jobs use the TUSZ seizure windows (PC1's stage1.py), not assemble()")
    if job.round == "t4":
        return assemble_t4(job, data, **set_kw)
    pkg = data if isinstance(data, Package) else Package(data)
    fit, val_pids, t1_pids = _fit_val_pids(job, pkg)
    vset = set(val_pids)
    t2 = pkg.split("t2").pid.tolist()
    t1set = set(t1_pids)
    t3 = pkg.split("t3_heldout").pid.tolist() + [p for p in pkg.split("t3_tuep").pid if p in t1set]

    tests = set(t1_pids) | set(t2) | set(t3) | set(pkg.split("t3_heldout").pid)
    for nm, lst in (("fit", fit), ("val", val_pids)):
        bad = tests & set(lst)
        if bad:
            raise LeakError(f"{len(bad)} test patient(s) in the {nm} set of {job.id}")
    if vset & set(fit):
        raise LeakError(f"validation patient(s) in the fit set of {job.id}")
    if len(set(fit)) != len(fit):
        raise LeakError(f"duplicate patients in the fit set of {job.id}")

    folder = job.windows_folder
    # Patients with no clean window have no windows file (PC1 checkpoint 06: 3 tusz_y patients, all in the
    # run B / C extras). They can't be trained on, so they leave the fit set and the count is reported. A
    # validation or test patient without windows would change a locked set: stop instead.
    has_windows = lambda p: (pkg.root / folder / pkg.group[p] / f"{p}.npz").is_file()
    fit_without = [p for p in fit if not has_windows(p)]
    fit = [p for p in fit if has_windows(p)]
    for nm, lst in (("val", val_pids), ("t1", t1_pids), ("t2", t2), ("t3", t3)):
        n = sum(not has_windows(p) for p in set(lst))
        if n:
            raise MissingWindowsError(f"{n} {nm} patient(s) of {job.id} have no windows file in {folder}/")
    mk = lambda pids, nm: pkg.patient_set(sorted(pids), folder=folder, name=nm, **set_kw)
    return Assembly(job, mk(fit, "fit"), mk(val_pids, "val"), mk(t1_pids, "t1"), mk(t2, "t2"),
                    mk(sorted(set(t3)), "t3"), lock_sha=pkg.lock_sha,
                    extra={"fit_without_windows": len(fit_without)})


# ----------------------------------------------------------------------------------------------- microstate maps

def fold_maps_with_record(job, fit_set: PatientSet, fitter=None):
    """Microstate maps (4 x C, float32) for hybrid / seqcnn, and the record for results.json.

    5 Dec (DECISIONS "Study template final"; PC4/04, one-off ownership exception): the ONE study template, the same
    maps for every fold, run and model, loaded with study_template.load_template(sha256=TEMPLATE_SHA256). A missing
    file or one with another SHA-256 raises, so the job stops. No map is fitted per fold and nothing is cached.
    `fitter(fit_set, seed)` is a stand-in for tests on a FAKE package only; a real package refuses it."""
    job = parse_job_id(job) if isinstance(job, str) else job
    if fitter is not None:
        if not _is_fake(fit_set.root):
            raise ValueError("a map fitter stand-in is for fake packages only: real jobs use the study template")
        out = fitter(fit_set, job.fold_seed)
        maps = np.asarray(out[0] if isinstance(out, tuple) else out, dtype=np.float32)
        return maps, {"source": "stand-in fitter (fake package, tests only)", "sha256": None}
    from experiments.epilepsy import study_template as ST
    path = ST.default_path()
    if job.channels == 10:                       # t4 (DECISIONS 10 Dec (3)): the template restricted to 10 channels
        maps, rec = ST.load_template10(path)
        return np.asarray(maps, dtype=np.float32), {**rec, "backfit": "every sample of x_ms (argmax |r|, no smoothing)"}
    maps = np.asarray(ST.load_template(path, sha256=ST.TEMPLATE_SHA256), dtype=np.float32)
    return maps, {"source": "study template", "file": path.name, "sha256": ST.TEMPLATE_SHA256,
                  "backfit": "every sample of x_ms (argmax |r|, no smoothing)"}


def fold_maps(job, fit_set: PatientSet, fitter=None, cache_dir=None):
    """The maps only (see fold_maps_with_record). `cache_dir` is ignored since 5 Dec (no per-fold fit to cache)."""
    return fold_maps_with_record(job, fit_set, fitter)[0]


def _pc4_map_fitter():
    try:
        from experiments.epilepsy.level0 import microstate_lr as ms   # PC4 (not on NeuroState_V2 yet, 1 Dec)
    except ImportError as e:
        raise RuntimeError("PC4's map fitting (level0/microstate_lr.py) is not on NeuroState_V2 yet; "
                           "hybrid / seqcnn jobs need it") from e
    for name in ("fit_fold_maps", "fit_maps_for_patients", "fit_maps"):
        if hasattr(ms, name):
            return getattr(ms, name)
    raise RuntimeError("level0.microstate_lr has no map-fitting function with a known name")


# ----------------------------------------------------------------------------------------------- job lists

JOB_COLS = ["priority", "job_id", "unit", "round", "level", "model", "run", "repeat", "fold", "seed", "arm",
            "fold_seed", "net_seed", "machine"]


def read_assignment(assignment) -> dict:
    """unit -> machine. A dict, or a CSV with columns unit, machine (machine 'pool' = shared pool). File order =
    priority (the director lists the longest units first)."""
    if isinstance(assignment, dict):
        return dict(assignment)
    df = pd.read_csv(assignment, dtype=str)
    if list(df.columns[:2]) != ["unit", "machine"]:
        raise ValueError("assignment file needs columns unit, machine")
    if df.unit.duplicated().any():
        raise ValueError("a unit is assigned twice")
    return dict(zip(df.unit, df.machine))


def make_job_list(round, models, runs, repeats, folds, seeds=(0,), arms=ARMS, assignment=None, out=None):
    """All jobs of a round, grouped by unit (all compared versions of a unit together), in assignment order.
    Writes jobs.csv to `out` if given. Every unit must be assigned (a machine name or 'pool')."""
    if round not in ROUNDS + ("l0",) + S2_ROUNDS:
        raise ValueError(f"unknown round {round!r}")
    if round in S2_ROUNDS and (set(models) - set(S2_MODELS) or RAND_ARM in arms):
        raise ValueError(f"Study 2 rounds take only {S2_MODELS} and arms {ARMS}")
    if round == "t4":                    # only the five versions of DECISIONS 10 Dec, repeat 0 (or t4_job_list)
        bad = [m for m in models if m not in T4_VERSIONS] + [r for r in repeats if r != 0]
        if bad or any((run, a) != T4_VERSIONS[m] for m in models for run in runs for a in arms):
            raise ValueError(f"t4 has only {T4_VERSIONS}, repeat 0 (DECISIONS 10 Dec): use t4_job_list()")
    amap = read_assignment(assignment) if assignment is not None else {}
    units = []
    for r in repeats:
        for f in folds:
            for k in ([None] if round == "l0" else seeds):
                units.append((r, f, k))
    rows = []
    for r, f, k in units:
        for model in models:
            for run in runs:
                model_arms = list(arms)
                if round == "scr" and model in FOUNDATION_MODELS and RAND_ARM not in model_arms:
                    model_arms.append(RAND_ARM)          # the rand control belongs to every screening unit (3 Dec)
                for arm in ([None] if round == "l0" or (LEVEL[model] == 0 and round != "t4") else model_arms):
                    if arm == RAND_ARM and not (round == "scr" and model in FOUNDATION_MODELS):
                        continue
                    j = Job(round, model, run, r, f, k, arm)
                    jid = build_job_id(j)
                    if j.unit not in amap and assignment is not None:
                        raise ValueError(f"unit {j.unit} has no machine in the assignment")
                    rows.append({"job_id": jid, "unit": j.unit, "round": round, "level": j.level, "model": model,
                                 "run": run, "repeat": r, "fold": f, "seed": k, "arm": arm,
                                 "fold_seed": j.fold_seed, "net_seed": j.net_seed,
                                 "machine": amap.get(j.unit, "unassigned")})
    df = pd.DataFrame(rows)
    order = {u: i for i, u in enumerate(amap)} if amap else {}
    df["priority"] = df.unit.map(lambda u: order.get(u, len(order)))
    df = df.sort_values("priority", kind="stable").reset_index(drop=True)[JOB_COLS]
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
    return df


T4_MACHINE = {"labram": "PC1", "labram_ms": "PC1", "shallow": "PC2", "hybrid": "PC2", "spectral_gbm": "PC4"}


def t4_job_list(models=None, out=None) -> pd.DataFrame:
    """The 125 t4 jobs (DECISIONS 10 Dec (2), (5)): 5 versions x repeat 0 x folds 0-4 x seeds 0-4, with the
    machine of DECISIONS 10 Dec (5); columns as make_job_list. Ordered by machine, unit, model."""
    rows = []
    for model in (models or T4_VERSIONS):
        run, arm = T4_VERSIONS[model]
        for f in range(N_FOLDS):
            for k in range(N_SEEDS):
                j = Job("t4", model, run, 0, f, k, arm)
                rows.append({"job_id": build_job_id(j), "unit": j.unit, "round": "t4", "level": j.level,
                             "model": model, "run": run, "repeat": 0, "fold": f, "seed": k, "arm": arm,
                             "fold_seed": j.fold_seed, "net_seed": j.net_seed, "machine": T4_MACHINE[model]})
    df = pd.DataFrame(rows).sort_values(["machine", "unit", "model"], kind="stable").reset_index(drop=True)
    df.insert(0, "priority", range(len(df)))
    df = df[JOB_COLS]
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
    return df


def main(argv=None):
    """python -m experiments.epilepsy.jobs --t4-list t4_jobs.csv [--machine PC1]: write the t4 job list (all 125, or
    one machine's share, DECISIONS 10 Dec (5)) for run_job --jobs ... --machine ... and t4_analysis --jobs."""
    import argparse
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--t4-list", required=True, metavar="CSV")
    ap.add_argument("--machine", choices=sorted(set(T4_MACHINE.values())), default=None)
    a = ap.parse_args(argv)
    df = t4_job_list()
    if a.machine:
        df = df[df.machine == a.machine]
    Path(a.t4_list).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.t4_list, index=False)
    print(f"{len(df)} t4 jobs written to {a.t4_list}")


if __name__ == "__main__":
    main()
