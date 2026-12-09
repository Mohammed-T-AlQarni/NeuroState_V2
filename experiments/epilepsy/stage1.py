"""Stage 1: seizure pretraining on TUSZ, and the TUEG Y seizure detector (PC1 owns this file; ops prompt PC1/09).

    fit = fit_stage1(model_name, seed, cfg, progress)    # seed = k (0-4); network seed = 1000 * k (2 Dec)
    save_checkpoint(fit, NS_CKPT / "s1_<model>_s<k>.pt")   # the build_model(name) state dict: train.load_encoder reads it
    model, info = load_stage1(path)                       # the whole stage 1 network (head and maps included)
    m = score_split(model, seizure_set)                   # any-overlap event scoring (PC3's scoring.py) + window AUC
    run_s1_job("s1_eegnet_s0")                            # one stage 1 job: fit, checkpoint, dev (and seed-0 eval) scores
    detect_to_csv(ckpt, edf_paths, out_csv, thr)          # TUEG Y: path,start_s,stop_s for seizure_cut.py --intervals

Decisions followed (ops repo shared/DECISIONS.md, shared/INTERFACES.md):
  - labram_ms stage 1 (DECISIONS 9 Dec, seizure follow-up, exploratory; PC4/21): s1_labram_ms_s<k> is s1_labram_s<k>
    in everything except the model: the published LaBraM weights plus a fresh microstate branch (study template),
    trained with the head in the head-only epochs (as Study 2 fine-tuning), then the whole network. The job scores
    NOTHING: no TUSZ dev or eval scores, no s1_metrics.csv (PC1/24); only the per-epoch dev window AUC that early
    stopping needs stays in the history. TUSZ eval predictions come from stage1_eval_predictions.py. Its checkpoint
    is never a pre arm's start (jobs.STAGE1_MODEL is unchanged).
  - Data: seizure/<pid>.npz of the package (x float16 [n, 19, 512] 1-40 Hz, y int8, start_s), patients from the locked
    splits tusz_train / tusz_dev / tusz_eval (split lock checked first). Read through PC3's memory-mapped PatientSet.
  - Sampling (30 Nov): every epoch uses EVERY seizure window of TUSZ train plus the same number of background windows
    drawn at random from TUSZ train (a new seeded draw each epoch, without replacement); every batch is half seizure,
    half background. Early stopping and every choice on TUSZ dev only.
  - Training as PC2's train.py where it applies: Adam (weight decay 1e-3), cosine schedule over max_epochs, dropout 0.5,
    up to 40 epochs, patience 8, the same augmentation, full 32-bit, deterministic, progress saved after every epoch and
    resumed. CNNs (eegnet, deep4, shallow, hybrid, seqcnn) train from scratch at lr 1e-3. The foundation model starts
    from its published weights and follows the fine-tuning recipe (3 Dec): head only for head_epochs at 1e-3, then the
    whole network at 1e-4.
  - Early-stopping score: window-level ROC AUC of seizure vs background over all TUSZ dev windows (PC1's choice: the
    event metrics need a threshold and jump between epochs; AUC does not).
  - Network seed for stage 1 = 1000 x k (2 Dec). The model is saved as the state dict of build_model(name) (30 Nov),
    with the microstate maps inside for hybrid / seqcnn.
  - Hybrid and sequence CNN (5 Dec, preregistration amendment 1, PC1/14): the ONE study template, loaded with
    study_template.load_template(sha256=TEMPLATE_SHA256); a missing file or another SHA-256 stops the job. Every
    sample of the derived x_ms is backfitted against it inside the model (|r| traces for hybrid, argmax labels for
    seqcnn; no smoothing). Stage 1 fits no maps and reads no map cache (the old maps_s1_tusz_train.npy is unused).
    Every s1 checkpoint (info.maps) and results.json ("maps") records the template file and SHA-256.
  - The package's seizure/ files hold only the 1-40 Hz band. The 2-20 Hz band (x_ms) for hybrid / seqcnn and the maps
    is derived here from x with the package's own filter (MNE FIR 2-20 Hz, zero phase), applied to each continuous run of
    windows (start_s steps of 4 s), and cached once per patient as float16 .npy (NS_S1_MS_CACHE, default
    <package>/../seizure_ms_cache). Only hybrid / seqcnn read it.
  - Scoring (29 Nov / 2 Dec): PC3's scoring.seizure_event_metrics, threshold 0.5, minimum event 8 s, no merging,
    any-overlap, per patient and summed. TUSZ eval is scored ONCE, only for seed 0 of each model; seeds 1-4 on TUSZ dev
    only. Nothing metric-like is printed (rule 14a); scores go to results.json and s1_metrics.csv (aggregate only).
  - Detector for TUEG Y seizure removal: amendment 2 (5 Dec) replaces the 2 Dec rule (raw p >= 0.3). Probabilities
    are smoothed by the mean of 3 consecutive windows; events = smoothed p >= thr, at least 8 s; thr = the lowest grid
    value (0.30-0.95, step 0.05) with TUSZ dev false alarms <= 24 / 24 h (seizure_cut.py holds the rule). Every
    event is cut +/- MARGIN_S = 60 s by seizure_cut.window_mask (the 60 s are not added twice).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import socket
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from experiments.epilepsy import jobs as J
from experiments.epilepsy import scoring
from experiments.epilepsy import train as T
from experiments.epilepsy.models import NEEDS_MAPS, build_model

SEIZURE_DIR = "seizure"
SPLITS = {"train": "tusz_train", "dev": "tusz_dev", "eval": "tusz_eval"}
FOUNDATION_MODELS = J.FOUNDATION_MODELS
SEED_STEP = 1000                 # stage 1 network seed = 1000 x k (2 Dec)
WIN_S = 4.0
# event scoring (29 Nov / 2 Dec, PC3 checkpoint 01)
SCORE_THR, SCORE_MIN_EVENT_S, SCORE_MERGE_GAP_S = 0.5, 8.0, 0.0
# TUEG Y removal, 2 Dec rule (raw p >= 0.3), superseded by amendment 2 (seizure_cut.THR_GRID / choose_threshold);
# kept only for marked_intervals
DETECT_THR = 0.3
MS_BAND = (2.0, 20.0)

DEFAULTS = {
    "data": None,                # package folder (default NS_DATA)
    "device": "cuda",
    "batch": 64,                 # half seizure, half background
    "lr": 1e-3,                  # CNNs from scratch
    "head_lr": 1e-3, "finetune_lr": 1e-4, "head_epochs": 5,   # foundation model (from its published weights)
    "max_epochs": 40, "patience": 8, "min_delta": 1e-4,
    "weight_decay": 1e-3, "dropout": 0.5, "augment": True, "amp": False,
    "predict_batch": 512,
    "maps": None,                # [4, 19] maps given by the caller (tests); None = the pinned study template
    "map_seed": 0,               # unused since 5 Dec (no map fit); kept so older cfg files still load
    "ms_cache": None,            # derived x_ms cache folder (default NS_S1_MS_CACHE or <data>/../seizure_ms_cache)
    "read_mode": None,           # PatientSet read mode ("mmap" | "file"); None = NS_READ_MODE or mmap
    "validate": True,            # False only for the speed check: no dev scoring, no early stopping
    "fm_pretrained": True,       # foundation model: start from the published weights (False only in tests)
    "max_batches": None,         # speed check only: stop an epoch after this many batches
}


def make_cfg(cfg=None) -> dict:
    out = dict(DEFAULTS)
    out.update(cfg or {})
    unknown = set(out) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown stage 1 cfg keys: {sorted(unknown)}")
    return out


def net_seed(k: int) -> int:
    return SEED_STEP * int(k)


# ----------------------------------------------------------------------------------------------- data

class SeizureSet(J.PatientSet):
    """TUSZ stage 1 windows of a list of patients, read like PC3's PatientSet (memory map, contiguous block reads).

    .pids, .labels (1 = the patient has at least one seizure window), .n_windows(pid), .y(pid) int8, .start_s(pid),
    .windows(pid, band), .windows_at(pid, idx, band) with band "x" (stored) or "x_ms" (derived 2-20 Hz, cached)."""

    def __init__(self, pids, root, name="", ms_cache=None, **kw):
        pids = list(pids)
        super().__init__(pids, [0] * len(pids), ["tusz_seiz"] * len(pids), root, folder=SEIZURE_DIR, name=name, **kw)
        self.ms_cache = Path(ms_cache) if ms_cache else Path(root).resolve().parent / "seizure_ms_cache"
        self._ms: dict = {}
        self.labels = np.array([int(np.any(self.y(p))) for p in self.pids], dtype=np.int64)
        self._label = dict(zip(self.pids, self.labels.tolist()))

    def path(self, pid) -> Path:
        return self.root / SEIZURE_DIR / f"{pid}.npz"

    def _arrays(self, pid) -> dict:
        a = self._cache.get(pid)
        if a is None:
            a = J._npz_members(self.path(pid))
            missing = {"x", "y", "start_s"} - set(a)
            if missing:
                raise KeyError(f"a seizure window file in set {self.name!r} lacks key(s) {sorted(missing)}")
            self._cache[pid] = a
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(pid)
        return a

    def _band(self, pid, band):
        if band == "x":
            return self._arrays(pid)["x"]
        if band == "x_ms":
            return self._x_ms(pid)
        raise ValueError(f"band must be 'x' or 'x_ms', not {band!r}")

    def y(self, pid) -> np.ndarray:
        return np.asarray(self._arrays(pid)["y"][: self.n_windows(pid)], dtype=np.int8)

    def clip_frac(self, pid):
        raise KeyError("seizure/ files have no clip_frac")

    def _x_ms(self, pid):
        a = self._ms.get(pid)
        if a is not None:
            return a
        f = self.ms_cache / f"{pid}.npy"
        if not f.is_file():
            arr = derive_x_ms(np.asarray(self._arrays(pid)["x"]), np.asarray(self._arrays(pid)["start_s"]))
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_name(f"{f.stem}.tmp{os.getpid()}.npy")
            np.save(tmp, arr)
            os.replace(tmp, f)
        a = np.load(f, mmap_mode="r")
        if a.shape != self._arrays(pid)["x"].shape:
            raise ValueError(f"cached x_ms of a patient in set {self.name!r} has the wrong shape; delete {f.parent}")
        self._ms[pid] = a
        return a


def continuous_runs(start_s, win_s=WIN_S):
    """[(lo, hi)] window ranges whose start times follow each other by exactly one window."""
    s = np.asarray(start_s, dtype=np.float64)
    if len(s) == 0:
        return []
    brk = np.flatnonzero(np.abs(np.diff(s) - win_s) > 1e-3) + 1
    edges = np.r_[0, brk, len(s)]
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]


def derive_x_ms(x, start_s, sfreq=128.0):
    """x_ms (2-20 Hz) from the stored 1-40 Hz windows, with the package's filter (preprocess._bands: MNE FIR, zero
    phase), applied to each continuous run of windows. x: [n, C, 512] -> float16 [n, C, 512]."""
    import mne
    x = np.asarray(x, dtype=np.float64)
    out = np.empty(x.shape, dtype=np.float16)
    for lo, hi in continuous_runs(start_s):
        run = x[lo:hi]                                      # [k, C, T]
        k, c, t = run.shape
        cont = run.transpose(1, 0, 2).reshape(c, k * t)     # continuous [C, k * T]
        filt = mne.filter.filter_data(cont, sfreq, *MS_BAND, method="fir", phase="zero", verbose="ERROR")
        out[lo:hi] = filt.reshape(c, k, t).transpose(1, 0, 2).astype(np.float16)
    return out


def _split_pids(data, split) -> list:
    import pandas as pd
    return pd.read_csv(Path(data) / "splits" / f"{SPLITS[split]}.csv", dtype={"pid": str}).pid.tolist()


def stage1_sets(data=None, splits=("train", "dev", "eval"), ms_cache=None, read_mode=None, verify=True):
    """{split: SeizureSet} of the locked TUSZ lists (split lock checked first) and {split: patients without a file}.
    A listed patient without a seizure/ file (no clean window) is left out and counted."""
    data = Path(data or os.environ.get("NS_DATA") or "")
    if not data.is_dir():
        raise SystemExit("NS_DATA is not set and no data folder given")
    lock = J.verify_split_lock(data) if verify else None
    sets, missing = {}, {}
    cache = ms_cache or os.environ.get("NS_S1_MS_CACHE")
    for sp in splits:
        pids = _split_pids(data, sp)
        have = [p for p in pids if (data / SEIZURE_DIR / f"{p}.npz").is_file()]
        missing[sp] = len(pids) - len(have)
        sets[sp] = SeizureSet(sorted(have), data, name=SPLITS[sp], ms_cache=cache, read_mode=read_mode)
    leak = (set(sets["train"].pids) if "train" in sets else set()) & \
        set().union(*(set(sets[s].pids) for s in sets if s != "train"))
    if leak:
        raise J.LeakError(f"{len(leak)} patient(s) of tusz_dev / tusz_eval in tusz_train")
    return sets, missing, lock


def window_index(sset: SeizureSet):
    """(seizure windows, background windows): int64 arrays [n, 2] of (patient position, window index)."""
    seiz, bg = [], []
    for p, pid in enumerate(sset.pids):
        y = sset.y(pid)
        i1, i0 = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        seiz.append(np.stack([np.full(len(i1), p), i1], 1))
        bg.append(np.stack([np.full(len(i0), p), i0], 1))
    cat = lambda a: np.concatenate(a).astype(np.int64) if a else np.zeros((0, 2), np.int64)  # noqa: E731
    return cat(seiz), cat(bg)


def epoch_plan(seiz, bg, rng, batch=64):
    """One epoch (30 Nov): every seizure window once, plus as many background windows drawn at random without
    replacement (with replacement only if there are fewer background than seizure windows). Returns a list of
    (rows [k, 2] of (patient position, window index), y [k]) batches, each half seizure and half background."""
    n = len(seiz)
    if n == 0 or len(bg) == 0:
        raise ValueError("stage 1 needs seizure and background windows in TUSZ train")
    s = seiz[rng.permutation(n)]
    b = bg[rng.choice(len(bg), size=n, replace=n > len(bg))]
    half = max(batch // 2, 1)
    out = []
    for i in range(0, n, half):
        rows = np.concatenate([s[i:i + half], b[i:i + half]])
        y = np.r_[np.ones(len(s[i:i + half]), np.int64), np.zeros(len(b[i:i + half]), np.int64)]
        perm = rng.permutation(len(rows))
        out.append((rows[perm], y[perm]))
    return out


def _gather(sset, rows, bands):
    """{band: float16 [len(rows), C, T]} in the order of rows, read patient by patient (contiguous blocks)."""
    order = np.argsort(rows[:, 0], kind="stable")
    srt = rows[order]
    out = {b: None for b in bands}
    starts = np.flatnonzero(np.r_[True, srt[1:, 0] != srt[:-1, 0]])
    ends = np.r_[starts[1:], len(srt)]
    for s, e in zip(starts, ends):
        pid = sset.pids[int(srt[s, 0])]
        for b in bands:
            w = sset.windows_at(pid, srt[s:e, 1], b)
            if out[b] is None:
                out[b] = np.empty((len(rows),) + w.shape[1:], np.float16)
            out[b][order[s:e]] = w
    return out


# ----------------------------------------------------------------------------------------------- models

def make_model(name, n_chans=19, n_times=512, dropout=0.5, fm_pretrained=True):
    """build_model(name) for the CNNs; the foundation model through PC5's wrapper (x in microvolts, in_uv 1.0)."""
    if name == "labram_ms":                         # published LaBraM weights + a fresh microstate branch (9 Dec)
        from experiments.epilepsy.models import foundation as F
        return F.build_labram_ms(n_chans, n_times, 2, pretrained=fm_pretrained, in_uv=1.0, amp=False)
    if name in FOUNDATION_MODELS:
        from experiments.epilepsy.models import foundation as F
        return F.build_model(name, n_chans, n_times, 2, pretrained=fm_pretrained, in_uv=1.0, amp=False)
    return build_model(name, n_chans=n_chans, n_times=n_times, n_classes=2, dropout=dropout)


def start_weights(model_name, model, net_seed_) -> dict:
    """What the network started from (amendment 1, item 6): published foundation weights (file, SHA-256, in_uv)
    or a random initialisation from the network seed. Goes into the checkpoint's info and results.json."""
    if model_name in FOUNDATION_MODELS:
        info = getattr(model, "pretrained_info", None)
        mcfg = getattr(model, "config", None) or {}
        return json.loads(json.dumps({
            "kind": "published weights" if info else "random init (authors' initialisation)",
            "pretrained": info is not None, "pretrained_info": info, "in_uv": mcfg.get("in_uv"),
            "net_seed": int(net_seed_)}, default=str))
    return {"kind": "random init", "pretrained": False, "pretrained_info": None, "in_uv": None,
            "net_seed": int(net_seed_)}


def stage1_maps_with_record(train_set: SeizureSet | None = None, fitter=None):
    """([4, C] float32 maps, record for the checkpoint and results.json) for hybrid / seqcnn stage 1.

    5 Dec (preregistration amendment 1, PC1/14): the ONE study template, the same as every other map user, loaded with
    study_template.load_template(sha256=TEMPLATE_SHA256). A missing file or one with another SHA-256 raises, so the
    job stops. Nothing is fitted or cached. `fitter(train_set, seed)` is a stand-in for tests on a FAKE package only;
    a real package refuses it (as jobs.fold_maps_with_record)."""
    if fitter is not None:
        if train_set is None or not J._is_fake(train_set.root):
            raise ValueError("a map fitter stand-in is for fake packages only: stage 1 uses the study template")
        out = fitter(train_set, 0)
        maps = np.asarray(out[0] if isinstance(out, tuple) else out, dtype=np.float32)
        return maps, {"source": "stand-in fitter (fake package, tests only)", "sha256": None}
    from experiments.epilepsy import study_template as ST
    path = ST.default_path()
    maps = np.asarray(ST.load_template(path, sha256=ST.TEMPLATE_SHA256), dtype=np.float32)
    return maps, {"source": "study template", "file": path.name, "sha256": ST.TEMPLATE_SHA256,
                  "backfit": "every sample of x_ms (argmax |r|, no smoothing)"}


def stage1_maps(train_set: SeizureSet | None = None, fitter=None) -> np.ndarray:
    """The maps only (see stage1_maps_with_record): the pinned study template."""
    return stage1_maps_with_record(train_set, fitter)[0]


@dataclass
class Stage1Fit:
    name: str
    model: nn.Module
    maps: np.ndarray | None
    cfg: dict
    seed: int
    net_seed: int
    history: list = field(default_factory=list)
    best_epoch: int = 0
    best_dev_auc: float = float("nan")
    minutes: float = 0.0
    counts: dict = field(default_factory=dict)
    start_weights: dict = field(default_factory=dict)
    maps_record: dict | None = None

    @property
    def inputs(self):
        return self.model.inputs

    def info(self) -> dict:
        dev = next(self.model.parameters()).device
        return {"model": self.name, "seed": self.seed, "net_seed": self.net_seed, "best_epoch": self.best_epoch,
                "best_dev_auc": self.best_dev_auc, "epochs_run": len(self.history), "minutes": round(self.minutes, 3),
                "n_chans": int(getattr(self.model, "n_chans", 19)), "inputs": list(self.inputs),
                "torch": torch.__version__, "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
                "fm_pretrained": bool(self.cfg.get("fm_pretrained", True)) if self.name in FOUNDATION_MODELS else None,
                "start_weights": self.start_weights, "maps": self.maps_record}


# ----------------------------------------------------------------------------------------------- prediction

@torch.no_grad()
def window_probs(model, sset, pids=None, batch=512, device=None) -> dict:
    """{pid: float64 seizure probability of every window, stored order}."""
    device = device or next(model.parameters()).device
    model.eval()
    bands = model.inputs
    out = {}
    for pid in (sset.pids if pids is None else pids):
        n = sset.n_windows(pid)
        parts = []
        for i in range(0, n, batch):
            idx = np.arange(i, min(i + batch, n))
            xs = T._to_dev([sset.windows_at(pid, idx, b) for b in bands], device)
            parts.append(torch.softmax(T._forward(model, bands, xs).float(), dim=1)[:, 1].double().cpu().numpy())
        out[pid] = np.concatenate(parts) if parts else np.zeros(0)
    return out


def _window_auc(sset, probs) -> float:
    y = np.concatenate([sset.y(p) for p in sset.pids])
    s = np.concatenate([probs[p] for p in sset.pids])
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def event_metrics(sset, probs, thr=SCORE_THR, min_dur_s=SCORE_MIN_EVENT_S, merge_gap_s=SCORE_MERGE_GAP_S) -> dict:
    """PC3's any-overlap seizure_event_metrics per patient (so events never join across patients), summed."""
    tot = dict(n_ref_events=0, n_hyp_events=0, detected=0, false_alarms=0, background_hours=0.0)
    for pid in sset.pids:
        m = scoring.seizure_event_metrics(sset.y(pid), probs[pid], sset.start_s(pid), thr, min_dur_s, merge_gap_s,
                                          WIN_S)
        for k in tot:
            tot[k] += m[k]
    tot["event_sensitivity"] = tot["detected"] / tot["n_ref_events"] if tot["n_ref_events"] else float("nan")
    tot["fa_per_24h"] = tot["false_alarms"] / tot["background_hours"] * 24.0 if tot["background_hours"] > 0 \
        else float("nan")
    tot["settings"] = {"thr": thr, "min_dur_s": min_dur_s, "merge_gap_s": merge_gap_s, "win_s": WIN_S,
                       "overlap": "any", "summed_over": "patients"}
    return tot


def score_split(model, sset, batch=512, device=None) -> dict:
    """Aggregate scores of one TUSZ split: window AUC and the event metrics (no per-patient output)."""
    probs = window_probs(model, sset, batch=batch, device=device)
    n_win = int(sum(len(v) for v in probs.values()))
    n_seiz = int(sum(int(sset.y(p).sum()) for p in sset.pids))
    return {"split": sset.name, "n_patients": len(sset.pids), "n_windows": n_win, "n_seizure_windows": n_seiz,
            "window_auc": _window_auc(sset, probs), **event_metrics(sset, probs)}


# ----------------------------------------------------------------------------------------------- fit

def fit_stage1(model_name, seed, cfg=None, progress=None, sets=None) -> Stage1Fit:
    """Stage 1 pretraining of one model with seed k (network seed 1000 x k) on TUSZ train, early-stopped on TUSZ
    dev. `progress`: object with .save(state) / .load() (PC3's progress.Progress), or None. `sets`: optional
    {"train": SeizureSet, "dev": SeizureSet} (else read from cfg["data"] / NS_DATA, split lock checked)."""
    t0 = time.time()
    cfg = make_cfg(cfg)
    device = torch.device(cfg["device"])
    ns = net_seed(seed)
    T.set_determinism(ns)
    rng = np.random.default_rng(ns)
    gen = torch.Generator(device=device)
    gen.manual_seed(ns + 1)

    if sets is None:
        sets, missing, _ = stage1_sets(cfg["data"], ("train", "dev") if cfg["validate"] else ("train",),
                                       cfg["ms_cache"], cfg["read_mode"])
    else:
        missing = {}
    train, dev = sets["train"], sets.get("dev")
    seiz, bg = window_index(train)
    n_chans = int(np.shape(train.windows_at(train.pids[0], [0], "x"))[1])
    model = make_model(model_name, n_chans=n_chans, dropout=cfg["dropout"], fm_pretrained=cfg["fm_pretrained"])
    started_from = start_weights(model_name, model, ns)
    maps, maps_record = None, None
    if model_name in NEEDS_MAPS:
        if cfg["maps"] is not None:
            maps = np.asarray(cfg["maps"], dtype=np.float32)
            maps_record = {"source": "given by the caller (tests)", "sha256": None}
        else:
            maps, maps_record = stage1_maps_with_record(train)
        model.set_maps(maps)
    model.to(device)
    bands = model.inputs

    head_epochs = cfg["head_epochs"] if model_name in FOUNDATION_MODELS else 0
    st = {"phase": "head" if head_epochs else "full", "epoch": 0, "phase_epoch": 0, "best_auc": -math.inf,
          "best_epoch": 0, "bad": 0, "history": [], "done": False}

    def new_phase_opt(phase):
        if phase == "head":
            T._set_frozen(model, True)
            # labram_ms: its new microstate branch trains with the head (T._new_params is empty for other models)
            return T._make_opt(list(model.head.parameters()) + T._new_params(model), cfg["head_lr"], cfg, 0)
        T._set_frozen(model, False)
        lr = cfg["finetune_lr"] if model_name in FOUNDATION_MODELS else cfg["lr"]
        return T._make_opt(list(model.parameters()), lr, cfg, cfg["max_epochs"])

    opt, sched = new_phase_opt(st["phase"])
    best = copy.deepcopy(model.state_dict())
    saved = progress.load() if progress is not None else None
    if saved is not None:
        model.load_state_dict(saved["model"])
        st = saved["st"]
        opt, sched = new_phase_opt(st["phase"])
        opt.load_state_dict(saved["opt"])
        if sched is not None and saved["sched"] is not None:
            sched.load_state_dict(saved["sched"])
        best = saved["best"]
        T._set_rng_state(saved["rng"], rng, gen)

    lossf = nn.CrossEntropyLoss()
    while not st["done"]:
        frozen = st["phase"] == "head"
        plan = epoch_plan(seiz, bg, rng, cfg["batch"])
        if cfg["max_batches"]:
            plan = plan[: cfg["max_batches"]]
        model.train()
        if frozen:
            T._freeze_eval(model)
        t_ep = time.time()
        # the epoch's draws are read once, patient by patient in contiguous blocks, kept as float16 (as train.py)
        buf = _gather(train, np.concatenate([r for r, _ in plan]), bands)
        total, n_seen = torch.zeros((), device=device), 0
        for rows, y in plan:
            xs = T._to_dev([buf[b][n_seen:n_seen + len(y)] for b in bands], device)
            xs = T._augment(xs, bands, gen, cfg["augment"])
            yt = torch.from_numpy(y).to(device)
            opt.zero_grad(set_to_none=True)
            loss = lossf(T._forward(model, bands, xs).float(), yt)
            loss.backward()
            opt.step()
            total += loss.detach() * len(y)
            n_seen += len(y)
        del buf
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_s = time.time() - t_ep
        if sched is not None:
            sched.step()
        auc = _window_auc(dev, window_probs(model, dev, batch=cfg["predict_batch"], device=device)) \
            if cfg["validate"] else float("nan")
        st["epoch"] += 1
        st["phase_epoch"] += 1
        st["history"].append({"epoch": st["epoch"], "phase": st["phase"], "loss": float(total) / max(n_seen, 1),
                              "dev_window_auc": auc, "train_windows": n_seen, "train_seconds": round(train_s, 3)})
        if not cfg["validate"]:
            best = copy.deepcopy(model.state_dict())
            st["best_epoch"] = st["epoch"]
        elif auc > st["best_auc"] + cfg["min_delta"]:
            st["best_auc"], st["best_epoch"], st["bad"] = auc, st["epoch"], 0
            best = copy.deepcopy(model.state_dict())
        elif st["phase"] == "full":
            st["bad"] += 1
        if st["phase"] == "head" and st["phase_epoch"] >= head_epochs:
            st["phase"], st["phase_epoch"], st["bad"] = "full", 0, 0
            opt, sched = new_phase_opt("full")
        elif st["phase"] == "full" and (st["bad"] >= cfg["patience"] or st["phase_epoch"] >= cfg["max_epochs"]):
            st["done"] = True
        if progress is not None:
            progress.save({"model": model.state_dict(), "st": st, "opt": opt.state_dict(),
                           "sched": sched.state_dict() if sched else None, "best": best,
                           "rng": T._rng_state(rng, gen)})

    model.load_state_dict(best)
    T._set_frozen(model, False)
    model.eval()
    counts = {"train": {"patients": len(train.pids), "seizure_windows": int(len(seiz)),
                        "background_windows": int(len(bg))},
              "missing_files": missing}
    if dev is not None:
        counts["dev"] = {"patients": len(dev.pids)}
    return Stage1Fit(model_name, model, maps, cfg, int(seed), ns, st["history"], st["best_epoch"],
                     st["best_auc"] if cfg["validate"] else float("nan"), (time.time() - t0) / 60, counts,
                     start_weights=started_from, maps_record=maps_record)


# ----------------------------------------------------------------------------------------------- checkpoints

def save_checkpoint(fit: Stage1Fit, path) -> Path:
    """NS_CKPT/s1_<model>_s<k>.pt: {"model": build_model(name) state dict, "maps": [4, C] or None, "info": {...}}.
    train.load_encoder takes "model" and skips the head and the maps. Written atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu() for k, v in fit.model.state_dict().items()}
    obj = {"model": sd, "maps": None if fit.maps is None else torch.as_tensor(np.asarray(fit.maps, np.float32)),
           "info": json.loads(json.dumps(fit.info()))}
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)
    return path


def load_stage1(path, device="cpu"):
    """(model, info): the whole stage 1 network (encoder, seizure head, maps) in eval mode, for the detector."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    info = ck["info"]
    model = make_model(info["model"], n_chans=int(info.get("n_chans", 19)), fm_pretrained=False)
    model.load_state_dict(ck["model"], strict=True)
    if info["model"] in NEEDS_MAPS:
        if ck.get("maps") is None:
            raise ValueError("a hybrid / seqcnn stage 1 checkpoint without maps")
        model.set_maps(ck["maps"].numpy())
    model.to(device).eval()
    return model, info


# ----------------------------------------------------------------------------------------------- one job

def _eval_already_scored(results: Path, model_name: str, this_id: str) -> bool:
    """True if another job folder of the same model's seed 0 (e.g. a rerun) already scored TUSZ eval."""
    for p in results.glob(f"s1_{model_name}_s0*"):
        if p.name == this_id:
            continue
        try:
            if "tusz_eval" in json.loads((p / "results.json").read_text()).get("scores", {}):
                return True
        except (OSError, ValueError):
            continue
    return False


def run_s1_job(job_id, data=None, results=None, device=None, machine=None, cfg_overrides=None, quiet=False,
               ckpt_dir=None) -> str:
    """Run one stage 1 job (s1_<model>_s<k>): fit, write NS_CKPT/<job id>.pt, score TUSZ dev (and TUSZ eval once,
    for seed 0 only), write NS_RESULTS/<job id>/results.json, s1_metrics.csv, log.txt, progress.pt.
    Returns 'done', 'skipped' (finished before, never overwritten), 'busy', 'refused' or 'failed' (as run_job.py)."""
    from experiments.epilepsy import run_job as R
    from experiments.epilepsy.progress import Progress
    job = J.parse_job_id(job_id)
    if job.round != "s1":
        print(f"{job_id}: refused: not a stage 1 job", flush=True)
        return "refused"
    results = Path(results or os.environ["NS_RESULTS"])
    ckpt_dir = Path(ckpt_dir or os.environ.get("NS_CKPT") or results / "checkpoints")
    out = results / job.id
    if R.is_done(out):
        if not quiet:
            print(f"{job.id}: already finished, skipped (never overwritten)", flush=True)
        return "skipped"
    out.mkdir(parents=True, exist_ok=True)
    if not R.acquire(out):
        print(f"{job.id}: being run by another process, skipped", flush=True)
        return "busy"
    log = R.Log(out / "log.txt", quiet)
    t0, started = time.time(), R.now()
    try:
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        progress = Progress(out / "progress.pt")
        resumed = progress.exists()
        log(f"job {job.id} on {machine or socket.gethostname()} ({'resume' if resumed else 'start'})")
        cfg = make_cfg({**(cfg_overrides or {}), "device": device, "data": data or (cfg_overrides or {}).get("data")})
        no_scores = job.model in J.S1_EXPLORE_MODELS          # 9 Dec follow-up: no dev / eval scoring in the job
        score_eval = job.seed == 0 and not no_scores and not _eval_already_scored(results, job.model, job.id)
        splits = ("train", "dev", "eval") if score_eval else ("train", "dev")
        sets, missing, lock = stage1_sets(cfg["data"], splits, cfg["ms_cache"], cfg["read_mode"])
        log(f"split lock ok ({(lock or '')[:12]}); patients " +
            ", ".join(f"{s} {len(sets[s].pids)}" for s in splits) +
            (f"; without a seizure/ file: {missing}" if any(missing.values()) else ""))
        if no_scores:
            log("exploratory stage 1 job (DECISIONS 9 Dec): no TUSZ dev or eval scores (stage1_eval_predictions.py)")
        elif job.seed == 0 and not score_eval:
            log("TUSZ eval was already scored for this model's seed 0: not scored again")
        if job.model in NEEDS_MAPS and cfg["maps"] is None:
            _, rec = stage1_maps_with_record(sets["train"])   # stops here, before training, if the template is wrong
            log(f"maps: study template {rec['file']} (SHA-256 {rec['sha256'][:12]}), every x_ms sample backfitted")
        fit = fit_stage1(job.model, job.seed, cfg, progress, sets={"train": sets["train"], "dev": sets["dev"]})
        log(f"fit finished in {fit.minutes:.1f} min ({len(fit.history)} epochs)")
        ckpt = save_checkpoint(fit, ckpt_dir / f"{job.id}.pt")
        log(f"checkpoint written: {ckpt.name}")
        scores = {} if no_scores else {"tusz_dev": score_split(fit.model, sets["dev"], cfg["predict_batch"])}
        if score_eval:
            scores["tusz_eval"] = score_split(fit.model, sets["eval"], cfg["predict_batch"])
            log("TUSZ eval scored (seed 0, once)")
        if not no_scores:
            rows = [{"job_id": job.id, "model": job.model, "seed": job.seed, **{k: v for k, v in s.items()
                                                                               if k != "settings"}}
                    for s in scores.values()]
            import pandas as pd
            R.write_csv_atomic(out / "s1_metrics.csv", pd.DataFrame(rows))
        res = {"job_id": job.id, "status": "done", "round": "s1", "model": job.model, "seed": job.seed,
               "seeds": {"net_seed": fit.net_seed, "rule": "stage 1 network seed 1000*k"},
               "cfg": {k: (v if k != "maps" else ("given" if v is not None else None)) for k, v in cfg.items()},
               "fit": fit.info(), "start_weights": fit.start_weights, "history": fit.history, "counts": fit.counts,
               "scores": scores,
               "eval_scored": score_eval, "checkpoint": {"file": ckpt.name, "sha256": J.sha256(ckpt)},
               "maps": None if fit.maps is None else {**fit.maps_record, "shape": list(np.shape(fit.maps))},
               "code": R.code_commit(), "machine": machine or socket.gethostname(),
               "environment": R.environment(), "split_lock_sha256": lock,
               "read_mode": sets["train"].read_mode, "started": started, "finished": R.now(),
               "minutes": round((time.time() - t0) / 60, 3), "resumed": resumed}
        R.write_json_atomic(out / "results.json", res)   # written last: marks the job finished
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
        R.release(out)


# ----------------------------------------------------------------------------------------------- detector (TUEG Y)

def marked_intervals(prob, start_s, thr=DETECT_THR, win_s=WIN_S) -> list:
    """[(start, stop)] seconds: consecutive windows with prob >= thr joined (back to back only). No margin here:
    seizure_cut.py adds MARGIN_S = 60 s on both sides."""
    return [(float(a), float(b)) for a, b in scoring._runs(np.asarray(prob) >= thr, np.asarray(start_s, float), win_s)]


def recording_windows(edf_path, max_seconds=None, missing="interpolate", clip_uv=None):
    """One raw recording, cleaned as the package (preprocess.clean_raw): (x, x_ms) float16 [n, 19, 512] and
    start_s from the start of the file. Every window of the loaded span, the first minute included (a seizure there
    still reaches later windows through the 60 s margin); windows with a flat channel are left out; clipped at
    +/- 800 uV like the package. Raises preprocess.Skip for a recording the package skips."""
    from experiments.epilepsy import preprocess as P
    max_seconds = P.DEFAULT_MAX_LOAD_MIN * 60 if max_seconds is None else max_seconds
    clip_uv = P.DEFAULT_CLIP_UV if clip_uv is None else clip_uv
    raw = P.load_edf(edf_path, max_seconds)
    x, x_ms, flat, _ = P.clean_raw(raw, missing)
    w, w_ms = P.to_windows(x), P.to_windows(x_ms)
    start = np.arange(len(w), dtype=np.float32) * P.WIN_S
    keep = ~(flat[: len(w)] | P.flat_pieces(w))
    w, w_ms, start = w[keep].copy(), w_ms[keep].copy(), start[keep]
    P.clip(w, clip_uv)
    P.clip(w_ms, clip_uv)
    return w.astype(np.float16), w_ms.astype(np.float16), start


@torch.no_grad()
def predict_windows(model, x, x_ms=None, batch=512) -> np.ndarray:
    """Seizure probability per window from arrays (bands as the model reads them)."""
    device = next(model.parameters()).device
    model.eval()
    arrs = {"x": x, "x_ms": x_ms}
    bands = model.inputs
    out = []
    for i in range(0, len(x), batch):
        xs = T._to_dev([np.asarray(arrs[b][i:i + batch], dtype=np.float32) for b in bands], device)
        out.append(torch.softmax(T._forward(model, bands, xs).float(), dim=1)[:, 1].double().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def detect_recording(model, edf_path, thr, batch=512, max_seconds=None):
    """(intervals [(start, stop)], stats) for one raw recording, by the amendment 2 rule (seizure_cut.Detector:
    windows after the 60 s skip, 3-window mean, events >= 8 s at thr)."""
    from experiments.epilepsy import seizure_cut as SC
    x, x_ms, start = recording_windows(edf_path, max_seconds)
    det = SC.Detector(lambda a, b: predict_windows(model, a, b, batch), thr)
    ivs = det(x, x_ms, start, np.zeros(len(start), bool))
    return ivs, {"windows": det.stats["windows"], "intervals": len(ivs)}


def detect_to_csv(ckpt, edf_paths, out_csv, thr, device=None, batch=512, max_seconds=None) -> dict:
    """Run a stage 1 model over raw recordings and write CSV path,start_s,stop_s (the paths as given, as in
    recordings.csv) for seizure_cut.py --intervals. Returns aggregate counts only (the CSV holds patient paths:
    keep it in the workspace, never in git)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, info = load_stage1(ckpt, device)
    agg = {"recordings": 0, "skipped": 0, "windows": 0, "intervals": 0,
           "recordings_with_marks": 0, "thr": thr, "model": info["model"], "seed": info.get("seed")}
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_csv.with_name(f"{out_csv.name}.tmp{os.getpid()}")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["path", "start_s", "stop_s"])
        for path in edf_paths:
            try:
                ivs, st = detect_recording(model, path, thr, batch, max_seconds)
            except Exception:
                agg["skipped"] += 1
                continue
            agg["recordings"] += 1
            agg["windows"] += st["windows"]
            agg["intervals"] += st["intervals"]
            agg["recordings_with_marks"] += int(st["intervals"] > 0)
            for a, b in ivs:
                wr.writerow([path, f"{a:.3f}", f"{b:.3f}"])
    os.replace(tmp, out_csv)
    return agg


# ----------------------------------------------------------------------------------------------- speed check

def speed_check(model_name="eegnet", data=None, epochs=1, device=None, max_batches=None, read_mode=None) -> dict:
    """Training speed on the real seizure/ windows: `epochs` stage 1 epochs, no dev or eval scoring, nothing saved.
    Returns aggregate numbers only (windows per second, epoch size)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {"data": data, "device": device, "max_epochs": epochs, "validate": False, "max_batches": max_batches,
           "read_mode": read_mode}
    t0 = time.time()
    sets, missing, lock = stage1_sets(data, ("train",), read_mode=read_mode)
    t_open = time.time() - t0
    fit = fit_stage1(model_name, 0, cfg, None, sets={"train": sets["train"]})
    h = fit.history
    return {"model": model_name, "device": torch.cuda.get_device_name(0) if device == "cuda" else device,
            "epochs": len(h), "train_windows_per_epoch": [e["train_windows"] for e in h],
            "train_seconds_per_epoch": [e["train_seconds"] for e in h],
            "windows_per_s": [round(e["train_windows"] / e["train_seconds"], 1) for e in h],
            "train_patients": len(sets["train"].pids), "missing_files": missing,
            "seizure_windows": fit.counts["train"]["seizure_windows"],
            "background_windows": fit.counts["train"]["background_windows"],
            "open_seconds": round(t_open, 1), "read_mode": sets["train"].read_mode,
            "read_stats": dict(sets["train"].read_stats), "split_lock_sha256": lock}


# ----------------------------------------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--job", help="one stage 1 job ID, e.g. s1_eegnet_s0")
    g.add_argument("--speed", metavar="MODEL", help="speed check on the real seizure/ windows (nothing saved)")
    g.add_argument("--detect", metavar="CKPT", help="stage 1 checkpoint for the TUEG Y detector")
    ap.add_argument("--data", default=None, help="package folder (default NS_DATA)")
    ap.add_argument("--results", default=None, help="results folder (default NS_RESULTS)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--machine", default=os.environ.get("NS_MACHINE"))
    ap.add_argument("--epochs", type=int, default=1, help="--speed: epochs")
    ap.add_argument("--read-mode", choices=("mmap", "file"), default=None)
    ap.add_argument("--recordings", help="--detect: recordings.csv (columns pid, group, role, path, ...)")
    ap.add_argument("--group", default="tueg_y", help="--detect: group in recordings.csv")
    ap.add_argument("--out", help="--detect: output CSV path,start_s,stop_s (workspace only, never in git)")
    ap.add_argument("--thr", type=float, default=None,
                    help="--detect: the threshold chosen on TUSZ dev (amendment 2); required")
    ap.add_argument("--cfg", action="append", help="--job: key=value override of the stage 1 settings (recorded)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    if a.job:
        from experiments.epilepsy.run_job import parse_cfg
        st = run_s1_job(a.job, a.data, a.results, a.device, a.machine, {**parse_cfg(a.cfg),
                        **({"read_mode": a.read_mode} if a.read_mode else {})}, quiet=a.quiet)
        return 0 if st in ("done", "skipped") else 1
    if a.speed:
        print(json.dumps(speed_check(a.speed, a.data, a.epochs, a.device, read_mode=a.read_mode), indent=2))
        return 0
    if not (a.recordings and a.out and a.thr is not None):
        ap.error("--detect needs --recordings, --out and --thr (chosen on TUSZ dev, amendment 2)")
    with open(a.recordings, newline="", encoding="utf-8") as fh:
        paths = [r["path"] for r in csv.DictReader(fh)
                 if r.get("group") == a.group and r.get("role", "diag") == "diag" and r["path"].lower().endswith(".edf")]
    print(json.dumps(detect_to_csv(a.detect, paths, a.out, a.thr, a.device), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
