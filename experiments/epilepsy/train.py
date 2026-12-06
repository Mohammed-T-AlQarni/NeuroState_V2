"""Fit and predict for every deep model of levels 1-2 (ops repo shared/INTERFACES.md, *Python interfaces*).

    fitted = fit(model_name, train, val, cfg, progress)
    probs = predict_patients(fitted, patients)            # pandas DataFrame: pid, prob

`train`, `val`, `patients`: PatientSet-like objects (PC3's jobs.py): .pids, .labels (1 = epilepsy),
.windows(pid, band="x"|"x_ms") -> float32 [n, C, 512], .group(pid). An optional .n_windows(pid) avoids
loading a patient just to count its windows. `progress`: object with .save(state) and .load() (PC3's
progress.py), or None.

Training (ops repo shared/PLAN.md, *Model ladder*; NeuroState_V2 experiments/run_experiment.py):
  - scratch arm: Adam (lr 1e-3, weight decay 1e-3), cosine schedule over max_epochs, dropout 0.5, up to 40 epochs,
    early stopping on validation patient AUC (patience 8); the best epoch's weights are kept.
  - pretrained arm: encoder loaded from cfg["init_ckpt"], new head; head only for head_epochs at head_lr (encoder
    frozen and in eval mode, so its batch-norm statistics don't move either), then the whole network at
    finetune_lr with the same schedule and early stopping.
  - pool "attention" (the default, as preregistered; DECISIONS 6 Dec, PC4/08): bag mode (sampler.bag_epoch),
    cross-entropy on patients through gated attention. pool "mean" only when a cfg asks for it explicitly: window
    mode (sampler.window_epoch), cross-entropy on windows, patient = mean window probability.
  - class-weighted cross-entropy as a back-up (weights from the epoch's draws; 1 / 1 when balanced, as planned).
  - augmentation as run_experiment.py: amplitude x U(0.9, 1.1) per window plus N(0, 2.5 uV) noise, on x only.
  - foundation model (labram / cbramod, PC5's models/foundation.py; 3 Dec decisions): same recipe as the
    pretrained arm in every arm (new head at head_lr for head_epochs, then the whole network at finetune_lr;
    labram_ms, Study 2: its new microstate branch trains with the head in the head-only epochs):
    arm "scratch" starts from the published weights, "pre" from the stage 1 checkpoint, "rand" (screening control
    only) from random initialisation. Input: x in microvolts (in_uv = FM_IN_UV); 32-bit unless cfg["amp"].
  - full 32-bit (TF32 off), cudnn.deterministic = True, benchmark = False, seeds from cfg["seed"]; cfg["amp"] =
    True gives bf16 autocast (foundation model only; CNNs keep False).
  - windows are read per patient as float32 and kept as float16 (the epoch's draws only, never a full 32-bit copy).
  - progress.save(state) after every epoch; a saved state is resumed from progress.load().
"""
import copy
import math
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS; must be set before CUDA starts

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from . import sampler
from .models import FOUNDATION, FOUNDATION_RECIPE, NEEDS_MAPS, AttentionPool, build_model, pool  # noqa: F401

WINDOWS_PER_MINUTE = 15  # 4-s windows

# Microvolts per input unit for the foundation wrappers. train.py hands every model the package's windows in
# microvolts; the fixed 1/50 scaling of the CNNs is applied inside PC2's wrappers (models/eegnet.py SCALE), not here,
# so the foundation wrappers get microvolts too: in_uv = 1 (in_uv = 50 would be right only for x already divided by 50).
FM_IN_UV = 1.0

DEFAULTS = {
    # shared/INTERFACES.md cfg keys. pool: gated attention, as preregistered (DECISIONS 6 Dec: the screening jobs at
    # faf2ac7 trained with "mean" from here by mistake; "mean" stays available only when a cfg asks for it)
    "pool": "attention", "arm": "scratch", "init_ckpt": None,
    "lr": 1e-3, "head_lr": 1e-3, "finetune_lr": 1e-4, "head_epochs": 5, "max_epochs": 40, "patience": 8,
    "batch": 64, "weight_decay": 1e-3, "dropout": 0.5, "seed": 0, "device": "cuda", "amp": False,
    # PC2 settings (defaults chosen in PC2/01; see the checkpoint)
    "windows_per_patient": 64,   # window mode: draws per patient per epoch (as run_experiment.py --crops)
    "bag_patients": 8,           # bag mode: patients per step (half per label)
    "bag_k": 32,                 # bag mode: up to K windows per patient per step
    "attn_hidden": 128,          # gated attention hidden size
    "augment": True,             # amplitude jitter + noise, as run_experiment.py
    "maps": None,                # hybrid / seqcnn: [4, C] microstate maps of the fold's training patients
    "min_delta": 1e-4,           # an epoch counts as better if validation AUC rises by more than this
    "predict_batch": 256,
}


def make_cfg(cfg=None):
    out = dict(DEFAULTS)
    out.update(cfg or {})
    unknown = set(out) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown cfg keys: {sorted(unknown)}")
    if out["pool"] not in ("mean", "attention"):
        raise ValueError("cfg['pool'] must be 'mean' or 'attention'")
    if out["arm"] not in ("scratch", "pre", "rand"):
        raise ValueError("cfg['arm'] must be 'scratch', 'pre' or 'rand' (foundation model only)")
    if out["arm"] == "pre" and not out["init_ckpt"]:
        raise ValueError("the pretrained arm needs cfg['init_ckpt']")
    return out


def set_determinism(seed):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # warn_only: a few CUDA kernels (e.g. adaptive average pooling backward) have no deterministic version;
    # the determinism test (tests/test_train.py) checks the end result on this GPU.
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(seed)


class Fitted:
    """A trained model: network, attention pool (attention mode), settings and training history."""

    def __init__(self, name, model, attn, cfg, history, best_epoch, best_val_auc, minutes):
        self.name, self.model, self.attn, self.cfg = name, model, attn, cfg
        self.history, self.best_epoch, self.best_val_auc, self.minutes = history, best_epoch, best_val_auc, minutes

    @property
    def inputs(self):
        return self.model.inputs

    def info(self):
        dev = next(self.model.parameters()).device
        return {"model": self.name, "pool": self.cfg["pool"], "arm": self.cfg["arm"], "seed": self.cfg["seed"],
                "best_epoch": self.best_epoch, "best_val_auc": self.best_val_auc,
                "epochs_run": len(self.history), "minutes": self.minutes,
                "torch": torch.__version__, "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
                "amp": self.cfg["amp"], "precision": "bf16-mixed" if self.cfg["amp"] else "fp32",
                "model_config": getattr(self.model, "config", None)}


# ----------------------------------------------------------------------------------------------- data access

def _n_windows(ps, pid):
    if hasattr(ps, "n_windows"):
        return int(ps.n_windows(pid))
    return int(len(ps.windows(pid, "x")))


def _load(ps, pid, bands, idx=None):
    """{band: float16 array} for one patient (all windows, or the given indices in that order).

    If the PatientSet has .windows_at(pid, idx, band) (only the given windows, e.g. from a memory map), it is used
    for index reads; otherwise .windows(pid, band) is read whole and indexed."""
    out = {}
    for b in bands:
        if idx is not None and hasattr(ps, "windows_at"):
            w = ps.windows_at(pid, idx, b)
        else:
            w = ps.windows(pid, b)
            w = w[idx] if idx is not None else w
        out[b] = np.asarray(w, dtype=np.float16)
    return out


def _to_dev(arrs, device):
    return [torch.from_numpy(np.ascontiguousarray(a)).to(device, non_blocking=True).float() for a in arrs]


def _forward(model, bands, xs, embed=False):
    """Call the model with the bands it reads, in its order."""
    fn = model.embed if embed else model
    return fn(*xs) if len(bands) > 1 else fn(xs[0])


def _augment(xs, bands, gen, on):
    if not on or "x" not in bands:
        return xs
    i = bands.index("x")
    x = xs[i]
    amp = torch.empty((x.shape[0], 1, 1), device=x.device).uniform_(0.9, 1.1, generator=gen)
    noise = torch.empty_like(x).normal_(0.0, 2.5, generator=gen)  # 0.05 after run_experiment's 1/50 scaling
    xs = list(xs)
    xs[i] = x * amp + noise
    return xs


# ----------------------------------------------------------------------------------------------- prediction

@torch.no_grad()
def _window_outputs(model, attn, ps, pid, bands, cfg, device, cache=None):
    """Window logits (mean mode) or embeddings (attention mode) for all of one patient's windows, in file order."""
    data = cache[pid] if cache is not None and pid in cache else _load(ps, pid, bands)
    if cache is not None:
        cache[pid] = data
    n = len(data[bands[0]])
    outs = []
    for i in range(0, n, cfg["predict_batch"]):
        xs = _to_dev([data[b][i:i + cfg["predict_batch"]] for b in bands], device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg["amp"]):
            outs.append(_forward(model, bands, xs, embed=cfg["pool"] == "attention").float())
    return torch.cat(outs)


@torch.no_grad()
def _patient_probs(model, attn, ps, pids, bands, cfg, device, first_minutes=(), cache=None):
    model.eval()
    if attn is not None:
        attn.eval()
    rows = []
    for pid in pids:
        out = _window_outputs(model, attn, ps, pid, bands, cfg, device, cache)
        row = {"pid": pid, "prob": float(pool(out, cfg["pool"], attn))}
        for m in first_minutes:
            row[f"prob_{m}m"] = float(pool(out[:m * WINDOWS_PER_MINUTE], cfg["pool"], attn))
        rows.append(row)
    return pd.DataFrame(rows)


def predict_patients(fitted, patients, first_minutes=()):
    """One probability of epilepsy per patient (all clean windows). first_minutes=(1, 2, 5, 10) adds prob_1m ...
    columns scored on the first m clean minutes (first 15 * m windows in file order) only."""
    device = next(fitted.model.parameters()).device
    return _patient_probs(fitted.model, fitted.attn, patients, list(patients.pids), fitted.inputs,
                          fitted.cfg, device, first_minutes)


def _val_auc(model, attn, val, bands, cfg, device, cache):
    p = _patient_probs(model, attn, val, list(val.pids), bands, cfg, device, cache=cache)
    y = np.asarray(val.labels)
    return float(roc_auc_score(y, p.prob.to_numpy())) if len(set(y)) == 2 else float("nan")


# ----------------------------------------------------------------------------------------------- checkpoints

def _head_prefix(model):
    for name, mod in model.named_modules():
        if mod is model.head:
            return name + "."
    raise RuntimeError("model.head is not a submodule")


def load_encoder(model, path):
    """Load every weight except the head (and the fold's microstate maps) from a stage 1 checkpoint.

    Accepted files: a state dict, or a dict with the state dict under "model" or "state_dict"."""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and ("model" in sd or "state_dict" in sd):
        sd = sd.get("model", sd.get("state_dict"))
    head = _head_prefix(model)
    keep = {k: v for k, v in sd.items() if not k.startswith(head) and k != "maps"}
    own = {k for k in model.state_dict() if not k.startswith(head) and k != "maps"}
    missing, extra = own - set(keep), set(keep) - own
    if missing or extra:
        raise ValueError(f"stage 1 checkpoint does not match the encoder: missing {sorted(missing)[:5]}, "
                         f"unexpected {sorted(extra)[:5]}")
    model.load_state_dict(keep, strict=False)
    return sorted(keep)


def _encoder_params(model):
    head = set(id(p) for p in model.head.parameters())
    return [p for p in model.parameters() if id(p) not in head]


def _new_modules(model):
    """Modules that are new at fine-tuning besides the head (labram_ms: its microstate branch; PC4/07, 6 Dec).
    They are trained with the head in the head-only epochs. Empty for every other model."""
    return list(getattr(model, "new_modules", lambda: [])())


def _new_params(model):
    return [p for m in _new_modules(model) for p in m.parameters()]


def _head_params(model, attn):
    return (list(attn.parameters()) if attn is not None else list(model.head.parameters())) + _new_params(model)


def _train_params(model, attn):
    # in attention mode the window head is not used: train the encoder and the attention pool
    return _encoder_params(model) + list(attn.parameters()) if attn is not None else list(model.parameters())


def _set_frozen(model, frozen):
    head = set(id(p) for p in list(model.head.parameters()) + _new_params(model))
    for p in model.parameters():
        if id(p) not in head:
            p.requires_grad_(not frozen)


# ----------------------------------------------------------------------------------------------- one epoch

def _class_weights(labels, device):
    n = np.bincount(np.asarray(labels, dtype=np.int64), minlength=2).astype(np.float64)
    w = n.sum() / (2 * np.maximum(n, 1))
    return torch.tensor(w, dtype=torch.float32, device=device)


def _epoch_window(model, opt, train, pids, labels, n_win, bands, cfg, device, rng, gen, encoder_frozen):
    plan = sampler.window_epoch(pids, labels, n_win, rng, cfg["windows_per_patient"], cfg["batch"])
    # gather the epoch's draws once per patient, kept as float16 (never a full 32-bit copy of the training set)
    flat = np.concatenate(plan)
    order = np.argsort(flat[:, 0], kind="stable")
    buf = {b: np.empty((len(flat),) + _shape(train, pids[0], b), np.float16) for b in bands}
    pos_in_flat = np.empty(len(flat), np.int64)
    pos_in_flat[order] = np.arange(len(flat))
    sorted_flat = flat[order]
    starts = np.flatnonzero(np.r_[True, sorted_flat[1:, 0] != sorted_flat[:-1, 0]])
    ends = np.r_[starts[1:], len(sorted_flat)]
    for s, e in zip(starts, ends):
        p = int(sorted_flat[s, 0])
        data = _load(train, pids[p], bands, sorted_flat[s:e, 1])
        for b in bands:
            buf[b][s:e] = data[b]
    y_all = np.asarray(labels)[flat[:, 0]]
    lossf = nn.CrossEntropyLoss(weight=_class_weights(y_all, device))
    model.train()
    if encoder_frozen:
        _freeze_eval(model)
    total, k = torch.zeros((), device=device), 0  # summed on the GPU: no CPU-GPU sync per batch
    for batch in plan:
        rows = pos_in_flat[k:k + len(batch)]
        y = torch.from_numpy(y_all[k:k + len(batch)]).to(device)
        k += len(batch)
        xs = _to_dev([buf[b][rows] for b in bands], device)
        xs = _augment(xs, bands, gen, cfg["augment"])
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg["amp"]):
            loss = lossf(_forward(model, bands, xs).float(), y)
        loss.backward()
        opt.step()
        total += loss.detach() * len(batch)
    return float(total) / k


def _shape(ps, pid, band):
    return tuple(np.shape(_load(ps, pid, [band], np.array([0]))[band])[1:])


def _epoch_bag(model, attn, opt, train, pids, labels, n_win, bands, cfg, device, rng, gen, encoder_frozen):
    plan = sampler.bag_epoch(pids, labels, n_win, rng, cfg["bag_patients"], cfg["bag_k"])
    y_all = np.array([labels[p] for step in plan for p, _ in step])
    lossf = nn.CrossEntropyLoss(weight=_class_weights(y_all, device))
    model.train()
    attn.train()
    if encoder_frozen:
        _freeze_eval(model)
    total, n = torch.zeros((), device=device), 0
    for step in plan:
        data = [_load(train, pids[p], bands, idx) for p, idx in step]
        sizes = [len(d[bands[0]]) for d in data]
        xs = _to_dev([np.concatenate([d[b] for d in data]) for b in bands], device)
        xs = _augment(xs, bands, gen, cfg["augment"])
        y = torch.tensor([labels[p] for p, _ in step], device=device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg["amp"]):
            emb = _forward(model, bands, xs, embed=True).float()
        K = max(sizes)
        h = emb.new_zeros((len(sizes), K, emb.shape[1]))
        mask = torch.zeros((len(sizes), K), dtype=torch.bool, device=device)
        for i, part in enumerate(torch.split(emb, sizes)):
            h[i, :len(part)] = part
            mask[i, :len(part)] = True
        loss = lossf(attn(h, mask), y)
        loss.backward()
        opt.step()
        total = total + loss.detach() * len(sizes)
        n += len(sizes)
    return float(total) / n


def _freeze_eval(model):
    """Head-only phase: everything except the head in eval mode (batch-norm statistics and dropout fixed)."""
    fresh = [mm for top in [model.head] + _new_modules(model) for mm in top.modules()]
    for m in model.modules():
        if m is not model and not any(m is h for h in fresh):
            m.eval()


# ----------------------------------------------------------------------------------------------- fit

def _rng_state(rng, gen):
    return {"np": rng.bit_generator.state, "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "aug": gen.get_state()}


def _set_rng_state(st, rng, gen):
    rng.bit_generator.state = st["np"]
    torch.set_rng_state(st["torch"])
    if st["cuda"]:
        torch.cuda.set_rng_state_all(st["cuda"])
    gen.set_state(st["aug"])


def _make_opt(params, lr, cfg, n_epochs):
    opt = torch.optim.Adam(params, lr=lr, weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_epochs, 1)) if n_epochs else None
    return opt, sched


def fit(model_name, train, val, cfg, progress=None):
    """Train one model on `train`, early-stopped on `val` patients (TUEP training folds only). Returns Fitted."""
    t0 = time.time()
    cfg = make_cfg(cfg)
    device = torch.device(cfg["device"])
    set_determinism(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    gen = torch.Generator(device=device)
    gen.manual_seed(cfg["seed"] + 1)

    pids = list(train.pids)
    labels = np.asarray(train.labels, dtype=np.int64)
    n_chans, n_times = _shape(train, pids[0], "x" if model_name != "seqcnn" else "x_ms")
    foundation = model_name in FOUNDATION_RECIPE
    if cfg["arm"] == "rand" and not foundation:
        raise ValueError("arm 'rand' exists only for the foundation model")
    if foundation:   # published weights only for the scratch arm; pre loads its stage 1 encoder below; rand stays random
        kw = {"pretrained": cfg["arm"] == "scratch", "in_uv": FM_IN_UV, "amp": cfg["amp"]}
    else:
        kw = {"dropout": cfg["dropout"]}
    model = build_model(model_name, n_chans=n_chans, n_times=n_times, n_classes=2, **kw)
    if model_name in NEEDS_MAPS:
        if cfg["maps"] is None:
            raise ValueError(f"{model_name} needs cfg['maps'] (the fold's training-patient microstate maps)")
        model.set_maps(cfg["maps"])
    if cfg["arm"] == "pre":
        # labram_ms: the LaBraM stage 1 checkpoint goes into its backbone (stage1_module); other models: the model
        load_encoder(getattr(model, "stage1_module", model), cfg["init_ckpt"])
    model.to(device)
    attn = AttentionPool(model.embed_dim, cfg["attn_hidden"]).to(device) if cfg["pool"] == "attention" else None
    bands = model.inputs
    n_win = np.array([_n_windows(train, p) for p in pids])
    val_cache = {}

    finetune = cfg["arm"] == "pre" or foundation
    head_epochs = cfg["head_epochs"] if finetune else 0
    st = {"phase": "head" if head_epochs else "full", "epoch": 0, "phase_epoch": 0, "best_auc": -math.inf,
          "best_epoch": 0, "bad": 0, "history": [], "done": False}

    def new_phase_opt(phase):
        if phase == "head":
            _set_frozen(model, True)
            return _make_opt(_head_params(model, attn), cfg["head_lr"], cfg, 0)
        _set_frozen(model, False)
        lr = cfg["finetune_lr"] if finetune else cfg["lr"]
        return _make_opt(_train_params(model, attn), lr, cfg, cfg["max_epochs"])

    opt, sched = new_phase_opt(st["phase"])
    best = {"model": copy.deepcopy(model.state_dict()), "attn": copy.deepcopy(attn.state_dict()) if attn else None}

    saved = progress.load() if progress is not None else None
    if saved is not None:
        model.load_state_dict(saved["model"])
        if attn is not None:
            attn.load_state_dict(saved["attn"])
        st = saved["st"]
        opt, sched = new_phase_opt(st["phase"])
        opt.load_state_dict(saved["opt"])
        if sched is not None and saved["sched"] is not None:
            sched.load_state_dict(saved["sched"])
        best = saved["best"]
        _set_rng_state(saved["rng"], rng, gen)

    while not st["done"]:
        frozen = st["phase"] == "head"
        if cfg["pool"] == "mean":
            loss = _epoch_window(model, opt, train, pids, labels, n_win, bands, cfg, device, rng, gen, frozen)
        else:
            loss = _epoch_bag(model, attn, opt, train, pids, labels, n_win, bands, cfg, device, rng, gen, frozen)
        if sched is not None:
            sched.step()
        auc = _val_auc(model, attn, val, bands, cfg, device, val_cache)
        st["epoch"] += 1
        st["phase_epoch"] += 1
        st["history"].append({"epoch": st["epoch"], "phase": st["phase"], "loss": loss, "val_auc": auc})
        if auc > st["best_auc"] + cfg["min_delta"]:
            st["best_auc"], st["best_epoch"], st["bad"] = auc, st["epoch"], 0
            best = {"model": copy.deepcopy(model.state_dict()),
                    "attn": copy.deepcopy(attn.state_dict()) if attn else None}
        elif st["phase"] == "full":
            st["bad"] += 1
        if st["phase"] == "head" and st["phase_epoch"] >= head_epochs:
            st["phase"], st["phase_epoch"], st["bad"] = "full", 0, 0
            opt, sched = new_phase_opt("full")
        elif st["phase"] == "full" and (st["bad"] >= cfg["patience"] or st["phase_epoch"] >= cfg["max_epochs"]):
            st["done"] = True
        if progress is not None:
            progress.save({"model": model.state_dict(), "attn": attn.state_dict() if attn else None, "st": st,
                           "opt": opt.state_dict(), "sched": sched.state_dict() if sched else None, "best": best,
                           "rng": _rng_state(rng, gen)})

    model.load_state_dict(best["model"])
    if attn is not None:
        attn.load_state_dict(best["attn"])
    _set_frozen(model, False)
    model.eval()
    return Fitted(model_name, model, attn, cfg, st["history"], st["best_epoch"], st["best_auc"],
                  (time.time() - t0) / 60)
