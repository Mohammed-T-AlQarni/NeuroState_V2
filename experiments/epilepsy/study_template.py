"""The study microstate template (PC1; ops prompts PC1/12 and PC1/12a, DECISIONS 4 Dec "Microstate maps: one study
template", preregistration amendment 1 of 5 Dec).

One fixed set of 4 maps for the whole study, fitted once on the BACKGROUND windows (y == 0) of the 300 TUSZ train
patients that are in no T1-T4 set and no run B / C training set, from the derived 2-20 Hz band of the stage 1 cache.
No labels other than the seizure mask are read, and no score is computed here.

    fit_template(pids, seed)                  -> dict (maps [4, 19], GEV, ...); method "two_step", clean=True
    save_template(d, path=None) / load_template(path=None)    -> JSON at NS_WORKSPACE/epilepsy/templates/
    match(maps, template)                     -> (order, |r|): maps[order] is in template order
    backfit_gev(template, data)               -> GEV of fixed maps on samples or windows
    clean_peaks(peaks)                        -> one patient's peaks scaled by its median GFP, loud peaks dropped

Peaks: every GFP peak of each patient's background windows (level0.microstate_lr.all_peaks), equal per patient up
to `max_peaks` in total, by the same water-filling as the fold maps (level0.microstate_lr.pooled_peaks, reused).

Method (amendment 1, 5 Dec; the default):
  - CLEANING (only for estimating the maps; backfitting labels every sample): per patient, GFP / median GFP, and the
    peaks above 2.5 x the patient's median GFP are dropped;
  - TWO-STEP FIT: 4 maps per patient (n_init 10, patients with >= 200 cleaned peaks), then 4 group maps from all
    the patient maps (n_init 100). Both steps: modified k-means K = 4 (experiments.microstates.fit_maps,
    Pycrostates, max_iter 300, polarity-invariant).
`method="pooled"` (one modified k-means on all peaks; PC1/12, failed both preregistered rules) is kept for the
record only.

Fixed rules (so the same peaks always give the same numbered, signed maps):
  - NUMBERING: maps 1-4 in descending GEV contribution on the fitting peaks (the cleaned peaks by default; each
    peak counted for the map it correlates with best, |r|, weighted by GFP^2 as in the GEV);
  - SIGN: each map is flipped so that its electrode with the largest absolute value is positive. Polarity carries
    no meaning in microstates (backfitting and matching use |r|); the rule only fixes how the file is written.
The template file is not committed (DECISIONS 4 Dec); its SHA-256 goes into the checkpoint.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from experiments import microstates as msx
from experiments.epilepsy.level0 import microstate_lr as M
from experiments.epilepsy.level0.common import CH19, SFREQ, code_commit

FILE_NAME = "study_template.json"
# THE pinned final template (PC1/12a, DECISIONS 5 Dec "Study template final"). Every map user (Level 0 microstates,
# hybrid / seqcnn jobs, stage 1) loads it with load_template(sha256=TEMPLATE_SHA256); one constant, read at call time.
TEMPLATE_SHA256 = "7c321de26a05aac537019f28db895e093ca5ce0df33611a4bdb43d5a5ffbae5b"
MAX_PEAKS = 1_000_000
N_INIT = 100                 # the pooled fit and the group step of the two-step fit
N_INIT_PATIENT = 10          # the per-patient step of the two-step fit
MIN_PATIENT_PEAKS = 200      # a patient enters the per-patient step with at least this many (cleaned) peaks
CLEAN_MAX = 2.5              # peaks above CLEAN_MAX x the patient's median GFP are dropped
METHODS = ("two_step", "pooled")
NUMBERING_RULE = "descending GEV contribution on the fitting peaks"
SIGN_RULE = "largest-|value| electrode positive"
CLEAN_RULE = f"per patient: peaks / median GFP; peaks with GFP > {CLEAN_MAX} x median dropped"


def default_path() -> Path:
    if os.environ.get("NS_STUDY_TEMPLATE"):
        return Path(os.environ["NS_STUDY_TEMPLATE"])
    ws = os.environ.get("NS_WORKSPACE")
    if not ws:
        raise RuntimeError("NS_WORKSPACE is not set: can't locate the study template (or set NS_STUDY_TEMPLATE)")
    return Path(ws) / "epilepsy" / "templates" / FILE_NAME


# ------------------------------------------------------------------------------------------------ helpers

def _flat(data) -> np.ndarray:
    """Samples as [C, N]: accepts [C, N] (e.g. GFP peaks) or windows [n_win, C, T]."""
    a = np.asarray(data, dtype=np.float64)
    if a.ndim == 3:
        return a.transpose(1, 0, 2).reshape(a.shape[1], -1)
    if a.ndim == 2:
        return a
    raise ValueError(f"expected [C, N] or [n_win, C, T], got shape {a.shape}")


def _abs_corr(maps, x):
    """|spatial correlation| [K, N] of each map with each sample (both average-referenced)."""
    return np.abs(msx._unit(np.asarray(maps, dtype=np.float64), 1) @ msx._unit(x, 0))


def backfit_gev(template, data, chunk=200_000) -> float:
    """Global explained variance of fixed maps on `data` (samples [C, N] or windows [n_win, C, T]):
    sum_t GFP_t^2 * max_k r_kt^2 / sum_t GFP_t^2, r = spatial correlation (polarity ignored)."""
    x = _flat(data)
    num = den = 0.0
    for s in range(0, x.shape[1], chunk):
        xs = x[:, s:s + chunk]
        g2 = xs.std(axis=0) ** 2
        num += float((g2 * _abs_corr(template, xs).max(axis=0) ** 2).sum())
        den += float(g2.sum())
    return num / den if den > 0 else float("nan")


def gev_contributions(maps, data) -> np.ndarray:
    """[K] share of the GEV carried by each map (they sum to backfit_gev(maps, data))."""
    x = _flat(data)
    g2 = x.std(axis=0) ** 2
    r = _abs_corr(maps, x)
    best = r.argmax(axis=0)
    out = np.array([float((g2[best == k] * r[k, best == k] ** 2).sum()) for k in range(len(maps))])
    return out / float(g2.sum())


def number_and_sign(maps, peaks):
    """Apply the fixed NUMBERING and SIGN rules. Returns (maps [K, C], GEV contribution per map [K])."""
    maps = np.asarray(maps, dtype=np.float64)
    contrib = gev_contributions(maps, peaks)
    order = np.argsort(-contrib, kind="stable")
    maps, contrib = maps[order].copy(), contrib[order]
    for k in range(len(maps)):
        if maps[k, np.argmax(np.abs(maps[k]))] < 0:
            maps[k] = -maps[k]
    return maps, contrib


def clean_peaks(peaks, max_ratio=CLEAN_MAX) -> np.ndarray:
    """One patient's peaks [C, n] -> [C, m]: divided by the patient's median GFP, peaks whose GFP is above
    `max_ratio` x that median dropped (order kept). Used only to estimate maps."""
    p = np.asarray(peaks, dtype=np.float64)
    if p.shape[1] == 0:
        return p
    g = p.std(axis=0)
    med = float(np.median(g))
    if med <= 0:
        return p[:, :0]
    return p[:, g <= max_ratio * med] / med


def match(maps, template):
    """One-to-one assignment of `maps` to the template maps maximising the summed |r| (polarity ignored).
    Returns (order [K], r [K]): maps[order[j]] is matched to template map j with |r| = r[j]."""
    from scipy.optimize import linear_sum_assignment
    r = np.abs(msx._unit(np.asarray(template, dtype=np.float64), 1) @ msx._unit(np.asarray(maps, dtype=np.float64), 1).T)
    rows, cols = linear_sum_assignment(-r)
    order = np.empty(len(rows), dtype=np.int64)
    order[rows] = cols
    return order, r[np.arange(len(rows)), order]


# ------------------------------------------------------------------------------------------------ fitting

def background_loader(sset):
    """load(pid) -> derived x_ms of that patient's background (y == 0) windows only."""
    def load(pid):
        idx = np.flatnonzero(np.asarray(sset.y(pid)) == 0)
        if idx.size == 0:
            return np.zeros((0, len(CH19), 512), np.float16)
        return sset.windows_at(pid, idx, "x_ms")
    return load


def _stage1_train_set():
    from experiments.epilepsy import stage1 as S
    sets, _, _ = S.stage1_sets(splits=("train",))
    return sets["train"]


def _patient_maps(peaks, seed, n_init, n_jobs):
    """[4, C] maps of each patient (list of [C, n] peak arrays), in input order."""
    one = lambda p: msx.fit_maps([p], CH19, SFREQ, seed=seed, n_init=n_init)[0]  # noqa: E731
    if n_jobs == 1:
        return [one(p) for p in peaks]
    from joblib import Parallel, delayed
    return Parallel(n_jobs=n_jobs)(delayed(one)(p) for p in peaks)


def fit_template(pids, seed, max_peaks=MAX_PEAKS, n_init=N_INIT, sset=None, load=None, method="two_step",
                 clean=True, n_init_patient=N_INIT_PATIENT, min_patient_peaks=MIN_PATIENT_PEAKS, n_jobs=1) -> dict:
    """Fit the study template on the background windows of `pids` (a SeizureSet of TUSZ train by default).
    `n_jobs` only parallelises the per-patient step (same result for any value)."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    t0 = time.perf_counter()
    if load is None:
        sset = sset if sset is not None else _stage1_train_set()
        missing = sorted(set(pids) - set(sset.pids))
        if missing:
            raise ValueError(f"{len(missing)} patient(s) are not in the stage 1 training set")
        load = background_loader(sset)
    pids = sorted(pids)
    raw, _ = M.pooled_peaks(pids, load, seed, total=max_peaks)
    raw = [p for p in raw if p.shape[1] > 0]
    if not raw:
        raise ValueError("no GFP peaks in the background windows of these patients")
    peaks = [clean_peaks(p) for p in raw] if clean else raw
    peaks = [p for p in peaks if p.shape[1] > 0]
    pooled = np.concatenate(peaks, axis=1)
    raw_all = np.concatenate(raw, axis=1)
    out = {"name": "NeuroState study template", "labels": ["1", "2", "3", "4"], "channel_order": list(CH19),
           "method": method, "clean": bool(clean), "clean_rule": CLEAN_RULE if clean else None}
    if method == "pooled":
        maps, gev_fit = msx.fit_maps(peaks, CH19, SFREQ, seed=seed, n_init=n_init)
        n_two = None
    else:
        two = [p for p in peaks if p.shape[1] >= min_patient_peaks]
        if not two:
            raise ValueError(f"no patient has {min_patient_peaks} or more peaks for the per-patient step")
        pm = _patient_maps(two, seed, n_init_patient, n_jobs)
        maps, _ = msx.fit_maps([np.concatenate(pm, axis=0).T], CH19, SFREQ, seed=seed, n_init=n_init)
        gev_fit, n_two = None, len(two)
    maps, contrib = number_and_sign(maps, pooled)
    gev_bf = backfit_gev(maps, pooled)
    out.update({
        "maps": maps.tolist(), "gev": float(gev_fit) if gev_fit is not None else gev_bf, "gev_backfit": gev_bf,
        "gev_raw_peaks": backfit_gev(maps, raw_all) if clean else gev_bf,
        "gev_per_map": [float(c) for c in contrib], "n_patients": len(peaks), "n_patients_two_step": n_two,
        "n_peaks_raw": int(raw_all.shape[1]), "n_peaks": int(pooled.shape[1]), "max_peaks": int(max_peaks),
        "n_init": int(n_init), "n_init_patient": int(n_init_patient) if method == "two_step" else None,
        "min_patient_peaks": int(min_patient_peaks) if method == "two_step" else None, "seed": int(seed),
        "band": "x_ms 2-20 Hz (derived)", "windows": "background only (y == 0)",
        "numbering_rule": NUMBERING_RULE, "sign_rule": SIGN_RULE, "code_commit": code_commit(),
        "minutes": round((time.perf_counter() - t0) / 60, 2)})
    return out


def save_template(d, path=None) -> tuple:
    """Write the JSON; returns (path, SHA-256 of the file)."""
    path = Path(path) if path else default_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.tmp{os.getpid()}.json")
    tmp.write_text(json.dumps(d, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def load_template(path=None, sha256=None) -> np.ndarray:
    """[4, 19] maps in CH19 order. With `sha256`, refuses a file whose SHA-256 differs."""
    path = Path(path) if path else default_path()
    if not path.is_file():
        raise FileNotFoundError(f"study template not found at {path}: fit it with "
                                "`python -m experiments.epilepsy.study_template --fit <patient list>`")
    raw = path.read_bytes()
    if sha256 and hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"{path}: SHA-256 is not the expected {sha256}")
    d = json.loads(raw.decode("utf-8"))
    maps = np.asarray(d["maps"], dtype=np.float64)
    if d.get("channel_order") != list(CH19) or maps.shape != (4, len(CH19)):
        raise ValueError(f"{path}: not a [4, 19] template in CH19 order")
    return maps


# ------------------------------------------------------------------------------------------------ 10 channels (T4)
# DECISIONS 10 Dec (3), PC4/23: the 10-channel copies for T4 (round t4) use the study template restricted to the 10
# shared channels, re-referenced to their mean, each map scaled to unit norm; not refitted. Map order and sign are
# the template's. Values are rounded to ROUND10 decimals so the same template gives the same maps (and SHA-256) on
# every machine; TEMPLATE10_SHA256 pins them (sha256 of json.dumps of the rounded [4, 10] list).
CH10 = ["F7", "F3", "F4", "F8", "T3", "T4", "T5", "T6", "O1", "O2"]
ROUND10 = 10
TEMPLATE10_SHA256 = "d8801265960c862097e2b20c112aceffede17fda723f5591923d3416c20901d5"


def restrict_maps(maps19) -> np.ndarray:
    """[4, 19] (CH19 order) -> [4, 10] (CH10 order): the 10 channels, minus their mean, unit L2 norm per map."""
    m = np.asarray(maps19, dtype=np.float64)
    if m.shape != (4, len(CH19)):
        raise ValueError(f"expected [4, 19] maps in CH19 order, got {m.shape}")
    m = m[:, [CH19.index(c) for c in CH10]]
    m = m - m.mean(axis=1, keepdims=True)
    return np.round(m / np.linalg.norm(m, axis=1, keepdims=True), ROUND10)


def maps10_sha256(maps10) -> str:
    return hashlib.sha256(json.dumps(np.round(np.asarray(maps10, dtype=np.float64), ROUND10).tolist())
                          .encode("utf-8")).hexdigest()


def load_template10(path=None) -> tuple:
    """(maps [4, 10] in CH10 order, record): the pinned study template (TEMPLATE_SHA256) restricted to 10 channels;
    refused unless the result's SHA-256 is TEMPLATE10_SHA256. Both constants are read at call time."""
    path = Path(path) if path else default_path()
    maps = restrict_maps(load_template(path, sha256=TEMPLATE_SHA256))
    sha10 = maps10_sha256(maps)
    if sha10 != TEMPLATE10_SHA256:
        raise ValueError(f"10-channel template SHA-256 {sha10[:12]} is not the pinned {TEMPLATE10_SHA256[:12]}")
    return maps, {"source": "study template restricted to 10 channels (DECISIONS 10 Dec (3))", "file": path.name,
                  "sha256": TEMPLATE_SHA256, "sha256_10": sha10, "channels": list(CH10),
                  "rule": "10 channels, minus their mean, unit L2 norm per map, rounded to 10 decimals; not refitted"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fit", metavar="PID_LIST", help="text file, one patient per line (never committed)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-peaks", type=int, default=MAX_PEAKS)
    ap.add_argument("--n-init", type=int, default=N_INIT)
    ap.add_argument("--method", choices=METHODS, default="two_step")
    ap.add_argument("--n-jobs", type=int, default=1, help="parallel per-patient fits (same result for any value)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.fit:
        pids = [p.strip() for p in Path(a.fit).read_text().splitlines() if p.strip()]
        d = fit_template(pids, a.seed, a.max_peaks, a.n_init, method=a.method, n_jobs=a.n_jobs)
        p, sha = save_template(d, a.out)
        print(f"wrote {p}\nsha256 {sha}\nGEV {d['gev']:.4f} ({d['method']}), {d['n_patients']} patients, "
              f"{d['n_peaks_raw']} peaks ({d['n_peaks']} after cleaning), {d['minutes']} min")
    else:
        p = Path(a.out) if a.out else default_path()
        maps = load_template(p)
        print(f"{p}: maps {maps.shape}, sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
