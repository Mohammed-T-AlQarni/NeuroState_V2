"""The study microstate template (PC1; ops prompt PC1/12, DECISIONS 4 Dec "Microstate maps: one study template").

One fixed set of 4 maps for the whole study, fitted once on the BACKGROUND windows (y == 0) of TUSZ train patients
that are in none of T1-T4, from the derived 2-20 Hz band of the stage 1 cache. No labels other than the seizure
mask are read, and no score is computed here.

    fit_template(pids, seed, max_peaks=1_000_000, n_init=100)  -> dict (maps [4, 19], GEV, ...)
    save_template(d, path=None) / load_template(path=None)    -> JSON at NS_WORKSPACE/epilepsy/templates/
    match(maps, template)                                     -> (order, |r|): maps[order] is in template order
    backfit_gev(template, data)                               -> GEV of fixed maps on samples or windows

Peaks: every GFP peak of each patient's background windows (level0.microstate_lr.all_peaks), equal per patient up
to `max_peaks` in total, by the same water-filling as the fold maps (level0.microstate_lr.pooled_peaks, reused).
Maps: modified k-means K = 4 (experiments.microstates.fit_maps, Pycrostates, max_iter 300, polarity-invariant).

Fixed rules (so the same peaks always give the same numbered, signed maps):
  - NUMBERING: maps 1-4 in descending GEV contribution on the fitting peaks (each peak counted for the map it
    correlates with best, |r|, weighted by GFP^2 as in the GEV);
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
MAX_PEAKS = 1_000_000
N_INIT = 100
NUMBERING_RULE = "descending GEV contribution on the fitting peaks"
SIGN_RULE = "largest-|value| electrode positive"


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


def fit_template(pids, seed, max_peaks=MAX_PEAKS, n_init=N_INIT, sset=None, load=None) -> dict:
    """Fit the study template on the background windows of `pids` (a SeizureSet of TUSZ train by default)."""
    t0 = time.perf_counter()
    if load is None:
        sset = sset if sset is not None else _stage1_train_set()
        missing = sorted(set(pids) - set(sset.pids))
        if missing:
            raise ValueError(f"{len(missing)} patient(s) are not in the stage 1 training set")
        load = background_loader(sset)
    pids = sorted(pids)
    peaks, shares = M.pooled_peaks(pids, load, seed, total=max_peaks)
    keep = [i for i, p in enumerate(peaks) if p.shape[1] > 0]
    peaks = [peaks[i] for i in keep]
    if not peaks:
        raise ValueError("no GFP peaks in the background windows of these patients")
    maps, gev_fit = msx.fit_maps(peaks, CH19, SFREQ, seed=seed, n_init=n_init)
    pooled = np.concatenate(peaks, axis=1)
    maps, contrib = number_and_sign(maps, pooled)
    return {"name": "NeuroState study template", "labels": ["1", "2", "3", "4"], "channel_order": list(CH19),
            "maps": maps.tolist(), "gev": float(gev_fit), "gev_backfit": backfit_gev(maps, pooled),
            "gev_per_map": [float(c) for c in contrib], "n_patients": len(peaks), "n_peaks": int(pooled.shape[1]),
            "max_peaks": int(max_peaks), "n_init": int(n_init), "seed": int(seed), "band": "x_ms 2-20 Hz (derived)",
            "windows": "background only (y == 0)", "numbering_rule": NUMBERING_RULE, "sign_rule": SIGN_RULE,
            "code_commit": code_commit(), "minutes": round((time.perf_counter() - t0) / 60, 2)}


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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fit", metavar="PID_LIST", help="text file, one patient per line (never committed)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-peaks", type=int, default=MAX_PEAKS)
    ap.add_argument("--n-init", type=int, default=N_INIT)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.fit:
        pids = [p.strip() for p in Path(a.fit).read_text().splitlines() if p.strip()]
        d = fit_template(pids, a.seed, a.max_peaks, a.n_init)
        p, sha = save_template(d, a.out)
        print(f"wrote {p}\nsha256 {sha}\nGEV {d['gev']:.4f}, {d['n_patients']} patients, {d['n_peaks']} peaks, "
              f"{d['minutes']} min")
    else:
        p = Path(a.out) if a.out else default_path()
        maps = load_template(p)
        print(f"{p}: maps {maps.shape}, sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
