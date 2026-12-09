"""Level 0 spectral features and models (PC4; ops prompt PC4/01, step 2).

Per patient, averaged over that patient's windows of `x` (1-40 Hz band, 19 channels, 4 s at 128 Hz):
  - relative band power per channel: delta 1-4, theta 4-8, alpha 8-13, beta 13-30, gamma 30-40 Hz
    (share of the 1-40 Hz power; the five bands tile 1-40 Hz, so they sum to 1 per channel)      19 x 5 = 95
  - spectral entropy per channel: Shannon entropy of the normalised 1-40 Hz spectrum / log(n bins)  19
  - magnitude-squared coherence per band for 13 fixed channel pairs (COH_PAIRS)                      13 x 5 = 65
  = 179 features.

Spectra: Welch-style, 2-s Hann segments with 50% overlap inside every 4-s window (3 segments per window,
0.5 Hz resolution); auto- and cross-spectra are averaged over all segments of the patient's windows first, then
coherence = |mean Sxy|^2 / (mean Sxx * mean Syy) averaged over the frequency bins of each band.

Models: `spectral_lr` = StandardScaler + LogisticRegression(C=0.5, class_weight="balanced") (scaler fitted inside
the training fold); `spectral_gbm` = LightGBM (settings in GBM_PARAMS).

The features of a patient don't depend on the fold, so they are computed once per package and cached in
NS_RESULTS/features/ (local only: the cache holds patient codes, never put it in git).

10 channels (T4 copy, DECISIONS 10 Dec; PC4/23): `channels=CH10` reads windows10/ (the 10 shared channels, average of
their own 10) and computes the same features from those channels only: relative band power 10 x 5 = 50, entropy 10,
coherence for the COH_PAIRS with both channels among the 10 (7 pairs) x 5 = 35; 95 features, own cache folder.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.epilepsy.level0.common import CH19, PREFIXES, SFREQ, package_fingerprint

CH10 = ["F7", "F3", "F4", "F8", "T3", "T4", "T5", "T6", "O1", "O2"]

BANDS = {"delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0), "gamma": (30.0, 40.0)}
FMIN, FMAX = 1.0, 40.0
# 8 left-right homologous pairs + 5 front-back pairs on the same side / midline
COH_PAIRS = [("FP1", "FP2"), ("F7", "F8"), ("F3", "F4"), ("T3", "T4"), ("C3", "C4"), ("T5", "T6"), ("P3", "P4"),
             ("O1", "O2"), ("F3", "P3"), ("F4", "P4"), ("FZ", "PZ"), ("T3", "T5"), ("T4", "T6")]
NPERSEG, HOP = 256, 128
CHUNK = 64                                   # windows converted to float32 at a time

LR_PARAMS = {"C": 0.5, "class_weight": "balanced", "max_iter": 5000}
GBM_PARAMS = {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 10,
              "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "class_weight": "balanced",
              "n_jobs": 4, "deterministic": True, "force_row_wise": True, "verbose": -1}

_FREQS = np.fft.rfftfreq(NPERSEG, 1 / SFREQ)
_PI = np.array([CH19.index(a) for a, _ in COH_PAIRS])
_PJ = np.array([CH19.index(b) for _, b in COH_PAIRS])
_HANN = np.hanning(NPERSEG).astype(np.float32)
_INB = (_FREQS >= FMIN) & (_FREQS <= FMAX)


def _band_mask(lo, hi):
    return (_FREQS >= lo) & ((_FREQS < hi) if hi < FMAX else (_FREQS <= hi))


BAND_MASKS = {b: _band_mask(lo, hi) for b, (lo, hi) in BANDS.items()}


def feature_names(channels=CH19):
    pairs = pairs_for(channels)
    names = [f"relpow_{b}_{c}" for b in BANDS for c in channels]
    names += [f"entropy_{c}" for c in channels]
    names += [f"coh_{b}_{a}-{c}" for b in BANDS for a, c in pairs]
    return names


def pairs_for(channels):
    """COH_PAIRS with both channels in `channels` (all 13 for CH19, 7 for CH10), in COH_PAIRS order."""
    return [(a, b) for a, b in COH_PAIRS if a in channels and b in channels]


def _pair_index(channels):
    if list(channels) == CH19:
        return _PI, _PJ
    pairs = pairs_for(channels)
    return np.array([list(channels).index(a) for a, _ in pairs]), np.array([list(channels).index(b) for _, b in pairs])


N_FEATURES = len(feature_names())


def window_spectra(x, pi=_PI, pj=_PJ):
    """x: float [n_win, C, 512] -> per-window summed auto-spectra [n, C, F] and cross-spectra [n, P, F] (complex).
    pi, pj: the channel indices of the coherence pairs (default: the 13 pairs in CH19)."""
    n = x.shape[0]
    auto = np.zeros((n, x.shape[1], len(_FREQS)), np.float64)
    cross = np.zeros((n, len(pi), len(_FREQS)), np.complex128)
    starts = range(0, x.shape[-1] - NPERSEG + 1, HOP)
    for i in range(0, n, CHUNK):
        xc = np.asarray(x[i:i + CHUNK], dtype=np.float32)
        for s in starts:
            X = np.fft.rfft(xc[:, :, s:s + NPERSEG] * _HANN, axis=-1)
            auto[i:i + CHUNK] += (X.real ** 2 + X.imag ** 2)
            cross[i:i + CHUNK] += X[:, pi] * np.conj(X[:, pj])
    return auto, cross


def features_from_sums(auto, cross, pi=_PI, pj=_PJ):
    """auto [C, F], cross [P, F]: spectra summed over segments -> 179 features (95 for CH10)."""
    tot = auto[:, _INB].sum(1) + 1e-30
    rel = [auto[:, m].sum(1) / tot for m in BAND_MASKS.values()]
    p = auto[:, _INB] / tot[:, None]
    ent = -(p * np.log(p + 1e-30)).sum(1) / np.log(_INB.sum())
    coh_f = (np.abs(cross) ** 2) / (auto[pi] * auto[pj] + 1e-30)
    coh = [coh_f[:, m].mean(1) for m in BAND_MASKS.values()]
    return np.concatenate(rel + [ent] + coh)


def patient_features(x, channels=CH19) -> dict:
    """x: [n_win, C, 512] -> {prefix name: features} for all windows and the first 1 / 2 / 5 / 10 minutes."""
    if x.shape[1] != len(channels):
        raise ValueError(f"windows have {x.shape[1]} channels, expected {len(channels)}")
    pi, pj = _pair_index(channels)
    auto, cross = window_spectra(x, pi, pj)
    ca, cc = np.cumsum(auto, 0), np.cumsum(cross, 0)
    n = x.shape[0]
    out = {}
    for name, k in PREFIXES.items():
        k = n if k is None else min(k, n)
        out[name] = features_from_sums(ca[k - 1], cc[k - 1], pi, pj)
    return out


def _load_x(data, pid, group, folder="windows19"):
    with np.load(Path(data) / folder / group / f"{pid}.npz") as z:
        return z["x"]                          # float16 on disk; converted per chunk


def spectral_table(data, pids, groups, cache_dir=None, log=None, channels=CH19) -> dict:
    """{prefix: DataFrame(index pid, 179 columns)} for these patients; cached per package (MANIFEST) if cache_dir.
    channels=CH10: from windows10/, 95 columns, cache folder spectral10_<fingerprint>."""
    ten = list(channels) == CH10
    if not ten and list(channels) != CH19:
        raise ValueError("channels must be CH19 or CH10")
    names = feature_names(channels)
    pids = list(pids)
    cached = {}
    cdir = Path(cache_dir) / f"spectral{'10' if ten else ''}_{package_fingerprint(data)}" if cache_dir else None
    if cdir and (cdir / "prob.csv").is_file():
        cached = {p: pd.read_csv(cdir / f"{p}.csv", index_col="pid") for p in PREFIXES}
    have = set(cached["prob"].index) if cached else set()
    todo = [(p, g) for p, g in zip(pids, groups) if p not in have]
    rows = {p: [] for p in PREFIXES}
    for j, (pid, g) in enumerate(todo):
        f = patient_features(_load_x(data, pid, g, "windows10" if ten else "windows19"), channels)
        for p in PREFIXES:
            rows[p].append(f[p])
        if log and (j + 1) % 200 == 0:
            log(f"spectral features: {j + 1} / {len(todo)} patients")
    out = {}
    for p in PREFIXES:
        new = pd.DataFrame(np.array(rows[p], dtype=np.float64).reshape(len(todo), len(names)),
                           index=pd.Index([t[0] for t in todo], name="pid"), columns=names)
        out[p] = (pd.concat([cached[p], new]) if todo else cached[p]) if cached else new
    if cdir and todo:
        cdir.mkdir(parents=True, exist_ok=True)
        for p in PREFIXES:
            out[p].to_csv(cdir / f"{p}.csv")
    return {p: df.loc[pids] for p, df in out.items()}


def make_model(name, seed):
    if name == "spectral_lr":
        return make_pipeline(StandardScaler(), LogisticRegression(**LR_PARAMS))
    if name == "spectral_gbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(random_state=seed, **GBM_PARAMS)
    raise ValueError(name)
