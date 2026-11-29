"""Level 0 microstates + logistic regression (PC4; ops prompt PC4/01, step 3).

Reuses experiments/microstates.py (the Alzheimer's study code) with its settings:
  - GFP peaks of the 2-20 Hz band `x_ms`, at most MAX_PEAKS = 1500 per patient (random subset, fold seed);
  - maps: Pycrostates modified k-means, K = 4, n_init = 20, max_iter = 300, polarity-invariant, fitted on the
    pooled peaks of the fold's TRAINING patients only (never validation, T1 test, T2 or T3 patients);
  - backfitting: label = argmax |spatial correlation| with the 4 maps, no smoothing (min segment 0);
  - the 24 features of microstates.features(): coverage, mean duration, occurrence per state, 12 transitions;
  - LogisticRegression(C=0.5, class_weight="balanced") after StandardScaler, as in run_experiment.py.

The package holds 4-s windows, not one continuous recording. Windows whose start times follow each other
(start_s step 4 s) are joined into one continuous run; segments and transitions never cross a gap between runs.
For a single run, features_runs() equals microstates.features() exactly (tested).
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import microstates as msx
from experiments.epilepsy.level0.common import CH19, PREFIXES, SFREQ, WIN

K = msx.N_STATES                     # 4
MAX_PEAKS = 1500
N_INIT = 20
LR_PARAMS = {"C": 0.5, "class_weight": "balanced", "max_iter": 5000}
FEATURE_NAMES = list(msx.FEATURE_NAMES)


def patient_peaks(x_ms, rng):
    """x_ms: [n_win, 19, 512] -> (19, <= MAX_PEAKS) maps at GFP peaks, found window by window."""
    peaks = np.concatenate([msx.gfp_peaks(np.asarray(w, dtype=np.float64)) for w in x_ms], axis=1)
    if peaks.shape[1] > MAX_PEAKS:
        peaks = peaks[:, np.sort(rng.choice(peaks.shape[1], MAX_PEAKS, replace=False))]
    return peaks


def fit_fold_maps(train_set, seed, load=None):
    """Maps from the GFP peaks of the training patients only. Returns (maps [4, 19], GEV, pids used)."""
    rng = np.random.default_rng(seed)
    load = load or (lambda pid: train_set.windows(pid, band="x_ms"))
    used = list(train_set.pids)
    peaks = [patient_peaks(load(pid), rng) for pid in used]
    maps, gev = msx.fit_maps(peaks, CH19, SFREQ, seed=seed, n_init=N_INIT)
    return maps, gev, used


def contiguous_runs(start_s, win_s=WIN / SFREQ):
    """Indices where a new continuous run starts (start time not exactly one window after the previous one)."""
    s = np.asarray(start_s, dtype=np.float64)
    brk = np.flatnonzero(np.abs(np.diff(s) - win_s) > 1e-3) + 1
    return np.r_[0, brk]


def features_runs(label_runs, sfreq=SFREQ):
    """24 features over several continuous label runs: the same definitions as microstates.features(),
    with segments and transitions counted inside runs only."""
    lengths, states, trans = [], [], np.zeros((K, K))
    n_total = 0
    for lab in label_runs:
        lab = np.asarray(lab)
        if lab.size == 0:
            continue
        n_total += lab.size
        change = np.flatnonzero(np.diff(lab)) + 1
        st = np.r_[0, change]
        lengths.append(np.diff(np.r_[st, lab.size]))
        rs = lab[st]
        states.append(rs)
        for a, b in zip(rs[:-1], rs[1:]):
            trans[a, b] += 1
    lengths, states = np.concatenate(lengths), np.concatenate(states)
    all_lab = np.concatenate([np.asarray(r) for r in label_runs])
    dur_s = n_total / sfreq
    cov, mdur, occ = [], [], []
    for k in range(K):
        m = states == k
        cov.append(np.mean(all_lab == k))
        mdur.append(lengths[m].mean() / sfreq * 1000 if m.any() else 0.0)
        occ.append(m.sum() / dur_s)
    trans /= max(trans.sum(), 1)
    tr = [trans[i, j] for i in range(K) for j in range(K) if i != j]
    return np.array(cov + mdur + occ + tr, dtype=np.float64)


def window_labels(x_ms, maps):
    """[n_win, 512] backfitted labels (argmax |correlation|), window by window."""
    return np.stack([msx.corr_sequence(np.asarray(w, dtype=np.float64), maps).argmax(0) for w in x_ms])


def patient_features(x_ms, start_s, maps) -> dict:
    """{prefix name: 24 features} for all windows and the first 1 / 2 / 5 / 10 minutes."""
    labs = window_labels(x_ms, maps)
    n = labs.shape[0]
    starts = contiguous_runs(start_s)
    out = {}
    for name, k in PREFIXES.items():
        k = n if k is None else min(k, n)
        bounds = [b for b in starts if b < k] + [k]
        runs = [labs[a:b].reshape(-1) for a, b in zip(bounds[:-1], bounds[1:])]
        out[name] = features_runs(runs)
    return out


def make_model(name="microstates_lr", seed=0):
    if name != "microstates_lr":
        raise ValueError(name)
    return make_pipeline(StandardScaler(), LogisticRegression(**LR_PARAMS))
