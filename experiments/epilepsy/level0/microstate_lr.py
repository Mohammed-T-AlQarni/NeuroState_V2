"""Level 0 microstates + logistic regression (PC4; ops prompts PC4/01 step 3, PC4/04).

Maps (5 Dec, DECISIONS "Study template final", preregistration amendment 1):
  - microstates_lr:        the ONE study template (study_template.json, SHA-256 pinned in
                           study_template.TEMPLATE_SHA256), the same 4 maps in every fold, run and model: study_maps();
  - microstates_koenig_lr: the Koenig 2002 A-D maps (secondary analysis): koenig_maps().
  No map is fitted per fold any more. fit_fold_maps() below (per-fold fit, Koenig order; 3 Dec) is kept only for
  tests and the record.

Reuses experiments/microstates.py (the Alzheimer's study code) with its settings:
  - backfitting labels EVERY sample of the 2-20 Hz band `x_ms` (no peak or sample dropped; amendment 1):
    label = argmax |spatial correlation| with the 4 maps, no smoothing (min segment 0);
  - the 24 features of microstates.features(): coverage, mean duration, occurrence per state, 12 transitions;
  - LogisticRegression(C=0.5, class_weight="balanced") after StandardScaler, as in run_experiment.py.

The package holds 4-s windows, not one continuous recording. Windows whose start times follow each other
(start_s step 4 s) are joined into one continuous run; segments and transitions never cross a gap between runs.
For a single run, features_runs() equals microstates.features() exactly (tested).
"""
from pathlib import Path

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
    """x_ms: [n_win, 19, 512] -> (19, <= MAX_PEAKS) maps at GFP peaks, found window by window.
    (Per-patient cap of PC4/01; the shared map function uses the total cap below.)"""
    peaks = all_peaks(x_ms)
    if peaks.shape[1] > MAX_PEAKS:
        peaks = peaks[:, np.sort(rng.choice(peaks.shape[1], MAX_PEAKS, replace=False))]
    return peaks


# ------------------------------------------------------------------------- shared map function (3 Dec)
MAX_TOTAL_PEAKS = 200_000            # GFP peaks in total over the training patients (DECISIONS 3 Dec)
KEEP_FACTOR = 4                      # first pass keeps up to 4 x the equal share per patient


def all_peaks(x_ms) -> np.ndarray:
    """(19, n) maps at every GFP peak, window by window (a peak never spans two windows)."""
    p = [msx.gfp_peaks(np.asarray(w, dtype=np.float64)) for w in x_ms]
    return np.concatenate(p, axis=1) if p else np.zeros((len(CH19), 0))


def peak_shares(counts, total, rng) -> np.ndarray:
    """Equal number of peaks per patient, at most `total` overall: q per patient (all of a patient's peaks
    if fewer), q as large as possible; the remainder (< number of patients with more than q) goes one
    each to patients picked at random (seeded) among those with peaks left. Shares differ by at most 1."""
    c = np.asarray(counts, dtype=np.int64)
    if c.sum() <= total:
        return c.copy()
    lo, hi = 0, int(c.max())                      # largest q with sum(min(c, q)) <= total
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if np.minimum(c, mid).sum() <= total else (lo, mid - 1)
    share = np.minimum(c, lo)
    extra = total - int(share.sum())
    if extra > 0:
        more = np.flatnonzero(c > lo)
        share[rng.choice(more, extra, replace=False)] += 1
    return share


def _patient_rng(seed, i):
    return np.random.default_rng([int(seed), int(i)])


def pooled_peaks(pids, load, seed, total=MAX_TOTAL_PEAKS):
    """GFP peaks of the training patients, at most `total` in all, equal per patient (peak_shares).
    Each patient's subset is the first `share` entries of a seeded permutation of all its peaks, so it
    depends on the seed and the patient's position only. A patient whose share exceeds what the first pass
    kept (many patients with few peaks) is read again. Returns (list of (19, share_i) arrays, shares)."""
    n = max(len(pids), 1)
    keep = max(1, KEEP_FACTOR * (total // n))
    kept, counts = [], []
    for i, pid in enumerate(pids):
        p = all_peaks(load(pid))
        perm = _patient_rng(seed, i).permutation(p.shape[1])[:keep]
        kept.append(p[:, perm])
        counts.append(p.shape[1])
    shares = peak_shares(counts, total, np.random.default_rng([int(seed), 2**31 - 1]))
    out = []
    for i, pid in enumerate(pids):
        s = int(shares[i])
        if s > kept[i].shape[1]:                  # second pass: same permutation, longer prefix
            p = all_peaks(load(pid))
            kept[i] = p[:, _patient_rng(seed, i).permutation(p.shape[1])]
        out.append(kept[i][:, :s])
        kept[i] = None
    return out, shares


def order_to_template(maps, template):
    """Put fitted maps in template (Koenig A-D) order: |r| of each fitted map with each template map
    (both average-referenced), one-to-one assignment maximising the summed |r|, sign flipped so r > 0.
    Returns (ordered maps [K, C], match |r| [K] in template order)."""
    from scipy.optimize import linear_sum_assignment
    a = msx._unit(np.asarray(maps, dtype=np.float64), 1)
    t = msx._unit(np.asarray(template, dtype=np.float64), 1)
    r = a @ t.T                                   # [fitted, template]
    rows, cols = linear_sum_assignment(-np.abs(r))
    out = np.empty_like(np.asarray(maps, dtype=np.float64))
    match = np.empty(len(cols))
    for i, j in zip(rows, cols):
        s = 1.0 if r[i, j] >= 0 else -1.0
        out[j] = s * np.asarray(maps[i], dtype=np.float64)
        match[j] = abs(r[i, j])
    return out, match


def _template_for(train_set):
    """The local Koenig copy; for a FAKE package without one, the synthetic stand-in."""
    from experiments.epilepsy.level0 import koenig_template as KT
    try:
        return KT.load_template()
    except (FileNotFoundError, RuntimeError):
        root = getattr(train_set, "root", None)
        if root is not None and _is_fake(root):
            return KT.synthetic_template()
        raise


def _is_fake(root) -> bool:
    import json
    from pathlib import Path
    try:
        return bool(json.loads((Path(root) / "PACKAGE_INFO.json").read_text()).get("fake", False))
    except (OSError, ValueError):
        return False


MAP_SOURCES = {"microstates_lr": "study template", "microstates_koenig_lr": "Koenig 2002 (secondary)"}


def study_maps(path=None):
    """THE map source of every map user from 5 Dec: the study template, SHA-256 pinned. A missing file or one with
    another SHA-256 raises (the job stops). Returns (maps [4, 19] float64, record for results.json)."""
    from experiments.epilepsy import study_template as ST
    p = Path(path) if path else ST.default_path()
    maps = ST.load_template(p, sha256=ST.TEMPLATE_SHA256)
    return maps, {"source": MAP_SOURCES["microstates_lr"], "file": p.name, "sha256": ST.TEMPLATE_SHA256,
                  "labels": ["1", "2", "3", "4"], "backfit": BACKFIT_RULE}


def koenig_maps(fit_set=None):
    """Koenig 2002 A-D maps (secondary analysis): the local copy (pinned source); the synthetic stand-in only for a
    FAKE package without one. Returns (maps [4, 19], record for results.json)."""
    import hashlib
    from experiments.epilepsy.level0 import koenig_template as KT
    try:
        p = KT.default_path()
        sha = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
    except RuntimeError:
        p, sha = None, None
    maps = _template_for(fit_set)
    return maps, {"source": MAP_SOURCES["microstates_koenig_lr"], "file": p.name if sha else None,
                  "sha256": sha if sha else "synthetic stand-in (fake package)",
                  "labels": ["A", "B", "C", "D"], "backfit": BACKFIT_RULE}


BACKFIT_RULE = "every sample of x_ms, argmax |r| with the 4 maps, no smoothing"


def fit_fold_maps(train_set, seed, load=None, template=None):
    """TESTS AND RECORD ONLY since 5 Dec (jobs use study_maps / koenig_maps). The 3 Dec map function: maps from the GFP peaks of the
    training patients only: at most MAX_TOTAL_PEAKS peaks in total, equal per patient (pooled_peaks), Pycrostates
    modified k-means (K = 4, n_init = 20), then Koenig 2002 A-D order (order_to_template).
    Returns (maps [4, 19] in A-D order, GEV, pids used, match |r| [4]); callers that take out[0] or unpack
    the first three items are unaffected."""
    load = load or (lambda pid: train_set.windows(pid, band="x_ms"))
    used = list(train_set.pids)
    peaks, _ = pooled_peaks(used, load, seed)
    maps, gev = msx.fit_maps(peaks, CH19, SFREQ, seed=seed, n_init=N_INIT)
    tpl = _template_for(train_set) if template is None else template
    maps, match = order_to_template(maps, tpl)
    return maps, gev, used, match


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
    """The same classifier for both map sources (microstates_lr, microstates_koenig_lr)."""
    if name not in MAP_SOURCES:
        raise ValueError(name)
    return make_pipeline(StandardScaler(), LogisticRegression(**LR_PARAMS))
