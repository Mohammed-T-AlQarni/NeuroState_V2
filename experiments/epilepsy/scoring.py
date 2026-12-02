"""Patient-level and seizure-event scoring (ops repo shared/INTERFACES.md; PC3 owns this file).

    patient_metrics(y_true, y_score)              auc, bal_acc (at 0.5), sens_at_90spec, brier, ece, n_pos, n_neg
    threshold_at_specificity(y_val, s_val, 0.90)  threshold fixed on T1 VALIDATION patients only, used for T2 / T3
    flagged_share(scores, thr)                    T2: share of normal-EEG patients flagged (score >= thr);
                                                  T3: share of epilepsy patients flagged
    seizure_events / seizure_event_metrics        stage 1: window probabilities -> events; any-overlap event
                                                  sensitivity and false alarms per 24 h of background

Conventions: label 1 = epilepsy (or seizure); a patient is flagged when score >= threshold.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

SPEC_TARGET = 0.90
ECE_BINS = 10


def _arrays(y_true, y_score):
    y = np.asarray(y_true, dtype=np.int64).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    if y.shape != s.shape:
        raise ValueError("y_true and y_score differ in length")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y_true must be 0 / 1")
    if not np.isfinite(s).all():
        raise ValueError("y_score has NaN or inf")
    return y, s


def sens_at_specificity(y_true, y_score, spec=SPEC_TARGET) -> float:
    """Highest sensitivity on the ROC curve at specificity >= spec (false-positive rate <= 1 - spec)."""
    y, s = _arrays(y_true, y_score)
    if y.min() == y.max():
        return float("nan")
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= (1 - spec) + 1e-12
    return float(tpr[ok].max())


def expected_calibration_error(y_true, y_prob, n_bins=ECE_BINS) -> float:
    """ECE with equal-width bins on [0, 1]: sum over bins of (bin share) * |mean prob - share positive|."""
    y, p = _arrays(y_true, y_prob)
    if len(y) == 0:
        return float("nan")
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for k in range(n_bins):
        m = b == k
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


def balanced_accuracy(y_true, y_score, thr=0.5) -> float:
    y, s = _arrays(y_true, y_score)
    pred = s >= thr
    parts = [np.mean(pred[y == 1]) if (y == 1).any() else np.nan, np.mean(~pred[y == 0]) if (y == 0).any() else np.nan]
    return float(np.nanmean(parts)) if not np.isnan(parts).all() else float("nan")


def patient_metrics(y_true, y_score, thr=0.5, spec=SPEC_TARGET) -> dict:
    """One score per patient (a probability in [0, 1]). AUC and sens_at_90spec are NaN with only one class."""
    y, s = _arrays(y_true, y_score)
    two = y.min() != y.max() if len(y) else False
    return {"auc": float(roc_auc_score(y, s)) if two else float("nan"),
            "bal_acc": balanced_accuracy(y, s, thr),
            "sens_at_90spec": sens_at_specificity(y, s, spec) if two else float("nan"),
            "brier": float(np.mean((s - y) ** 2)) if len(y) else float("nan"),
            "ece": expected_calibration_error(y, s),
            "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum())}


def threshold_at_specificity(y_val, s_val, spec=SPEC_TARGET) -> float:
    """Lowest threshold t with specificity >= spec on the validation patients (flag = score >= t), i.e. the
    most sensitive threshold that keeps the specificity. Fixed on T1 validation patients only (RULES 8)."""
    y, s = _arrays(y_val, s_val)
    neg = np.sort(s[y == 0])
    if len(neg) == 0:
        raise ValueError("no negative validation patients: specificity undefined")
    cands = np.unique(np.r_[s, np.nextafter(neg.max(), np.inf)])
    for t in cands:                                  # ascending: the first that meets the target is the lowest
        if np.mean(neg < t) >= spec - 1e-12:
            return float(t)
    return float(cands[-1])                          # pragma: no cover - nextafter(max) always meets it


def flagged_share(scores, thr) -> dict:
    """Share of patients with score >= thr (T2: wrongly flagged normals; T3: correctly flagged epilepsy)."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    k = int((s >= thr).sum())
    return {"flagged": k, "n": int(len(s)), "share": float(k / len(s)) if len(s) else float("nan")}


# ------------------------------------------------------------------------------------------- seizure events

def _recordings(start_s):
    """Split window indices into recordings: start_s restarts at 0 for each recording (shared/INTERFACES.md)."""
    st = np.asarray(start_s, dtype=np.float64)
    cut = np.flatnonzero(np.diff(st) <= 0) + 1
    return np.split(np.arange(len(st)), cut)


def _runs(mask, start, win_s):
    """[start, end) intervals in seconds of consecutive True windows (windows joined only if back to back)."""
    ev = []
    cur = None
    for m, t in zip(mask, start):
        if m and cur is not None and abs(t - cur[1]) < 1e-6:
            cur[1] = t + win_s
        elif m:
            if cur is not None:
                ev.append(tuple(cur))
            cur = [t, t + win_s]
        else:
            if cur is not None:
                ev.append(tuple(cur))
            cur = None
    if cur is not None:
        ev.append(tuple(cur))
    return ev


def seizure_events(prob, start_s, thr=0.5, min_dur_s=8.0, merge_gap_s=0.0, win_s=4.0):
    """Window probabilities -> hypothesis events per recording: [(recording, start, end)].
    Windows with prob >= thr form runs; runs closer than merge_gap_s are merged; events shorter than min_dur_s
    are dropped. Defaults (thr 0.5, min 8 s = 2 windows, no merging) await the director's confirmation."""
    p = np.asarray(prob, dtype=np.float64)
    st = np.asarray(start_s, dtype=np.float64)
    out = []
    for r, idx in enumerate(_recordings(st)):
        ev = _runs(p[idx] >= thr, st[idx], win_s)
        merged = []
        for a, b in ev:
            if merged and a - merged[-1][1] <= merge_gap_s + 1e-9:
                merged[-1] = (merged[-1][0], b)
            else:
                merged.append((a, b))
        out += [(r, a, b) for a, b in merged if b - a >= min_dur_s - 1e-9]
    return out


def reference_events(y, start_s, win_s=4.0):
    """Reference seizure events from window labels (y = 1), consecutive windows joined: [(recording, start, end)]."""
    yy = np.asarray(y).astype(bool)
    st = np.asarray(start_s, dtype=np.float64)
    return [(r, a, b) for r, idx in enumerate(_recordings(st)) for a, b in _runs(yy[idx], st[idx], win_s)]


def seizure_event_metrics(y, prob, start_s, thr=0.5, min_dur_s=8.0, merge_gap_s=0.0, win_s=4.0) -> dict:
    """Any-overlap scoring over one or more patients' windows (concatenate patients; start_s restarting at 0 marks a
    new recording, so pass each patient's windows in stored order).
      event sensitivity = reference events overlapped by at least one hypothesis event / reference events
      false alarms      = hypothesis events overlapping no reference event, per 24 h of background
                          (background = windows with y = 0, x win_s)."""
    yy = np.asarray(y).astype(int)
    ref = reference_events(yy, start_s, win_s)
    hyp = seizure_events(prob, start_s, thr, min_dur_s, merge_gap_s, win_s)
    ov = lambda e, f: e[0] == f[0] and e[1] < f[2] and f[1] < e[2]
    hit = sum(any(ov(e, h) for h in hyp) for e in ref)
    fa = sum(not any(ov(h, e) for e in ref) for h in hyp)
    bg_h = float((yy == 0).sum()) * win_s / 3600.0
    return {"n_ref_events": len(ref), "n_hyp_events": len(hyp), "detected": int(hit),
            "event_sensitivity": hit / len(ref) if ref else float("nan"), "false_alarms": int(fa),
            "background_hours": bg_h, "fa_per_24h": fa / bg_h * 24.0 if bg_h > 0 else float("nan"),
            "settings": {"thr": thr, "min_dur_s": min_dur_s, "merge_gap_s": merge_gap_s, "win_s": win_s}}


def bootstrap_ci(y_true, y_score, metric="auc", n=None, seed=None, stratified=True):
    """(lo, hi) 95% patient-bootstrap interval, the form PC4's stand-in returned (checks/dataset_detector.py).
    One implementation: this is stats.bootstrap_ci (n and seed default to its N_BOOT and BOOT_SEED)."""
    from experiments.epilepsy import stats   # stats imports this module
    kw = {k: v for k, v in (("n", n), ("seed", seed)) if v is not None}
    r = stats.bootstrap_ci(y_true, y_score, metric=metric, stratified=stratified, **kw)
    return r["lo"], r["hi"]
