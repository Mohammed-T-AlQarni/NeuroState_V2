"""Statistics for the epilepsy study (ops repo shared/INTERFACES.md; PC3 owns this file).

    bootstrap_ci(y, s, metric="auc", n=2000, seed=12345, stratified=True)
        patient bootstrap 95% interval. s may be [n_patients] or [n_patients, n_repeats]: with repeats the metric is
        averaged over the repeat columns in every resample (as summarize_main.boot_auc does).
    bootstrap_diff_ci(y, s_a, s_b, ...)        paired patient bootstrap of metric(a) - metric(b)
    corrected_ttest(diffs, n_test, n_train)    Nadeau-Bengio corrected resampled t-test (summarize_main.corrected_t)
    paired_fold_diffs(folds, a, b, metric)     paired per-fold differences for a preregistered comparison, with the
                                               test/train ratio taken from the real fold sizes (n_test, n_train)
    holm(pvalues)                              Holm step-down adjusted p-values across the preregistered comparisons
                                               (added by PC4, PC4/14)

Bootstrap settings as the earlier NeuroState analyses (experiments/summarize_main.py): 2000 resamples, seed 12345,
stratified by label, percentile interval.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.summarize_main import BOOT_SEED, N_BOOT, corrected_t
from experiments.epilepsy import scoring

METRICS = {
    "auc": lambda y, s: scoring.patient_metrics(y, s)["auc"],
    "bal_acc": lambda y, s: scoring.balanced_accuracy(y, s),
    "sens_at_90spec": lambda y, s: scoring.sens_at_specificity(y, s),
    "brier": lambda y, s: float(np.mean((np.asarray(s, float) - np.asarray(y)) ** 2)),
}
# preregistered comparisons (shared/PLAN.md, *Two rounds*): (name, version a, version b)
PREREGISTERED = [
    ("run_B_vs_A", "B", "A"), ("run_C_vs_B", "C", "B"),
    ("pre_vs_scratch", "pre", "scratch"),
    ("level_vs_level_below", "level n", "level n-1"),
    ("hybrid_vs_eegnet", "hybrid", "eegnet"),
]


def _metric(metric):
    if callable(metric):
        return metric
    try:
        return METRICS[metric]
    except KeyError:
        raise ValueError(f"unknown metric {metric!r}; one of {sorted(METRICS)} or a function") from None


def _value(f, y, s):
    """Metric of one sample; with repeat columns the mean over the columns."""
    if s.ndim == 1:
        return f(y, s)
    return float(np.mean([f(y, s[:, c]) for c in range(s.shape[1])]))


def _draws(y, n, seed, stratified):
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for _ in range(n):
        if stratified:
            yield np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        else:
            yield rng.choice(len(y), len(y))


def bootstrap_ci(y_true, y_score, metric="auc", n=N_BOOT, seed=BOOT_SEED, stratified=True, level=0.95) -> dict:
    """Patient bootstrap: {"metric", "point", "lo", "hi", "n", "seed", "stratified", "n_valid"}."""
    y = np.asarray(y_true, dtype=np.int64).ravel()
    s = np.asarray(y_score, dtype=np.float64)
    if s.shape[0] != len(y):
        raise ValueError("y_true and y_score differ in length")
    f = _metric(metric)
    vals = []
    for idx in _draws(y, n, seed, stratified):
        yy = y[idx]
        vals.append(_value(f, yy, s[idx]) if yy.min() != yy.max() else np.nan)
    vals = np.asarray(vals, dtype=float)
    a = (1 - level) / 2 * 100
    lo, hi = np.nanpercentile(vals, [a, 100 - a]) if np.isfinite(vals).any() else (np.nan, np.nan)
    return {"metric": metric if isinstance(metric, str) else getattr(metric, "__name__", "custom"),
            "point": _value(f, y, s), "lo": float(lo), "hi": float(hi), "n": int(n), "seed": int(seed),
            "stratified": bool(stratified), "n_valid": int(np.isfinite(vals).sum()), "samples": vals}


def bootstrap_diff_ci(y_true, s_a, s_b, metric="auc", n=N_BOOT, seed=BOOT_SEED, stratified=True, level=0.95) -> dict:
    """Paired patient bootstrap of metric(a) - metric(b) (same resampled patients for both)."""
    y = np.asarray(y_true, dtype=np.int64).ravel()
    a_, b_ = np.asarray(s_a, float), np.asarray(s_b, float)
    f = _metric(metric)
    vals = []
    for idx in _draws(y, n, seed, stratified):
        yy = y[idx]
        vals.append(_value(f, yy, a_[idx]) - _value(f, yy, b_[idx]) if yy.min() != yy.max() else np.nan)
    vals = np.asarray(vals, float)
    q = (1 - level) / 2 * 100
    lo, hi = np.nanpercentile(vals, [q, 100 - q])
    return {"point": _value(f, y, a_) - _value(f, y, b_), "lo": float(lo), "hi": float(hi), "n": int(n),
            "seed": int(seed), "p_two_sided": float(min(1.0, 2 * min(np.nanmean(vals <= 0), np.nanmean(vals >= 0))))}


def corrected_ttest(diffs, n_test, n_train):
    """Nadeau & Bengio (2003) corrected resampled t-test on per-fold differences -> (t, p two-sided).
    Same function as experiments/summarize_main.corrected_t (note: that one takes n_train before n_test)."""
    d = np.asarray(diffs, dtype=float)
    if len(d) < 2:
        return float("nan"), float("nan")
    return corrected_t(d, n_train, n_test)


def holm(pvalues) -> np.ndarray:
    """Holm (1979) step-down adjusted p-values, in the input order: the k-th smallest of m p-values is multiplied by
    (m - k + 1), a running maximum keeps them monotone, and they are capped at 1. NaN stays NaN and does not count
    in m (an incomplete comparison is not part of the family)."""
    p = np.asarray(pvalues, dtype=float).ravel()
    out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    if len(ok) == 0:
        return out
    if ((p[ok] < 0) | (p[ok] > 1)).any():
        raise ValueError("p-values must be in [0, 1]")
    order = ok[np.argsort(p[ok], kind="mergesort")]
    m = len(order)
    out[order] = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    return out


def paired_fold_diffs(folds: pd.DataFrame, a, b, metric="auc", by="model", keys=("repeat", "fold"),
                      n_test_col="n_test", n_train_col="n_train") -> dict:
    """Per-fold differences metric(a) - metric(b) for rows where folds[by] is a / b, matched on `keys`.
    The test/train ratio for the corrected t-test is the mean of the real fold sizes (columns n_test, n_train)."""
    x = folds[folds[by] == a].set_index(list(keys)).sort_index()
    z = folds[folds[by] == b].set_index(list(keys)).sort_index()
    if not x.index.equals(z.index):
        raise ValueError(f"{a} and {b} do not have the same folds")
    if len(x) == 0:
        raise ValueError(f"no folds for {a} / {b}")
    d = (x[metric] - z[metric]).to_numpy(float)
    n_test = float(x[n_test_col].mean()) if n_test_col in x else float("nan")
    n_train = float(x[n_train_col].mean()) if n_train_col in x else float("nan")
    t, p = corrected_ttest(d, n_test, n_train)
    return {"a": a, "b": b, "metric": metric, "n_folds": int(len(d)), "diffs": d.tolist(),
            "diff_mean": float(d.mean()), "diff_sd": float(d.std(ddof=1)) if len(d) > 1 else float("nan"),
            "better": int((d > 1e-12).sum()), "tied": int((np.abs(d) <= 1e-12).sum()),
            "worse": int((d < -1e-12).sum()), "n_test": n_test, "n_train": n_train,
            "corrected_t": t, "corrected_p": p}
