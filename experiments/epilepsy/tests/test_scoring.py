"""PC3/01: scoring.py and stats.py on hand-made examples with known answers, and against the earlier analysis code
(experiments/summarize_main.py, improve_analysis.py: the functions confirmation.py uses)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import brier_score_loss, roc_auc_score

from experiments.epilepsy import scoring, stats

EXP = Path(__file__).resolve().parents[2]          # experiments/ (the older scripts import each other by name)


# ------------------------------------------------------------------------------------------ patient metrics

def test_perfect_scores():
    y = [0, 0, 0, 1, 1, 1]
    m = scoring.patient_metrics(y, [0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert m["auc"] == 1.0 and m["bal_acc"] == 1.0 and m["sens_at_90spec"] == 1.0
    assert m["n_pos"] == 3 and m["n_neg"] == 3
    assert m["brier"] == pytest.approx(np.mean([0.01, 0.04, 0.09, 0.09, 0.04, 0.01]))


def test_uninformative_scores():
    y = [0, 1] * 10
    m = scoring.patient_metrics(y, [0.5] * 20)
    assert m["auc"] == 0.5
    assert m["bal_acc"] == 0.5                       # everyone flagged at 0.5: sens 1, spec 0
    assert m["sens_at_90spec"] == 0.0                # no threshold separates anyone


def test_inverted_scores():
    m = scoring.patient_metrics([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9])
    assert m["auc"] == 0.0 and m["bal_acc"] == 0.0


def test_known_sensitivity_at_90_specificity_and_threshold():
    neg = np.arange(10) / 10                         # 0.0 ... 0.9
    pos = np.array([0.95, 0.85, 0.75, 0.65, 0.55, 0.05, 0.04, 0.03, 0.02, 0.01])
    y = np.r_[np.zeros(10), np.ones(10)]
    s = np.r_[neg, pos]
    # specificity >= 0.9 allows one negative (0.9) above the threshold: only 0.95 and 0.85 of the positives
    assert scoring.sens_at_specificity(y, s, 0.90) == pytest.approx(0.2)
    thr = scoring.threshold_at_specificity(y, s, 0.90)
    assert thr == pytest.approx(0.85)
    assert np.mean(neg < thr) >= 0.9 and np.mean(pos >= thr) == pytest.approx(0.2)
    # stricter target: no negative above -> threshold just above the highest negative
    t100 = scoring.threshold_at_specificity(y, s, 1.0)
    assert 0.9 < t100 <= 0.95 and np.mean(pos >= t100) == pytest.approx(0.1)


def test_threshold_needs_negatives():
    with pytest.raises(ValueError):
        scoring.threshold_at_specificity([1, 1], [0.2, 0.3])


def test_brier_matches_sklearn_and_one_class_auc_is_nan():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 2, 50), rng.random(50)
    assert scoring.patient_metrics(y, p)["brier"] == pytest.approx(brier_score_loss(y, p))
    assert scoring.patient_metrics(y, p)["auc"] == pytest.approx(roc_auc_score(y, p))
    one = scoring.patient_metrics([1, 1, 1], [0.2, 0.5, 0.9])
    assert np.isnan(one["auc"]) and np.isnan(one["sens_at_90spec"])


def test_expected_calibration_error():
    assert scoring.expected_calibration_error([1, 1, 1, 1, 0], [0.8] * 5) == pytest.approx(0.0)
    assert scoring.expected_calibration_error([0, 0, 0], [0.9, 0.9, 0.9]) == pytest.approx(0.9)
    # two bins: 0.15 with 1/2 positive (|0.15-0.5|), 0.85 with 2/2 positive (|0.85-1|), each half the patients
    assert scoring.expected_calibration_error([0, 1, 1, 1], [0.15, 0.15, 0.85, 0.85]) == pytest.approx(0.25)


def test_flagged_share():
    f = scoring.flagged_share([0.1, 0.5, 0.7, 0.9], 0.7)
    assert f == {"flagged": 2, "n": 4, "share": 0.5}


def test_inputs_checked():
    with pytest.raises(ValueError):
        scoring.patient_metrics([0, 1], [0.5])
    with pytest.raises(ValueError):
        scoring.patient_metrics([0, 2], [0.5, 0.5])
    with pytest.raises(ValueError):
        scoring.patient_metrics([0, 1], [0.5, np.nan])


# ------------------------------------------------------------------------------------------ seizure events

def _seizure_case():
    # recording 1: 40 windows (start 0, 4, ...), seizure in windows 5-7; recording 2: 10 windows, seizure 2-3
    st = np.r_[np.arange(40) * 4.0, np.arange(10) * 4.0]
    y = np.zeros(50, int)
    y[5:8] = 1
    y[42:44] = 1
    p = np.zeros(50)
    p[5:7] = 0.9          # detects seizure 1 (8 s)
    p[20] = 0.9           # 4 s: shorter than min_dur 8 s -> dropped
    p[30:32] = 0.9        # 8 s, no seizure -> 1 false alarm
    return y, p, st


def test_seizure_events_and_metrics():
    y, p, st = _seizure_case()
    ev = scoring.seizure_events(p, st, thr=0.5, min_dur_s=8.0)
    assert ev == [(0, 20.0, 28.0), (0, 120.0, 128.0)]
    ref = scoring.reference_events(y, st)
    assert ref == [(0, 20.0, 32.0), (1, 8.0, 16.0)]
    m = scoring.seizure_event_metrics(y, p, st, thr=0.5, min_dur_s=8.0)
    assert m["n_ref_events"] == 2 and m["detected"] == 1 and m["event_sensitivity"] == 0.5
    assert m["false_alarms"] == 1
    bg_h = (50 - 5) * 4 / 3600
    assert m["background_hours"] == pytest.approx(bg_h)
    assert m["fa_per_24h"] == pytest.approx(24 / bg_h)


def test_seizure_min_duration_and_merging():
    y, p, st = _seizure_case()
    assert len(scoring.seizure_events(p, st, min_dur_s=4.0)) == 3
    p2 = np.zeros(50)
    p2[[10, 12]] = 0.9                                  # two 4-s runs, 4 s apart
    assert scoring.seizure_events(p2, st, min_dur_s=8.0, merge_gap_s=4.0) == [(0, 40.0, 52.0)]
    assert scoring.seizure_events(p2, st, min_dur_s=8.0, merge_gap_s=0.0) == []


def test_events_do_not_cross_recordings():
    st = np.r_[np.arange(5) * 4.0, np.arange(5) * 4.0]
    p = np.r_[np.zeros(4), 0.9, 0.9, np.zeros(4)]       # last window of rec 1 + first of rec 2
    assert scoring.seizure_events(p, st, min_dur_s=8.0) == []


# ------------------------------------------------------------------------------------------ statistics

@pytest.fixture(scope="module")
def old_stats():
    sys.path.insert(0, str(EXP))
    import summarize_main
    try:
        import improve_analysis
    except Exception:                                    # pragma: no cover - needs the older scripts' imports
        improve_analysis = None
    return summarize_main, improve_analysis


def _oof(n_pos=14, n_neg=11, repeats=1, seed=3):
    rng = np.random.default_rng(seed)
    subj = [f"s{i:03d}" for i in range(n_pos + n_neg)]
    lab = np.r_[np.ones(n_pos, int), np.zeros(n_neg, int)]
    rows = []
    for r in range(repeats):
        prob = np.clip(0.5 + 0.25 * (lab - 0.5) + 0.2 * rng.standard_normal(len(lab)), 0, 1)
        rows += [{"subject": s, "label": l, "model": "m", "repeat": r, "prob": p} for s, l, p in zip(subj, lab, prob)]
    return pd.DataFrame(rows).sort_values(["subject", "repeat"]).reset_index(drop=True)


@pytest.mark.parametrize("repeats", [1, 3])
def test_bootstrap_matches_summarize_main(old_stats, repeats):
    sm, _ = old_stats
    oof = _oof(repeats=repeats)
    point, boots = sm.boot_auc(oof, ["m"], np.random.default_rng(sm.BOOT_SEED))
    piv = oof.pivot_table(index="subject", columns="repeat", values="prob")
    subj = oof[["subject", "label"]].drop_duplicates().set_index("subject").label
    y = subj.to_numpy()
    s = piv.loc[subj.index].to_numpy()
    ci = stats.bootstrap_ci(y, s if repeats > 1 else s[:, 0], "auc")
    assert ci["n"] == 2000 and ci["seed"] == 12345 and ci["stratified"]
    assert ci["point"] == pytest.approx(point["m"])
    np.testing.assert_allclose(ci["samples"], boots["m"])
    lo, hi = np.percentile(boots["m"], [2.5, 97.5])
    assert (ci["lo"], ci["hi"]) == pytest.approx((lo, hi))


def test_corrected_ttest_matches_summarize_main(old_stats):
    sm, _ = old_stats
    d = np.array([0.02, -0.01, 0.05, 0.03, 0.00, 0.04, 0.01, -0.02, 0.06, 0.02])
    assert stats.corrected_ttest(d, n_test=40, n_train=160) == pytest.approx(sm.corrected_t(d, 160, 40))
    # hand check of the formula: t = mean / sqrt((1/n + n_test/n_train) * var)
    t = d.mean() / np.sqrt((1 / 10 + 40 / 160) * d.var(ddof=1))
    assert stats.corrected_ttest(d, 40, 160)[0] == pytest.approx(t)


def test_paired_fold_diffs_matches_improve_analysis(old_stats):
    sm, ia = old_stats
    rng = np.random.default_rng(1)
    rows = []
    for r in range(3):
        for f in range(5):
            base = rng.random()
            for m, off in (("a", 0.03), ("b", 0.0)):
                rows.append({"repeat": r, "fold": f, "model": m, "auc": base + off + 0.02 * rng.standard_normal(),
                             "n_test": 13, "n_train": 52})
    folds = pd.DataFrame(rows)
    got = stats.paired_fold_diffs(folds, "a", "b", "auc")
    assert got["n_test"] == 13 and got["n_train"] == 52 and got["n_folds"] == 15
    if ia is None:
        pytest.skip("improve_analysis.py does not import in this environment")
    want = ia.paired(folds, "a", "b", "auc")           # uses N_TRAIN, N_TEST = 52, 13
    for k in ("diff_mean", "diff_sd", "better", "tied", "worse", "corrected_t", "corrected_p"):
        assert got[k] == pytest.approx(want[k]), k


def test_paired_fold_diffs_uses_real_fold_sizes():
    folds = pd.DataFrame([{"repeat": 0, "fold": f, "model": m, "auc": v, "n_test": 40, "n_train": 135}
                          for f in range(5) for m, v in (("x", 0.7 + 0.01 * f), ("y", 0.68))])
    got = stats.paired_fold_diffs(folds, "x", "y")
    d = np.array(got["diffs"])
    t = d.mean() / np.sqrt((1 / 5 + 40 / 135) * d.var(ddof=1))
    assert got["corrected_t"] == pytest.approx(t)
    with pytest.raises(ValueError):
        stats.paired_fold_diffs(folds[~((folds.model == "y") & (folds.fold == 0))], "x", "y")


def test_bootstrap_other_metrics_and_diff():
    rng = np.random.default_rng(2)
    y = np.r_[np.ones(20, int), np.zeros(20, int)]
    a = np.clip(0.5 + 0.3 * (y - 0.5) + 0.15 * rng.standard_normal(40), 0, 1)
    b = rng.random(40)
    for metric in ("auc", "bal_acc", "sens_at_90spec", "brier"):
        ci = stats.bootstrap_ci(y, a, metric, n=200)
        assert ci["lo"] <= ci["point"] + 1e-9 or metric == "sens_at_90spec"
        assert ci["lo"] <= ci["hi"]
    d = stats.bootstrap_diff_ci(y, a, b, "auc", n=300)
    assert d["point"] == pytest.approx(roc_auc_score(y, a) - roc_auc_score(y, b))
    assert d["lo"] <= d["point"] <= d["hi"]
    same = stats.bootstrap_ci(y, a, "auc", n=100)
    again = stats.bootstrap_ci(y, a, "auc", n=100)
    np.testing.assert_array_equal(same["samples"], again["samples"])     # seeded


def test_scoring_bootstrap_ci_is_stats_bootstrap_ci_as_a_pair():
    from experiments.epilepsy import scoring as SC, stats as ST
    rng = np.random.default_rng(3)
    y = np.r_[np.ones(30, int), np.zeros(40, int)]
    s = y * 0.4 + rng.random(70)
    full = ST.bootstrap_ci(y, s, n=300, seed=7)
    assert SC.bootstrap_ci(y, s, n=300, seed=7) == (full["lo"], full["hi"])
    lo, hi = SC.bootstrap_ci(y, s, n=200)
    assert lo < full["point"] < hi
