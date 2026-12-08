"""PC4/14: the preregistered Study 1 analysis (final_analysis.py) and stats.holm, on a small planted world of fake
job folders whose numbers are checked against hand computations. No real data."""
import json
import shutil
import zlib

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from experiments.epilepsy import final_analysis as FA
from experiments.epilepsy import jobs as J
from experiments.epilepsy import merge as M
from experiments.epilepsy import stats

C62 = "62a949dd288a06b5516c199418c777c286b813c1"
E4 = "e4ea966c9f4fdae86078a3c586d8d7906f9d5ec8"
LOCK = "576f979556c2" + "0" * 52
N_TRAIN = 100
N_BOOT = 60
# T1: 20 patients (odd index = epilepsy), 5 folds x 3 repeats, 2 + 2 per fold (stratified, fold order per repeat)
T1 = [f"t{i:02d}" for i in range(20)]
LAB = {p: i % 2 for i, p in enumerate(T1)}
T2_BASE = [0.1, 0.45, 0.6, 0.2, 0.9, 0.525]          # thresholds are 0.50 + 0.01 f: 0.525 flagged in folds 0-2 only
H_BASE = [0.4, 0.515, 0.7]                           # 0.515 flagged in folds 0-1 only
T3_TUEP = ["t01", "t03"]


def _folds(r):
    rng = np.random.default_rng(r)
    pos = rng.permutation([p for p in T1 if LAB[p] == 1])
    neg = rng.permutation([p for p in T1 if LAB[p] == 0])
    return {f: sorted(list(pos[2 * f:2 * f + 2]) + list(neg[2 * f:2 * f + 2])) for f in range(5)}


FOLDS = {r: _folds(r) for r in range(3)}


def _val(f):
    neg = [(f"vn{k}", 0, 0.05 * (k + 1) + 0.01 * f) for k in range(10)]     # 90% specificity -> thr 0.50 + 0.01 f
    pos = [(f"vp{k}", 1, 0.6 + 0.1 * k) for k in range(4)]
    return neg + pos


def _clip(x):
    return float(np.clip(x, 0.01, 0.99))


def plant_job(job, root, commit=C62, pool="attention", t4=False, machine="PCt"):
    r, f = job.repeat, job.fold
    off = (job.seed - 2) * 0.01 if job.seed is not None else 0.0
    rng = np.random.default_rng(zlib.crc32(job.id.encode()))
    rows = []
    t1 = {}
    for p in FOLDS[r][f]:
        t1[p] = _clip(0.4 + 0.2 * LAB[p] + rng.normal(0, 0.35))       # noisy: per-fold AUCs differ between versions
        rows.append((p, "T1", LAB[p], t1[p]))
    rows += [(f"n{k}", "T2", 0, v + off) for k, v in enumerate(T2_BASE)]
    rows += [(f"h{k}", "T3", 1, v + off) for k, v in enumerate(H_BASE)]
    rows += [(p, "T3", 1, t1[p]) for p in T3_TUEP if p in t1]
    if t4:
        rows.append(("x0", "T4", 1, 0.5))
    oof = pd.DataFrame(rows, columns=["pid", "test", "label", "prob"])
    for k, m_ in enumerate((1, 2, 5, 10)):
        oof[f"prob_{m_}m"] = [_clip(v + rng.normal(0, 0.05)) for v in oof.prob]
    val = pd.DataFrame([(p, "val", y, v) for p, y, v in _val(f)], columns=["pid", "test", "label", "prob"])
    for m_ in (1, 2, 5, 10):
        val[f"prob_{m_}m"] = val.prob
    d = root / job.id
    d.mkdir(parents=True)
    oof.to_csv(d / "oof_predictions.csv", index=False)
    val.to_csv(d / "val_predictions.csv", index=False)
    res = {"status": "done", "job_id": job.id, "machine": machine, "code": {"commit": commit},
           "split_lock_sha256": LOCK, "counts": {"fit": {"n": N_TRAIN}}, "package": {"fake": True}}
    if job.level >= 1:
        res["cfg"] = {"pool": pool}
    (d / "results.json").write_text(json.dumps(res))


def job_list():
    parts = [J.make_job_list("scr", ["shallow"], ["A", "B", "C"], [0], range(5), (0,), arms=("scratch",)),
             J.make_job_list("scr", ["eegnet"], ["B", "C"], [0], range(5), (0,), arms=("scratch",)),
             J.make_job_list("scr", ["hybrid"], ["B"], [0], range(5), (0,), arms=("scratch",)),
             J.make_job_list("l0", ["spectral_gbm"], ["A", "B"], [0], range(5)),
             J.make_job_list("conf", ["shallow"], ["A"], range(3), range(5), range(5)),
             J.make_job_list("conf", ["spectral_gbm"], ["A"], range(3), range(5), range(5))]
    return pd.concat(parts, ignore_index=True)


CHOICE = {"by_level": {"0": {"level": 0, "model": "spectral_gbm", "run": "A", "arm": None},
                       "1": {"level": 1, "model": "shallow", "run": "A", "arm": "scratch"}},
          "by_model": {"hybrid": {"level": 2, "model": "hybrid", "run": "B", "arm": "scratch"},
                       "eegnet": {"level": 1, "model": "eegnet", "run": "C", "arm": "scratch"}}}


def side_csv(path):
    rng = np.random.default_rng(7)
    rows = [{"run": run, "repeat": r, "fold": f, "pid": p, "y": LAB[p], "prob": _clip(0.3 + 0.3 * LAB[p] +
             rng.normal(0, 0.2))} for run in "ABC" for r in range(3) for f in range(5) for p in FOLDS[r][f]]
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    base = tmp_path_factory.mktemp("final_world")
    jobs = job_list()
    jobs.to_csv(base / "jobs.csv", index=False)
    for jid in jobs.job_id:
        job = J.parse_job_id(jid)
        plant_job(job, base / "res", commit=E4 if (job.round == "conf" and job.level == 0) else C62)
    return {"base": base, "jobs": base / "jobs.csv", "res": base / "res", "list": jobs,
            "side": side_csv(base / "oof_side_variables.csv")}


@pytest.fixture(scope="module")
def gathered(world):
    return FA.gather([world["res"]], world["jobs"])


@pytest.fixture(scope="module")
def tables(world, gathered):
    return FA.analyse(gathered, CHOICE, world["side"], n_boot=N_BOOT)


@pytest.fixture
def copy(world, tmp_path):
    shutil.copytree(world["res"], tmp_path / "res")
    shutil.copy(world["jobs"], tmp_path / "jobs.csv")
    return tmp_path


def _read(world, jid, name="oof_predictions.csv"):
    return pd.read_csv(world["res"] / jid / name, dtype={"pid": str})


def hand_auc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def hand_ensemble(world, model, run, arm, r, f, seeds=range(5)):
    """Mean over the seeds of the planted rows (pid, test) -> prob columns."""
    ids = [J.build_job_id(round="conf", model=model, run=run, repeat=r, fold=f, seed=k, arm=arm) for k in seeds]
    df = pd.concat([pd.concat([_read(world, i), _read(world, i, "val_predictions.csv")]) for i in ids])
    return df.groupby(["pid", "test"], as_index=False).mean(numeric_only=True)


# ------------------------------------------------------------------------------------------------ Holm
def test_holm_hand():
    # sorted 0.005, 0.01, 0.03, 0.04 (m = 4): x4 = 0.02, x3 = 0.03, x2 = 0.06, x1 = 0.04 -> running max 0.06
    got = stats.holm([0.01, 0.04, 0.03, np.nan, 0.005])
    np.testing.assert_allclose(got, [0.03, 0.06, 0.06, np.nan, 0.02])
    np.testing.assert_allclose(stats.holm([0.5, 0.6]), [1.0, 1.0])            # capped at 1
    np.testing.assert_allclose(stats.holm([0.02]), [0.02])
    assert np.isnan(stats.holm([np.nan])).all()
    with pytest.raises(ValueError):
        stats.holm([1.2])


# ------------------------------------------------------------------------------------------------ building blocks
def test_seed_ensemble_is_mean_over_seeds(world, gathered):
    folds = FA.fold_ensembles(gathered, "conf", ("shallow", "A", "pre"))
    assert sorted(folds) == [(r, f) for r in range(3) for f in range(5)]
    got = folds[(1, 3)].set_index(["pid", "test"]).sort_index()
    want = hand_ensemble(world, "shallow", "A", "pre", 1, 3).set_index(["pid", "test"]).sort_index()
    assert got.index.equals(want.index)
    for c in M.PROB_COLS:
        np.testing.assert_allclose(got[c].to_numpy(float), want[c].to_numpy(float))
    one = _read(world, "conf_shallow_A_r1_f3_s0_pre").set_index(["pid", "test"]).sort_index()
    assert not np.allclose(got.loc[one.index, "prob"], one["prob"])            # it is not seed 0 alone


def test_threshold_on_validation_only(gathered):
    folds = FA.fold_ensembles(gathered, "conf", ("shallow", "A", "scratch"))
    for (r, f), ens in folds.items():
        assert FA.fold_threshold(ens) == pytest.approx(0.50 + 0.01 * f)        # 9 of 10 negatives below it
        moved = ens.copy()
        test_rows = moved["test"] != "val"
        moved.loc[test_rows, "prob"] = 1 - moved.loc[test_rows, "prob"]       # any test number: no change
        moved.loc[test_rows & (moved["label"] == 0), "prob"] = 0.999
        assert FA.fold_threshold(moved) == FA.fold_threshold(ens)
    with pytest.raises(FA.Refused):
        FA.fold_threshold(ens[ens["test"] != "val"])


def test_t1_primary_matches_hand(world, tables):
    t1 = tables["t1_primary"]
    m = t1[t1.level != "reference"]
    assert list(zip(m.model, m.arm.fillna("-"), m.chosen)) == \
        [("spectral_gbm", "-", True), ("shallow", "scratch", True), ("shallow", "pre", False)]
    row = t1[(t1.model == "shallow") & (t1.arm == "pre")].iloc[0]
    aucs, bal, sens, spec = [], [], [], []
    for r in range(3):
        ys, ss, fl = [], [], []
        for f in range(5):
            e = hand_ensemble(world, "shallow", "A", "pre", r, f)
            t = e[e.test == "T1"]
            ys += list(t.label)
            ss += list(t.prob)
            fl += list(t.prob >= 0.50 + 0.01 * f - 1e-12)
        ys, fl = np.array(ys), np.array(fl)
        aucs.append(hand_auc(ys, ss))
        se, sp = fl[ys == 1].mean(), (~fl[ys == 0]).mean()
        sens.append(se), spec.append(sp), bal.append((se + sp) / 2)
    assert row.auc == pytest.approx(np.mean(aucs)) and row.auc_per_repeat == pytest.approx(aucs, abs=1e-6)
    assert row.bal_acc_at_thr == pytest.approx(np.mean(bal))
    assert (row.sens_at_thr, row.spec_at_thr) == (pytest.approx(np.mean(sens)), pytest.approx(np.mean(spec)))
    assert row.auc_lo <= row.auc <= row.auc_hi and (row.n_patients, row.n_repeats, row.n_folds) == (20, 3, 15)
    assert row["ci_excludes_0.5"] == bool(row.auc_lo > 0.5 or row.auc_hi < 0.5)
    assert not row.chosen                                                      # scratch is the chosen arm
    # reference rows: side-variable model, same pooled AUC
    ref = t1[t1.level == "reference"].set_index("run")
    assert list(ref.index) == ["A", "B", "C"]
    sv = pd.read_csv(world["side"])
    want = np.mean([hand_auc(g.y, g.prob) for _, g in sv[sv.run == "B"].groupby("repeat")])
    assert ref.loc["B", "auc"] == pytest.approx(want)


def test_t2_t3_shares_hand(world, tables):
    t = tables["t2_t3"]
    row = t[(t.model == "shallow") & (t.arm == "scratch")].iloc[0]
    assert row.t2_share == pytest.approx((9 * 3 / 6 + 6 * 2 / 6) / 15)        # folds 0-2: 3 of 6; folds 3-4: 2 of 6
    assert (row.t2_share_min, row.t2_share_max) == (pytest.approx(2 / 6), pytest.approx(3 / 6))
    assert row.t3_heldout_share == pytest.approx((6 * 2 / 3 + 9 * 1 / 3) / 15)
    assert (row.t2_n, row.t3_heldout_n, row.n_folds) == ("6", "3", 15)
    shares = []
    for r in range(3):
        k = n = 0
        for f in range(5):
            e = hand_ensemble(world, "shallow", "A", "scratch", r, f)
            tu = e[(e.test == "T3") & e.pid.isin(T3_TUEP)]
            k += int((tu.prob >= 0.50 + 0.01 * f).sum())
            n += len(tu)
        shares.append(k / n)
    assert row.t3_tuep_share == pytest.approx(np.mean(shares)) and row.t3_tuep_n == "2/2/2"
    # headline T3 (DECISIONS 8 Dec): per repeat (TUEP flagged + 3 x the repeat's mean held-out share) / (2 + 3);
    # held-out share per repeat = (2/3 + 2/3 + 1/3 + 1/3 + 1/3) / 5 = 7/15 in every repeat
    comb = [(s * 2 + 3 * 7 / 15) / 5 for s in shares]
    assert row.t3_share == pytest.approx(np.mean(comb)) and row.t3_n == "5/5/5"


def test_comparison5_in_confirmation_when_both_are_winners(gathered):
    ch = {"by_level": {"1": {"model": "eegnet", "run": "B", "arm": "scratch"},
                       "2": {"model": "hybrid", "run": "B", "arm": "scratch"}}}
    s = [x for x in FA.comparison_specs(gathered, ch) if x.family == "hybrid_vs_eegnet"]
    assert [(x.round, x.a, x.b) for x in s] == [("conf", ("hybrid", "B", "scratch"), ("eegnet", "B", "scratch"))]
    ch["by_level"]["1"]["run"] = "C"                                           # EEGNet chosen at another run
    s = [x for x in FA.comparison_specs(gathered, ch) if x.family == "hybrid_vs_eegnet"]
    assert [(x.round, x.b) for x in s] == [("scr", ("eegnet", "B", "scratch"))]


def test_short_recordings(tables):
    s = tables["t1_short_recordings"]
    v = s[(s.model == "shallow") & (s.arm == "scratch")]
    assert list(v.score) == ["prob_1m", "prob_2m", "prob_5m", "prob_10m", "prob"]
    assert list(v.minutes) == [1, 2, 5, 10, 14]
    t1 = tables["t1_primary"]
    prim = t1[(t1.model == "shallow") & (t1.arm == "scratch")].iloc[0]
    assert v[v.score == "prob"].iloc[0].auc == pytest.approx(prim.auc)
    assert len(s[s.model == FA.REFERENCE]) == 3


def test_comparisons_hand_corrected_t_and_holm(world, tables):
    c = tables["comparisons"]
    assert list(zip(c.number, c.family)) == [(2, "run_C_vs_B"), (1, "run_B_vs_A"), (2, "run_C_vs_B"),
                                             (1, "run_B_vs_A"), (3, "pre_vs_scratch"), (4, "level_vs_level_below"),
                                             (5, "hybrid_vs_eegnet")]
    assert (c.status == "complete").all() and (c.n_folds == [5, 5, 5, 5, 15, 15, 5]).all()
    assert list(c.round_label) == ["screening"] * 4 + ["confirmation"] * 2 + ["screening"]
    # comparison 5 (DECISIONS 8 Dec): both at hybrid's chosen run and arm, although EEGNet's own choice is C
    assert c.iloc[6].a == "hybrid/B/scratch" and c.iloc[6].b == "eegnet/B/scratch"
    # comparison 3 by hand: per fold-repeat AUC of the seed ensembles, corrected resampled t-test
    d = []
    for r in range(3):
        for f in range(5):
            a = hand_ensemble(world, "shallow", "A", "pre", r, f)
            b = hand_ensemble(world, "shallow", "A", "scratch", r, f)
            a, b = a[a.test == "T1"], b[b.test == "T1"]
            d.append(hand_auc(a.label, a.prob) - hand_auc(b.label, b.prob))
    d = np.array(d)
    t = d.mean() / np.sqrt((1 / 15 + 4 / N_TRAIN) * d.var(ddof=1))
    row = c[c.family == "pre_vs_scratch"].iloc[0]
    assert row.diff_mean == pytest.approx(d.mean())
    assert row.corrected_t == pytest.approx(t) and row.corrected_p == pytest.approx(2 * sps.t.sf(abs(t), 14))
    assert row.boot_lo <= row.boot_hi
    np.testing.assert_allclose(c.p_holm, stats.holm(c.corrected_p))
    lv = c[c.family == "level_vs_level_below"].iloc[0]                          # Level 0 at e4ea966, deep at 62a949d
    assert lv.commit == C62[:12] and lv.commits_equivalent == f"{C62[:12]}+{E4[:12]}"


# ------------------------------------------------------------------------------------------------ refusals
def _refused(path, match):
    with pytest.raises(FA.Refused, match=match):
        FA.gather([path / "res"], path / "jobs.csv")


def test_t4_row_refused(copy):
    jid = "conf_shallow_A_r0_f0_s0_scratch"
    shutil.rmtree(copy / "res" / jid)
    plant_job(J.parse_job_id(jid), copy / "res", t4=True)
    _refused(copy, "t4_early")


def test_t4_or_study2_job_in_list_refused(copy):
    jl = pd.read_csv(copy / "jobs.csv", dtype=str)
    extra = J.make_job_list("t4", ["shallow"], ["A"], [0], [0], (0,), arms=("scratch",)).astype(str)
    pd.concat([jl, extra]).to_csv(copy / "jobs.csv", index=False)
    _refused(copy, "round")


def test_study2_folder_refused(copy):
    plant_job(J.parse_job_id("s2scr_labram_ms_A_r0_f0_s0_scratch"), copy / "res")
    _refused(copy, "Study 2")


def test_mean_pool_refused(copy):
    jid = "conf_shallow_A_r2_f4_s3_pre"
    shutil.rmtree(copy / "res" / jid)
    plant_job(J.parse_job_id(jid), copy / "res", pool="mean")
    _refused(copy, "pool")


def test_superseded_mean_pool_original_is_not_used(copy):
    jid = "scr_shallow_B_r0_f2_s0_scratch"
    shutil.copytree(copy / "res" / jid, copy / "res" / (jid + "_rerun1"))
    p = copy / "res" / jid / "results.json"
    p.write_text(json.dumps({**json.loads(p.read_text()), "cfg": {"pool": "mean"}}))
    m = FA.gather([copy / "res"], copy / "jobs.csv")
    assert m.entries[jid].id == jid + "_rerun1"


@pytest.mark.parametrize("jid,commit", [("conf_shallow_A_r0_f1_s2_pre", "1" * 40),       # other commit
                                        ("scr_eegnet_C_r0_f3_s0_scratch", E4),         # deep job at e4ea966
                                        ("l0_spectral_gbm_B_r0_f0", "2" * 40)])        # Level 0 at another commit
def test_other_commit_refused(copy, jid, commit):
    for d in (copy / "res").iterdir():                                        # the whole unit, so no unit problem
        if J.parse_job_id(d.name).unit == J.parse_job_id(jid).unit:
            p = d / "results.json"
            p.write_text(json.dumps({**json.loads(p.read_text()), "code": {"commit": commit}}))
    _refused(copy, "allowed commit|commit")


def test_missing_job_refused(copy):
    shutil.rmtree(copy / "res" / "conf_spectral_gbm_A_r2_f2_s4")
    _refused(copy, "missing")


# ------------------------------------------------------------------------------------------------ exploratory guard
def _all_bytes(folder):
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir())}


def test_guard_leaves_study1_outputs_byte_identical(world, tmp_path, monkeypatch):
    """PC4/16: the guard against the exploratory EEGNet pair changes no Study 1 output (gather and every table)."""
    ch = tmp_path / "choice.json"
    ch.write_text(json.dumps(CHOICE))
    args = ["--results", str(world["res"]), "--jobs", str(world["jobs"]), "--choice", str(ch),
            "--side-variables", str(world["side"]), "--scores", "--n-boot", str(N_BOOT)]
    assert FA.main(args + ["--out", str(tmp_path / "with_guard")]) == 0
    monkeypatch.setattr(FA, "refuse_exploratory", lambda folders, expected=None: None)
    assert FA.main(args + ["--out", str(tmp_path / "without_guard")]) == 0
    a, b = _all_bytes(tmp_path / "with_guard"), _all_bytes(tmp_path / "without_guard")
    assert sorted(a) == sorted(b) and len(a) == 8 and all(a[k] == b[k] for k in a)


def test_conf_eegnet_folder_refused(copy):
    plant_job(J.parse_job_id("conf_eegnet_B_r0_f0_s0_scratch"), copy / "res")
    _refused(copy, "conf_eegnet_")
    shutil.rmtree(copy / "res" / "conf_eegnet_B_r0_f0_s0_scratch")
    (copy / "res" / "conf_eegnet_B_r0_f0_s0_pre_rerun1").mkdir()                 # even unfinished, any rerun
    _refused(copy, "conf_eegnet_")


def test_explore_folder_refused(copy):
    ex = copy / "res" / FA.EXPLORE_FOLDER                                          # contained in a results folder
    ex.mkdir()
    _refused(copy, "exploratory folder")
    shutil.rmtree(ex)
    inside = copy / FA.EXPLORE_FOLDER / "pc2"                                      # a results folder inside one
    inside.mkdir(parents=True)
    with pytest.raises(FA.Refused, match="exploratory folder"):
        FA.gather([copy / "res", inside], copy / "jobs.csv")


def test_conf_eegnet_in_jobs_csv_refused(copy):
    jl = pd.read_csv(copy / "jobs.csv", dtype=str)
    extra = J.make_job_list("conf", ["eegnet"], ["B"], [0], [0], (0,), arms=("scratch",)).astype(str)
    pd.concat([jl, extra]).to_csv(copy / "jobs.csv", index=False)
    _refused(copy, "confirmation eegnet")


# ------------------------------------------------------------------------------------------------ command line
def test_cli_gathers_without_scores_and_writes_tables_with(world, tmp_path):
    out = tmp_path / "gather"
    rc = FA.main(["--results", str(world["res"]), "--jobs", str(world["jobs"]), "--out", str(out)])
    assert rc == 0 and sorted(p.name for p in out.iterdir()) == ["gather_report.json", "gather_report.md"]
    g = json.loads((out / "gather_report.json").read_text())
    assert (g["jobs_finished"], g["jobs_expected"], g["problems"]) == (len(world["list"]), len(world["list"]), 0)
    assert "auc" not in (out / "gather_report.md").read_text()
    assert FA.main(["--results", str(world["res"]), "--jobs", str(world["jobs"]), "--out", str(out)]) == 2   # exists
    ch = tmp_path / "choice.json"
    ch.write_text(json.dumps(CHOICE))
    out2 = tmp_path / "tables"
    rc = FA.main(["--results", str(world["res"]), "--jobs", str(world["jobs"]), "--out", str(out2), "--choice",
                  str(ch), "--side-variables", str(world["side"]), "--scores", "--n-boot", str(N_BOOT)])
    assert rc == 0
    for name in ("t1_primary", "t1_short_recordings", "t2_t3", "comparisons"):
        assert (out2 / f"{name}.csv").is_file()
    assert "FAKE DATA" in (out2 / "analysis_report.md").read_text()
    assert not (pd.read_csv(out2 / "t1_primary.csv").astype(str) == "T4").any().any()
