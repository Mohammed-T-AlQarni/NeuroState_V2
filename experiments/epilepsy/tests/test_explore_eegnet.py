"""PC4/16: the exploratory EEGNet pair (explore_eegnet.py; DECISIONS 8 Dec "Exploratory EEGNet pair approved", point
5) on planted fake job folders, checked against hand computations. No real data."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from experiments.epilepsy import explore_eegnet as X
from experiments.epilepsy import jobs as J
from experiments.epilepsy import stats
from test_final_analysis import C62, LAB, N_BOOT, N_TRAIN, hand_auc, plant_job, side_csv

RERUN = "conf_hybrid_B_r0_f0_s0_scratch"            # planted with a _rerun1 next to it: the rerun is used
JOB_A = "conf_hybrid_B_r1_f2_s3_pre"                # PC3 copy: one T2 row + 0.1
JOB_B = "conf_hybrid_B_r0_f0_s2_scratch"            # PC3 copy: every prob x 0.5


def _edit(folder, **kv):
    p = folder / "results.json"
    p.write_text(json.dumps({**json.loads(p.read_text()), **kv}))


def _plant_world(base):
    s1, pc1, pc2, pc3 = (base / "s1res", base / X.EXPLORE_FOLDER / "pc1", base / X.EXPLORE_FOLDER / "pc2", base / "pc3")
    jl = X.pair_job_list(out=base / "pair_jobs.csv")
    where = {}
    for jid in jl.job_id:
        job = J.parse_job_id(jid)
        if X.source(job) == "study1":
            root, machine = s1, "PC1"
        else:
            root, machine = (pc1, "PC1") if job.seed in (0, 1) else (pc2, "PC2")
        if jid == RERUN:
            plant_job(job, root, machine=machine)                             # the original, superseded
            job = J.parse_job_id(jid + "_rerun1")
        plant_job(job, root, machine=machine)
        where[jid] = root / job.id
    plant_job(J.parse_job_id("conf_shallow_A_r0_f0_s0_scratch"), s1, machine="PC1")   # ignored Study 1 job
    for jid, folder in where.items():                                         # PC3's Study 1 hybrid seeds 2-4
        job = J.parse_job_id(jid)
        if job.model != "hybrid" or job.seed < 2:
            continue
        d = pc3 / jid
        shutil.copytree(folder, d)
        _edit(d, machine="PC3")
        for name in ("oof_predictions.csv", "val_predictions.csv"):
            df = pd.read_csv(d / name, dtype={"pid": str}).drop(columns="label")      # no label: none is read
            if jid == JOB_A and name == "oof_predictions.csv":
                df.loc[(df.pid == "n0") & (df.test == "T2"), "prob"] += 0.1
            if jid == JOB_B:
                df["prob"] *= 0.5
            df.to_csv(d / name, index=False)
    return {"base": base, "s1": s1, "pc1": pc1, "pc2": pc2, "pc3": pc3, "jobs": base / "pair_jobs.csv",
            "where": where, "side": side_csv(base / "oof_side_variables.csv")}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return _plant_world(tmp_path_factory.mktemp("explore_world"))


def _gather(w, **kw):
    return X.gather([w["s1"]], [w["pc1"], w["pc2"]], w["jobs"], kw.get("pc3", ()))


@pytest.fixture(scope="module")
def gathered(world):
    return _gather(world)


@pytest.fixture(scope="module")
def result(world, tmp_path_factory):
    out = tmp_path_factory.mktemp("explore_out") / "out"
    return X.run([world["s1"]], [world["pc1"], world["pc2"]], world["jobs"], out, world["side"], [world["pc3"]],
                 scores=True, n_boot=N_BOOT)[1] | {"out": out}


@pytest.fixture
def copy(world, tmp_path):
    shutil.copytree(world["base"], tmp_path / "w")
    b = tmp_path / "w"
    return {"base": b, "s1": b / "s1res", "pc1": b / X.EXPLORE_FOLDER / "pc1", "pc2": b / X.EXPLORE_FOLDER / "pc2",
            "pc3": b / "pc3", "jobs": b / "pair_jobs.csv"}


def _read(folder, name):
    return pd.read_csv(folder / name, dtype={"pid": str})


def hand_ensemble(world, model, arm, r, f):
    ids = [J.build_job_id(round="conf", model=model, run="B", repeat=r, fold=f, seed=k, arm=arm) for k in range(5)]
    df = pd.concat([pd.concat([_read(world["where"][i], "oof_predictions.csv"),
                               _read(world["where"][i], "val_predictions.csv")]) for i in ids])
    return df.groupby(["pid", "test"], as_index=False).mean(numeric_only=True)


def hand_fold_aucs(world, model, arm):
    out = {}
    for r in range(3):
        for f in range(5):
            e = hand_ensemble(world, model, arm, r, f)
            t = e[e.test == "T1"]
            out[(r, f)] = (list(t.label), list(t.prob))
    return out


# ------------------------------------------------------------------------------------------------ pairing
def test_pair_list_and_sources(gathered):
    m, info = gathered
    assert len(X.pair_job_list()) == 300 and len(m.entries) == 300
    assert len({e.unit for e in m.entries.values()}) == 75
    for base, e in m.entries.items():
        assert e.run == "B" and e.commits == (C62,) and e.machine == X.MACHINE[e.seed]
        if e.model == "hybrid" and e.seed in (0, 1):
            assert e.folder.parent.name == "s1res"                        # Study 1 hybrid (PC1)
        elif e.seed in (0, 1):
            assert e.folder.parent.name == "pc1"                          # explore eegnet (PC1)
        else:
            assert e.folder.parent.name == "pc2"                          # explore, both models (PC2); never PC3
    assert m.entries[RERUN].id == RERUN + "_rerun1"
    assert m.superseded == [{"job": RERUN, "used": RERUN + "_rerun1", "superseded": RERUN}]
    assert info["study1_ignored"] == 1
    assert info["sources"] == {"study1": ["PC1"], "explore": ["PC1", "PC2"]}


# ------------------------------------------------------------------------------------------------ scores
def test_t1_rows_match_hand(world, result):
    t1 = result["t1"]
    assert list(zip(t1.model, t1.arm.fillna("-"))) == [("hybrid", "scratch"), ("eegnet", "scratch"),
                                                        ("hybrid", "pre"), ("eegnet", "pre"),
                                                        ("side_variables", "-")]
    for model, arm in (("hybrid", "pre"), ("eegnet", "scratch")):
        folds = hand_fold_aucs(world, model, arm)
        aucs = []
        for r in range(3):
            y = sum((folds[(r, f)][0] for f in range(5)), [])
            s = sum((folds[(r, f)][1] for f in range(5)), [])
            aucs.append(hand_auc(y, s))
        row = t1[(t1.model == model) & (t1.arm == arm)].iloc[0]
        assert row.auc == pytest.approx(np.mean(aucs)) and row.auc_per_repeat == pytest.approx(aucs, abs=1e-6)
        assert row.auc_lo <= row.auc <= row.auc_hi and (row.n_patients, row.n_repeats, row.n_folds) == (20, 3, 15)
    ref = t1[t1.model == "side_variables"].iloc[0]
    sv = pd.read_csv(world["side"])
    assert ref.run == "B"
    assert ref.auc == pytest.approx(np.mean([hand_auc(g.y, g.prob) for _, g in sv[sv.run == "B"].groupby("repeat")]))


def test_comparisons_hand_t_test_and_holm_over_2(world, result):
    c = result["comparisons"]
    assert list(c.name) == ["hybrid vs eegnet run B scratch", "hybrid vs eegnet run B pre"]
    assert (c.status == "complete").all() and (c.n_folds == 15).all() and (c.commit == C62[:12]).all()
    ps = []
    for arm, (_, row) in zip(("scratch", "pre"), c.iterrows()):
        h, e = hand_fold_aucs(world, "hybrid", arm), hand_fold_aucs(world, "eegnet", arm)
        d = np.array([hand_auc(*h[k]) - hand_auc(*e[k]) for k in sorted(h)])
        t = d.mean() / np.sqrt((1 / 15 + 4 / N_TRAIN) * d.var(ddof=1))
        p = 2 * sps.t.sf(abs(t), 14)
        assert row.diff_mean == pytest.approx(d.mean())
        assert row.corrected_t == pytest.approx(t) and row.corrected_p == pytest.approx(p)
        assert row.boot_lo <= row.boot_diff <= row.boot_hi
        ps.append(p)
    lo, hi = sorted(ps)                                                   # Holm over 2, by hand
    h_lo = min(1.0, 2 * lo)
    h_hi = min(1.0, max(h_lo, hi))
    want = [h_lo if p == lo else h_hi for p in ps]
    assert list(c.p_holm) == pytest.approx(want)


def test_holm_over_2_hand():
    np.testing.assert_allclose(stats.holm([0.03, 0.02]), [0.04, 0.04])     # 2 x 0.02 = 0.04; max(0.04, 0.03)
    np.testing.assert_allclose(stats.holm([0.01, 0.30]), [0.02, 0.30])
    np.testing.assert_allclose(stats.holm([0.60, 0.70]), [1.0, 1.0])


# ------------------------------------------------------------------------------------------------ machine check
def test_machine_check_hand(world, result):
    mc = result["machine_check"]
    assert len(mc) == 90 and set(mc.seed) == {2, 3, 4} and (mc.n_rows > 0).all()
    same = mc[~mc.job_id.isin([JOB_A, JOB_B])]
    assert (same.max_abs_diff == 0).all() and (same.median_abs_diff == 0).all()
    assert same.pearson_r.to_numpy() == pytest.approx(1.0)
    a = mc.set_index("job_id").loc[JOB_A]
    assert a.max_abs_diff == pytest.approx(0.1) and a.median_abs_diff == 0
    pa = pd.concat([_read(world["where"][JOB_A], n) for n in ("oof_predictions.csv", "val_predictions.csv")])
    pc = pa.copy()
    pc.loc[(pc.pid == "n0") & (pc.test == "T2"), "prob"] += 0.1
    assert a.pearson_r == pytest.approx(np.corrcoef(pa.prob, pc.prob)[0, 1])
    b = mc.set_index("job_id").loc[JOB_B]
    pb = pd.concat([_read(world["where"][JOB_B], n) for n in ("oof_predictions.csv", "val_predictions.csv")]).prob
    assert b.max_abs_diff == pytest.approx(0.5 * pb.max()) and b.median_abs_diff == pytest.approx(0.5 * pb.median())
    assert b.pearson_r == pytest.approx(1.0)
    s = X.machine_summary(mc)
    assert (s["all"]["n_job_pairs"], s["all"]["identical"]) == (90, 88)
    assert (s["pre"]["identical"], s["scratch"]["identical"]) == (44, 44)
    assert s["all"]["max_abs_diff_max"] == pytest.approx(max(0.1, 0.5 * pb.max()))


@pytest.mark.parametrize("change", ["missing", "machine"])
def test_machine_check_refuses(copy, change):
    if change == "missing":
        shutil.rmtree(copy["pc3"] / JOB_A)
    else:
        _edit(copy["pc3"] / JOB_A, machine="PC2")
    m, _ = _gather(copy)
    with pytest.raises(X.Refused, match="machine check"):
        X.machine_check(m, [copy["pc3"]])


# ------------------------------------------------------------------------------------------------ outputs
def test_scores_needed_for_any_auc(world, tmp_path):
    out = tmp_path / "no_scores"
    rc = X.main(["--study1-results", str(world["s1"]), "--explore-results", str(world["pc1"]), str(world["pc2"]),
                 "--jobs", str(world["jobs"]), "--side-variables", str(world["side"]), "--out", str(out),
                 "--pc3-hybrid", str(world["pc3"])])
    assert rc == 0
    assert sorted(p.name for p in out.iterdir()) == ["explore_report.json", "explore_report.md", "machine_check.csv"]
    for p in out.iterdir():
        text = p.read_text(encoding="utf-8").lower()
        assert "auc" not in text and "holm" not in text and "corrected_p" not in text
    rep = json.loads((out / "explore_report.json").read_text())
    assert (rep["gather"]["jobs_finished"], rep["gather"]["units"], rep["gather"]["problems"]) == (300, 75, 0)
    assert rep["gather"]["commits"] == [C62[:12]] and rep["gather"]["pool"] == ["attention"]
    out2 = tmp_path / "gather_only"
    assert X.main(["--study1-results", str(world["s1"]), "--explore-results", str(world["pc1"]), str(world["pc2"]),
                   "--jobs", str(world["jobs"]), "--out", str(out2)]) == 0
    assert sorted(p.name for p in out2.iterdir()) == ["explore_report.json", "explore_report.md"]
    assert X.main(["--study1-results", str(world["s1"]), "--explore-results", str(world["pc1"]), str(world["pc2"]),
                   "--jobs", str(world["jobs"]), "--out", str(out2)]) == 2                      # exists


def test_outputs_carry_the_label(result):
    out = result["out"]
    assert sorted(p.name for p in out.iterdir()) == ["explore_comparisons.csv", "explore_report.json",
                                                     "explore_report.md", "explore_t1.csv", "machine_check.csv"]
    for name in ("explore_t1.csv", "explore_comparisons.csv", "machine_check.csv"):
        assert (out / name).read_text(encoding="utf-8").splitlines()[0] == f"# {X.LABEL}"
        assert len(X.read_table(out / name)) == {"explore_t1.csv": 5, "explore_comparisons.csv": 2,
                                                 "machine_check.csv": 90}[name]
    md = (out / "explore_report.md").read_text(encoding="utf-8")
    assert md.count(X.LABEL) >= 5 and "FAKE DATA" in md                    # intro + every table section
    assert not any(p in md for p in LAB)                                    # no patient code


# ------------------------------------------------------------------------------------------------ refusals
def _job(c, jid):
    """The folder of a pair job in the copied world."""
    job = J.parse_job_id(jid)
    if X.source(job) == "study1":
        return c["s1"] / (jid + "_rerun1" if jid == RERUN else jid)
    return (c["pc1"] if job.seed in (0, 1) else c["pc2"]) / jid


def _unit(c, r, f, k):
    return [_job(c, J.build_job_id(round="conf", model=mo, run="B", repeat=r, fold=f, seed=k, arm=a))
            for mo in X.MODELS for a in J.ARMS]


def _mut_missing_explore(c):
    shutil.rmtree(_job(c, "conf_eegnet_B_r2_f4_s4_pre"))


def _mut_missing_study1(c):
    shutil.rmtree(_job(c, "conf_hybrid_B_r1_f1_s1_scratch"))


def _mut_machine_in_unit(c):
    _edit(_job(c, "conf_eegnet_B_r0_f0_s0_scratch"), machine="PC2")


def _mut_machine_whole_unit(c):
    for d in _unit(c, 0, 1, 3):
        _edit(d, machine="PC3")


def _mut_commit_whole_unit(c):
    for d in _unit(c, 0, 2, 0):
        _edit(d, code={"commit": "1" * 40})


def _mut_commit_one_job(c):
    _edit(_job(c, "conf_eegnet_B_r2_f2_s2_pre"), code={"commit": "e4ea966c9f4fdae86078a3c586d8d7906f9d5ec8"})


def _mut_pool(c):
    _edit(_job(c, "conf_hybrid_B_r2_f0_s3_pre"), cfg={"pool": "mean"})


def _mut_run_c(c):
    plant_job(J.parse_job_id("conf_eegnet_C_r0_f0_s2_scratch"), c["pc2"], machine="PC2")


def _mut_hybrid_s0_in_explore(c):
    plant_job(J.parse_job_id("conf_hybrid_B_r0_f0_s0_pre"), c["pc1"], machine="PC1")


def _mut_eegnet_in_study1(c):
    plant_job(J.parse_job_id("conf_eegnet_B_r0_f0_s0_scratch"), c["s1"], machine="PC1")


def _mut_duplicate(c):
    shutil.copytree(_job(c, "conf_eegnet_B_r0_f3_s2_pre"), c["pc1"] / "conf_eegnet_B_r0_f3_s2_pre")


def _mut_lock(c):
    _edit(_job(c, "conf_hybrid_B_r1_f0_s4_scratch"), split_lock_sha256="f" * 64)


def _mut_t4(c):
    jid = "conf_eegnet_B_r1_f1_s3_scratch"
    shutil.rmtree(_job(c, jid))
    plant_job(J.parse_job_id(jid), c["pc2"], machine="PC2", t4=True)


def _mut_jobs_missing_row(c):
    pd.read_csv(c["jobs"], dtype=str).iloc[1:].to_csv(c["jobs"], index=False)


def _mut_jobs_run_c(c):
    jl = pd.read_csv(c["jobs"], dtype=str)
    extra = J.make_job_list("conf", ["eegnet"], ["C"], [0], [0], (2,)).astype(str)
    pd.concat([jl, extra]).to_csv(c["jobs"], index=False)


@pytest.mark.parametrize("mutate,match", [
    (_mut_missing_explore, "missing"), (_mut_missing_study1, "missing"), (_mut_machine_in_unit, "machine"),
    (_mut_machine_whole_unit, "machine"), (_mut_commit_whole_unit, "commit"), (_mut_commit_one_job, "commit"),
    (_mut_pool, "pool"), (_mut_run_c, "unexpected"), (_mut_hybrid_s0_in_explore, "unexpected"),
    (_mut_eegnet_in_study1, "unexpected"), (_mut_duplicate, "duplicate"), (_mut_lock, "lock"), (_mut_t4, "t4_early"),
    (_mut_jobs_missing_row, "pair list"), (_mut_jobs_run_c, "pair list")])
def test_refusals(copy, mutate, match):
    mutate(copy)
    with pytest.raises(X.Refused, match=match):
        _gather(copy)


def test_folder_refusals(copy):
    with pytest.raises(X.Refused, match="does not lie in"):                  # explore jobs outside their folder
        X.gather([copy["s1"]], [copy["pc1"], copy["base"] / "pc3"], copy["jobs"])
    with pytest.raises(X.Refused, match="Study 1 results folder"):          # Study 1 folder inside it
        X.gather([copy["pc1"]], [copy["pc1"], copy["pc2"]], copy["jobs"])
    with pytest.raises(X.Refused, match="pc3-hybrid"):
        X.gather([copy["s1"]], [copy["pc1"], copy["pc2"]], copy["jobs"], [copy["pc2"]])
