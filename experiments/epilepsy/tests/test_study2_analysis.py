"""PC4/19: the preregistered Study 2 analysis (study2_analysis.py) on planted fake folders whose per-fold T1 AUCs,
T2 / T3 shares and seed values are set by hand. No real data."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as t_dist

from experiments.epilepsy import final_analysis as FA
from experiments.epilepsy import jobs as J
from experiments.epilepsy import merge as MG
from experiments.epilepsy import stats
from experiments.epilepsy import study2_analysis as S2
from test_final_analysis import C62, FOLDS, LAB, LOCK, N_TRAIN, T1, _val, plant_job, side_csv

N_BOOT = 60
CHOICE = {"study": 2, "date": "2026-12-08", "chosen": {"run": "A", "arm": "pre"}}
NEG = [0.4, 0.6]
# q = pairs (positive above negative) out of 2 x 2 in a fold, so the fold's T1 AUC is q / 4
POS = {4: [0.7, 0.8], 3: [0.5, 0.7], 2: [0.3, 0.7], 1: [0.3, 0.5], 0: [0.3, 0.35]}
QC = {"labram_ms": {0: [4, 3, 3, 2, 4], 1: [3, 3, 4, 2, 3], 2: [4, 2, 3, 3, 4]},
      "labram": {0: [3, 3, 2, 2, 3], 1: [3, 2, 3, 3, 2], 2: [2, 3, 3, 2, 3]}}
QS = {(m, r, a): [(i + j + k) % 5 for k in range(5)] for i, m in enumerate(J.S2_MODELS)
      for j, (r, a) in enumerate((r, a) for r in "ABC" for a in J.ARMS)}
SEED_OFF = {0: -0.2, 1: 0.2, 2: 0.0, 3: 0.0, 4: 0.0}         # on positive T1 patients only; mean over the 5 seeds 0
T2P = {"labram_ms": [0.1, 0.9, 0.95, 0.2], "labram": [0.1, 0.2, 0.3, 0.9]}     # thresholds 0.50-0.54: 1/2 and 1/4
HELD = [0.8, 0.1, 0.3]                                                          # 1 of 3 flagged
TUEP_P = {"labram_ms": 0.9, "labram": 0.2}                                      # flagged / not


def q_of(job):
    return QC[job.model][job.repeat][job.fold] if job.round == "s2conf" else QS[(job.model, job.run, job.arm)][job.fold]


def t1_design(job, seed_off=0.0):
    """{pid: prob} of the job's fold: NEG for the 2 negatives, POS[q] (+ seed offset) for the 2 positives."""
    pids = FOLDS[job.repeat][job.fold]
    neg, pos = [p for p in pids if LAB[p] == 0], [p for p in pids if LAB[p] == 1]
    return {**dict(zip(neg, NEG)), **{p: v + seed_off for p, v in zip(pos, POS[q_of(job)])}}


def plant(job, root, machine=None, commit=C62, pool="attention", t4=False):
    machine = machine or ("PC1" if (job.seed or 0) <= 2 else "PC2")
    pids = FOLDS[job.repeat][job.fold]
    t1 = t1_design(job, SEED_OFF[job.seed])
    oof = [(p, "T1", LAB[p], t1[p]) for p in pids]
    oof += [(f"n{k}", "T2", 0, v) for k, v in enumerate(T2P[job.model])]
    oof += [(f"h{k}", "T3", 1, v) for k, v in enumerate(HELD)]
    oof += [(next(p for p in pids if LAB[p] == 1), "T3", 1, TUEP_P[job.model])]
    oof += [("x0", "T4", 1, 0.5)] if t4 else []
    d = root / job.id
    d.mkdir(parents=True)
    val = [(p, "val", y, s) for p, y, s in _val(job.fold)]
    for name, rows in (("val_predictions.csv", val), ("oof_predictions.csv", oof)):
        df = pd.DataFrame(rows, columns=["pid", "test", "label", "prob"])
        for m_ in (1, 2, 5, 10):
            df[f"prob_{m_}m"] = df.prob
        df.to_csv(d / name, index=False)
    res = {"status": "done", "job_id": job.id, "machine": machine, "code": {"commit": commit},
           "split_lock_sha256": LOCK, "counts": {"fit": {"n": N_TRAIN}}, "package": {"fake": True},
           "cfg": {"pool": pool}}
    (d / "results.json").write_text(json.dumps(res))


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    base = tmp_path_factory.mktemp("s2a_world")
    full = S2.expected_jobs("A", "pre")
    full.to_csv(base / "jobs.csv", index=False)
    full[full["round"] == "s2conf"].to_csv(base / "jobs_conf.csv", index=False)
    for jid in full.job_id:
        job = J.parse_job_id(jid)
        plant(job, base / ("conf" if job.round == "s2conf" else "scr"))
    return {"base": base, "conf": base / "conf", "scr": base / "scr", "jobs": base / "jobs.csv",
            "jobs_conf": base / "jobs_conf.csv", "side": side_csv(base / "oof_side_variables.csv")}


@pytest.fixture(scope="module")
def result(world):
    m = S2.gather([world["conf"], world["scr"]], world["jobs"], CHOICE, scores=True)
    return S2.analyse(m, CHOICE, world["side"], n_boot=N_BOOT)


@pytest.fixture
def copy(world, tmp_path):
    for k in ("conf", "scr"):
        shutil.copytree(world[k], tmp_path / k)
    for k in ("jobs", "jobs_conf"):
        shutil.copy(world[k], tmp_path / world[k].name)
    return tmp_path


def mw_auc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def hand_t1(model, r, seed_only=None):
    """Seed-ensembled T1 predictions of repeat r pooled over its folds: {pid: prob}."""
    out = {}
    for f in range(5):
        job = J.Job("s2conf", model, "A", r, f, 0, "pre")
        offs = [SEED_OFF[seed_only]] if seed_only is not None else list(SEED_OFF.values())
        for p, v in t1_design(job).items():
            out[p] = v if LAB[p] == 0 else float(np.mean([v + o for o in offs]))
    return out


# ------------------------------------------------------------------------------------------------ gathering
def test_expected_jobs():
    full = S2.expected_jobs("A", "pre")
    conf = full[full["round"] == "s2conf"]
    assert len(full) == 210 and len(conf) == 150 and conf.unit.nunique() == 75
    assert set(conf.run) == {"A"} and set(conf.arm) == {"pre"} and set(conf.model) == set(J.S2_MODELS)
    assert sorted(conf.seed.unique()) == list(range(5)) and sorted(conf.repeat.unique()) == [0, 1, 2]
    scr = full[full["round"] == "s2scr"]
    assert len(scr) == 60 and set(scr.run) == set("ABC") and set(scr.arm) == set(J.ARMS)


def test_gather_confirmation_only_writes_no_score(world, tmp_path):
    out = tmp_path / "out"
    m, res = S2.run([world["conf"]], world["jobs_conf"], CHOICE, out)
    assert res is None and m.problems == [] and m.study == 2
    g = json.loads((out / "gather_report.json").read_text())
    assert g["jobs_finished"] == g["jobs_expected"] == 150 and g["confirmation_units"] == 75
    assert g["units_on_one_machine"] == 75 and g["problems"] == 0 and g["commits"] == [C62[:12]]
    assert g["pool"] == "attention" and g["chosen"] == {"run": "A", "arm": "pre"}
    assert g["by_round_model_machine"] == {"s2conf/labram/PC1": 45, "s2conf/labram/PC2": 30,
                                          "s2conf/labram_ms/PC1": 45, "s2conf/labram_ms/PC2": 30}
    assert sorted(p.name for p in out.iterdir()) == ["gather_report.json", "gather_report.md"]
    text = (out / "gather_report.md").read_text() + json.dumps(g)
    assert "auc" not in text.lower() and "(FAKE DATA)" in text


def test_gather_with_screening(world, tmp_path):
    m, res = S2.run([world["conf"], world["scr"]], world["jobs"], CHOICE, tmp_path / "out")
    g = S2.gather_summary(m, CHOICE)
    assert res is None and g["jobs_finished"] == 210 and g["by_round"] == {"s2conf": 150, "s2scr": 60}
    assert g["confirmation_units"] == 75 and g["units_on_one_machine"] == 80


# ------------------------------------------------------------------------------------------------ primary
def test_primary_against_hand(result):
    p = result["s2_primary"]
    assert len(p) == 1
    p = p.iloc[0]
    d = np.array([(QC["labram_ms"][r][f] - QC["labram"][r][f]) / 4 for r in range(3) for f in range(5)])
    assert p["status"] == "complete" and p["n_folds"] == 15 and p["a"] == "labram_ms/A/pre" and p["b"] == "labram/A/pre"
    assert p["diff_mean"] == pytest.approx(d.mean())
    assert (p["better"], p["worse"]) == (int((d > 0).sum()), int((d < 0).sum())) == (9, 2)
    t = d.mean() / np.sqrt((1 / 15 + 4 / N_TRAIN) * d.var(ddof=1))
    assert p["corrected_t"] == pytest.approx(t) and p["corrected_p"] == pytest.approx(2 * t_dist.sf(abs(t), 14))
    assert p["significant_0.05"] == (p["corrected_p"] < 0.05)
    assert p["auc_a"] == pytest.approx(np.mean([q / 4 for r in range(3) for q in QC["labram_ms"][r]]))
    assert p["auc_b"] == pytest.approx(np.mean([q / 4 for r in range(3) for q in QC["labram"][r]]))
    # paired patient bootstrap: patients x repeats built by hand from the designed seed means
    y = np.array([LAB[q] for q in sorted(T1)])
    sa = np.column_stack([[hand_t1("labram_ms", r)[q] for q in sorted(T1)] for r in range(3)])
    sb = np.column_stack([[hand_t1("labram", r)[q] for q in sorted(T1)] for r in range(3)])
    bs = stats.bootstrap_diff_ci(y, sa, sb, "auc", n=N_BOOT)
    assert (p["boot_lo"], p["boot_hi"], p["boot_diff"]) == pytest.approx((bs["lo"], bs["hi"], bs["point"]))
    assert p["ci_excludes_0"] == bool(bs["lo"] > 0 or bs["hi"] < 0) and p["n_boot"] == N_BOOT
    assert p["commit"] == C62[:12]


def test_seed_averaging_matters():
    """Seed 0 alone would rank the positives differently: the hand values only hold for the 5-seed mean."""
    one = hand_t1("labram_ms", 0, seed_only=0)
    five = hand_t1("labram_ms", 0)
    assert mw_auc([LAB[q] for q in T1], [one[q] for q in T1]) != mw_auc([LAB[q] for q in T1], [five[q] for q in T1])


# ------------------------------------------------------------------------------------------------ secondary
def test_t1_rows(result, world):
    t1 = result["s2_t1"].set_index("model")
    assert list(t1.index) == ["labram_ms", "labram", "side_variables"]
    for model in J.S2_MODELS:
        per = [mw_auc([LAB[q] for q in T1], [hand_t1(model, r)[q] for q in T1]) for r in range(3)]
        assert t1.loc[model, "auc"] == pytest.approx(np.mean(per))
        assert t1.loc[model, "auc_per_repeat"] == pytest.approx(per, abs=1e-6)
        assert (t1.loc[model, "round"], t1.loc[model, "run"], t1.loc[model, "arm"]) == ("s2conf", "A", "pre")
        for c in ("bal_acc_at_thr", "sens_at_thr", "spec_at_thr", "sens_at_90spec", "ece", "auc_lo", "auc_hi"):
            assert np.isfinite(t1.loc[model, c])
    sv = pd.read_csv(world["side"])
    sv = sv[sv.run == "A"]
    per = [mw_auc(g.y, g.prob) for _, g in sv.groupby("repeat")]
    ref = t1.loc["side_variables"]
    assert ref["run"] == "A" and ref["round"] == "reference" and ref["auc"] == pytest.approx(np.mean(per))


def test_t1_rows_reuse_final_analysis(world, result):
    m = S2.gather([world["conf"], world["scr"]], world["jobs"], CHOICE, scores=True)
    row = FA.t1_row(FA.fold_ensembles(m, "s2conf", ("labram", "A", "pre")), N_BOOT)
    got = result["s2_t1"].set_index("model").loc["labram"]
    for k in ("auc", "auc_lo", "auc_hi", "bal_acc_at_thr", "sens_at_90spec", "ece"):
        assert got[k] == pytest.approx(row[k])


def test_t2_t3_against_hand(result):
    t = result["s2_t2_t3"].set_index("model")
    assert t.loc["labram_ms", "t2_share"] == pytest.approx(0.5) and t.loc["labram", "t2_share"] == pytest.approx(0.25)
    assert t.loc["labram_ms", "t3_heldout_share"] == pytest.approx(1 / 3)
    assert t.loc["labram_ms", "t3_tuep_share"] == 1.0 and t.loc["labram", "t3_tuep_share"] == 0.0
    assert t.loc["labram_ms", "t3_share"] == pytest.approx((5 + 3 / 3) / 8)        # combined: 5 TUEP + 3 held out
    assert t.loc["labram", "t3_share"] == pytest.approx((0 + 3 / 3) / 8)
    assert set(t["t3_n"]) == {"8/8/8"} and set(t["n_folds"]) == {15}


def test_short_recordings(result):
    s = result["s2_short_recordings"]
    assert len(s) == 2 * 5 + 1 and list(s[s.model == "labram"].minutes) == [1, 2, 5, 10, 14]
    t1 = result["s2_t1"].set_index("model")
    for model in J.S2_MODELS:
        assert s[s.model == model].auc.tolist() == pytest.approx([t1.loc[model, "auc"]] * 5)       # prob_Xm == prob here
    assert s[s["round"] == "reference"].run.tolist() == ["A"]


def test_screening_table(result):
    s = result["s2_screening_t1"]
    assert len(s) == 12 and set(s["round"]) == {"s2scr"} and set(s.n_folds) == {5} and set(s.n_repeats) == {1}
    assert s[s.chosen][["run", "arm"]].drop_duplicates().values.tolist() == [["A", "pre"]]
    assert set(s[s.tuab_caveat].run) == {"C"} and s.tuab_caveat.sum() == 4
    row = s[(s.model == "labram") & (s.run == "B") & (s.arm == "scratch")].iloc[0]
    pooled = {}
    for f in range(5):
        pooled.update(t1_design(J.Job("s2scr", "labram", "B", 0, f, 0, "scratch")))
    pooled = {q: v + (SEED_OFF[0] if LAB[q] else 0) for q, v in pooled.items()}            # one seed: seed 0 only
    assert row["auc"] == pytest.approx(mw_auc([LAB[q] for q in T1], [pooled[q] for q in T1]))


def test_no_t4_anywhere(result, tmp_path, world):
    for name, df in result.items():
        assert not any("t4" in str(c).lower() for c in df.columns), name
    out = tmp_path / "out"
    S2.run([world["conf"], world["scr"]], world["jobs"], CHOICE, out, world["side"], scores=True, n_boot=N_BOOT)
    assert sorted(p.name for p in out.iterdir()) == sorted(
        ["gather_report.json", "gather_report.md", "study2.json", "study2_report.md", "s2_primary.csv", "s2_t1.csv",
         "s2_short_recordings.csv", "s2_t2_t3.csv", "s2_screening_t1.csv"])
    rep = (out / "study2_report.md").read_text()
    assert "T4 not computed" in rep and "Primary (one test, no correction)" in rep


# ------------------------------------------------------------------------------------------------ refusals
def _mut_study1_job(c):
    plant_job(J.parse_job_id("conf_labram_A_r0_f0_s0_pre"), c / "conf")


def _mut_explore_job(c):
    plant_job(J.parse_job_id("conf_eegnet_B_r0_f0_s0_scratch"), c / "conf", machine="PC1")


def _mut_holds_explore(c):
    (c / "conf" / MG.EXPLORE_FOLDER).mkdir()


def _mut_missing(c):
    shutil.rmtree(c / "conf" / "s2conf_labram_ms_A_r2_f4_s3_pre")


def _edit(folder, **kv):
    p = folder / "results.json"
    p.write_text(json.dumps({**json.loads(p.read_text()), **kv}))


def _mut_machine(c):
    _edit(c / "conf" / "s2conf_labram_A_r1_f2_s0_pre", machine="PC2")             # unit r1 f2 s0 is on PC1


def _mut_commit(c):
    for d in (c / "conf").iterdir():
        if J.parse_job_id(d.name).unit == "s2conf_r0_f3_s4":
            _edit(d, code={"commit": "1" * 40})


def _mut_pool(c):
    _edit(c / "conf" / "s2conf_labram_ms_A_r1_f0_s1_pre", cfg={"pool": "mean"})


def _mut_t4(c):
    jid = "s2conf_labram_A_r0_f1_s2_pre"
    shutil.rmtree(c / "conf" / jid)
    plant(J.parse_job_id(jid), c / "conf", t4=True)


def _mut_wrong_arm_folder(c):
    plant(J.Job("s2conf", "labram_ms", "A", 0, 0, 0, "scratch"), c / "conf")


@pytest.mark.parametrize("mut, check", [
    (_mut_study1_job, "study"), (_mut_explore_job, "study"), (_mut_holds_explore, "study"), (_mut_missing, "missing"),
    (_mut_machine, "machine"), (_mut_commit, "commit"), (_mut_pool, "pool"), (_mut_t4, "t4_early"),
    (_mut_wrong_arm_folder, "unexpected")])
def test_refused_on_merge_problem(copy, mut, check):
    mut(copy)
    with pytest.raises(S2.Refused, match=check):
        S2.run([copy / "conf", copy / "scr"], copy / "jobs.csv", CHOICE, copy / "out", scores=True, n_boot=N_BOOT)
    assert not (copy / "out").exists()


def test_refused_wrong_run_in_jobs(copy):
    jl = S2.expected_jobs("B", "pre")
    jl.to_csv(copy / "jobs.csv", index=False)
    with pytest.raises(S2.Refused, match="not the Study 2 list for run A pre"):
        S2.run([copy / "conf", copy / "scr"], copy / "jobs.csv", CHOICE, copy / "out")


def test_refused_wrong_arm_in_jobs(copy):
    jl = pd.concat([S2.expected_jobs("A", "pre"), S2.expected_jobs("A", "scratch", screening=False)])
    jl.to_csv(copy / "jobs.csv", index=False)
    with pytest.raises(S2.Refused, match="150 extra"):
        S2.run([copy / "conf", copy / "scr"], copy / "jobs.csv", CHOICE, copy / "out")


def test_refused_study1_rows_in_jobs(copy):
    jl = pd.read_csv(copy / "jobs.csv", dtype=str)
    extra = J.make_job_list("conf", ["labram"], ["A"], [0], [0], (0,), arms=("pre",)).astype(str)
    pd.concat([jl, extra]).to_csv(copy / "jobs.csv", index=False)
    with pytest.raises(S2.Refused, match="1 extra"):
        S2.run([copy / "conf", copy / "scr"], copy / "jobs.csv", CHOICE, copy / "out")


def test_scores_need_screening(world, tmp_path):
    with pytest.raises(S2.Refused, match="--scores needs the 60 screening jobs"):
        S2.run([world["conf"]], world["jobs_conf"], CHOICE, tmp_path / "out", scores=True, n_boot=N_BOOT)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("choice", [{"chosen": {"run": "A", "arm": "pre"}}, {"study": 2},
                                    {"study": 2, "chosen": {"run": "D", "arm": "pre"}},
                                    {"study": 2, "chosen": {"run": "A", "arm": "rand"}}])
def test_refused_bad_choice(world, tmp_path, choice):
    with pytest.raises(S2.Refused):
        S2.run([world["conf"]], world["jobs_conf"], choice, tmp_path / "out")


def test_refused_existing_out(world, tmp_path):
    (tmp_path / "out").mkdir()
    with pytest.raises(S2.Refused, match="must be new"):
        S2.run([world["conf"]], world["jobs_conf"], CHOICE, tmp_path / "out")


def test_final_analysis_still_refuses_study2(world):
    with pytest.raises(FA.Refused):
        FA.gather([world["conf"]], world["jobs_conf"])


# ------------------------------------------------------------------------------------------------ CLI
def test_cli(world, tmp_path, capsys):
    ch = tmp_path / "choice.json"
    ch.write_text(json.dumps(CHOICE))
    args = ["--results", str(world["conf"]), "--jobs", str(world["jobs_conf"]), "--choice", str(ch)]
    assert S2.main(args + ["--out", str(tmp_path / "a")]) == 0
    assert "gathered 150 / 150" in capsys.readouterr().out
    assert S2.main(args + ["--out", str(tmp_path / "b"), "--scores"]) == 2
    assert "REFUSED" in capsys.readouterr().out and not (tmp_path / "b").exists()
