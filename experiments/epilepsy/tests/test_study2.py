"""PC4/18: merge.py Study 2 mode and the Study 2 screening choice (choice.py --study 2), on planted fake job folders
whose validation AUCs are set by hand. No real data; no T1-T4 number may reach any output."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from experiments.epilepsy import choice as CH
from experiments.epilepsy import jobs as J
from experiments.epilepsy import merge as MG
from test_final_analysis import C62, LOCK, N_TRAIN, plant_job

DATE = "2026-12-08"
PLANT = 0.987654321                     # a T1 value that must never reach an output
# q per fold: every positive validation patient beats q of the 10 negatives, so the job's validation AUC = q / 10
Q = {("labram_ms", "A", "scratch"): [6, 7, 8, 7, 6], ("labram_ms", "A", "pre"): [7] * 5,
     ("labram_ms", "B", "scratch"): [9, 8, 8, 9, 8], ("labram_ms", "B", "pre"): [8] * 5,
     ("labram_ms", "C", "scratch"): [9, 9, 9, 8, 7], ("labram_ms", "C", "pre"): [5] * 5,
     ("labram", "A", "scratch"): [5] * 5, ("labram", "A", "pre"): [6] * 5,
     ("labram", "B", "scratch"): [7, 7, 6, 6, 7], ("labram", "B", "pre"): [9] * 5,
     ("labram", "C", "scratch"): [10] * 5, ("labram", "C", "pre"): [4] * 5}       # labram's best is not used


def plant_s2(job, root, machine="PC2", commit=C62, pool="attention", t4=False, label_text=False):
    q = Q[(job.model, job.run, job.arm)][job.fold]
    val = [(f"vn{k}", "val", 0, 0.05 * (k + 1)) for k in range(10)]
    val += [(f"vp{k}", "val", 1, 0.05 * q + 0.025) for k in range(4)]
    oof = [(f"t{k}", "T1", k % 2, PLANT if k % 2 else 0.01 * (k + 1)) for k in range(6)]
    oof += [("n0", "T2", 0, 0.3), ("h0", "T3", 1, 0.6)] + ([("x0", "T4", 1, 0.5)] if t4 else [])
    d = root / job.id
    d.mkdir(parents=True)
    for name, rows in (("val_predictions.csv", val), ("oof_predictions.csv", oof)):
        df = pd.DataFrame(rows, columns=["pid", "test", "label", "prob"])
        for m_ in (1, 2, 5, 10):
            df[f"prob_{m_}m"] = df.prob
        if label_text:
            df["label"] = df["label"].map({0: "control", 1: "epilepsy"})
        df.to_csv(d / name, index=False)
    res = {"status": "done", "job_id": job.id, "machine": machine, "code": {"commit": commit},
           "split_lock_sha256": LOCK, "counts": {"fit": {"n": N_TRAIN}}, "package": {"fake": True},
           "cfg": {"pool": pool}}
    (d / "results.json").write_text(json.dumps(res))


def s2_jobs():
    return J.make_job_list("s2scr", list(J.S2_MODELS), ["A", "B", "C"], [0], range(5), [0], J.ARMS)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    base = tmp_path_factory.mktemp("s2_world")
    jl = s2_jobs()
    jl.to_csv(base / "jobs.csv", index=False)
    for jid in jl.job_id:
        plant_s2(J.parse_job_id(jid), base / "res")
    return {"base": base, "res": base / "res", "jobs": base / "jobs.csv", "list": jl}


@pytest.fixture
def copy(world, tmp_path):
    shutil.copytree(world["res"], tmp_path / "res")
    shutil.copy(world["jobs"], tmp_path / "jobs.csv")
    return tmp_path


def hand_mean(model, run, arm):
    return float(np.mean([q / 10 for q in Q[(model, run, arm)]]))


# ------------------------------------------------------------------------------------------------ merge, Study 2 mode
def test_study2_mode_merges_only_study2(world, tmp_path):
    m = MG.merge([world["res"]], world["jobs"], study=2)
    assert m.problems == [] and len(m.entries) == 60 and m.study2 == []
    assert {e.round for e in m.entries.values()} == {"s2scr"} and {e.unit for e in m.entries.values()} == \
        {f"s2scr_r0_f{f}_s0" for f in range(5)}
    m1 = MG.merge([world["res"]], world["jobs"])                     # Study 1 mode: unchanged, skips them all
    assert m1.entries == {} and len(m1.study2) == 60 and {p.check for p in m1.problems} == {"missing"}
    MG.run([world["res"]], world["jobs"], tmp_path, study=2)
    rep = json.loads((tmp_path / "merge_report.json").read_text())
    assert rep["study"] == 2 and rep["completeness"]["finished"] == 60 and rep["problems"] == []
    assert (tmp_path / "merge_report.md").read_text().startswith("# Merge report (Study 2 mode) (FAKE DATA)")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["merge_report.json", "merge_report.md"]


def _mut_study1_job(c):
    plant_job(J.parse_job_id("scr_shallow_A_r0_f0_s0_scratch"), c / "res")


def _mut_explore_job(c):
    plant_job(J.parse_job_id("conf_eegnet_B_r0_f0_s0_scratch"), c / "res", machine="PC1")


def _mut_holds_explore_folder(c):
    (c / "res" / MG.EXPLORE_FOLDER).mkdir()


def _mut_jobs_study1_row(c):
    jl = pd.read_csv(c / "jobs.csv", dtype=str)
    extra = J.make_job_list("scr", ["shallow"], ["A"], [0], [0], (0,), arms=("scratch",)).astype(str)
    pd.concat([jl, extra]).to_csv(c / "jobs.csv", index=False)


def _mut_missing(c):
    shutil.rmtree(c / "res" / "s2scr_labram_ms_C_r0_f4_s0_pre")


def _mut_duplicate(c):
    (c / "res2").mkdir()
    shutil.copytree(c / "res" / "s2scr_labram_B_r0_f2_s0_pre", c / "res2" / "s2scr_labram_B_r0_f2_s0_pre")


def _edit(folder, **kv):
    p = folder / "results.json"
    p.write_text(json.dumps({**json.loads(p.read_text()), **kv}))


def _mut_machine(c):
    _edit(c / "res" / "s2scr_labram_A_r0_f1_s0_pre", machine="PC1")


def _mut_commit_unit(c):
    for d in (c / "res").iterdir():
        if J.parse_job_id(d.name).unit == "s2scr_r0_f3_s0":
            _edit(d, code={"commit": "1" * 40})


def _mut_pool(c):
    _edit(c / "res" / "s2scr_labram_ms_B_r0_f0_s0_scratch", cfg={"pool": "mean"})


def _mut_lock(c):
    _edit(c / "res" / "s2scr_labram_ms_A_r0_f2_s0_pre", split_lock_sha256="f" * 64)


def _mut_label(c):
    jid = "s2scr_labram_C_r0_f1_s0_scratch"
    shutil.rmtree(c / "res" / jid)
    plant_s2(J.parse_job_id(jid), c / "res", label_text=True)


def _mut_t4(c):
    jid = "s2scr_labram_ms_A_r0_f0_s0_pre"
    shutil.rmtree(c / "res" / jid)
    plant_s2(J.parse_job_id(jid), c / "res", t4=True)


MUTATIONS = [(_mut_study1_job, "study"), (_mut_explore_job, "study"), (_mut_holds_explore_folder, "study"),
             (_mut_jobs_study1_row, "study"), (_mut_missing, "missing"), (_mut_duplicate, "duplicate"),
             (_mut_machine, "machine"), (_mut_commit_unit, "commit"), (_mut_pool, "pool"), (_mut_lock, "lock"),
             (_mut_label, "label"), (_mut_t4, "t4_early")]


@pytest.mark.parametrize("mutate,check", MUTATIONS)
def test_study2_mode_checks(copy, mutate, check):
    mutate(copy)
    folders = [copy / "res"] + ([copy / "res2"] if (copy / "res2").exists() else [])
    m = MG.merge(folders, copy / "jobs.csv", study=2)
    assert check in {p.check for p in m.problems}


def test_study2_mode_refuses_folder_inside_explore(copy):
    inside = copy / MG.EXPLORE_FOLDER / "x"
    shutil.copytree(copy / "res", inside)
    m = MG.merge([inside], copy / "jobs.csv", study=2)
    assert [p.check for p in m.problems] == ["study"]


def test_study2_mode_is_completeness_only(world, tmp_path):
    with pytest.raises(ValueError):
        MG.run([world["res"]], world["jobs"], tmp_path / "a", scores=True, study=2)
    with pytest.raises(ValueError):
        MG.merge([world["res"]], world["jobs"], study=3)
    base = ["--results", str(world["res"]), "--jobs", str(world["jobs"]), "--out", str(tmp_path / "b"), "--study", "2"]
    assert MG.main(base) == 0
    for bad in (["--scores"], ["--final"]):
        with pytest.raises(SystemExit):
            MG.main(base + bad)


# ------------------------------------------------------------------------------------------------ the Study 2 choice
def test_study2_table_and_choice_match_hand(world, tmp_path):
    c = CH.run_study2([world["res"]], world["jobs"], tmp_path, DATE)
    t = pd.DataFrame(c["table"])
    assert len(t) == 12 and (t.n_folds == 5).all()
    assert list(zip(t.model, t.run, t.arm))[:6] == [("labram_ms", r, a) for r in "ABC" for a in ("scratch", "pre")]
    for _, r in t.iterrows():
        assert r.val_auc == pytest.approx(hand_mean(r.model, r.run, r.arm))
    # B scratch and C scratch tie at 0.84 (labram_ms's best): the smaller run letter wins, the tie is reported
    assert c["chosen"] == {"run": "B", "arm": "scratch"}
    assert [(x["run"], x["arm"]) for x in c["ties"]] == [("B", "scratch"), ("C", "scratch")]
    assert c["by_model"]["labram_ms"]["val_auc"] == pytest.approx(0.84)
    assert c["by_model"]["labram"] == {"model": "labram", "run": "B", "arm": "scratch",
                                       "val_auc": pytest.approx(0.66), "n_folds": 5}   # same setting, not labram's best
    on_disk = json.loads((tmp_path / f"choice_s2scr_{DATE}.json").read_text())
    assert on_disk["chosen"] == c["chosen"] and on_disk["study"] == 2 and on_disk["jobs"] == 60
    assert on_disk["commits"] == [C62[:12]] and on_disk["test"] == "val"


def _t(rows):
    return pd.DataFrame([{"model": m, "run": r, "arm": a, "val_auc": v, "n_folds": 5} for m, r, a, v in rows])


def test_study2_tie_rule_by_hand():
    base = [("labram", r, a, 0.5) for r in "ABC" for a in J.ARMS]
    c = CH.study2_choice(_t([("labram_ms", "B", "pre", 0.8), ("labram_ms", "B", "scratch", 0.8),
                             ("labram_ms", "A", "scratch", 0.7)] + base))
    assert (c["run"], c["arm"]) == ("B", "scratch") and len(c["ties"]) == 2          # same run: scratch wins
    c = CH.study2_choice(_t([("labram_ms", "C", "scratch", 0.81), ("labram_ms", "A", "pre", 0.81 + 1e-12),
                             ("labram_ms", "B", "scratch", 0.6)] + base))
    assert (c["run"], c["arm"]) == ("A", "pre")                                       # run letter before the arm
    c = CH.study2_choice(_t([("labram_ms", "C", "pre", 0.9), ("labram_ms", "A", "scratch", 0.89)] + base))
    assert (c["run"], c["arm"]) == ("C", "pre") and c["ties"] == []
    with pytest.raises(CH.ChoiceRefused):
        CH.study2_choice(_t(base))


def test_study2_choice_reads_no_test_number(world, tmp_path, monkeypatch):
    reads = []
    real = pd.read_csv

    def spy(path, *a, **kw):
        reads.append((str(path), kw.get("usecols")))
        return real(path, *a, **kw)
    monkeypatch.setattr(pd, "read_csv", spy)
    CH.run_study2([world["res"]], world["jobs"], tmp_path, DATE)
    monkeypatch.undo()
    oof = [(p, u) for p, u in reads if p.endswith("oof_predictions.csv")]
    assert len(oof) == 60 and all(u == ["test"] for _, u in oof)
    val = pd.read_csv(tmp_path / "val_table_s2scr.csv")
    assert set(val.test) == {"val"} and len(val) == 60 * 5                      # 5 score columns per job
    for p in tmp_path.iterdir():
        text = p.read_text(encoding="utf-8")
        assert str(PLANT) not in text and "0.98765" not in text, p.name
        assert not any(x in text for x in ("T1", "T2", "T3", "T4")), p.name


def test_study2_choice_refused(copy, tmp_path):
    shutil.rmtree(copy / "res" / "s2scr_labram_ms_B_r0_f2_s0_pre")
    with pytest.raises(CH.ChoiceRefused):
        CH.run_study2([copy / "res"], copy / "jobs.csv", tmp_path / "a", DATE)
    assert not list((tmp_path / "a").glob("choice_*"))
    jl = s2_jobs()                                                            # confirmation rows: refused
    conf = J.make_job_list("s2conf", list(J.S2_MODELS), ["B"], [0], [0], [0], J.ARMS)
    pd.concat([jl, conf]).to_csv(copy / "jobs2.csv", index=False)
    with pytest.raises(CH.ChoiceRefused):
        CH.run_study2([copy / "res"], copy / "jobs2.csv", tmp_path / "b", DATE)
    rep = json.loads((tmp_path / "b" / "merge_report.json").read_text())
    assert "study" in rep["problem_counts"]


def test_study2_cli(world, tmp_path, capsys):
    args = ["--study", "2", "--results", str(world["res"]), "--jobs", str(world["jobs"]), "--out", str(tmp_path),
            "--date", DATE]
    assert CH.main(args) == 0
    assert "run B scratch (tie broken: 2 tied)" in capsys.readouterr().out
    assert (tmp_path / f"choice_s2scr_{DATE}.json").is_file()
    for bad in (["--scores"], ["--final"], ["--test", "T1"]):
        with pytest.raises(SystemExit):
            CH.main(args + bad)
