"""Level 0 confirmation job IDs (7 Dec, PC4/12): conf_<Level 0 model>_<run>_r<r>_f<f>_s<k>, a seed and no arm."""
import json

import pandas as pd
import pytest

from experiments.epilepsy import fake_data as fd
from experiments.epilepsy import jobs as J
from experiments.epilepsy import merge as M
from experiments.epilepsy import run_job as RJ
from experiments.epilepsy.level0 import run_l0 as RL


@pytest.fixture(scope="module")
def pkg(tmp_path_factory):
    root = fd.write_package(tmp_path_factory.mktemp("l0conf_pkg") / "data", seed=0)
    J.write_lock(root / "splits")
    return root


def test_parse_and_build_round_trip():
    j = J.parse_job_id("conf_spectral_gbm_A_r2_f4_s3")
    assert (j.round, j.model, j.run, j.repeat, j.fold, j.seed, j.arm) == ("conf", "spectral_gbm", "A", 2, 4, 3, None)
    assert j.id == "conf_spectral_gbm_A_r2_f4_s3" and j.level == 0
    assert j.unit == "conf_l0_r2_f4_s3"                   # PC4's own unit, apart from the deep unit conf_r2_f4_s3
    assert j.fold_seed == 204 and j.net_seed == 3204
    r = J.parse_job_id("conf_spectral_gbm_A_r0_f1_s0_rerun1")
    assert r.rerun == "rerun1" and r.id == "conf_spectral_gbm_A_r0_f1_s0_rerun1"
    assert J.build_job_id(round="conf", model="microstates_lr", run="B", repeat=1, fold=0, seed=4) == \
        "conf_microstates_lr_B_r1_f0_s4"


@pytest.mark.parametrize("bad", ["conf_spectral_gbm_A_r0_f0_s0_scratch", "conf_spectral_gbm_A_r0_f0_s0_pre",
                                 "conf_spectral_gbm_A_r0_f0", "scr_spectral_gbm_A_r0_f0_s0",
                                 "t4_spectral_gbm_A_r0_f0_s0", "conf_spectral_gbm_A_r0_f0_s5",
                                 "conf_spectral_gbm_D_r0_f0_s0", "l0_spectral_gbm_A_r0_f0_s0"])
def test_other_forms_refused(bad):
    with pytest.raises(J.JobIdError):
        J.parse_job_id(bad)


def test_deep_ids_unchanged():
    j = J.parse_job_id("conf_shallow_A_r0_f2_s1_pre")
    assert j.arm == "pre" and j.unit == "conf_r0_f2_s1"
    assert J.parse_job_id("l0_spectral_gbm_A_r1_f2").unit == "l0_r1_f2"
    with pytest.raises(J.JobIdError):
        J.parse_job_id("conf_shallow_A_r0_f2_s1")         # a deep confirmation job still needs its arm


def test_job_list_75():
    df = J.make_job_list("conf", ["spectral_gbm"], ["A"], range(3), range(5), range(5))
    assert len(df) == 75 and df.job_id.is_unique and df.arm.isna().all()
    assert df.unit.nunique() == 75 and df.unit.str.startswith("conf_l0_").all()
    for jid in df.job_id:
        assert J.parse_job_id(jid).seed is not None
    assert set(df.net_seed) == {100 * r + f + 1000 * k for r in range(3) for f in range(5) for k in range(5)}


def test_deep_runner_refuses():
    with pytest.raises(RJ.Refused):
        RJ.check_runnable(J.parse_job_id("conf_spectral_gbm_A_r0_f0_s0"))


def test_conf_job_end_to_end_and_seed(pkg, tmp_path):
    res_dir = tmp_path / "results"
    out0 = RL.run_job("conf_spectral_gbm_A_r0_f2_s0", pkg, res_dir, cache_dir=tmp_path / "f", quiet=True)
    out1 = RL.run_job("conf_spectral_gbm_A_r0_f2_s1", pkg, res_dir, cache_dir=tmp_path / "f", quiet=True)
    l0 = RL.run_job("l0_spectral_gbm_A_r0_f2", pkg, tmp_path / "l0", cache_dir=tmp_path / "f", quiet=True)
    r0 = json.loads((out0 / "results.json").read_text())
    r1 = json.loads((out1 / "results.json").read_text())
    assert (r0["round"], r0["unit"], r0["seed"], r0["model_seed"], r0["fold_seed"]) == \
        ("conf", "conf_l0_r0_f2_s0", 0, 2, 2)
    assert (r1["unit"], r1["seed"], r1["model_seed"]) == ("conf_l0_r0_f2_s1", 1, 1002)
    assert "seed" not in json.loads((l0 / "results.json").read_text())
    assert pd.read_csv(out1 / "fold_metrics.csv").seed[0] == 1
    # seed 0 is the screening fit (same LightGBM random_state): same predictions
    pd.testing.assert_frame_equal(pd.read_csv(out0 / "oof_predictions.csv"), pd.read_csv(l0 / "oof_predictions.csv"))
    with pytest.raises(SystemExit):                       # rule 15
        RL.run_job("conf_spectral_gbm_A_r0_f2_s0", pkg, res_dir, quiet=True)


def test_completeness_merge_and_versions(pkg, tmp_path):
    res_dir = tmp_path / "results"
    exp = J.make_job_list("conf", ["spectral_gbm"], ["A"], [0], [1], [0, 1])
    exp.to_csv(tmp_path / "jobs.csv", index=False)
    for jid in exp.job_id:
        RL.run_job(jid, pkg, res_dir, cache_dir=tmp_path / "f", quiet=True)
    m = M.merge([res_dir], tmp_path / "jobs.csv")
    assert m.problems == [] and len(m.entries) == 2
    assert {e.unit for e in m.entries.values()} == {"conf_l0_r0_f1_s0", "conf_l0_r0_f1_s1"}
    v = ("spectral_gbm", "A", None)
    assert v in M._versions(m, "conf")
    assert len(M._version_entries(m, "conf", v)) == 2
    assert M._expected_folds(m, "conf", v) == {(0, 1): {0, 1}}
    assert M._version_entries(m, "scr", v) == []          # screening Level 0 stays l0_
