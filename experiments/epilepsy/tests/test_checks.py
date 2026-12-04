"""Shortcut checks (PC4): the side-variable model and the dataset detector run and return an AUC. Fake package only."""
import json

import pandas as pd
import pytest

from experiments.epilepsy import fake_data as fd
from experiments.epilepsy.checks import dataset_detector as DD
from experiments.epilepsy.checks import side_variables as SV


@pytest.fixture(scope="module")
def pkg(tmp_path_factory):
    from experiments.epilepsy import jobs
    root = fd.write_package(tmp_path_factory.mktemp("chk_pkg") / "data", seed=0)
    jobs.write_lock(root / "splits")                    # splits/LOCK.sha256 the way PC1 / PC3 write it
    return root


def test_side_table_has_no_eeg(pkg):
    X, used = SV.side_table(pd.read_csv(pkg / "meta.csv"))
    assert set(used) <= set(SV.NUM_COLS + SV.CAT_COLS)
    assert {"age", "sex", "year", "montage", "sfreq_orig", "minutes"} <= set(used)
    assert X.index.is_unique


def test_side_variables_runs(pkg, tmp_path):
    s = SV.run(pkg, tmp_path / "sv", runs=("A", "C"), repeats=(0,), n_boot=200)
    for run in ("A", "C"):
        v = s["runs"][run]["per_repeat"]["r0"]
        assert 0 <= v["auc"] <= 1 and v["ci95"][0] <= v["ci95"][1]
        assert v["n_pos"] == 12 and v["n_neg"] == 12          # every TUEP patient once over the 5 folds
    oof = pd.read_csv(tmp_path / "sv" / "oof_side_variables.csv")
    assert oof.groupby(["run", "repeat"]).pid.nunique().eq(24).all()
    assert "pid" not in json.dumps(s)                       # summary is aggregate only


def test_dataset_detector_runs(pkg, tmp_path):
    s = DD.run(pkg, tmp_path / "dd", cache_dir=tmp_path / "cache", n_boot=200)
    assert set(s["pairs"]) == {f"{a}_vs_{b}" for a, b in DD.PAIRS}
    for v in s["pairs"].values():
        assert 0 <= v["auc"] <= 1
    never = set(pd.read_csv(pkg / "splits" / "t2.csv").pid) | set(pd.read_csv(pkg / "splits" / "t3_heldout.csv").pid)
    oof = pd.read_csv(tmp_path / "dd" / "oof_dataset_detector.csv")
    assert not (set(oof.pid) & never)
    assert s["pairs"]["tuab_train_vs_tuep_ctrl"]["n_tuab_train"] == 10
