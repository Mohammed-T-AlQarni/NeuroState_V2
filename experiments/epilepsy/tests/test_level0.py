"""Level 0 (PC4): feature shapes, maps fitted on training patients only, one job end to end. Fake package only."""
import json

import numpy as np
import pandas as pd
import pytest

from experiments import microstates as msx
from experiments.epilepsy import fake_data as fd
from experiments.epilepsy.level0 import common as C
from experiments.epilepsy.level0 import microstate_lr as MS
from experiments.epilepsy.level0 import run_l0 as RL
from experiments.epilepsy.level0 import spectral as SP


@pytest.fixture(scope="module")
def pkg(tmp_path_factory):
    return fd.write_package(tmp_path_factory.mktemp("l0_pkg") / "data", seed=0)


@pytest.fixture
def fast_ms(monkeypatch):
    """Fewer k-means restarts and peaks: same code path, test-sized."""
    monkeypatch.setattr(MS, "N_INIT", 2)
    monkeypatch.setattr(MS, "MAX_PEAKS", 200)


def _lock(pkg):
    sp = pkg / "splits"
    lines = [f"{C.sha256(p)}  {p.name}" for p in sorted(sp.glob("*.csv"))]
    (sp / "LOCK.sha256").write_text("\n".join(lines) + "\n")


def _x(pkg, group_glob="tuep_epi"):
    p = sorted((pkg / "windows19" / group_glob).glob("*.npz"))[0]
    with np.load(p) as z:
        return z["x"].astype(np.float32), z["x_ms"].astype(np.float32), z["start_s"]


# --------------------------------------------------------------------------- job IDs and assembly
def test_parse_job_id():
    jobs, _, _ = C.job_api()
    j = jobs.parse_job_id("l0_microstates_lr_B_r1_f2")
    assert (j["model"], j["run"], j["repeat"], j["fold"], j["seed"]) == ("microstates_lr", "B", 1, 2, None)
    assert jobs.parse_job_id("scr_eegnet_C_r0_f3_s0_pre")["arm"] == "pre"
    for bad in ("l0_spectral_lr_D_r0_f0", "l0_spectral_lr_A_r0_f0_s0_pre", "foo"):
        with pytest.raises(ValueError):
            jobs.parse_job_id(bad)


@pytest.mark.parametrize("run", ["A", "B", "C"])
def test_assemble_no_leak(pkg, run):
    jobs, _, _ = C.job_api()
    s = jobs.assemble(jobs.parse_job_id(f"l0_spectral_lr_{run}_r0_f1"), pkg)
    fit, val, t1 = set(s["fit"].pids), set(s["val"].pids), set(s["t1"].pids)
    t2, t3 = set(s["t2"].pids), set(s["t3"].pids)
    assert not (fit & val) and not (fit & t1) and not (val & t1)
    assert not (fit & (t2 | t3)) and not (val & (t2 | t3))
    extra = set(pd.read_csv(pkg / "splits" / f"run_{run}_extra.csv").pid) if run != "A" else set()
    assert extra <= fit
    t1df = pd.read_csv(pkg / "splits" / "t1_r0.csv")
    assert t1 == set(t1df.pid[t1df.fold == 1])


# --------------------------------------------------------------------------- spectral features
def test_spectral_feature_shapes(pkg):
    x, _, _ = _x(pkg)
    f = SP.patient_features(x)
    assert set(f) == set(C.PREFIXES)
    names = SP.feature_names()
    assert len(names) == len(set(names)) == SP.N_FEATURES == 19 * 5 + 19 + 13 * 5
    for v in f.values():
        assert v.shape == (SP.N_FEATURES,) and np.isfinite(v).all()
    rel = f["prob"][:95].reshape(5, 19)
    np.testing.assert_allclose(rel.sum(0), 1.0, atol=1e-9)           # bands tile 1-40 Hz
    ent, coh = f["prob"][95:114], f["prob"][114:]
    assert (ent > 0).all() and (ent <= 1).all() and (coh >= 0).all() and (coh <= 1 + 1e-9).all()
    # the 1-minute prefix uses only the first 15 windows
    np.testing.assert_allclose(f["prob_1m"], SP.patient_features(x[:15])["prob"])


def test_spectral_alpha_peak():
    """A pure 10 Hz signal puts almost all relative power in alpha."""
    t = np.arange(512) / 128
    x = np.tile(np.sin(2 * np.pi * 10 * t), (20, 19, 1)).astype(np.float32)
    rel = SP.patient_features(x)["prob"][:95].reshape(5, 19)
    assert (rel[list(SP.BANDS).index("alpha")] > 0.95).all()


def test_spectral_cache(pkg, tmp_path):
    lab = pd.read_csv(pkg / "labels.csv").head(5)
    a = SP.spectral_table(pkg, lab.pid, lab.group, cache_dir=tmp_path)
    b = SP.spectral_table(pkg, lab.pid, lab.group, cache_dir=tmp_path)      # read back from the cache
    for p in C.PREFIXES:
        np.testing.assert_allclose(a[p].to_numpy(), b[p].to_numpy(), rtol=1e-12)
        assert list(a[p].index) == list(lab.pid)


# --------------------------------------------------------------------------- microstates
def test_features_runs_equals_msx_for_one_run():
    rng = np.random.default_rng(0)
    lab = np.repeat(rng.integers(0, 4, 300), rng.integers(1, 12, 300))
    np.testing.assert_allclose(MS.features_runs([lab]), msx.features(lab, 128.0))


def test_runs_do_not_join_across_gaps():
    a, b = np.zeros(10, int), np.ones(10, int)
    f = MS.features_runs([a, b])
    trans = f[12:]
    assert trans.sum() == 0                              # no transition across the gap
    assert np.isclose(f[0], 0.5) and np.isclose(f[1], 0.5)
    np.testing.assert_array_equal(MS.contiguous_runs([60, 64, 68, 100, 104]), [0, 3])


def test_microstate_feature_shapes(pkg, fast_ms):
    _, x_ms, st = _x(pkg)
    rng = np.random.default_rng(0)
    maps, _ = msx.fit_maps([MS.patient_peaks(x_ms, rng)], C.CH19, 128.0, seed=0, n_init=2)
    assert maps.shape == (4, 19)
    f = MS.patient_features(x_ms, st, maps)
    assert set(f) == set(C.PREFIXES)
    for v in f.values():
        assert v.shape == (24,) and np.isfinite(v).all()
        np.testing.assert_allclose(v[:4].sum(), 1.0)       # coverages


def test_maps_fitted_on_training_patients_only(pkg, fast_ms):
    jobs, _, _ = C.job_api()
    s = jobs.assemble(jobs.parse_job_id("l0_microstates_lr_C_r1_f3"), pkg)
    seen = []

    def load(pid):
        seen.append(pid)
        return s["fit"].windows(pid, band="x_ms")

    _, _, used = MS.fit_fold_maps(s["fit"], seed=103, load=load)
    assert sorted(seen) == sorted(used) == sorted(s["fit"].pids)
    others = set(s["val"].pids) | set(s["t1"].pids) | set(s["t2"].pids) | set(s["t3"].pids)
    assert not (set(seen) & others)


# --------------------------------------------------------------------------- one job end to end
@pytest.mark.parametrize("model,run", [("spectral_lr", "A"), ("spectral_gbm", "B"), ("microstates_lr", "C")])
def test_job_end_to_end(pkg, tmp_path, fast_ms, model, run):
    _lock(pkg)
    job_id = f"l0_{model}_{run}_r0_f2"
    out = RL.run_job(job_id, pkg, tmp_path / "results", cache_dir=tmp_path / "features", quiet=True)
    for f in ("results.json", "fold_metrics.csv", "oof_predictions.csv", "val_predictions.csv", "log.txt"):
        assert (out / f).is_file(), f
    oof = pd.read_csv(out / "oof_predictions.csv")
    assert list(oof.columns) == ["pid", "test", "label", "prob", "prob_1m", "prob_2m", "prob_5m", "prob_10m"]
    t1 = pd.read_csv(pkg / "splits" / "t1_r0.csv")
    assert sorted(oof.pid[oof.test == "T1"]) == sorted(t1.pid[t1.fold == 2])
    assert sorted(oof.pid[oof.test == "T2"]) == sorted(pd.read_csv(pkg / "splits" / "t2.csv").pid)
    assert set(pd.read_csv(pkg / "splits" / "t3_heldout.csv").pid) <= set(oof.pid[oof.test == "T3"])
    p = oof[[c for c in oof.columns if c.startswith("prob")]].to_numpy()
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    res = json.loads((out / "results.json").read_text())
    for k in ("code_commit", "fold_seed", "versions", "package", "minutes", "model_params", "counts"):
        assert k in res
    assert res["fold_seed"] == 2 and res["package"]["lock"].startswith("fake package, LOCK")
    for k in ("gpu", "driver", "cuda", "torch"):
        assert k in res["versions"]
    fm = pd.read_csv(out / "fold_metrics.csv")
    assert len(fm) == 1 and 0 <= fm.auc[0] <= 1
    val = pd.read_csv(out / "val_predictions.csv")
    assert sorted(val.pid) == sorted(pd.read_csv(pkg / "splits" / "t1_r0_f2_val.csv").pid)
    if model == "microstates_lr":
        assert res["feature_info"]["map_fit_patients"] == res["counts"]["fit"]["n"]
    with pytest.raises(SystemExit):                       # rule 15: never overwritten
        RL.run_job(job_id, pkg, tmp_path / "results", quiet=True)


def test_job_deterministic(pkg, tmp_path):
    a = RL.run_job("l0_spectral_gbm_A_r0_f0", pkg, tmp_path / "a", quiet=True)
    b = RL.run_job("l0_spectral_gbm_A_r0_f0", pkg, tmp_path / "b", quiet=True)
    pd.testing.assert_frame_equal(pd.read_csv(a / "oof_predictions.csv"), pd.read_csv(b / "oof_predictions.csv"))


def test_changed_split_file_is_refused(pkg, tmp_path):
    _lock(pkg)
    t2 = pkg / "splits" / "t2.csv"
    keep = t2.read_bytes()
    try:
        t2.write_bytes(keep + b"\n")
        with pytest.raises(SystemExit):
            RL.run_job("l0_spectral_lr_A_r0_f0", pkg, tmp_path / "r", quiet=True)
    finally:
        t2.write_bytes(keep)


def test_rejects_non_level0_job(pkg, tmp_path):
    with pytest.raises(SystemExit):
        RL.run_job("scr_eegnet_A_r0_f0_s0_pre", pkg, tmp_path, quiet=True)
