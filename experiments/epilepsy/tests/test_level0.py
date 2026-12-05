"""Level 0 (PC4): feature shapes, maps fitted on training patients only, one job end to end. Fake package only."""
import json

import numpy as np
import pandas as pd
import pytest

from experiments import microstates as msx
from experiments.epilepsy import fake_data as fd
from experiments.epilepsy import study_template as ST
from experiments.epilepsy.level0 import common as C
from experiments.epilepsy.level0 import microstate_lr as MS
from experiments.epilepsy.level0 import run_l0 as RL
from experiments.epilepsy.level0 import spectral as SP

import _planted_template as PT


@pytest.fixture(scope="module")
def pkg(tmp_path_factory):
    root = fd.write_package(tmp_path_factory.mktemp("l0_pkg") / "data", seed=0)
    jobs, _, _ = C.job_api()
    jobs.write_lock(root / "splits")                    # splits/LOCK.sha256 the way PC1 / PC3 write it
    return root


@pytest.fixture
def fast_ms(monkeypatch):
    """Fewer k-means restarts and peaks: same code path, test-sized."""
    monkeypatch.setattr(MS, "N_INIT", 2)
    monkeypatch.setattr(MS, "MAX_PEAKS", 200)
    monkeypatch.setattr(MS, "MAX_TOTAL_PEAKS", 4000)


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

    maps, _, used, match = MS.fit_fold_maps(s["fit"], seed=103, load=load)
    assert sorted(set(seen)) == sorted(used) == sorted(s["fit"].pids)
    others = set(s["val"].pids) | set(s["t1"].pids) | set(s["t2"].pids) | set(s["t3"].pids)
    assert not (set(seen) & others)
    assert maps.shape == (4, 19) and match.shape == (4,) and ((match >= 0) & (match <= 1 + 1e-9)).all()


# --------------------------------------------------------------------------- shared map function (3 Dec)
def test_koenig_order_recovers_shuffled_flipped_template():
    from experiments.epilepsy.level0 import koenig_template as KT
    tpl = KT.synthetic_template()
    rng = np.random.default_rng(1)
    perm = rng.permutation(4)
    sign = np.array([-1.0, 1.0, -1.0, -1.0])
    shuffled = 3.7 * sign[:, None] * tpl[perm]                   # any order, sign and scale
    out, match = MS.order_to_template(shuffled, tpl)
    np.testing.assert_allclose(match, 1.0, atol=1e-12)
    np.testing.assert_allclose(msx._unit(out, 1), msx._unit(tpl, 1), atol=1e-12)   # A-D order, r = +1


def test_koenig_order_with_the_real_template_if_present():
    from experiments.epilepsy.level0 import koenig_template as KT
    try:
        tpl = KT.load_template()
    except (FileNotFoundError, RuntimeError):
        pytest.skip("local Koenig template not made on this PC")
    assert tpl.shape == (4, 19)
    out, match = MS.order_to_template(-tpl[[2, 0, 3, 1]], tpl)
    np.testing.assert_allclose(match, 1.0, atol=1e-12)
    np.testing.assert_allclose(out, tpl, atol=1e-12)


def test_no_local_template_fake_only(pkg, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from experiments.epilepsy.level0 import koenig_template as KT
    monkeypatch.setenv("NS_KOENIG", str(tmp_path / "missing.json"))
    np.testing.assert_array_equal(MS._template_for(SimpleNamespace(root=pkg)), KT.synthetic_template())
    real = tmp_path / "real"
    real.mkdir()
    (real / "PACKAGE_INFO.json").write_text('{"fake": false}')
    with pytest.raises(FileNotFoundError):
        MS._template_for(SimpleNamespace(root=real))         # a real package never uses the stand-in


def test_peak_shares_cap_and_equal():
    rng = np.random.default_rng(0)
    counts = rng.integers(50, 6000, 400)
    counts[:30] = rng.integers(0, 40, 30)                         # some patients with very few peaks
    sh = MS.peak_shares(counts, 200_000, np.random.default_rng(5))
    assert sh.sum() == 200_000 and (sh <= counts).all()
    short = sh < counts                                           # patients not giving all their peaks
    assert sh[short].max() - sh[short].min() <= 1                 # equal shares (up to the remainder)
    assert (sh[~short] <= sh[short].min() + 1).all()              # the few-peak patients gave all theirs
    np.testing.assert_array_equal(MS.peak_shares(counts, 10**9, rng), counts)    # under the cap: all
    np.testing.assert_array_equal(sh, MS.peak_shares(counts, 200_000, np.random.default_rng(5)))


def test_pooled_peaks_total_cap_and_second_pass():
    rng = np.random.default_rng(3)
    n_win = {f"p{i}": (1 if i < 8 else 30) for i in range(20)}    # 8 short patients -> second pass for others
    data = {p: rng.standard_normal((n, 19, 512)) for p, n in n_win.items()}
    pids = list(data)
    total = 4000
    peaks, sh = MS.pooled_peaks(pids, data.__getitem__, seed=7, total=total)
    assert sum(p.shape[1] for p in peaks) == sh.sum() == total
    assert [p.shape[1] for p in peaks] == list(sh)
    full = np.array([MS.all_peaks(data[p]).shape[1] for p in pids])
    short = sh < full
    assert short.any() and sh[short].max() - sh[short].min() <= 1
    again, _ = MS.pooled_peaks(pids, data.__getitem__, seed=7, total=total)
    for a, b in zip(peaks, again):
        np.testing.assert_array_equal(a, b)


def test_same_seed_same_maps(pkg, fast_ms):
    jobs, _, _ = C.job_api()
    fit = jobs.assemble(jobs.parse_job_id("l0_microstates_lr_A_r0_f0"), pkg)["fit"]
    a = MS.fit_fold_maps(fit, seed=0)
    b = MS.fit_fold_maps(fit, seed=0)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[3], b[3])


# --------------------------------------------------------------------------- study template (5 Dec, PC4/04)
def test_study_template_right_sha_loads_wrong_sha_refused(tmp_path, monkeypatch):
    planted, sha = PT.plant(tmp_path, monkeypatch, pin=False)
    np.testing.assert_allclose(ST.load_template(sha256=sha), planted)
    with pytest.raises(ValueError, match="SHA-256"):
        ST.load_template(sha256="0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        MS.study_maps()                                   # pinned SHA is the real template's: the planted file is refused
    monkeypatch.setattr(ST, "TEMPLATE_SHA256", sha)
    maps, rec = MS.study_maps()
    np.testing.assert_allclose(maps, planted)
    assert rec["sha256"] == sha and rec["file"] == ST.FILE_NAME
    monkeypatch.setenv("NS_STUDY_TEMPLATE", str(tmp_path / "missing.json"))
    with pytest.raises(FileNotFoundError):
        MS.study_maps()


def test_pinned_sha_is_the_final_template():
    assert ST.TEMPLATE_SHA256 == "7c321de26a05aac537019f28db895e093ca5ce0df33611a4bdb43d5a5ffbae5b"


def test_real_study_template_if_present():
    try:
        maps, rec = MS.study_maps()
    except (FileNotFoundError, RuntimeError):
        pytest.skip("study template not unpacked on this PC")
    assert maps.shape == (4, 19) and rec["sha256"] == ST.TEMPLATE_SHA256


def test_backfit_labels_every_sample(pkg):
    _, x_ms, st = _x(pkg)
    maps = PT.planted_maps(3)
    labs = MS.window_labels(x_ms, maps)
    assert labs.shape == (x_ms.shape[0], x_ms.shape[2])                  # one label per sample, none dropped
    assert set(np.unique(labs)) <= {0, 1, 2, 3}
    w = x_ms[0].astype(np.float64)
    want = np.abs(msx._unit(maps, 1) @ msx._unit(w, 0)).argmax(0)       # argmax |r| at every sample, no smoothing
    np.testing.assert_array_equal(labs[0], want)
    f = MS.patient_features(x_ms, st, maps)["prob"]
    np.testing.assert_allclose(f[:4], np.bincount(labs.ravel(), minlength=4) / labs.size)   # coverage over all samples


def test_same_template_same_features_in_every_fold(pkg, tmp_path, monkeypatch):
    """With one template the features of a patient don't depend on the fold or run (T2 is in every job)."""
    PT.plant(tmp_path, monkeypatch)
    jobs, _, _ = C.job_api()
    got = []
    for jid in ("l0_microstates_lr_A_r0_f0", "l0_microstates_lr_C_r1_f3"):
        sets = jobs.assemble(jobs.parse_job_id(jid), pkg)
        feats, info = RL._sets_features("microstates_lr", sets, pkg, 0, None, lambda m: None)
        got.append((list(sets["t2"].pids), feats["t2"], info["maps"]))
    assert got[0][0] == got[1][0]
    for p in C.PREFIXES:
        np.testing.assert_array_equal(got[0][1][p], got[1][1][p])
    assert got[0][2] == got[1][2]


# --------------------------------------------------------------------------- one job end to end
@pytest.mark.parametrize("model,run", [("spectral_lr", "A"), ("spectral_gbm", "B"), ("microstates_lr", "C"),
                                       ("microstates_koenig_lr", "A")])
def test_job_end_to_end(pkg, tmp_path, monkeypatch, model, run):
    _, sha = PT.plant(tmp_path / "tpl", monkeypatch)
    monkeypatch.setattr(MS, "fit_fold_maps", lambda *a, **k: pytest.fail("per-fold map fit in a Level 0 job"))
    job_id = f"l0_{model}_{run}_r0_f2"
    out = RL.run_job(job_id, pkg, tmp_path / "results", cache_dir=tmp_path / "features", quiet=True)
    for f in ("results.json", "fold_metrics.csv", "oof_predictions.csv", "val_predictions.csv", "log.txt"):
        assert (out / f).is_file(), f
    oof = pd.read_csv(out / "oof_predictions.csv")
    assert list(oof.columns) == ["pid", "test", "label", "prob", "prob_1m", "prob_2m", "prob_5m", "prob_10m"]
    assert oof.label.dtype.kind == "i" and set(oof.label) <= {0, 1}          # 1 = epilepsy (3 Dec)
    lab = pd.read_csv(pkg / "labels.csv", dtype=str).set_index("pid").label
    assert (oof.label == (oof.pid.map(lab) == "epilepsy").astype(int)).all()
    t1 =pd.read_csv(pkg / "splits" / "t1_r0.csv")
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
    assert val.label.dtype.kind == "i"
    if model == "microstates_lr":
        assert res["feature_info"]["map_source"]["sha256"] == res["features"]["map_sha256"] == sha
        assert res["features"]["maps"] == "study template"
    if model == "microstates_koenig_lr":
        assert res["features"]["maps"] == "Koenig 2002 (secondary)" and res["model_params"] == MS.LR_PARAMS
        assert res["feature_info"]["map_source"]["labels"] == ["A", "B", "C", "D"]
    with pytest.raises(SystemExit):                       # rule 15: never overwritten
        RL.run_job(job_id, pkg, tmp_path / "results", quiet=True)


def test_job_deterministic(pkg, tmp_path):
    a = RL.run_job("l0_spectral_gbm_A_r0_f0", pkg, tmp_path / "a", quiet=True)
    b = RL.run_job("l0_spectral_gbm_A_r0_f0", pkg, tmp_path / "b", quiet=True)
    pd.testing.assert_frame_equal(pd.read_csv(a / "oof_predictions.csv"), pd.read_csv(b / "oof_predictions.csv"))


def test_changed_split_file_is_refused(pkg, tmp_path):
    t2 =pkg / "splits" / "t2.csv"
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
