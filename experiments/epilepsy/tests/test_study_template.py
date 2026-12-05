"""PC1 study_template.py on the fake package (PC1/12): background windows only, same seed -> same template,
matching recovers a shuffled / sign-flipped template, GEV helpers, save / load."""
import json

import numpy as np
import pytest

from experiments.epilepsy import jobs as J
from experiments.epilepsy import stage1 as S
from experiments.epilepsy import study_template as ST
from experiments.epilepsy.fake_data import write_package

SMALL = {"max_peaks": 4000, "n_init": 3}


@pytest.fixture(scope="module")
def train(tmp_path_factory):
    root = write_package(tmp_path_factory.mktemp("stfake") / "data", seed=0)
    J.write_lock(root / "splits")
    sets, missing, _ = S.stage1_sets(root, splits=("train",), ms_cache=tmp_path_factory.mktemp("mscache"))
    assert missing["train"] == 0
    return sets["train"]


class _Spy:
    """SeizureSet stand-in that records every window index read for the map fit."""

    def __init__(self, sset):
        self.s, self.read = sset, []
        self.pids = sset.pids

    def y(self, pid):
        return self.s.y(pid)

    def windows_at(self, pid, idx, band):
        self.read.append((pid, np.asarray(idx).copy(), band))
        return self.s.windows_at(pid, idx, band)


@pytest.mark.parametrize("method", ST.METHODS)
def test_no_seizure_window_is_used(train, method):
    assert any((train.y(p) == 1).any() for p in train.pids), "fake package should have seizure windows"
    spy = _Spy(train)
    d = ST.fit_template(train.pids, 0, sset=spy, method=method, **SMALL)
    assert spy.read and all(band == "x_ms" for _, _, band in spy.read)
    for pid, idx, _ in spy.read:
        assert (train.y(pid)[idx] == 0).all()
    assert np.asarray(d["maps"]).shape == (4, 19) and d["windows"].startswith("background")
    assert d["method"] == method and d["clean"] is True


def test_same_seed_same_template(train):
    a = ST.fit_template(train.pids, 3, sset=train, **SMALL)
    b = ST.fit_template(train.pids, 3, sset=train, n_jobs=2, **SMALL)          # n_jobs does not change it
    assert a["method"] == "two_step" and a["n_patients_two_step"] > 0
    assert np.array_equal(np.asarray(a["maps"]), np.asarray(b["maps"]))
    assert a["n_peaks"] == b["n_peaks"] <= a["n_peaks_raw"] <= SMALL["max_peaks"]
    c = ST.fit_template(train.pids, 4, sset=train, **SMALL)
    assert not np.array_equal(np.asarray(a["maps"]), np.asarray(c["maps"]))


def test_clean_drops_exactly_the_loud_peaks():
    rng = np.random.default_rng(3)
    pat = rng.standard_normal(19)
    pat = (pat - pat.mean()) / (pat - pat.mean()).std()                       # GFP of pat * a is |a|
    amp = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 12.5, 12.6, 30.0])          # median GFP 5 -> cut at 12.5
    p = pat[:, None] * amp[None, :] * rng.choice([-1, 1], amp.size)
    out = ST.clean_peaks(p)
    keep = amp <= 2.5 * 5.0
    assert out.shape == (19, int(keep.sum())) and keep.sum() == 7               # 12.5 kept, 12.6 and 30 dropped
    assert np.allclose(out, p[:, keep] / 5.0)
    assert np.allclose(out.std(axis=0), amp[keep] / 5.0)
    assert ST.clean_peaks(np.zeros((19, 0))).shape == (19, 0)


def test_two_step_recovers_planted_maps():
    """6 synthetic patients whose background is the 4 planted maps (random order, amplitude and sign) plus noise
    and a few loud artifact samples: the two-step template matches the planted maps with |r| > 0.95."""
    rng = np.random.default_rng(5)
    planted = rng.standard_normal((4, 19))
    planted -= planted.mean(1, keepdims=True)
    art = rng.standard_normal(19)
    art -= art.mean()

    def make(i):
        r = np.random.default_rng(100 + i)
        n_win, T_ = 12, 512
        k = np.repeat(r.integers(0, 4, n_win * T_ // 16), 16)                   # states last 16 samples
        a = np.abs(np.sin(np.arange(n_win * T_) / 3.0)) * r.uniform(0.5, 1.5, n_win * T_) + 0.05
        x = planted[k].T * a * r.choice([-1, 1], n_win * T_) + 0.15 * r.standard_normal((19, n_win * T_))
        loud = r.choice(n_win * T_, 30, replace=False)
        x[:, loud] += art[:, None] * 40                                          # artifacts, dropped by cleaning
        return x.reshape(19, n_win, T_).transpose(1, 0, 2)

    data = {f"p{i}": make(i) for i in range(6)}
    d = ST.fit_template(sorted(data), 0, load=data.__getitem__, max_peaks=60_000, n_init=5, n_init_patient=3)
    assert d["n_patients_two_step"] == 6 and d["n_peaks"] < d["n_peaks_raw"]
    _, r = ST.match(np.asarray(d["maps"]), planted)
    assert (r > 0.95).all(), r


def test_numbering_and_sign_rules(train):
    d = ST.fit_template(train.pids, 0, sset=train, **SMALL)
    m = np.asarray(d["maps"])
    assert all(m[k, np.argmax(np.abs(m[k]))] > 0 for k in range(4))
    g = d["gev_per_map"]
    assert g == sorted(g, reverse=True)
    assert abs(sum(g) - d["gev_backfit"]) < 1e-9


def test_match_recovers_shuffled_flipped_template():
    rng = np.random.default_rng(1)
    t = rng.standard_normal((4, 19))
    t -= t.mean(1, keepdims=True)
    perm = np.array([2, 0, 3, 1])
    shuffled = t[perm] * np.array([[1], [-1], [-1], [1]])
    order, r = ST.match(shuffled, t)
    assert np.allclose(r, 1.0)
    assert np.allclose(np.abs(ST._abs_corr(shuffled[order], t.T).diagonal()), 1.0)
    assert np.array_equal(perm[order], np.arange(4))


def test_backfit_gev():
    rng = np.random.default_rng(2)
    t = rng.standard_normal((4, 19))
    t -= t.mean(1, keepdims=True)
    x = (t[rng.integers(0, 4, 500)] * rng.uniform(0.5, 2, (500, 1)) * rng.choice([-1, 1], (500, 1))).T
    assert abs(ST.backfit_gev(t, x) - 1.0) < 1e-12
    noisy = x + rng.standard_normal(x.shape)
    assert 0 < ST.backfit_gev(t, noisy) < 1
    w = noisy[:, :400].reshape(19, 2, 200).transpose(1, 0, 2)       # windows [2, 19, 200], same samples
    assert abs(ST.backfit_gev(t, w) - ST.backfit_gev(t, noisy[:, :400])) < 1e-12


def test_save_load_roundtrip(train, tmp_path):
    d = ST.fit_template(train.pids, 0, sset=train, **SMALL)
    p, sha = ST.save_template(d, tmp_path / "t.json")
    m = ST.load_template(p, sha256=sha)
    assert np.allclose(m, np.asarray(d["maps"]))
    with pytest.raises(ValueError):
        ST.load_template(p, sha256="0" * 64)
    bad = json.loads(p.read_text())
    bad["channel_order"] = bad["channel_order"][::-1]
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        ST.load_template(tmp_path / "bad.json")
