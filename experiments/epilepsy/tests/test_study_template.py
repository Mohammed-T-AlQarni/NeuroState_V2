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


def test_no_seizure_window_is_used(train):
    assert any((train.y(p) == 1).any() for p in train.pids), "fake package should have seizure windows"
    spy = _Spy(train)
    d = ST.fit_template(train.pids, 0, sset=spy, **SMALL)
    assert spy.read and all(band == "x_ms" for _, _, band in spy.read)
    for pid, idx, _ in spy.read:
        assert (train.y(pid)[idx] == 0).all()
    assert np.asarray(d["maps"]).shape == (4, 19) and d["windows"].startswith("background")


def test_same_seed_same_template(train):
    a = ST.fit_template(train.pids, 3, sset=train, **SMALL)
    b = ST.fit_template(train.pids, 3, sset=train, **SMALL)
    assert np.array_equal(np.asarray(a["maps"]), np.asarray(b["maps"]))
    assert a["n_peaks"] == b["n_peaks"] <= SMALL["max_peaks"]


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
