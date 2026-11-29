"""PC2 train.py on the fake package: every model in both pooling modes, the pretrained arm, determinism, resume.

Runs on the GPU when there is one (the determinism test is about this GPU), else on the CPU.
"""
import copy

import numpy as np
import pandas as pd
import pytest
import torch

from experiments.epilepsy import train as T
from experiments.epilepsy.fake_data import write_package
from experiments.epilepsy.models import NAMES, NEEDS_MAPS, build_model

from _train_fakes import Crash, MemoryProgress, fold_sets

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAPS = np.random.default_rng(0).standard_normal((4, 19))


@pytest.fixture(scope="module")
def sets(tmp_path_factory):
    root = write_package(tmp_path_factory.mktemp("fake") / "pkg", seed=0)
    return fold_sets(root, r=0, f=0)


def _cfg(name, **kw):
    cfg = {"device": DEVICE, "max_epochs": 1, "seed": 3, "maps": MAPS if name in NEEDS_MAPS else None}
    cfg.update(kw)
    return cfg


def _same(a, b):
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_exact=True)


@pytest.mark.parametrize("pool", ["mean", "attention"])
@pytest.mark.parametrize("name", NAMES)
def test_one_epoch_every_model(sets, name, pool):
    tr, va, te = sets
    f = T.fit(name, tr, va, _cfg(name, pool=pool))
    assert len(f.history) == 1 and np.isfinite(f.history[0]["loss"])
    p = T.predict_patients(f, te, first_minutes=(1, 2))
    assert list(p.columns) == ["pid", "prob", "prob_1m", "prob_2m"]
    assert list(p.pid) == list(te.pids)
    assert p[["prob", "prob_1m", "prob_2m"]].apply(lambda c: c.between(0, 1)).all().all()


class Recorder(MemoryProgress):
    def __init__(self):
        super().__init__()
        self.all = []

    def save(self, state):
        super().save(state)
        self.all.append(copy.deepcopy(state))


@pytest.mark.parametrize("pool", ["mean", "attention"])
def test_pretrained_arm_head_only_first(sets, tmp_path, pool):
    tr, va, _ = sets
    torch.manual_seed(123)
    s1 = build_model("eegnet")
    ckpt = tmp_path / "s1_eegnet_s0.pt"
    torch.save({"model": s1.state_dict()}, ckpt)
    rec = Recorder()
    T.fit("eegnet", tr, va, _cfg("eegnet", pool=pool, arm="pre", init_ckpt=str(ckpt), head_epochs=2, max_epochs=1),
          rec)
    assert [s["st"]["phase"] for s in rec.all] == ["head", "full", "full"]  # phase switches after epoch 2
    ref = s1.state_dict()
    for epoch in (0, 1):  # after each head-only epoch: encoder (weights and batch-norm statistics) unchanged
        sd = rec.all[epoch]["model"]
        for k, v in ref.items():
            if k.startswith("net.head."):
                continue
            assert torch.equal(sd[k].cpu(), v), f"{k} changed in head-only epoch {epoch + 1}"
    head_moved = not torch.equal(rec.all[1]["model"]["net.head.weight"].cpu(), ref["net.head.weight"])
    attn_moved = pool == "attention" and rec.all[1]["attn"] is not None
    assert head_moved or attn_moved
    # the full phase then changes the encoder
    assert not torch.equal(rec.all[2]["model"]["net.eeg.net.0.weight"].cpu(), ref["net.eeg.net.0.weight"])


def test_encoder_mismatch_is_refused(sets, tmp_path):
    tr, va, _ = sets
    ckpt = tmp_path / "wrong.pt"
    torch.save(build_model("shallow").state_dict(), ckpt)
    with pytest.raises(ValueError):
        T.fit("eegnet", tr, va, _cfg("eegnet", arm="pre", init_ckpt=str(ckpt)))


@pytest.mark.parametrize("name,pool", [("eegnet", "mean"), ("deep4", "mean"), ("shallow", "attention"),
                                       ("hybrid", "mean"), ("seqcnn", "attention")])
def test_same_seed_identical_predictions(sets, name, pool):
    tr, va, te = sets
    a = T.predict_patients(T.fit(name, tr, va, _cfg(name, pool=pool, max_epochs=2)), te)
    b = T.predict_patients(T.fit(name, tr, va, _cfg(name, pool=pool, max_epochs=2)), te)
    _same(a, b)


def test_different_seed_differs(sets):
    tr, va, te = sets
    a = T.predict_patients(T.fit("eegnet", tr, va, _cfg("eegnet", seed=1)), te)
    b = T.predict_patients(T.fit("eegnet", tr, va, _cfg("eegnet", seed=2)), te)
    assert not np.array_equal(a.prob.to_numpy(), b.prob.to_numpy())


@pytest.mark.parametrize("name,pool,extra", [
    ("eegnet", "mean", {}),
    ("hybrid", "attention", {}),
    ("eegnet", "mean", {"arm": "pre", "head_epochs": 2}),  # crash exactly at the switch to the full phase
])
def test_resume_after_crash_matches_uninterrupted(sets, tmp_path, name, pool, extra):
    tr, va, te = sets
    if extra.get("arm") == "pre":
        torch.manual_seed(5)
        ckpt = tmp_path / "s1.pt"
        torch.save(build_model(name).state_dict(), ckpt)
        extra = {**extra, "init_ckpt": str(ckpt)}
    cfg = _cfg(name, pool=pool, max_epochs=4, patience=99, **extra)
    full = T.fit(name, tr, va, cfg)
    prog = MemoryProgress(crash_after=2)
    with pytest.raises(Crash):
        T.fit(name, tr, va, cfg, prog)
    resumed = T.fit(name, tr, va, cfg, prog)
    assert [h["val_auc"] for h in resumed.history] == [h["val_auc"] for h in full.history]
    assert [h["loss"] for h in resumed.history] == [h["loss"] for h in full.history]
    _same(T.predict_patients(full, te), T.predict_patients(resumed, te))


def test_finished_state_is_not_retrained(sets):
    tr, va, te = sets
    prog = MemoryProgress()
    f1 = T.fit("eegnet", tr, va, _cfg("eegnet", max_epochs=2), prog)
    saves = prog.saves
    f2 = T.fit("eegnet", tr, va, _cfg("eegnet", max_epochs=2), prog)
    assert prog.saves == saves  # nothing trained again
    _same(T.predict_patients(f1, te), T.predict_patients(f2, te))


def test_cfg_checks():
    with pytest.raises(ValueError):
        T.make_cfg({"pool": "max"})
    with pytest.raises(ValueError):
        T.make_cfg({"arm": "pre"})
    with pytest.raises(ValueError):
        T.make_cfg({"no_such_key": 1})


def test_hybrid_needs_maps(sets):
    tr, va, _ = sets
    with pytest.raises(ValueError):
        T.fit("hybrid", tr, va, {"device": DEVICE, "max_epochs": 1})
