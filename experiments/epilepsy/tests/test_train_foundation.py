"""PC2/02: the foundation model (PC5's models/foundation.py) through PC2's build_model, train.fit and
predict_patients on the fake package, both pooling modes, arms scratch / pre / rand (3 Dec decisions).

Tests of the scratch arm need the published weight files (NS_FM_WEIGHTS or NS_WORKSPACE); they skip without them.
"""
import numpy as np
import pytest
import torch

from experiments.epilepsy import train as T
from experiments.epilepsy.fake_data import write_package
from experiments.epilepsy.models import FOUNDATION, build_model
from experiments.epilepsy.models import foundation as fm

from _train_fakes import fold_sets

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _have_weights(name):
    try:
        return fm.weights_path(name).is_file()
    except RuntimeError:
        return False


@pytest.fixture(scope="module")
def sets(tmp_path_factory):
    root = write_package(tmp_path_factory.mktemp("fake_fm") / "pkg", seed=0)
    return fold_sets(root, r=0, f=0)


def _cfg(**kw):
    cfg = {"device": DEVICE, "head_epochs": 1, "max_epochs": 1, "seed": 3, "batch": 16, "predict_batch": 64,
           "windows_per_patient": 8, "bag_k": 8}
    cfg.update(kw)
    return cfg


@pytest.mark.parametrize("name", FOUNDATION)
def test_build_model_routes_to_foundation(name):
    m = build_model(name, pretrained=False)
    assert isinstance(m, fm.FoundationModel) and m.name == name
    assert m.inputs == ("x",) and m.head.out_features == 2 and m.precision == "fp32"
    assert m.config["pretrained"] is False


def test_rand_arm_only_for_foundation(sets):
    tr, va, _ = sets
    with pytest.raises(ValueError, match="rand"):
        T.fit("eegnet", tr, va, _cfg(arm="rand"))


def _check_fit(f, te, name, arm):
    hist = f.history
    assert [h["phase"] for h in hist] == ["head", "full"]                 # fine-tuning recipe in every arm
    assert all(np.isfinite(h["loss"]) for h in hist)
    assert f.model.in_uv == T.FM_IN_UV == 1.0                            # x reaches the wrapper in microvolts
    assert f.model.precision == "fp32" and f.info()["precision"] == "fp32"
    assert f.model.config["pretrained"] is (arm == "scratch")
    p = T.predict_patients(f, te, first_minutes=(1,))
    assert list(p.columns) == ["pid", "prob", "prob_1m"] and list(p.pid) == list(te.pids)
    assert p[["prob", "prob_1m"]].apply(lambda c: c.between(0, 1)).all().all()


@pytest.mark.parametrize("pool", ["mean", "attention"])
@pytest.mark.parametrize("name", FOUNDATION)
def test_rand_arm_fit_predict(sets, name, pool):
    tr, va, te = sets
    f = T.fit(name, tr, va, _cfg(arm="rand", pool=pool))
    _check_fit(f, te, name, "rand")
    assert f.model.pretrained_info is None


@pytest.mark.parametrize("pool", ["mean", "attention"])
@pytest.mark.parametrize("name", FOUNDATION)
def test_scratch_arm_fine_tunes_published_weights(sets, name, pool):
    if not _have_weights(name):
        pytest.skip(f"{name} weights not on this PC")
    tr, va, te = sets
    f = T.fit(name, tr, va, _cfg(arm="scratch", pool=pool))
    _check_fit(f, te, name, "scratch")
    assert f.model.pretrained_info["sha256"] == fm.WEIGHTS[name]["sha256"]


@pytest.mark.parametrize("name", FOUNDATION)
def test_pre_arm_loads_stage1_encoder(sets, tmp_path, name):
    tr, va, te = sets
    torch.manual_seed(11)
    s1 = build_model(name, pretrained=False)
    ck = tmp_path / f"s1_{name}_s0.pt"
    torch.save(s1.state_dict(), ck)
    f = T.fit(name, tr, va, _cfg(arm="pre", init_ckpt=str(ck), head_epochs=1, max_epochs=1, finetune_lr=0.0,
                                 head_lr=0.0))
    _check_fit(f, te, name, "pre")
    # with both learning rates 0 the encoder is exactly the stage 1 one
    got, want = f.model.state_dict(), s1.state_dict()
    for k, v in want.items():
        if not k.startswith("head."):
            assert torch.equal(got[k].cpu(), v), k


def test_foundation_fit_is_deterministic(sets):
    tr, va, te = sets
    a = T.predict_patients(T.fit("labram", tr, va, _cfg(arm="rand")), te)
    b = T.predict_patients(T.fit("labram", tr, va, _cfg(arm="rand")), te)
    assert np.array_equal(a.prob.to_numpy(), b.prob.to_numpy())
