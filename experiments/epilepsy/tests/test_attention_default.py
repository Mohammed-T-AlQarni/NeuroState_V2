"""PC4/08 (DECISIONS 6 Dec): gated attention is the default pool, every job records the pool it used, and every deep
model runs and predicts in attention mode. Fake package only; no real job, no score.
"""
import json

import numpy as np
import pytest
import torch

from experiments.epilepsy import jobs as J
from experiments.epilepsy import run_job as R
from experiments.epilepsy import train as T
from experiments.epilepsy.fake_data import write_package
from experiments.epilepsy.models import NEEDS_MAPS, AttentionPool

import _planted_template as PT
from _train_fakes import fold_sets

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEEP = ("eegnet", "deep4", "shallow", "hybrid", "seqcnn", "labram", "labram_ms")


@pytest.fixture(scope="module")
def pkg(tmp_path_factory):
    root = write_package(tmp_path_factory.mktemp("fake_attn") / "pkg", seed=0)
    J.write_lock(root / "splits")
    return root


@pytest.fixture(scope="module")
def sets(pkg):
    return fold_sets(pkg, r=0, f=0)


# ------------------------------------------------------------------------------------------ defaults
def test_attention_is_the_default_everywhere():
    assert T.DEFAULTS["pool"] == "attention" and R.FALLBACK_CFG["pool"] == "attention"
    assert T.make_cfg()["pool"] == "attention"
    assert T.make_cfg({"pool": "mean"})["pool"] == "mean"            # mean only when asked for explicitly
    job = J.parse_job_id("scr_eegnet_A_r0_f0_s0_scratch")
    assert R.build_cfg(job, T, "cpu")["pool"] == "attention"
    assert R.build_cfg(job, T, "cpu", overrides={"pool": "mean"})["pool"] == "mean"

    class NoDefaults:                                                    # a train module without DEFAULTS
        pass
    assert R.build_cfg(job, NoDefaults, "cpu")["pool"] == "attention"


def test_cfg_record_keeps_the_pool_actually_used():
    class Fitted:
        cfg = {"pool": "mean"}
    assert R.cfg_record({"pool": "attention", "maps": np.zeros(2)}, {"sha256": "x"}, Fitted()) == \
        {"pool": "mean", "maps": {"sha256": "x"}}
    assert R.cfg_record({"pool": "attention"}, None, {"w": 0})["pool"] == "attention"   # stub result: as asked


# ------------------------------------------------------------------------------------------ every deep model
@pytest.mark.parametrize("name", DEEP)
def test_every_deep_model_fits_and_predicts_with_the_default_pool(sets, name):
    """One short fit with the default cfg (no pool given) per deep model: attention mode, an attention pool of the
    model's embedding size, finite losses, patient probabilities in [0, 1]. Foundation models: arm rand (no weights
    needed), 1 head + 1 whole-network epoch."""
    tr, va, te = sets
    cfg = {"device": DEVICE, "max_epochs": 1, "seed": 3, "bag_k": 8, "bag_patients": 4, "predict_batch": 64}
    if name in NEEDS_MAPS:
        cfg["maps"] = PT.planted_maps(0)
    if name.startswith("labram"):
        cfg.update(arm="rand", head_epochs=1)
    f = T.fit(name, tr, va, cfg)
    assert f.cfg["pool"] == "attention" and f.info()["pool"] == "attention"
    assert isinstance(f.attn, AttentionPool) and f.attn.V.in_features == f.model.embed_dim
    assert len(f.history) == (2 if name.startswith("labram") else 1)
    assert all(np.isfinite(h["loss"]) for h in f.history)
    p = T.predict_patients(f, te, first_minutes=(1,))
    assert list(p.pid) == list(te.pids) and p[["prob", "prob_1m"]].apply(lambda c: c.between(0, 1)).all().all()


# ------------------------------------------------------------------------------------------ results.json
@pytest.mark.parametrize("over,want", [({}, "attention"), ({"pool": "mean"}, "mean")])
def test_job_records_its_pool(pkg, tmp_path, over, want):
    """A fake job through run_one with the real train.py: results.json cfg.pool is attention by default, and the
    pool a job asked for explicitly otherwise."""
    jid = "scr_eegnet_A_r0_f0_s0_scratch"
    res = tmp_path / "res"
    cfg = {"max_epochs": 1, "bag_k": 8, "bag_patients": 4, "windows_per_patient": 8, **over}
    assert R.run_one(jid, pkg, res, device=DEVICE, machine="PC4", cfg_overrides=cfg, quiet=True) == "done"
    assert json.loads((res / jid / "results.json").read_text())["cfg"]["pool"] == want
