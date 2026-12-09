"""PC4/07 (6 Dec): Study 2 model labram_ms (LaBraM + microstate branch) on the fake package.

Shapes and parameter count; the EEG branch is exactly the labram wrapper; the 24 features are PC4's Level 0 function
on the same window; the study template is loaded with the pinned SHA-256; s2scr_ / s2conf_ job IDs; the fine-tuning
recipe (microstate branch trained in the head-only epochs, backbone frozen there); scratch arm loads the published
weights (a small FAKE weight file with its SHA-256 patched in: the real file is not needed); pre arm loads the LaBraM
stage 1 backbone; a fake s2scr_labram_ms job runs to done through run_job and a Study 1 merge ignores it.
Fake data and random or fake weights only; no real job, no Study 1 score.
"""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from experiments import microstates as msx
from experiments.epilepsy import jobs as J
from experiments.epilepsy import merge as MG
from experiments.epilepsy import run_job as R
from experiments.epilepsy import train as T
from experiments.epilepsy.fake_data import write_package
from experiments.epilepsy.level0 import microstate_lr as MSL
from experiments.epilepsy.models import AttentionPool, FOUNDATION, NEEDS_MAPS, build_model, n_params
from experiments.epilepsy.models import foundation as fm

import _planted_template as PT
from _train_fakes import fold_sets

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
JID = "s2scr_labram_ms_A_r0_f0_s0_scratch"


@pytest.fixture(scope="module")
def pkg(tmp_path_factory):
    root = write_package(tmp_path_factory.mktemp("fake_s2") / "pkg", seed=0)
    J.write_lock(root / "splits")
    return root


@pytest.fixture(scope="module")
def sets(pkg):
    return fold_sets(pkg, r=0, f=0)


def _cfg(**kw):
    cfg = {"device": DEVICE, "head_epochs": 1, "max_epochs": 1, "seed": 3, "batch": 16, "predict_batch": 64,
           "windows_per_patient": 8, "bag_k": 8, "maps": PT.planted_maps(0)}
    cfg.update(kw)
    return cfg


def _windows(seed=0, n=3):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 19, 512, generator=g) * 20, torch.randn(n, 19, 512, generator=g) * 10


def _fake_weights(folder, monkeypatch, seed=5):
    """A small fake LaBraM weight file in the authors' format ("student." keys, no fc_norm); its SHA-256 is patched
    into fm.WEIGHTS for this test only. Returns (encoder it came from, sha256)."""
    torch.manual_seed(seed)
    enc = fm.LabramEncoder()
    sd = {"student." + k: v for k, v in enc.state_dict().items() if not k.startswith("fc_norm")}
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / fm.WEIGHTS["labram"]["file"]
    torch.save({"model": sd}, path)
    sha = fm.sha256_file(path)
    monkeypatch.setenv("NS_FM_WEIGHTS", str(folder))
    monkeypatch.setitem(fm.WEIGHTS, "labram", dict(fm.WEIGHTS["labram"], sha256=sha))
    return enc, sha


# ------------------------------------------------------------------------------------------ model
def test_shapes_inputs_and_parameter_count():
    m = build_model("labram_ms", pretrained=False).set_maps(PT.planted_maps(0))
    x, xm = _windows()
    assert m.inputs == ("x", "x_ms") and "labram_ms" in NEEDS_MAPS and "labram_ms" not in FOUNDATION
    assert m(x, xm).shape == (3, 2) and m.embed(x, xm).shape == (3, 232) and m.ms_features(xm).shape == (3, 24)
    assert m.embed_dim == fm.EMBED_DIM + fm.MS_HIDDEN and isinstance(m.fm.head, torch.nn.Identity)
    lab = build_model("labram", pretrained=False)
    # microstate branch LayerNorm(24) + Linear(24, 32) = 848; window head 232 x 2 + 2 instead of 200 x 2 + 2
    assert n_params(m) - n_params(lab) == 848 + 64
    attn_extra = n_params(AttentionPool(m.embed_dim)) - n_params(AttentionPool(lab.embed_dim))
    assert attn_extra == 2 * 32 * 128 + 32 * 2                  # V, U and the classifier see 32 more values


def test_eeg_branch_is_the_labram_wrapper():
    torch.manual_seed(1)
    lab = build_model("labram", pretrained=False).eval()
    torch.manual_seed(1)
    m = build_model("labram_ms", pretrained=False).set_maps(PT.planted_maps(0)).eval()
    x, xm = _windows(2)
    with torch.no_grad():
        assert torch.equal(m.fm.embed(x), lab.embed(x))
        assert torch.equal(m.embed(x, xm)[:, :fm.EMBED_DIM], lab.embed(x))


def test_features_are_pc4_level0_function_on_the_window():
    maps = PT.planted_maps(0)
    m = build_model("labram_ms", pretrained=False).set_maps(maps)
    _, xm = _windows(3, n=4)
    got = m.ms_features(xm).numpy()
    for i, w in enumerate(xm.numpy().astype(np.float64)):
        lab = np.abs(msx._unit(maps, 1) @ msx._unit(w, 0)).argmax(0)      # every sample, argmax |r|, no smoothing
        want = MSL.features_runs([MSL.window_labels(w[None], maps)[0]])
        assert np.allclose(got[i], want.astype(np.float32))
        assert np.allclose(want, msx.features(lab, 128))               # = the Alzheimer study's features()
    flipped = maps * np.array([-1, 1, -1, 1])[:, None]                   # polarity ignored
    assert torch.equal(m.set_maps(flipped).ms_features(xm), torch.as_tensor(got))


def test_maps_required():
    m = build_model("labram_ms", pretrained=False)
    x, xm = _windows()
    with pytest.raises(RuntimeError, match="set_maps"):
        m(x, xm)
    with pytest.raises(ValueError, match="maps must be"):
        m.set_maps(np.zeros((4, 10)))


# ------------------------------------------------------------------------------------------ template, job IDs
def test_template_sha_pinned_for_labram_ms(pkg, tmp_path, monkeypatch):
    asm = J.assemble(JID, pkg)
    maps, sha = PT.plant(tmp_path / "tpl", monkeypatch)
    got, rec = J.fold_maps_with_record(J.parse_job_id(JID), asm.fit)
    assert np.allclose(got, maps) and rec["sha256"] == sha and rec["source"] == "study template"
    PT.plant(tmp_path / "other", monkeypatch, seed=1, pin=False)        # another file, pinned SHA unchanged
    with pytest.raises(ValueError):
        J.fold_maps_with_record(J.parse_job_id(JID), asm.fit)


@pytest.mark.parametrize("text", ["s2scr_labram_ms_A_r0_f0_s0_scratch", "s2scr_labram_C_r0_f4_s0_pre",
                                  "s2conf_labram_ms_B_r2_f3_s4_pre", "s2conf_labram_A_r1_f0_s2_scratch_rerun1"])
def test_study2_ids_round_trip(text):
    j = J.parse_job_id(text)
    assert j.id == text and j.round in J.S2_ROUNDS and j.model in J.S2_MODELS and j.level == 3
    assert j.unit == f"{j.round}_r{j.repeat}_f{j.fold}_s{j.seed}"   # one unit holds both models


@pytest.mark.parametrize("text", ["s2scr_labram_ms_A_r0_f0_s0_rand", "s2scr_eegnet_A_r0_f0_s0_scratch",
                                  "scr_labram_ms_A_r0_f0_s0_scratch", "conf_labram_ms_A_r0_f0_s0_pre",
                                  "s2t4_labram_ms_A_r0_f0_s0_pre", "s2scr_labram_ms_A_r0_f5_s0_pre"])
def test_study2_ids_rejected(text):
    # s1_labram_ms_s<k> is valid since DECISIONS 9 Dec (exploratory stage 1; tests in test_followup_jobs.py)
    with pytest.raises(J.JobIdError):
        J.parse_job_id(text)


def test_study2_job_list():
    df = J.make_job_list("s2scr", J.S2_MODELS, "ABC", [0], range(5), [0], J.ARMS)
    assert len(df) == 60 and set(df.arm) == set(J.ARMS)                 # draft preregistration: 60 screening jobs
    assert (df.groupby("unit").size() == 12).all()
    with pytest.raises(ValueError):
        J.make_job_list("s2scr", ["eegnet"], "A", [0], [0])
    with pytest.raises(ValueError):
        J.make_job_list("s2scr", ["labram_ms"], "A", [0], [0], arms=("scratch", "rand"))


def test_pre_arm_starts_from_the_labram_stage1_checkpoint(tmp_path, monkeypatch):
    (tmp_path / "s1_labram_s2.pt").write_bytes(b"x")
    monkeypatch.setenv("NS_CKPT", str(tmp_path))
    cfg = R.build_cfg(J.parse_job_id("s2conf_labram_ms_A_r0_f0_s2_pre"), T, "cpu")
    assert cfg["init_ckpt"] == str(tmp_path / "s1_labram_s2.pt")


# ------------------------------------------------------------------------------------------ recipe and arms
class _Rec:
    def __init__(self):
        self.states = []

    def save(self, st):
        self.states.append({"model": {k: v.detach().cpu().clone() for k, v in st["model"].items()},
                            "phase": st["st"]["history"][-1]["phase"]})

    def load(self):
        return None


@pytest.mark.parametrize("pool", ["attention", "mean"])
def test_head_phase_trains_ms_branch_backbone_frozen(sets, pool):
    tr, va, te = sets
    cfg = _cfg(arm="rand", pool=pool, max_epochs=1)
    T.set_determinism(T.make_cfg(cfg)["seed"])
    start = {k: v.clone() for k, v in build_model("labram_ms", pretrained=False, in_uv=T.FM_IN_UV,
                                                  amp=False).state_dict().items()}
    rec = _Rec()
    f = T.fit("labram_ms", tr, va, cfg, progress=rec)
    head, full = rec.states
    assert (head["phase"], full["phase"]) == ("head", "full")
    enc = [k for k in start if k.startswith("fm.encoder.")]
    ms = [k for k in start if k.startswith("ms.")]
    assert all(torch.equal(head["model"][k], start[k]) for k in enc)            # backbone frozen in head epochs
    assert any(not torch.equal(head["model"][k], start[k]) for k in ms)         # microstate branch trained there
    assert any(not torch.equal(full["model"][k], head["model"][k]) for k in enc)  # whole network afterwards
    p = T.predict_patients(f, te, first_minutes=(1,))
    assert list(p.pid) == list(te.pids) and p[["prob", "prob_1m"]].apply(lambda c: c.between(0, 1)).all().all()


def test_scratch_arm_loads_published_weights(tmp_path, monkeypatch):
    enc, sha = _fake_weights(tmp_path / "w", monkeypatch)
    m = build_model("labram_ms", pretrained=True)
    got = m.fm.encoder.state_dict()
    assert all(torch.equal(got[k], v) for k, v in enc.state_dict().items() if not k.startswith("fc_norm"))
    assert m.pretrained_info["sha256"] == sha and m.config["pretrained"] is True and m.config["model"] == "labram_ms"


def test_pre_arm_loads_labram_stage1_backbone(sets, tmp_path):
    tr, va, te = sets
    torch.manual_seed(11)
    s1 = build_model("labram", pretrained=False)
    ck = tmp_path / "s1_labram_s0.pt"
    torch.save({"model": s1.state_dict(), "maps": None, "info": {"model": "labram"}}, ck)
    f = T.fit("labram_ms", tr, va, _cfg(arm="pre", init_ckpt=str(ck), head_lr=0.0, finetune_lr=0.0))
    got = f.model.state_dict()
    for k, v in s1.state_dict().items():
        if not k.startswith("head."):
            assert torch.equal(got["fm." + k].cpu(), v), k
    assert f.model.pretrained_info is None and f.model.config["pretrained"] is False


# ------------------------------------------------------------------------------------------ job and Study 1 merge
def test_fake_study2_job_runs_and_study1_merge_ignores_it(pkg, tmp_path, monkeypatch):
    _, wsha = _fake_weights(tmp_path / "w", monkeypatch)
    _, tsha = PT.plant(tmp_path / "tpl", monkeypatch)
    res = tmp_path / "res"
    over = {"max_epochs": 1, "head_epochs": 1, "patience": 99, "batch": 16, "windows_per_patient": 8,
            "bag_k": 8, "pool": "attention"}
    assert R.run_one(JID, pkg, res, device=DEVICE, machine="PC4", cfg_overrides=over, quiet=True) == "done"
    r = json.loads((res / JID / "results.json").read_text())
    assert r["status"] == "done" and r["round"] == "s2scr" and r["model"] == "labram_ms" and r["level"] == 3
    assert r["maps"]["sha256"] == tsha and r["unit"] == "s2scr_r0_f0_s0"
    f = r["foundation"]
    assert f["pretrained"] is True and f["weights_sha256"] == wsha and f["in_uv"] == 1.0
    oof = pd.read_csv(res / JID / "oof_predictions.csv")
    assert set(oof.test) == {"T1", "T2", "T3"} and oof.prob.between(0, 1).all()
    # a Study 1 merge over the same folder: the Study 2 folder is counted, never merged, no problem
    jobs_csv = tmp_path / "jobs.csv"
    pd.DataFrame(columns=J.JOB_COLS).to_csv(jobs_csv, index=False)
    m = MG.merge([res], jobs_csv)
    assert m.entries == {} and m.problems == [] and m.study2 == [JID]
    rep = MG.write_report(m, tmp_path / "rep").read_text(encoding="utf-8")
    assert "Study 2 job folders ignored (not part of this merge): 1" in rep
