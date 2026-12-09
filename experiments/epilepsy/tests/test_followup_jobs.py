"""PC4/21: the job-side code of PC1's two 9 Dec follow-ups, on the fake package only: s1_labram_ms (job ID, model,
head-only phase trains the microstate branch, no scoring in the job), stage 1 TUSZ eval predictions (no metric),
the hybrid microstate ablation (weights from progress.pt, x_ms set to zero) and the cost table."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from experiments.epilepsy import ablation_msoff as AB
from experiments.epilepsy import cost_table as CT
from experiments.epilepsy import jobs as J
from experiments.epilepsy import run_job as R
from experiments.epilepsy import stage1 as S
from experiments.epilepsy import stage1_eval_predictions as EP
from experiments.epilepsy import train as T
from experiments.epilepsy.fake_data import write_package
from experiments.epilepsy.models import build_model
from experiments.epilepsy.models.hybrid import corr_traces

from _planted_template import plant
from _train_fakes import Crash, MemoryProgress

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAPS = np.random.default_rng(0).standard_normal((4, 19)).astype(np.float32)


@pytest.fixture(scope="module")
def pkg(tmp_path_factory):
    root = write_package(tmp_path_factory.mktemp("fu_fake") / "data", seed=0)
    J.write_lock(root / "splits")
    return root


@pytest.fixture(scope="module")
def sets(pkg, tmp_path_factory):
    s, _, _ = S.stage1_sets(pkg, ms_cache=tmp_path_factory.mktemp("fu_ms"))
    return s


# ------------------------------------------------------------------------------------------------ s1_labram_ms
@pytest.mark.parametrize("k", range(5))
def test_s1_labram_ms_job_ids(k):
    j = J.parse_job_id(f"s1_labram_ms_s{k}")
    assert (j.round, j.model, j.seed, j.unit) == ("s1", "labram_ms", k, f"s1_s{k}")
    assert J.build_job_id(j) == f"s1_labram_ms_s{k}"
    assert J.parse_job_id(f"s1_labram_s{k}").model == "labram"                     # the old IDs are unchanged


def test_study2_pre_arm_still_starts_from_plain_labram(tmp_path, monkeypatch):
    assert J.STAGE1_MODEL == {"labram_ms": "labram"}
    (tmp_path / "s1_labram_s3.pt").write_bytes(b"x")
    monkeypatch.setenv("NS_CKPT", str(tmp_path))
    cfg = R.build_cfg(J.parse_job_id("s2conf_labram_ms_A_r0_f0_s3_pre"), T, "cpu")
    assert cfg["init_ckpt"].endswith("s1_labram_s3.pt")


def test_s1_labram_ms_model_and_head_phase(sets):
    """labram_ms stage 1 = LaBraM wrapper + microstate branch; in the head-only epoch the microstate branch and the
    head train, the LaBraM backbone does not."""
    cfg = {"device": DEVICE, "max_epochs": 1, "head_epochs": 1, "patience": 99, "batch": 8, "fm_pretrained": False,
           "maps": MAPS}
    T.set_determinism(S.net_seed(0))
    init = S.make_model("labram_ms", fm_pretrained=False).state_dict()
    prog = MemoryProgress(crash_after=1)
    with pytest.raises(Crash):
        S.fit_stage1("labram_ms", 0, cfg, prog, sets=sets)
    after = prog.state["model"]
    assert prog.state["st"]["history"][0]["phase"] == "head"
    fm = [k for k in init if k.startswith("fm.") and init[k].is_floating_point()]
    ms = [k for k in init if k.startswith("ms.")]
    assert fm and all(torch.equal(init[k], after[k].cpu()) for k in fm)              # backbone frozen
    assert any(not torch.equal(init[k], after[k].cpu()) for k in ms)                # microstate branch trained
    assert not torch.equal(init["head.weight"], after["head.weight"].cpu())


def test_s1_labram_ms_job_scores_nothing(pkg, tmp_path, monkeypatch):
    _, sha = plant(tmp_path / "tpl", monkeypatch)
    res, ck = tmp_path / "results", tmp_path / "ckpt"
    over = {"max_epochs": 1, "head_epochs": 1, "batch": 8, "fm_pretrained": False, "ms_cache": str(tmp_path / "ms")}
    assert S.run_s1_job("s1_labram_ms_s0", pkg, res, DEVICE, "PCtest", over, quiet=True, ckpt_dir=ck) == "done"
    out = res / "s1_labram_ms_s0"
    r = json.loads((out / "results.json").read_text())
    assert r["scores"] == {} and r["eval_scored"] is False and not (out / "s1_metrics.csv").exists()
    assert r["maps"]["sha256"] == sha and r["model"] == "labram_ms"
    assert [h["phase"] for h in r["history"]] == ["head", "full"]
    assert "no TUSZ dev or eval scores" in (out / "log.txt").read_text()
    model, info = S.load_stage1(ck / "s1_labram_ms_s0.pt")
    assert type(model).__name__ == "LabramMS" and model.maps_set and info["model"] == "labram_ms"
    assert r["checkpoint"]["sha256"] == J.sha256(ck / "s1_labram_ms_s0.pt")


# ------------------------------------------------------------------------------------------------ eval predictions
@pytest.fixture(scope="module")
def eegnet_ckpt(sets, tmp_path_factory):
    fit = S.fit_stage1("eegnet", 2, {"device": DEVICE, "max_epochs": 1, "batch": 16}, sets=sets)
    return S.save_checkpoint(fit, tmp_path_factory.mktemp("fu_ck") / "s1_eegnet_s2.pt")


def test_eval_predictions_are_the_window_probabilities(eegnet_ckpt, pkg, sets, tmp_path):
    out = EP.predict(eegnet_ckpt, tmp_path / "preds", pkg, DEVICE, J.sha256(eegnet_ckpt), sets["eval"].ms_cache)
    assert out.name == "s1_eegnet_s2_tusz_eval"
    df = pd.read_csv(out / "window_predictions.csv", dtype={"pid": str})
    assert list(df.columns) == EP.COLS
    ev = sets["eval"]
    model, _ = S.load_stage1(eegnet_ckpt, device=DEVICE)
    direct = S.window_probs(model, ev, device=DEVICE)
    assert sorted(df.pid.unique()) == sorted(ev.pids) and len(df) == sum(ev.n_windows(p) for p in ev.pids)
    for pid in ev.pids:
        d = df[df.pid == pid]
        assert d.window.tolist() == list(range(ev.n_windows(pid)))
        assert np.array_equal(d.label.to_numpy(), np.asarray(ev.y(pid)).astype(int))
        assert np.allclose(d.start_s.to_numpy(), ev.start_s(pid)) and np.allclose(d.prob.to_numpy(), direct[pid])
    meta = json.loads((out / "predictions.json").read_text())
    assert meta["checkpoint"]["sha256"] == J.sha256(eegnet_ckpt) and (meta["model"], meta["seed"]) == ("eegnet", 2)
    assert meta["split_lock_sha256"] and "best_dev_auc" not in json.dumps(meta)
    assert "auc" not in json.dumps(meta).lower()
    with pytest.raises(EP.Refused, match="never overwritten"):
        EP.predict(eegnet_ckpt, tmp_path / "preds", pkg, DEVICE)


def test_eval_predictions_refusals(eegnet_ckpt, pkg, tmp_path, capsys):
    with pytest.raises(EP.Refused, match="SHA-256"):
        EP.predict(eegnet_ckpt, tmp_path / "a", pkg, DEVICE, expected_sha="0" * 64)
    renamed = tmp_path / "s1_hybrid_s2.pt"
    shutil.copy(eegnet_ckpt, renamed)
    with pytest.raises(EP.Refused, match="does not match"):
        EP.predict(renamed, tmp_path / "a", pkg, DEVICE)
    assert not (tmp_path / "a").exists()
    assert EP.main(["--ckpt", str(renamed), "--out-root", str(tmp_path / "b"), "--data", str(pkg)]) == 2
    assert "REFUSED" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------ ablation
JOB = "conf_hybrid_B_r0_f1_s0_scratch"


@pytest.fixture(scope="module")
def hybrid_job(pkg, tmp_path_factory):
    base = tmp_path_factory.mktemp("fu_hyb")
    mp = pytest.MonkeyPatch()
    plant(base / "tpl", mp)
    try:
        st = R.run_one(JOB, pkg, base / "res", device=DEVICE, machine="PC1", quiet=True,
                       cfg_overrides={"max_epochs": 2, "patience": 99})
    finally:
        mp.undo()
    assert st == "done"
    return base / "res" / JOB


def test_msoff_zeroes_the_microstate_input_only():
    torch.manual_seed(0)
    m = build_model("hybrid").eval()
    m.set_maps(MAPS)
    x, x_ms = torch.randn(3, 19, 512) * 20, torch.randn(3, 19, 512) * 20
    assert torch.equal(corr_traces(torch.zeros_like(x_ms), m.maps), torch.zeros(3, 4, 512))
    off = AB.MsOff(m)
    with torch.no_grad():
        e = off.embed(x, x_ms)
        hand = torch.cat([m.net.eeg(x * 0.02), m.net.ms(torch.zeros(3, 4, 512))], dim=1)
        assert torch.allclose(e, hand) and torch.equal(e, m.embed(x, torch.zeros_like(x_ms)))
        assert not torch.allclose(e, m.embed(x, x_ms))
        assert torch.equal(off(x, x_ms), m(x, torch.zeros_like(x_ms)))
    assert off.inputs == ("x", "x_ms") and off.head is m.head


def test_trained_weights_are_kept_in_progress_pt(hybrid_job):
    """PC4/21 step 1: a finished job keeps progress.pt; its 'best' is the state that made the job's predictions."""
    state = torch.load(hybrid_job / "progress.pt", map_location="cpu", weights_only=False)
    assert state["st"]["done"] and set(state["best"]) == {"model", "attn"} and "maps" in state["best"]["model"]


def test_ablation_writes_msoff_predictions(hybrid_job, pkg, tmp_path):
    out = AB.ablate(hybrid_job, tmp_path / "abl", pkg, DEVICE, "PC1")
    assert out.name == JOB + "_msoff" and sorted(p.name for p in out.iterdir()) == \
        ["msoff.json", "oof_predictions.csv", "val_predictions.csv"]
    meta = json.loads((out / "msoff.json").read_text())
    assert meta["source_job"] == JOB and meta["source_machine"] == "PC1" and meta["machine"] == "PC1"
    assert meta["self_check_max_abs_diff"] <= AB.TOL and meta["model_code_62a949d"] == AB.MODEL_CODE
    assert meta["progress_sha256"] == J.sha256(hybrid_job / "progress.pt")
    for f in ("oof_predictions.csv", "val_predictions.csv"):
        a = pd.read_csv(out / f, dtype={"pid": str})
        b = pd.read_csv(hybrid_job / f, dtype={"pid": str})
        assert list(a.columns) == R.OOF_COLS and a[["pid", "test", "label"]].equals(b[["pid", "test", "label"]])
        assert a[R.PROB_COLS].notna().all().all()
    oof = pd.read_csv(out / "oof_predictions.csv")
    assert set(oof.test) == {"T1", "T2", "T3"}
    assert not np.allclose(oof.prob, pd.read_csv(hybrid_job / "oof_predictions.csv").prob)   # the input mattered
    text = (out / "msoff.json").read_text().lower()
    assert "auc" not in text and "thr" not in text.replace("threshold", "")
    with pytest.raises(AB.Refused, match="never overwritten"):
        AB.ablate(hybrid_job, tmp_path / "abl", pkg, DEVICE, "PC1")
    # the hand version: the trained model with x_ms = 0 gives the same probabilities
    job, res, fitted, _ = AB.load_trained(hybrid_job, DEVICE)
    asm = J.assemble(job, pkg)
    off = T.Fitted("hybrid", AB.MsOff(fitted.model), fitted.attn, fitted.cfg, [], 0, 0, 0)
    p = R.predict(T, off, asm.t1).set_index("pid").prob
    got = oof[oof.test == "T1"].astype({"pid": str}).set_index("pid").prob
    assert np.allclose(p.loc[got.index].to_numpy(), got.to_numpy())


def test_ablation_refusals(hybrid_job, pkg, tmp_path, monkeypatch, capsys):
    no_w = tmp_path / "res" / JOB
    shutil.copytree(hybrid_job, no_w, ignore=shutil.ignore_patterns("progress.pt*"))
    with pytest.raises(AB.Refused, match="progress.pt"):
        AB.ablate(no_w, tmp_path / "abl", pkg, DEVICE)
    other = tmp_path / "res2" / "conf_eegnet_B_r0_f1_s0_scratch"
    shutil.copytree(hybrid_job, other)
    with pytest.raises(AB.Refused, match="not a finished Study 1"):
        AB.ablate(other, tmp_path / "abl", pkg, DEVICE)
    broken = tmp_path / "res3" / JOB
    shutil.copytree(hybrid_job, broken)
    oof = pd.read_csv(broken / "oof_predictions.csv")
    oof.loc[0, "prob"] = 1 - oof.loc[0, "prob"]
    oof.to_csv(broken / "oof_predictions.csv", index=False)
    with pytest.raises(AB.Refused, match="differ from the job's"):
        AB.ablate(broken, tmp_path / "abl", pkg, DEVICE)
    monkeypatch.setitem(AB.MODEL_CODE, "experiments/epilepsy/models/hybrid.py", "0" * 64)
    with pytest.raises(AB.Refused, match="model code differs"):
        AB.ablate(hybrid_job, tmp_path / "abl", pkg, DEVICE)
    assert not (tmp_path / "abl").exists()
    assert AB.main(["--job", JOB, "--results", str(hybrid_job.parent), "--out-root", str(tmp_path / "c"),
                    "--data", str(pkg)]) == 2
    assert "REFUSED" in capsys.readouterr().out


def test_ablation_job_list(tmp_path):
    jl = J.make_job_list("conf", ["hybrid", "eegnet"], ["B"], range(3), range(5), range(5), arms=("pre",))
    jl["machine"] = jl.seed.map({0: "PC1", 1: "PC1", 2: "PC3", 3: "PC3", 4: "PC3"})
    jl.to_csv(tmp_path / "jobs.csv", index=False)
    ids = AB.job_ids(jobs_csv=tmp_path / "jobs.csv", machine="PC3")
    assert len(ids) == 45 and all(i.startswith("conf_hybrid_B_") and i.endswith("_pre") for i in ids)
    assert len(AB.job_ids(jobs_csv=tmp_path / "jobs.csv", machine="PC1")) == 30


# ------------------------------------------------------------------------------------------------ cost table
def test_cost_table():
    df = CT.table(reps=1, gpu=False).set_index("model")
    assert df.loc["hybrid", "parameters_network"] == 8370                             # PC1/11
    assert df.loc["labram", "parameters_network"] == 5820338                          # PC1/11
    for m in ("hybrid", "labram"):
        r = df.loc[m]
        assert r.parameters_total == r.parameters_network + r.parameters_attention_pool
        assert r.windows == 210 and r.cpu_seconds > 0 and np.isnan(r.gpu_seconds)
        # float32 weights (+ the 4 x 19 maps buffer of hybrid) plus a little torch.save overhead
        assert 4 * r.parameters_total <= r.file_bytes <= 4 * (r.parameters_total + 76) + 200_000
