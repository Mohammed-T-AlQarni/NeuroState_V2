"""PC1 stage1.py on the fake package: balanced epochs, checkpoint -> train.load_encoder, resume, scoring by hand,
seed-0-only eval, the derived 2-20 Hz band, the TUEG Y detector intervals.

Runs on the GPU when there is one, else on the CPU.
"""
import json

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from experiments.epilepsy import jobs as J
from experiments.epilepsy import seizure_cut
from experiments.epilepsy import stage1 as S
from experiments.epilepsy import train as T
from experiments.epilepsy.fake_data import write_package
from experiments.epilepsy.models import build_model

from _planted_template import plant
from _train_fakes import Crash, MemoryProgress, fold_sets

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAPS = np.random.default_rng(0).standard_normal((4, 19)).astype(np.float32)


@pytest.fixture(scope="module")
def pkg(tmp_path_factory):
    root = write_package(tmp_path_factory.mktemp("s1fake") / "data", seed=0)
    J.write_lock(root / "splits")
    return root


@pytest.fixture(scope="module")
def sets(pkg, tmp_path_factory):
    s, missing, _ = S.stage1_sets(pkg, ms_cache=tmp_path_factory.mktemp("mscache"))
    assert missing == {"train": 0, "dev": 0, "eval": 0}
    return s


def _cfg(**kw):
    cfg = {"device": DEVICE, "max_epochs": 2, "patience": 99, "batch": 16}
    cfg.update(kw)
    return cfg


# ------------------------------------------------------------------------------------------ data and sampling

def test_sets_follow_locked_splits(pkg, sets):
    for sp, name in S.SPLITS.items():
        listed = pd.read_csv(pkg / "splits" / f"{name}.csv", dtype=str).pid.tolist()
        assert sorted(sets[sp].pids) == sorted(listed)
    assert not set(sets["train"].pids) & (set(sets["dev"].pids) | set(sets["eval"].pids))


def test_seizure_set_reads_the_files(pkg, sets):
    tr = sets["train"]
    pid = tr.pids[0]
    with np.load(pkg / "seizure" / f"{pid}.npz") as z:
        x, y, st = z["x"], z["y"], z["start_s"]
    idx = np.array([5, 0, 3, 3])
    assert np.array_equal(tr.windows_at(pid, idx, "x"), x[idx].astype(np.float32))
    assert np.array_equal(tr.y(pid), y) and np.array_equal(tr.start_s(pid), st)
    assert tr.n_windows(pid) == len(y)
    assert tr.labels[0] == int(y.any())


def test_derived_x_ms_band(sets):
    """2-20 Hz band derived from x: cached once, same shape, keeps the 3-10 Hz content and removes 30 Hz."""
    tr = sets["train"]
    pid = tr.pids[0]
    a = tr.windows(pid, "x_ms")
    assert a.shape == tr.windows(pid, "x").shape
    assert (tr.ms_cache / f"{pid}.npy").is_file()
    n, sf = 6, 128.0
    t = np.arange(n * 512) / sf
    sig = np.stack([np.sin(2 * np.pi * 6 * t) + np.sin(2 * np.pi * 30 * t)] * 19)
    w = sig.reshape(19, n, 512).transpose(1, 0, 2)
    out = S.derive_x_ms(w, np.arange(n) * 4.0 + 60.0).astype(np.float64)
    cont = out.transpose(1, 0, 2).reshape(19, -1)[:, 512:-512]          # away from the run edges
    f = np.fft.rfftfreq(cont.shape[1], 1 / sf)
    spec = np.abs(np.fft.rfft(cont[0]))
    assert spec[np.argmin(np.abs(f - 6))] > 50 * spec[np.argmin(np.abs(f - 30))]
    # two runs (a gap in start_s) are filtered separately
    assert S.continuous_runs([60, 64, 68, 80, 84]) == [(0, 3), (3, 5)]


def test_epoch_plan_balanced_and_seeded(sets):
    seiz, bg = S.window_index(sets["train"])
    assert len(seiz) > 0 and len(bg) > len(seiz)
    rng = np.random.default_rng(7)
    p1 = S.epoch_plan(seiz, bg, rng, batch=16)
    p2 = S.epoch_plan(seiz, bg, rng, batch=16)
    for plan in (p1, p2):
        rows = np.concatenate([r for r, _ in plan])
        y = np.concatenate([yy for _, yy in plan])
        s_rows = {tuple(r) for r in rows[y == 1]}
        assert s_rows == {tuple(r) for r in seiz} and (y == 1).sum() == len(seiz)   # every seizure window once
        assert (y == 0).sum() == len(seiz)                                           # as many background windows
        b_rows = rows[y == 0]
        assert len({tuple(r) for r in b_rows}) == len(b_rows)                        # no background repeat
        assert {tuple(r) for r in b_rows} <= {tuple(r) for r in bg}
        for r, yy in plan:                                                           # balanced batches
            assert yy.sum() * 2 == len(yy)
        tr = sets["train"]
        for (p, i), lab in zip(rows, y):                                             # labels match the files
            assert tr.y(tr.pids[p])[i] == lab
    bg1 =sorted(tuple(r) for rr, yy in p1 for r in rr[yy == 0])
    bg2 = sorted(tuple(r) for rr, yy in p2 for r in rr[yy == 0])
    assert bg1 != bg2                                                                # a new draw each epoch
    again = S.epoch_plan(seiz, bg, np.random.default_rng(7), batch=16)
    assert all(np.array_equal(a[0], b[0]) for a, b in zip(p1, again))                # seeded


# ------------------------------------------------------------------------------------------ fit and checkpoint

def test_fit_checkpoint_loads_into_load_encoder(pkg, sets, tmp_path):
    fit = S.fit_stage1("eegnet", 0, _cfg(), sets=sets)
    assert len(fit.history) == 2 and all(np.isfinite(h["loss"]) for h in fit.history)
    assert fit.net_seed == 0 and fit.best_epoch in (1, 2)
    ck = S.save_checkpoint(fit, tmp_path / "s1_eegnet_s0.pt")
    m = build_model("eegnet")
    keys = T.load_encoder(m, ck)
    sd = fit.model.state_dict()
    for k in keys:
        assert torch.equal(m.state_dict()[k], sd[k].cpu())
    assert not any(k.startswith("net.head.") for k in keys)
    # the pretrained arm of PC2's train.fit starts from it
    tr, va, te = fold_sets(pkg, 0, 0)
    f = T.fit("eegnet", tr, va, {"device": DEVICE, "max_epochs": 1, "arm": "pre", "init_ckpt": str(ck),
                                 "head_epochs": 1})
    assert len(f.history) == 2
    # the whole network (head included) comes back for the detector
    model, info = S.load_stage1(ck, DEVICE)
    x = torch.from_numpy(sets["dev"].windows(sets["dev"].pids[0])).to(DEVICE)
    with torch.no_grad():
        assert torch.allclose(model(x), fit.model(x), atol=1e-6)
    assert info["model"] == "eegnet" and info["seed"] == 0
    assert info["start_weights"] == {"kind": "random init", "pretrained": False, "pretrained_info": None,
                                     "in_uv": None, "net_seed": 0}


@pytest.mark.parametrize("name", ["hybrid", "seqcnn"])
def test_maps_inside_checkpoint(sets, tmp_path, name):
    fit = S.fit_stage1(name, 1, _cfg(max_epochs=1, maps=MAPS), sets=sets)
    assert fit.net_seed == 1000
    ck = S.save_checkpoint(fit, tmp_path / f"s1_{name}_s1.pt")
    raw = torch.load(ck, weights_only=True)
    assert np.allclose(raw["maps"].numpy(), MAPS)
    m = build_model(name)
    m.set_maps(np.ones((4, 19)))                    # fine-tuning keeps the FOLD's maps
    T.load_encoder(m, ck)
    assert torch.equal(m.maps, torch.ones(4, 19))
    model, _ = S.load_stage1(ck)                    # the detector gets the stage 1 maps back
    assert np.allclose(model.maps.numpy(), MAPS)
    assert fit.maps_record == {"source": "given by the caller (tests)", "sha256": None}


@pytest.mark.parametrize("name", ["hybrid", "seqcnn"])
def test_stage1_maps_are_the_study_template(sets, tmp_path, monkeypatch, name):
    """PC1/14: stage 1 uses the pinned study template (no fit, no cache) and records its SHA-256 in the checkpoint."""
    planted, sha = plant(tmp_path / "tpl", monkeypatch)
    monkeypatch.setenv("NS_RESULTS", str(tmp_path / "results"))
    maps, rec = S.stage1_maps_with_record(sets["train"])
    assert np.allclose(maps, planted) and maps.dtype == np.float32
    assert rec["source"] == "study template" and rec["sha256"] == sha and rec["file"] == "study_template.json"
    assert np.array_equal(S.stage1_maps(sets["train"]), maps)
    fit = S.fit_stage1(name, 0, _cfg(max_epochs=1), sets=sets)          # no cfg maps: the template
    assert np.allclose(fit.model.maps.cpu().numpy(), planted)
    ck = S.save_checkpoint(fit, tmp_path / f"s1_{name}_s0.pt")
    raw = torch.load(ck, weights_only=True)
    assert np.allclose(raw["maps"].numpy(), planted) and raw["info"]["maps"]["sha256"] == sha
    model, info = S.load_stage1(ck)
    assert np.allclose(model.maps.numpy(), planted) and info["maps"]["source"] == "study template"
    assert not (tmp_path / "results" / "maps").exists()                 # nothing fitted or cached


def test_stage1_wrong_or_missing_template_stops(sets, tmp_path, monkeypatch):
    plant(tmp_path / "tpl", monkeypatch, pin=False)                     # a file whose SHA-256 is not the pinned one
    with pytest.raises(Exception, match="(?i)sha"):
        S.stage1_maps(sets["train"])
    with pytest.raises(Exception, match="(?i)sha"):
        S.fit_stage1("hybrid", 0, _cfg(max_epochs=1), sets=sets)
    monkeypatch.setenv("NS_STUDY_TEMPLATE", str(tmp_path / "nowhere" / "study_template.json"))
    with pytest.raises(Exception):
        S.stage1_maps(sets["train"])


def test_stage1_map_stand_in_only_on_a_fake_package(sets, tmp_path):
    stand_in = lambda s, seed: MAPS                                     # noqa: E731
    maps, rec = S.stage1_maps_with_record(sets["train"], fitter=stand_in)
    assert np.array_equal(maps, MAPS) and rec["sha256"] is None
    real = type("RealSet", (), {"root": tmp_path})()                    # no PACKAGE_INFO "fake": a real package
    with pytest.raises(ValueError, match="fake packages only"):
        S.stage1_maps_with_record(real, fitter=stand_in)


def test_hybrid_job_records_the_template(pkg, tmp_path, monkeypatch):
    _, sha = plant(tmp_path / "tpl", monkeypatch)
    res, ck = tmp_path / "results", tmp_path / "ckpt"
    over = {"max_epochs": 1, "batch": 16, "ms_cache": str(tmp_path / "ms")}
    assert S.run_s1_job("s1_hybrid_s1", pkg, res, DEVICE, "PCtest", over, quiet=True, ckpt_dir=ck) == "done"
    r = json.loads((res / "s1_hybrid_s1" / "results.json").read_text())
    assert r["maps"]["source"] == "study template" and r["maps"]["sha256"] == sha and r["maps"]["shape"] == [4, 19]
    assert r["fit"]["maps"]["sha256"] == sha
    assert torch.load(ck / "s1_hybrid_s1.pt", weights_only=True)["info"]["maps"]["sha256"] == sha
    assert "study template" in (res / "s1_hybrid_s1" / "log.txt").read_text()
    # a wrong template stops the job before training: no checkpoint
    plant(tmp_path / "tpl2", monkeypatch, seed=1, pin=False)          # other maps, so another SHA-256
    assert S.run_s1_job("s1_seqcnn_s1", pkg, res, DEVICE, "PCtest", over, quiet=True, ckpt_dir=ck) == "failed"
    assert not (ck / "s1_seqcnn_s1.pt").exists()


def test_resume_matches_uninterrupted(sets):
    cfg = _cfg(max_epochs=4)
    full = S.fit_stage1("eegnet", 2, cfg, sets=sets)
    prog = MemoryProgress(crash_after=2)
    with pytest.raises(Crash):
        S.fit_stage1("eegnet", 2, cfg, prog, sets=sets)
    resumed = S.fit_stage1("eegnet", 2, cfg, prog, sets=sets)
    strip = lambda h: [{k: v for k, v in e.items() if k != "train_seconds"} for e in h]  # noqa: E731
    assert strip(resumed.history) == strip(full.history)
    for k, v in full.model.state_dict().items():
        assert torch.equal(v, resumed.model.state_dict()[k]), k


def test_same_seed_same_model_other_seed_differs(sets):
    a = S.fit_stage1("eegnet", 3, _cfg(max_epochs=1), sets=sets).model.state_dict()
    b = S.fit_stage1("eegnet", 3, _cfg(max_epochs=1), sets=sets).model.state_dict()
    c = S.fit_stage1("eegnet", 4, _cfg(max_epochs=1), sets=sets).model.state_dict()
    k = "net.eeg.net.0.weight"
    assert torch.equal(a[k], b[k]) and not torch.equal(a[k], c[k])


def test_foundation_model_head_first(sets, tmp_path):
    """LaBraM path (random weights here): head only first, then the whole network; loads into the wrapper."""
    from experiments.epilepsy.models import foundation as F
    prog = MemoryProgress()
    fit = S.fit_stage1("labram", 0, _cfg(max_epochs=1, head_epochs=1, fm_pretrained=False, batch=8), prog,
                       sets=sets)
    assert [h["phase"] for h in fit.history] == ["head", "full"]
    ck = S.save_checkpoint(fit, tmp_path / "s1_labram_s0.pt")
    m = F.build_model("labram", pretrained=False)
    assert T.load_encoder(m, ck)
    sw = torch.load(ck, weights_only=True)["info"]["start_weights"]           # start weights recorded (amendment 1)
    assert sw["pretrained"] is False and sw["pretrained_info"] is None and sw["in_uv"] == 1.0
    assert sw["kind"].startswith("random init")


def test_start_weights_records_published_weights():
    """With published weights the record carries the wrapper's pretrained_info (file, SHA-256) and in_uv."""
    class Stub(nn.Module):
        pretrained_info = {"file": "labram-base.pth", "sha256": "7c50583826af" + "0" * 52, "n_loaded": 3}
        config = {"in_uv": 1.0}

    sw = S.start_weights("labram", Stub(), 0)
    assert sw == {"kind": "published weights", "pretrained": True, "in_uv": 1.0, "net_seed": 0,
                  "pretrained_info": Stub.pretrained_info}
    assert json.loads(json.dumps(sw)) == sw


def test_unknown_cfg_key_is_refused():
    with pytest.raises(ValueError):
        S.make_cfg({"no_such_key": 1})


# ------------------------------------------------------------------------------------------ scoring

class LookupModel(nn.Module):
    """Stand-in network: the seizure probability of a window is written in its first sample (x[:, 0, 0])."""
    inputs = ("x",)

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        p = x[:, 0, 0].clamp(1e-6, 1 - 1e-6)
        return torch.stack([torch.log(1 - p), torch.log(p)], 1) + 0 * self.w


def _tiny_set(tmp_path, recs):
    """recs: {pid: (y, prob, start_s)} -> SeizureSet whose x carries prob in x[:, 0, 0]."""
    root = tmp_path / "tiny"
    (root / "seizure").mkdir(parents=True)
    for pid, (y, p, st) in recs.items():
        x = np.zeros((len(y), 19, 512), np.float16)
        x[:, 0, 0] = p
        np.savez(root / "seizure" / f"{pid}.npz", x=x, y=np.asarray(y, np.int8), start_s=np.asarray(st, np.float32))
    return S.SeizureSet(sorted(recs), root, name="tiny", ms_cache=tmp_path / "ms")


def test_scoring_matches_hand_calculation(tmp_path):
    # patient A, one recording of 10 windows (60 ... 96 s): reference seizure = windows 3-5 (72-84 s).
    #   p >= 0.5 at windows 4-5 (76-84 s, 8 s: kept, overlaps -> detected) and window 8 (92-96 s, 4 s < 8 s: dropped)
    # patient B, two recordings: rec 1 windows 60-72 s, no seizure, p >= 0.5 at 60-68 s (8 s: a false alarm);
    #   rec 2 starts again at 60 s: seizure at windows 1-2 (64-72 s), p below 0.5 everywhere (missed)
    a_y = [0, 0, 0, 1, 1, 1, 0, 0, 0, 0]
    a_p = [.1, .1, .2, .4, .9, .8, .3, .1, .7, .1]
    a_s = 60 + 4 * np.arange(10)
    b_y = [0, 0, 0, 0, 1, 1, 0]
    b_p = [.6, .6, .1, .2, .3, .4, .1]
    b_s = [60, 64, 68, 60, 64, 68, 72]
    ss = _tiny_set(tmp_path, {"pa": (a_y, a_p, a_s), "pb": (b_y, b_p, b_s)})
    m = S.score_split(LookupModel().to(DEVICE), ss)
    assert m["n_ref_events"] == 2 and m["detected"] == 1 and m["event_sensitivity"] == 0.5
    assert m["n_hyp_events"] == 2 and m["false_alarms"] == 1
    bg_windows = 7 + 5                                  # y == 0 windows of A and B
    assert m["background_hours"] == pytest.approx(bg_windows * 4 / 3600)
    assert m["fa_per_24h"] == pytest.approx(1 / (bg_windows * 4 / 3600) * 24)
    assert m["n_windows"] == 17 and m["n_seizure_windows"] == 5
    # window AUC by hand: 5 seizure windows vs 12 background windows
    ys = np.r_[a_y, b_y]
    ps = np.r_[a_p, b_p].astype(np.float16).astype(np.float64)
    pos, neg = ps[ys == 1], ps[ys == 0]
    auc = np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg])
    assert m["window_auc"] == pytest.approx(auc)


# ------------------------------------------------------------------------------------------ one job

def test_job_writes_checkpoint_and_scores_eval_for_seed0_only(pkg, tmp_path):
    res, ck = tmp_path / "results", tmp_path / "ckpt"
    over = {"max_epochs": 1, "batch": 16, "ms_cache": str(tmp_path / "ms")}
    assert S.run_s1_job("s1_eegnet_s1", pkg, res, DEVICE, "PCtest", over, quiet=True, ckpt_dir=ck) == "done"
    r1 = json.loads((res / "s1_eegnet_s1" / "results.json").read_text())
    assert set(r1["scores"]) == {"tusz_dev"} and not r1["eval_scored"]          # seed 1: dev only
    assert (ck / "s1_eegnet_s1.pt").is_file() and r1["seeds"]["net_seed"] == 1000
    assert S.run_s1_job("s1_eegnet_s0", pkg, res, DEVICE, "PCtest", over, quiet=True, ckpt_dir=ck) == "done"
    r0 = json.loads((res / "s1_eegnet_s0" / "results.json").read_text())
    assert set(r0["scores"]) == {"tusz_dev", "tusz_eval"} and r0["eval_scored"]   # seed 0: eval once
    assert r0["checkpoint"]["sha256"] == J.sha256(ck / "s1_eegnet_s0.pt")
    assert r0["start_weights"]["kind"] == "random init" and r0["fit"]["start_weights"] == r0["start_weights"]
    m = pd.read_csv(res / "s1_eegnet_s0" / "s1_metrics.csv")
    assert set(m.split) == {"tusz_dev", "tusz_eval"} and "pid" not in m.columns
    # finished: skipped, never overwritten; a rerun of seed 0 does not score eval again
    assert S.run_s1_job("s1_eegnet_s0", pkg, res, DEVICE, quiet=True, ckpt_dir=ck) == "skipped"
    assert S.run_s1_job("s1_eegnet_s0_rerun1", pkg, res, DEVICE, "PCtest", over, quiet=True, ckpt_dir=ck) == "done"
    rr = json.loads((res / "s1_eegnet_s0_rerun1" / "results.json").read_text())
    assert set(rr["scores"]) == {"tusz_dev"} and not rr["eval_scored"]
    # PC3's runner builds the pretrained arm's path as NS_CKPT/s1_<model>_s<seed>.pt
    assert (ck / "s1_eegnet_s0.pt").is_file()


def test_job_resumes_after_a_crash(pkg, tmp_path, monkeypatch):
    res, ck = tmp_path / "results", tmp_path / "ckpt"
    over = {"max_epochs": 3, "patience": 99, "batch": 16, "ms_cache": str(tmp_path / "ms")}
    real_save = S.save_checkpoint

    def boom(*a, **k):
        raise RuntimeError("simulated crash before the checkpoint")

    monkeypatch.setattr(S, "save_checkpoint", boom)
    assert S.run_s1_job("s1_eegnet_s2", pkg, res, DEVICE, "PCtest", over, quiet=True, ckpt_dir=ck) == "failed"
    assert (res / "s1_eegnet_s2" / "progress.pt").is_file()
    monkeypatch.setattr(S, "save_checkpoint", real_save)
    assert S.run_s1_job("s1_eegnet_s2", pkg, res, DEVICE, "PCtest", over, quiet=True, ckpt_dir=ck) == "done"
    r = json.loads((res / "s1_eegnet_s2" / "results.json").read_text())
    assert r["resumed"] and len(r["history"]) == 3


def test_non_stage1_job_refused(pkg, tmp_path):
    assert S.run_s1_job("scr_eegnet_A_r0_f0_s0_scratch", pkg, tmp_path, DEVICE, quiet=True) == "refused"


# ------------------------------------------------------------------------------------------ detector

def test_detect_recording_amended_rule(tmp_path, monkeypatch):
    """Amendment 2: detect_recording skips the first 60 s, smooths over 3 windows and keeps events >= 8 s."""
    st = np.arange(0, 400, 4.0)
    x = np.zeros((len(st), 19, 512), np.float16)
    monkeypatch.setattr(S, "recording_windows", lambda path, max_seconds=None: (x, x, st))
    probs = np.zeros(len(st))
    probs[5:8] = 0.95                                              # 20-32 s: inside the skipped first minute
    probs[50:53] = 0.95                                            # 200-212 s
    probs[80] = 0.95                                               # one window: smoothed below 0.5
    monkeypatch.setattr(S, "predict_windows", lambda model, a, b, batch=512: probs[-len(a):])
    ivs, info = S.detect_recording(None, "rec.edf", thr=0.5)
    assert ivs == [(200.0, 212.0)] and info["windows"] == len(st) - 15


def test_marked_intervals_and_seizure_cut_margin(tmp_path):
    p = np.array([.1, .35, .5, .2, .31, .1, .9])
    st = np.array([0, 4, 8, 12, 16, 24, 28], float)        # a gap between 16-20 and 24
    ivs = S.marked_intervals(p, st, thr=0.3)
    assert ivs == [(4.0, 12.0), (16.0, 20.0), (28.0, 32.0)]
    # written as seizure_cut.py --intervals reads it; the 60 s margin is added there, once
    f = tmp_path / "det.csv"
    pd.DataFrame([{"path": "rec.edf", "start_s": a, "stop_s": b} for a, b in ivs]).to_csv(f, index=False)
    table = seizure_cut.read_interval_table(f)
    merged = table["rec.edf"]
    mask = seizure_cut.window_mask(np.arange(0, 200, 4.0), merged)
    starts = np.arange(0, 200, 4.0)[mask]
    assert starts.min() == 0 and starts.max() == 88       # last marked stop 32 + 60 s: windows up to 88-92 s


def test_predict_windows_uses_the_model_bands(sets):
    fit = S.fit_stage1("hybrid", 0, _cfg(max_epochs=1, maps=MAPS), sets=sets)
    pid = sets["dev"].pids[0]
    x, xm = sets["dev"].windows(pid, "x"), sets["dev"].windows(pid, "x_ms")
    p = S.predict_windows(fit.model, x, xm, batch=7)
    ref = S.window_probs(fit.model, sets["dev"], [pid], batch=5)[pid]
    assert np.allclose(p, ref, atol=1e-6) and ((p >= 0) & (p <= 1)).all()
