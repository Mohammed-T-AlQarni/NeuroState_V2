"""PC4/23 (DECISIONS 10 Dec): the t4 round (10-channel copies) and t4_analysis.py, on fake data only.

Job IDs, units, the job list and machines; the T4 assembly (same fit / val patients, settings and seeds as the
matching conf_ job); the 10-channel template (hand values, pinned SHA-256); the pre start (a 19-channel stage 1
checkpoint loads into the 10-channel LaBraM unchanged); Level 0 spectral features from 10 channels; one fake t4 job
per model (val and T4 rows only, nothing scored); t4_analysis on planted folders against hand values, and its
refusals. No real T4 row is read.
"""
import json
import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from experiments.epilepsy import jobs as J
from experiments.epilepsy import run_job as R
from experiments.epilepsy import study_template as ST
from experiments.epilepsy import t4_analysis as TA
from experiments.epilepsy import train as T
from experiments.epilepsy.fake_data import write_package
from experiments.epilepsy.level0 import run_l0 as L0
from experiments.epilepsy.level0 import spectral as SP
from experiments.epilepsy.models import build_model

import _planted_template as PT

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OVER = {"max_epochs": 1, "head_epochs": 1, "patience": 99, "batch": 16, "windows_per_patient": 8, "bag_k": 8}
FIVE = {m: f"t4_{m}_{r}_r0_f1_s2_{a}" for m, (r, a) in J.T4_VERSIONS.items()}


@pytest.fixture(scope="module")
def pkg(tmp_path_factory):
    root = write_package(tmp_path_factory.mktemp("fake_t4") / "pkg", seed=0)
    J.write_lock(root / "splits")
    return root


# ------------------------------------------------------------------------------------------ job IDs and list
def test_the_five_versions_parse():
    for m, jid in FIVE.items():
        j = J.parse_job_id(jid)
        assert (j.round, j.model, j.repeat, j.fold, j.seed) == ("t4", m, 0, 1, 2)
        assert j.channels == 10 and j.windows_folder == "windows10" and J.build_job_id(j) == jid
    assert J.parse_job_id(FIVE["labram"] + "_rerun1").rerun is not None


@pytest.mark.parametrize("bad", ["t4_shallow_B_r0_f0_s0_scratch", "t4_shallow_A_r0_f0_s0_pre",
                                 "t4_hybrid_A_r0_f0_s0_scratch", "t4_labram_A_r0_f0_s0_scratch",
                                 "t4_labram_ms_B_r0_f0_s0_pre", "t4_labram_A_r1_f0_s0_pre",
                                 "t4_spectral_gbm_A_r0_f0_s0", "t4_spectral_gbm_A_r0_f0_s0_pre",
                                 "t4_spectral_lr_A_r0_f0_s0_scratch", "t4_eegnet_A_r0_f0_s0_scratch",
                                 "t4_deep4_A_r0_f0_s0_scratch", "t4_cbramod_A_r0_f0_s0_pre",
                                 "t4_shallow_A_r0_f5_s0_scratch", "t4_shallow_A_r0_f0_s5_scratch"])
def test_other_t4_forms_refused(bad):
    with pytest.raises(J.JobIdError):
        J.parse_job_id(bad)


def test_job_list_units_and_machines():
    d = J.t4_job_list()
    assert len(d) == 125 and d.job_id.is_unique
    assert d.groupby("model").size().to_dict() == {m: 25 for m in J.T4_VERSIONS}
    assert dict(d.groupby("model").machine.first()) == {"labram": "PC1", "labram_ms": "PC1", "shallow": "PC2",
                                                        "hybrid": "PC2", "spectral_gbm": "PC4"}
    assert d.groupby("unit").machine.nunique().max() == 1 and d.unit.nunique() == 100
    pair = d[d.unit == "t4_s2_r0_f3_s4"]
    assert sorted(pair.model) == ["labram", "labram_ms"]
    assert set(d.repeat) == {0} and set(d.fold) == set(range(5)) and set(d.seed) == set(range(5))
    assert J.parse_job_id("t4_spectral_gbm_A_r0_f3_s4_scratch").unit == "t4_l0_r0_f3_s4"


def test_matching_job_and_seeds():
    want = {"spectral_gbm": "conf_spectral_gbm_A_r0_f1_s2", "shallow": "conf_shallow_A_r0_f1_s2_scratch",
            "hybrid": "conf_hybrid_B_r0_f1_s2_scratch", "labram": "conf_labram_A_r0_f1_s2_pre",
            "labram_ms": "s2conf_labram_ms_A_r0_f1_s2_pre"}
    for m, jid in FIVE.items():
        j, c = J.parse_job_id(jid), J.matching_job(jid)
        assert c.id == want[m]
        assert (j.fold_seed, j.net_seed) == (c.fold_seed, c.net_seed) == (1, 2001)
        assert L0.model_seed(j) == L0.model_seed(c) == 2001
    with pytest.raises(ValueError):
        J.matching_job("conf_shallow_A_r0_f1_s2_scratch")


# ------------------------------------------------------------------------------------------ assembly
@pytest.mark.parametrize("model", list(J.T4_VERSIONS))
def test_same_patients_as_the_matching_job(pkg, model):
    a, c = J.assemble(FIVE[model], pkg), J.assemble(J.matching_job(FIVE[model]), pkg)
    assert a.fit.pids == c.fit.pids and a.val.pids == c.val.pids
    assert list(a.fit.labels) == list(c.fit.labels) and list(a.val.labels) == list(c.val.labels)
    lab = pd.read_csv(pkg / "labels.csv")
    t4 = sorted(lab.pid[lab.group.isin(J.T4_GROUPS)])
    assert a.t4.pids == t4 and a.keys() == ["fit", "val", "t4"]
    assert not set(a.t4.pids) & (set(c.fit.pids) | set(c.val.pids) | set(c.t1.pids) | set(c.t2.pids) | set(c.t3.pids))
    assert a.extra["t4_without_windows"] == 0 and a.extra["matching_job"] == J.matching_job(FIVE[model]).id
    x = a.t4.windows(a.t4.pids[0])
    assert x.shape[1:] == (10, 512) and a.fit.windows(a.fit.pids[0]).shape[1:] == (10, 512)


@pytest.mark.parametrize("model", ["shallow", "hybrid", "labram", "labram_ms"])
def test_same_settings_as_the_matching_job(model, tmp_path, monkeypatch):
    for k in range(5):
        (tmp_path / f"s1_labram_s{k}.pt").write_bytes(b"x")
    monkeypatch.setenv("NS_CKPT", str(tmp_path))
    j = J.parse_job_id(FIVE[model])
    assert R.build_cfg(j, T, "cpu") == R.build_cfg(J.matching_job(j), T, "cpu")


def test_t4_patient_without_windows_is_counted(pkg, tmp_path):
    cp = tmp_path / "pkg"
    shutil.copytree(pkg, cp)
    lab = pd.read_csv(cp / "labels.csv")
    p = sorted(lab.pid[lab.group == "nigeria"])[0]
    (cp / "windows10" / "nigeria" / f"{p}.npz").unlink()
    a = J.assemble(FIVE["shallow"], cp)
    assert p not in a.t4.pids and a.extra["t4_without_windows"] == 1
    assert J.t4_patients(cp)[1] == [p]


# ------------------------------------------------------------------------------------------ 10-channel template
def test_restricted_template_hand_values():
    m = np.zeros((4, 19))
    for k, c in enumerate(["F7", "F3", "F4", "F8"]):
        m[k, ST.CH19.index(c)] = 3.0                       # one channel at 3, the other nine of the ten at 0
    m[:, ST.CH19.index("FP1")] = 100.0                     # outside the ten: dropped
    got = ST.restrict_maps(m)
    want = np.full((4, 10), -0.3)
    for k in range(4):
        want[k, k] = 2.7                                   # minus the mean 0.3
    want /= np.sqrt(2.7 ** 2 + 9 * 0.3 ** 2)
    assert got.shape == (4, 10) and np.allclose(got, np.round(want, 10), atol=0, rtol=0)
    assert np.allclose(got.mean(1), 0, atol=1e-9) and np.allclose(np.linalg.norm(got, axis=1), 1, atol=1e-9)
    assert ST.CH10 == list(J.T4_CHANNELS) == SP.CH10


def test_pinned_sha_and_refusal(tmp_path, monkeypatch):
    maps, _ = PT.plant(tmp_path, monkeypatch)
    m10, rec = ST.load_template10()
    assert rec["sha256_10"] == ST.maps10_sha256(ST.restrict_maps(maps)) == ST.TEMPLATE10_SHA256
    monkeypatch.setattr(ST, "TEMPLATE10_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="not the pinned"):
        ST.load_template10()


def test_real_template_gives_the_pinned_sha():
    path = ST.default_path()
    if not path.is_file():
        pytest.skip("the real study template is not on this machine")
    maps, rec = ST.load_template10(path)
    assert rec["sha256"] == ST.TEMPLATE_SHA256 and rec["sha256_10"] == ST.TEMPLATE10_SHA256
    assert ST.TEMPLATE10_SHA256 == "d8801265960c862097e2b20c112aceffede17fda723f5591923d3416c20901d5"


def test_maps_for_t4_jobs_are_the_10_channel_ones(pkg, tmp_path, monkeypatch):
    maps, sha = PT.plant(tmp_path, monkeypatch)
    a = J.assemble(FIVE["hybrid"], pkg)
    m, rec = J.fold_maps_with_record(FIVE["hybrid"], a.fit)
    assert m.shape == (4, 10) and np.allclose(m, ST.restrict_maps(maps).astype(np.float32))
    assert rec["sha256"] == sha and rec["sha256_10"] == ST.TEMPLATE10_SHA256
    m19, rec19 = J.fold_maps_with_record("conf_hybrid_B_r0_f1_s2_scratch", a.fit)
    assert m19.shape == (4, 19) and "sha256_10" not in rec19


# ------------------------------------------------------------------------------------------ pre start
@pytest.mark.parametrize("model", ["labram", "labram_ms"])
def test_19_channel_stage1_checkpoint_loads_into_10_channels(model, tmp_path):
    torch.manual_seed(3)
    s1 = build_model("labram", pretrained=False)                         # stage 1 is always plain labram
    ck = tmp_path / "s1_labram_s0.pt"
    torch.save({"model": s1.state_dict(), "maps": None, "info": {"model": "labram"}}, ck)
    torch.manual_seed(4)
    m10 = build_model(model, n_chans=10, pretrained=False)
    enc = getattr(m10, "stage1_module", m10)
    before = {k: v.clone() for k, v in m10.state_dict().items()}
    kept = T.load_encoder(enc, ck)
    sd, s1sd = enc.state_dict(), s1.state_dict()
    assert kept == sorted(k for k in s1sd if not k.startswith("head."))
    for k in kept:
        assert torch.equal(sd[k], s1sd[k]), k                           # every encoder weight as in stage 1
    if model == "labram":                                               # head fresh (labram_ms: its own head)
        assert torch.equal(sd["head.weight"], before["head.weight"])
    pe = [n for n in kept if n.endswith("pos_embed")][0]
    assert s1sd[pe].shape == sd[pe].shape                               # one table for all electrodes
    idx = enc._chan_index.tolist()
    from experiments.epilepsy.models.foundation import STANDARD_1020
    assert idx == [0] + [STANDARD_1020.index(c) + 1 for c in ST.CH10]   # the 10 channels' own rows
    if model == "labram_ms":                                            # microstate branch fresh, maps 4 x 10
        assert m10.maps.shape == (4, 10)
        for k, v in m10.state_dict().items():
            if not k.startswith("fm."):
                assert torch.equal(v, before[k]), k
    assert set(R.T4_PRE_START) == {"checkpoint", "kept", "unused", "fresh"}


# ------------------------------------------------------------------------------------------ Level 0, 10 channels
def test_spectral_features_from_the_10_channels_only():
    assert SP.pairs_for(SP.CH10) == [("F7", "F8"), ("F3", "F4"), ("T3", "T4"), ("T5", "T6"), ("O1", "O2"),
                                     ("T3", "T5"), ("T4", "T6")]
    n10 = SP.feature_names(SP.CH10)
    assert len(n10) == 95 and len(SP.feature_names()) == SP.N_FEATURES == 179
    rng = np.random.default_rng(0)
    x10 = rng.standard_normal((7, 10, 512)).astype(np.float32)
    x19 = rng.standard_normal((7, 19, 512)).astype(np.float32) * 5
    x19[:, [SP.CH19.index(c) for c in SP.CH10]] = x10                    # the same ten channels inside 19
    f10, f19 = SP.patient_features(x10, SP.CH10), SP.patient_features(x19)
    col = {n: i for i, n in enumerate(SP.feature_names())}
    for p in f10:
        assert np.allclose(f10[p], f19[p][[col[n] for n in n10]], rtol=1e-12, atol=0)
    with pytest.raises(ValueError):
        SP.patient_features(x19, SP.CH10)


# ------------------------------------------------------------------------------------------ one fake job per model
@pytest.fixture(scope="module")
def t4_jobs(pkg, tmp_path_factory):
    base = tmp_path_factory.mktemp("t4_jobs")
    mp = pytest.MonkeyPatch()
    PT.plant(base / "tpl", mp)
    ck = base / "ckpt"
    ck.mkdir()
    mp.setenv("NS_CKPT", str(ck))
    torch.manual_seed(0)
    torch.save({"model": build_model("labram", pretrained=False).state_dict(), "maps": None}, ck / "s1_labram_s2.pt")
    res = base / "res"
    try:
        for m, jid in FIVE.items():
            if m == "spectral_gbm":
                L0.run_job(jid, pkg, res, cache_dir=base / "cache", quiet=True, machine="PC4")
            else:
                assert R.run_one(jid, pkg, res, device=DEVICE, machine="PC4", cfg_overrides=OVER, quiet=True) == "done"
    finally:
        mp.undo()
    return res


@pytest.mark.parametrize("model", list(J.T4_VERSIONS))
def test_t4_job_writes_val_and_t4_rows_only(t4_jobs, pkg, model):
    d = t4_jobs / FIVE[model]
    r = json.loads((d / "results.json").read_text())
    c = J.assemble(J.matching_job(FIVE[model]), pkg)
    oof, val = pd.read_csv(d / "oof_predictions.csv"), pd.read_csv(d / "val_predictions.csv")
    assert set(oof.test) == {"T4"} and sorted(oof.pid) == J.t4_patients(pkg)[0]
    assert set(val.test.str.lower()) == {"val"} and sorted(val.pid) == c.val.pids
    assert not (d / "fold_metrics.csv").exists()
    assert r["status"] == "done" and r["round"] == "t4" and r["unit"] == J.parse_job_id(FIVE[model]).unit
    assert r["t4"]["matching_job"] == J.matching_job(FIVE[model]).id and r["t4"]["scored_by_job"] is False
    assert r["t4"]["channels"] == ST.CH10 and r["t4"]["t4_without_windows"] == 0
    assert isinstance(r["code"], dict) and "dirty" in r["code"]
    assert "auc" not in (d / "log.txt").read_text().lower()
    if model in ("hybrid", "labram_ms"):
        assert r["maps"]["sha256_10"] == ST.maps10_sha256(ST.restrict_maps(PT.planted_maps(0)))   # planted pin
    if J.T4_VERSIONS[model][1] == "pre":
        assert r["t4"]["pre_start"] == R.T4_PRE_START and r["cfg"]["init_ckpt"].endswith("s1_labram_s2.pt")
    if model == "spectral_gbm":
        assert r["model_seed"] == 2001 and r["feature_info"]["n_features"] == 95
    else:
        assert r["seeds"]["net_seed"] == 2001 and r["counts"]["fit"]["n"] == len(c.fit)


# ------------------------------------------------------------------------------------------ t4_analysis, planted
COMMIT = "a" * 40
VAL = [f"v{i:02d}" for i in range(12)]                    # 10 other + 2 epilepsy
VAL_Y = [0] * 10 + [1] * 2
# thresholds by hand (90% specificity, lowest t with 9 of 10 negatives below): seed 0 -> 0.95, seed 1 -> 0.9
VAL_P = {0: [0.05 + 0.1 * i for i in range(10)] + [0.97, 0.99], 1: [0.1 * i for i in range(10)] + [0.96, 0.99]}
T4P = ["n1", "n2", "n3", "n4", "g1", "g2", "g3", "g4"]
T4Y = [1, 1, 0, 0, 1, 0, 1, 0]
MEAN = {"labram": [0.95, 0.5, 0.93, 0.1, 0.99, 0.2, 0.3, 0.4],
        "labram_ms": [0.95, 0.6, 0.45, 0.1, 0.99, 0.2, 0.5, 0.4]}
JOBS2 = {m: [f"t4_{m}_A_r0_f0_s{k}_pre" for k in (0, 1)] for m in ("labram", "labram_ms")}


def _plant_world(base):
    data = base / "data"
    data.mkdir(parents=True)
    groups = ["nigeria"] * 4 + ["guinea_bissau"] * 4
    pd.DataFrame({"pid": T4P + VAL + ["n9"], "group": groups + ["tuep"] * 12 + ["nigeria"],
                  "label": T4Y + VAL_Y + [0]}).to_csv(data / "labels.csv", index=False)
    res = base / "res"
    for m, ids in JOBS2.items():
        for k, jid in enumerate(ids):
            d = res / jid
            d.mkdir(parents=True)
            sign = 1 if k == 0 else -1                       # job probabilities = mean +- 0.01
            pd.DataFrame({"pid": T4P, "test": "T4", "label": T4Y,
                          "prob": [p + sign * 0.01 for p in MEAN[m]]}).to_csv(d / "oof_predictions.csv", index=False)
            pd.DataFrame({"pid": VAL, "test": "val", "label": VAL_Y, "prob": VAL_P[k]}).to_csv(
                d / "val_predictions.csv", index=False)
            j = J.parse_job_id(jid)
            r = {"job_id": jid, "status": "done", "round": "t4", "model": m, "unit": j.unit, "machine": "PC1",
                 "code": {"commit": COMMIT, "dirty": False}, "split_lock_sha256": "lock",
                 "t4": {"matching_job": J.matching_job(j).id, "t4_without_windows": 1}}
            if m == "labram_ms":
                r["maps"] = {"sha256_10": ST.TEMPLATE10_SHA256}
            (d / "results.json").write_text(json.dumps(r))
    jl = base / "jobs.csv"
    pd.DataFrame({"job_id": sum(JOBS2.values(), [])}).to_csv(jl, index=False)
    return data, res, jl


@pytest.fixture()
def world(tmp_path):
    return _plant_world(tmp_path)


def test_hand_thresholds(world):
    _, res, _ = world
    assert TA.job_threshold(res / JOBS2["labram"][0]) == pytest.approx(0.95)
    assert TA.job_threshold(res / JOBS2["labram"][1]) == pytest.approx(0.9)


def test_gather_only_writes_no_number(world, tmp_path):
    data, res, jl = world
    out = tmp_path / "g"
    r = TA.run([res], data, out, jobs_csv=jl, commit=COMMIT)
    assert sorted(p.name for p in out.iterdir()) == ["gather_report.json", "gather_report.md"]
    s = r["gather"]["summary"]
    assert s["n_jobs"] == 4 and s["n_t4_patients"] == 8 and s["n_t4_in_package"] == 9 and s["n_units"] == 2
    assert s["n_t4_patients_by_group"] == {"nigeria": 4, "guinea_bissau": 4} and s["t4_without_windows"] == [1]
    txt = (out / "gather_report.md").read_text() + (out / "gather_report.json").read_text()
    assert "auc" not in txt.lower() and "0.75" not in txt


def test_gather_reads_no_t4_label_or_probability(world, tmp_path):
    data, res, jl = world
    for ids in JOBS2.values():
        for jid in ids:
            p = res / jid / "oof_predictions.csv"
            pd.read_csv(p).assign(label="unreadable", prob="unreadable").to_csv(p, index=False)
    TA.run([res], data, tmp_path / "g", jobs_csv=jl)


def test_scores_against_hand_values(world, tmp_path):
    data, res, jl = world
    r = TA.run([res], data, tmp_path / "s", jobs_csv=jl, commit=COMMIT, scores=True, n_boot=200)["result"]
    sc = r["scores"].set_index(["model", "subset"])
    want = {("labram", "nigeria"): (0.75, 0.5, 0.5, 0.5), ("labram", "guinea_bissau"): (0.75, 0.75, 0.5, 1.0),
            ("labram", "both"): (13 / 16, 0.625, 0.5, 0.75),
            ("labram_ms", "nigeria"): (1.0, 0.75, 0.5, 1.0), ("labram_ms", "guinea_bissau"): (1.0, 0.75, 0.5, 1.0),
            ("labram_ms", "both"): (1.0, 0.75, 0.5, 1.0)}
    # labram at 0.925: flagged n1 0.95, n3 0.93 (other), g1 0.99; labram_ms: n1 and g1 only
    for key, (auc, bal, sens, spec) in want.items():
        row = sc.loc[key]
        assert row.auc == pytest.approx(auc) and row.bal_acc == pytest.approx(bal)
        assert row.sens == pytest.approx(sens) and row.spec == pytest.approx(spec), key
        assert row.threshold == pytest.approx(0.925) and row.auc_lo <= row.auc + 1e-12 <= row.auc_hi + 2e-12
    assert sc.loc[("labram", "both"), "n"] == 8 and sc.loc[("labram", "nigeria"), "n_epilepsy"] == 2
    pair = r["pair"].set_index("subset")
    assert pair.loc["both", "diff"] == pytest.approx(1 - 13 / 16)
    assert pair.loc["nigeria", "diff"] == pytest.approx(0.25) and pair.loc["guinea_bissau", "diff"] == pytest.approx(0.25)
    assert set(pair.columns) == {"a", "b", "n", "n_epilepsy", "n_other", "diff", "lo", "hi", "n_boot"}   # no p
    assert r["thresholds"]["labram"]["mean"] == pytest.approx(0.925)
    out = tmp_path / "s"
    assert {"t4_scores.csv", "t4_pair.csv", "t4_report.md", "t4_analysis.json"} <= {p.name for p in out.iterdir()}


def test_each_patient_scored_on_what_it_has(world, tmp_path):
    data, res, jl = world
    p = res / JOBS2["labram"][0] / "oof_predictions.csv"
    df = pd.read_csv(p)
    df.loc[df.pid == "n3", "prob"] = np.nan                  # job 0 has no value for n3: the mean is job 1's
    df.to_csv(p, index=False)
    g = TA.gather([res], data, jl)
    pr, thr, _ = TA.model_predictions(g, "labram")
    row = pr.set_index("pid").loc["n3"]
    assert row.prob == pytest.approx(0.93 - 0.01) and row.n_jobs == 1 and thr == pytest.approx(0.925)


def _plant(world, what):
    data, res, jl = world
    a, b = JOBS2["labram"]
    if what == "non_t4_folder":
        (res / "conf_labram_A_r0_f0_s0_pre").mkdir()
    elif what == "non_t4_in_list":
        pd.DataFrame({"job_id": [a, "conf_labram_A_r0_f0_s0_pre"]}).to_csv(jl, index=False)
    elif what == "missing":
        shutil.rmtree(res / b)
    elif what == "mixed_commits":
        r = json.loads((res / b / "results.json").read_text())
        r["code"]["commit"] = "b" * 40
        (res / b / "results.json").write_text(json.dumps(r))
    elif what == "split_unit":
        ms = res / JOBS2["labram_ms"][0] / "results.json"
        r = json.loads(ms.read_text())
        r["machine"] = "PC2"
        ms.write_text(json.dumps(r))
    elif what == "dirty":
        r = json.loads((res / a / "results.json").read_text())
        r["code"]["dirty"] = True
        (res / a / "results.json").write_text(json.dumps(r))
    elif what == "t1_rows":
        p = res / a / "oof_predictions.csv"
        df = pd.read_csv(p)
        pd.concat([df, df.head(1).assign(test="T1", pid="v00")]).to_csv(p, index=False)
    elif what == "other_t4_set":
        p = res / a / "oof_predictions.csv"
        pd.read_csv(p).iloc[1:].to_csv(p, index=False)
    elif what == "wrong_maps":
        p = res / JOBS2["labram_ms"][1] / "results.json"
        r = json.loads(p.read_text())
        r["maps"]["sha256_10"] = "0" * 64
        p.write_text(json.dumps(r))
    elif what == "wrong_match":
        r = json.loads((res / a / "results.json").read_text())
        r["t4"]["matching_job"] = "conf_labram_A_r0_f0_s0_scratch"
        (res / a / "results.json").write_text(json.dumps(r))
    elif what == "not_done":
        r = json.loads((res / a / "results.json").read_text())
        r["status"] = "failed"
        (res / a / "results.json").write_text(json.dumps(r))
    elif what == "duplicate":
        shutil.copytree(res / a, res.parent / "res2" / a)
    elif what == "extra_job":
        shutil.copytree(res / a, res / "t4_labram_A_r0_f1_s0_pre")
    return [res] + ([res.parent / "res2"] if what == "duplicate" else [])


@pytest.mark.parametrize("what", ["non_t4_folder", "non_t4_in_list", "missing", "mixed_commits", "split_unit",
                                  "dirty", "t1_rows", "other_t4_set", "wrong_maps", "wrong_match", "not_done",
                                  "duplicate", "extra_job"])
def test_refusals(world, tmp_path, what):
    data, _, jl = world
    folders = _plant(world, what)
    out = tmp_path / "o"
    with pytest.raises(TA.Refused):
        TA.run(folders, data, out, jobs_csv=jl, scores=True, n_boot=50)
    assert not out.exists()


def test_required_commit_and_new_folder(world, tmp_path):
    data, res, jl = world
    with pytest.raises(TA.Refused, match="not the required"):
        TA.run([res], data, tmp_path / "o", jobs_csv=jl, commit="c" * 40)
    (tmp_path / "exists").mkdir()
    with pytest.raises(TA.Refused, match="exists"):
        TA.run([res], data, tmp_path / "exists", jobs_csv=jl)


def test_rerun_replaces_the_original(world, tmp_path):
    data, res, jl = world
    a = JOBS2["labram"][0]
    shutil.copytree(res / a, res / f"{a}_rerun1")
    r = json.loads((res / a / "results.json").read_text())
    r["status"] = "failed"
    (res / a / "results.json").write_text(json.dumps(r))
    g = TA.gather([res], data, jl)
    assert g["summary"]["superseded_by_rerun"] == [a] and g["jobs"][a]["folder"].endswith("_rerun1")


def test_default_job_list_is_the_125():
    assert len(TA.expected_jobs()) == 125


def test_make_job_list_takes_only_the_t4_versions():
    d = J.make_job_list("t4", ["spectral_gbm"], ["A"], [0], [0, 1], (0,), arms=("scratch",))
    assert d.job_id.tolist() == ["t4_spectral_gbm_A_r0_f0_s0_scratch", "t4_spectral_gbm_A_r0_f1_s0_scratch"]
    for bad in [dict(models=["eegnet"], runs=["A"], arms=("scratch",)), dict(models=["shallow"], runs=["B"],
                arms=("scratch",)), dict(models=["labram"], runs=["A"], arms=("pre", "scratch"))]:
        with pytest.raises(ValueError):
            J.make_job_list("t4", bad["models"], bad["runs"], [0], [0], (0,), arms=bad["arms"])
    with pytest.raises(ValueError):
        J.make_job_list("t4", ["shallow"], ["A"], [1], [0], (0,), arms=("scratch",))


def test_t4_list_cli_and_completeness_merge(t4_jobs, tmp_path):
    from experiments.epilepsy import merge as M
    J.main(["--t4-list", str(tmp_path / "pc1.csv"), "--machine", "PC1"])
    pc1 = pd.read_csv(tmp_path / "pc1.csv")
    assert len(pc1) == 50 and set(pc1.model) == {"labram", "labram_ms"} and list(pc1.columns) == J.JOB_COLS
    # a completeness merge (no scores) of t4 folders: --final, the job list of the folder -> 0 problems
    jl = J.t4_job_list()
    jl[jl.job_id.isin(FIVE.values())].to_csv(tmp_path / "five.csv", index=False)
    m = M.merge([t4_jobs], tmp_path / "five.csv", final=True)
    assert len(m.entries) == 5 and m.problems == []
    assert {p.check for p in M.merge([t4_jobs], tmp_path / "five.csv").problems} == {"t4_early"}
