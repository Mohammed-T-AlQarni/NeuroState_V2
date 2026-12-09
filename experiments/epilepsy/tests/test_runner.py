"""PC3/01: jobs.py, progress.py, run_job.py on the fake package (stub training code from _runner_stub.py)."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.epilepsy import jobs as J
from experiments.epilepsy import run_job as R
from experiments.epilepsy.fake_data import write_package
from experiments.epilepsy.progress import Progress

import _runner_stub as STUB

REPO = Path(__file__).resolve().parents[3]
TESTS = Path(__file__).resolve().parent


@pytest.fixture(scope="session")
def pkg(tmp_path_factory):
    root = tmp_path_factory.mktemp("fakepkg") / "data"
    write_package(root, seed=0)
    J.write_lock(root / "splits")
    return root


def small_copy(pkg, dst):
    """labels, PACKAGE_INFO and splits only (enough for lock and assembly checks)."""
    dst.mkdir(parents=True)
    for f in ("labels.csv", "PACKAGE_INFO.json"):
        shutil.copy(pkg / f, dst / f)
    shutil.copytree(pkg / "splits", dst / "splits")
    return dst


def child_env(tmp_path, **extra):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO), str(TESTS)])
    env["NS_CKPT"] = str(tmp_path / "ckpt")
    env["PYTHONWARNINGS"] = "ignore"
    env.update(extra)
    return env


def cli(args, tmp_path, **extra):
    return subprocess.run([sys.executable, "-m", "experiments.epilepsy.run_job", *args, "--quiet"], cwd=REPO,
                          env=child_env(tmp_path, **extra), capture_output=True, text=True, timeout=600)


# ------------------------------------------------------------------------------------------ job IDs

VALID = ["scr_eegnet_C_r0_f3_s0_pre", "conf_labram_C_r2_f1_s4_scratch", "l0_microstates_lr_B_r1_f2", "s1_eegnet_s3",
         "scr_deep4_A_r0_f4_s0_scratch_rerun1", "t4_hybrid_B_r0_f0_s2_scratch", "l0_spectral_gbm_A_r0_f0_rerun2",
         "s1_cbramod_s0"]
INVALID = ["", "scr_eegnet_C_r0_f3_s0", "scr_eegnet_D_r0_f3_s0_pre", "scr_eegnet_C_r3_f0_s0_pre",
           "scr_eegnet_C_r0_f5_s0_pre", "scr_eegnet_C_r0_f0_s5_pre", "scr_eegnet_C_r0_f0_s0_both",
           "scr_resnet_C_r0_f0_s0_pre", "conf_eegnet_C_r01_f0_s0_pre", "l0_eegnet_A_r0_f0",
           "l0_spectral_lr_A_r0_f0_s0_pre", "s1_spectral_lr_s0", "x_eegnet_C_r0_f0_s0_pre",
           "scr_eegnet_C_r0_f0_s0_pre_rerun0", "scr_eegnet_C_r0_f0_s0_pre ", "SCR_eegnet_C_r0_f0_s0_pre",
           "scr_late_fusion_C_r0_f0_s0_pre"]


@pytest.mark.parametrize("text", VALID)
def test_job_id_round_trip(text):
    job = J.parse_job_id(text)
    assert job.id == text and J.build_job_id(job) == text


@pytest.mark.parametrize("text", INVALID)
def test_job_id_rejected(text):
    with pytest.raises(J.JobIdError):
        J.parse_job_id(text)


def test_every_generated_job_round_trips():
    n = 0
    for rnd in J.ROUNDS:
        if rnd == "t4":                  # t4: only the five versions of DECISIONS 10 Dec (tests/test_t4.py)
            continue
        for m in J.DEEP_MODELS:
            for run in J.RUNS:
                for r in range(3):
                    for f in range(5):
                        for s in range(5):
                            for arm in J.ARMS:
                                j = J.Job(rnd, m, run, r, f, s, arm)
                                assert J.parse_job_id(J.build_job_id(j)) == j
                                n += 1
    assert n == 2 * 7 * 3 * 3 * 5 * 5 * 2
    for jid in J.t4_job_list().job_id:
        assert J.build_job_id(J.parse_job_id(jid)) == jid


def test_job_reads_like_the_stand_in_dict():
    # PC4's level0/ and checks/ were written against tests/_jobs_local.py, which returns a dict.
    j = J.parse_job_id("l0_microstates_lr_B_r1_f2")
    assert (j["model"], j["run"], j["repeat"], j["fold"], j["seed"]) == ("microstates_lr", "B", 1, 2, None)
    assert j["job_id"] == "l0_microstates_lr_B_r1_f2" and j.get("arm") is None and j.get("nope", 7) == 7
    d = J.parse_job_id("scr_eegnet_C_r0_f3_s0_pre")
    assert d["arm"] == "pre" and {k: d[k] for k in ("round", "model")} == {"round": "scr", "model": "eegnet"}
    assert set(d.keys()) == set(J.JOB_KEYS)
    with pytest.raises(KeyError):
        d["net_seed"]  # only the stand-in's keys; properties stay attributes
    with pytest.raises(Exception):
        d.model = "deep4"  # still frozen


def test_assembly_iterates_like_the_stand_in_dict(pkg):
    a = J.assemble("l0_spectral_lr_A_r0_f1", pkg)
    assert [k for k, _ in a.items()] == a.keys() == ["fit", "val", "t1", "t2", "t3"]
    assert all(v is a[k] for k, v in zip(a.keys(), a.values()))
    labels = J.Package(pkg).label
    for s in a.values():
        assert all(s.label_str(p) == labels[p] for p in s.pids)
        assert all((s.label_str(p) == "epilepsy") == bool(s.label(p)) for p in s.pids)
    sub = a.fit.subset(a.fit.pids[:3])
    assert [sub.label_str(p) for p in sub.pids] == [labels[p] for p in a.fit.pids[:3]]


@pytest.mark.parametrize("text", ["scr_labram_A_r0_f0_s0_rand", "scr_cbramod_C_r0_f4_s0_rand",
                                  "scr_labram_B_r0_f2_s0_rand_rerun1"])
def test_rand_arm_accepted_for_foundation_models_in_screening(text):
    j = J.parse_job_id(text)
    assert j.arm == "rand" and j.id == text and j.unit == f"scr_r{j.repeat}_f{j.fold}_s{j.seed}"


@pytest.mark.parametrize("text", ["conf_labram_A_r0_f0_s0_rand", "t4_labram_A_r0_f0_s0_rand",
                                  "scr_eegnet_A_r0_f0_s0_rand", "scr_hybrid_C_r0_f0_s0_rand",
                                  "conf_cbramod_C_r2_f4_s4_rand"])
def test_rand_arm_refused_elsewhere(text):
    with pytest.raises(J.JobIdError):
        J.parse_job_id(text)
    with pytest.raises(J.JobIdError):
        J.build_job_id(J.Job(*text.split("_")[:2], text.split("_")[2], 0, 0, 0, "rand"))


def test_screening_job_list_adds_rand_for_the_foundation_model_only(tmp_path):
    df = J.make_job_list("scr", ["eegnet", "labram"], "AC", [0], range(5), [0], J.ARMS, None, None)
    rand = df[df.arm == "rand"]
    assert set(rand.model) == {"labram"} and len(rand) == 2 * 5
    assert (df.groupby("unit").size() == 2 * 2 + 2 * 3).all()   # eegnet 2 runs x 2 arms, labram 2 runs x 3 arms
    conf = J.make_job_list("conf", ["labram"], "A", [0], range(5), [0], J.ARMS + ("rand",), None, None)
    assert "rand" not in set(conf.arm)


@pytest.mark.parametrize("model", ["eegnet", "deep4", "shallow", "hybrid", "seqcnn"])
def test_cfg_is_accepted_by_pc2_train(model):
    # Found in PC3/02: build_cfg added n_chans, which PC2's train.make_cfg refuses; the stub trainer hid it.
    from experiments.epilepsy import train as T
    job = J.parse_job_id(f"scr_{model}_C_r0_f0_s0_scratch")
    T.make_cfg(R.build_cfg(job, T, "cpu"))


def _copy_pkg(pkg, tmp_path):
    dst = tmp_path / "pkg"
    shutil.copytree(pkg, dst)
    for p in dst.rglob("*"):
        if p.is_file():
            p.chmod(0o666)
    return dst


def test_fit_patients_without_windows_are_dropped_and_counted(pkg, tmp_path):
    dst = _copy_pkg(pkg, tmp_path)
    full = J.assemble("scr_eegnet_C_r0_f0_s0_scratch", dst)
    extra = J.Package(dst).split("run_C_extra").pid.tolist()
    gone = [p for p in extra if p in set(full.fit.pids)][:2]
    for p in gone:
        full.fit.path(p).unlink()
    a = J.assemble("scr_eegnet_C_r0_f0_s0_scratch", J.Package(dst, verify=False))
    assert a.extra["fit_without_windows"] == 2 and len(a.fit) == len(full.fit) - 2
    assert not set(gone) & set(a.fit.pids)
    assert J.assemble("scr_eegnet_A_r0_f0_s0_scratch", J.Package(dst, verify=False)).extra["fit_without_windows"] == 0


def test_test_patient_without_windows_stops_the_job(pkg, tmp_path):
    dst = _copy_pkg(pkg, tmp_path)
    a = J.assemble("scr_eegnet_A_r0_f0_s0_scratch", dst)
    a.t1.path(a.t1.pids[0]).unlink()
    with pytest.raises(J.MissingWindowsError):
        J.assemble("scr_eegnet_A_r0_f0_s0_scratch", J.Package(dst, verify=False))


def test_fold_maps_takes_the_maps_from_pc4_tuple(pkg, tmp_path):
    asm = J.assemble("scr_hybrid_C_r0_f1_s0_scratch", pkg)
    maps4 = np.arange(4 * 19, dtype=np.float32).reshape(4, 19)
    got = J.fold_maps("scr_hybrid_C_r0_f1_s0_scratch", asm.fit,
                      fitter=lambda s, seed: (maps4, 0.7, list(s.pids)), cache_dir=tmp_path)
    assert got.shape == (4, 19) and np.array_equal(got, maps4)


@pytest.mark.parametrize("model", ["eegnet", "deep4", "labram", "cbramod"])
def test_cfg_is_32_bit_for_every_model(model):
    job = J.parse_job_id(f"scr_{model}_A_r0_f0_s0_scratch")
    cfg = R.build_cfg(job, train=None, device="cpu")
    assert cfg["amp"] is False and "amp_dtype" not in cfg


def test_seeds_and_units():
    j = J.parse_job_id("conf_eegnet_B_r2_f3_s4_pre")
    assert j.fold_seed == 203 and j.net_seed == 4203 and j.unit == "conf_r2_f3_s4"
    assert J.parse_job_id("s1_eegnet_s3").net_seed == 3000
    assert J.parse_job_id("scr_hybrid_A_r0_f4_s0_scratch").level == 2
    assert J.parse_job_id("t4_shallow_A_r0_f4_s0_scratch").windows_folder == "windows10"


# ------------------------------------------------------------------------------------------ lock and assembly

def test_assembly_runs_A_B_C(pkg):
    splits = {p.stem: pd.read_csv(p) for p in (pkg / "splits").glob("*.csv")}
    for run in "ABC":
        for f in range(5):
            a = J.assemble(f"scr_eegnet_{run}_r0_f{f}_s0_scratch", pkg)
            t1 = splits["t1_r0"]
            val = set(splits[f"t1_r0_f{f}_val"].pid)
            assert set(a.t1.pids) == set(t1.pid[t1.fold == f])
            assert set(a.val.pids) == val
            n_fit = (t1.fold != f).sum() - len(val)
            extra = {"A": 0, "B": len(splits["run_B_extra"]), "C": len(splits["run_C_extra"])}[run]
            assert len(a.fit) == n_fit + extra
            tests = set(a.t1.pids) | set(a.t2.pids) | set(a.t3.pids)
            assert not tests & set(a.fit.pids) and not tests & set(a.val.pids) and not val & set(a.fit.pids)
            assert set(a.t2.pids) == set(splits["t2"].pid)
            t3 = set(splits["t3_heldout"].pid) | (set(splits["t3_tuep"].pid) & set(a.t1.pids))
            assert set(a.t3.pids) == t3
            assert all(a.fit.label(p) == int(a.fit.group(p) in ("tuep_epi", "tueg_y", "tusz_y")) for p in a.fit.pids)
            if run == "A":
                assert set(a.fit.group(p) for p in a.fit.pids) <= {"tuep_epi", "tuep_ctrl"}
            if run == "C":
                assert "tuab_train" in {a.fit.group(p) for p in a.fit.pids}
    # fake package sizes: 24 TUEP, 5 folds -> about 19 in training folds; B adds 10 epilepsy, C also 10 normals
    a = J.assemble("scr_eegnet_C_r0_f0_s0_scratch", pkg)
    assert a.counts()["t2"]["n"] == 4 and a.counts()["t3"]["n"] >= 2


def test_lock_catches_changed_split(pkg, tmp_path):
    d = small_copy(pkg, tmp_path / "pkg")
    J.verify_split_lock(d)
    extra = d / "splits" / "run_B_extra.csv"
    t1 = pd.read_csv(d / "splits" / "t1_r0.csv")
    leak = t1.pid[t1.fold == 0].iloc[0]                       # a T1 test patient of fold 0
    with open(extra, "a") as fh:
        fh.write(f"{leak},epilepsy\n")
    with pytest.raises(J.LockError, match="changed since the lock"):
        J.verify_split_lock(d)
    with pytest.raises(J.LockError):
        J.assemble("scr_eegnet_B_r0_f0_s0_scratch", d)
    # even if somebody re-locks the leaked file, the assembly check refuses it
    (d / "splits" / "LOCK.sha256").unlink()
    J.write_lock(d / "splits")
    with pytest.raises(J.LeakError):
        J.assemble("scr_eegnet_B_r0_f0_s0_scratch", d)


def test_lock_missing_or_unlisted_file(pkg, tmp_path):
    d = small_copy(pkg, tmp_path / "pkg")
    (d / "splits" / "extra.csv").write_text("pid\n")
    with pytest.raises(J.LockError, match="not in LOCK"):
        J.verify_split_lock(d)
    (d / "splits" / "extra.csv").unlink()
    (d / "splits" / "LOCK.sha256").unlink()
    with pytest.raises(J.LockError, match="missing"):
        J.verify_split_lock(d)


def test_real_package_needs_the_locked_lock_hash(pkg, tmp_path):
    d = small_copy(pkg, tmp_path / "pkg")
    info = json.loads((d / "PACKAGE_INFO.json").read_text())
    info["fake"] = False
    (d / "PACKAGE_INFO.json").write_text(json.dumps(info))
    with pytest.raises(J.LockError, match="not the locked version"):
        J.verify_split_lock(d)
    J.verify_split_lock(d, expected_lock_sha=J.sha256(d / "splits" / "LOCK.sha256"))


# ------------------------------------------------------------------------------------------ PatientSet

def test_patientset_reads_like_np_load(pkg):
    a = J.assemble("scr_eegnet_C_r0_f1_s0_scratch", pkg)
    s = a.fit
    rng = np.random.default_rng(0)
    for pid in s.pids[:6]:
        z = np.load(s.path(pid))
        assert isinstance(s._arrays(pid)["x"], np.memmap)
        for band in ("x", "x_ms"):
            w = s.windows(pid, band)
            assert w.dtype == np.float32
            np.testing.assert_array_equal(w, z[band].astype(np.float32))
            idx = rng.integers(0, len(z["start_s"]), 25)            # random order, repeats
            np.testing.assert_array_equal(s.windows_at(pid, idx, band), z[band][idx].astype(np.float32))
        assert s.n_windows(pid) == len(z["start_s"])
        np.testing.assert_array_equal(s.start_s(pid), z["start_s"])
    with pytest.raises(IndexError):
        s.windows_at(s.pids[0], [10_000])
    with pytest.raises(ValueError):
        s.windows(s.pids[0], "y")


def test_windows_at_reads_contiguous_blocks(pkg):
    s = J.assemble("scr_eegnet_A_r0_f0_s0_scratch", pkg).fit
    pid = s.pids[0]
    s.coalesce_gap = 0
    s.windows_at(pid, [9, 3, 4, 5, 20, 21], "x")
    assert s.read_stats["blocks"] == 3 and s.read_stats["windows_read"] == 6
    s.coalesce_gap = 64                                       # gaps read through: one block
    before = dict(s.read_stats)
    s.windows_at(pid, [9, 3, 4, 5, 20, 21], "x")
    assert s.read_stats["blocks"] - before["blocks"] == 1
    assert s.read_stats["windows_read"] - before["windows_read"] == 19


@pytest.mark.parametrize("gap", [0, 3, 64])
def test_file_read_mode_gives_the_same_windows(pkg, gap):
    a = J.assemble("scr_eegnet_B_r0_f1_s0_scratch", pkg)
    m = a.fit
    f = a.fit.subset(a.fit.pids)
    f.read_mode, f.coalesce_gap, m.coalesce_gap = "file", gap, gap
    rng = np.random.default_rng(gap)
    for pid in m.pids[:8]:
        idx = rng.integers(0, m.n_windows(pid), 30)
        for band in ("x", "x_ms"):
            np.testing.assert_array_equal(f.windows_at(pid, idx, band), m.windows_at(pid, idx, band))
            np.testing.assert_array_equal(f.windows(pid, band), m.windows(pid, band))
    v = f.first_minutes(1)
    assert v.read_mode == "file"
    np.testing.assert_array_equal(v.windows(m.pids[0]), m.windows(m.pids[0])[:15])
    with pytest.raises(ValueError):
        J.PatientSet([], [], [], pkg, read_mode="disk")


def test_first_minutes_view_and_file_order(pkg):
    s = J.assemble("scr_eegnet_C_r0_f0_s0_scratch", pkg).fit
    v = s.first_minutes(1)
    pid = s.pids[0]
    assert v.n_windows(pid) == 15 and v.windows(pid).shape[0] == 15
    np.testing.assert_array_equal(v.windows(pid), s.windows(pid)[:15])
    assert s.first_minutes(10).n_windows(pid) == s.n_windows(pid)         # fewer windows than 10 minutes: all
    with pytest.raises(IndexError):
        v.windows_at(pid, [15])
    order = s.file_order()
    assert order == sorted(s.pids, key=lambda p: (s.group(p), p))
    got = [p for p, _ in s.iter_windows("x", chunk=7)]
    assert got == order


def test_preload_same_values_and_budget(pkg):
    a = J.assemble("scr_hybrid_B_r0_f2_s0_scratch", pkg)
    ref = {p: a.fit.windows(p, "x_ms") for p in a.fit.pids[:5]}
    need = a.fit.bytes_needed(("x", "x_ms"))
    assert need > 0
    assert J.preload_sets([a.fit], ("x", "x_ms"), ram_budget=need - 1) is False and not a.fit.preloaded
    assert J.preload_sets([a.fit], ("x", "x_ms"), ram_budget=need) is True and a.fit.preloaded
    for p, w in ref.items():
        assert a.fit._ram[p]["x_ms"].dtype == np.float16                   # kept as float16, float32 per call
        np.testing.assert_array_equal(a.fit.windows(p, "x_ms"), w)
        np.testing.assert_array_equal(a.fit.windows_at(p, [3, 1], "x_ms"), w[[3, 1]])
    assert J.default_ram_budget() <= 0.5 * __import__("psutil").virtual_memory().total


# ------------------------------------------------------------------------------------------ job list

def test_make_job_list(tmp_path):
    units = [f"scr_r0_f{f}_s0" for f in (4, 0, 1, 2, 3)]
    assign = {u: m for u, m in zip(units, ["PC3", "PC2", "PC2", "PC5", "pool"])}
    out = tmp_path / "jobs.csv"
    df = J.make_job_list("scr", ["eegnet", "hybrid"], "ABC", [0], range(5), [0], J.ARMS, assign, out)
    assert len(df) == 5 * 2 * 3 * 2 and list(df.columns) == J.JOB_COLS
    assert df.unit.iloc[0] == "scr_r0_f4_s0" and (df.machine.iloc[:12] == "PC3").all()
    assert pd.read_csv(out).job_id.tolist() == df.job_id.tolist()
    assert all(J.parse_job_id(j).unit == u for j, u in zip(df.job_id, df.unit))
    first_unit_rows = df.index[df.unit == df.unit.iloc[0]]
    assert list(first_unit_rows) == list(range(12))                      # all versions of a unit together
    with pytest.raises(ValueError, match="no machine"):
        J.make_job_list("scr", ["eegnet"], "A", [0], range(5), [0], J.ARMS, {"scr_r0_f4_s0": "PC3"})
    a = tmp_path / "assign.csv"
    a.write_text("unit,machine\n" + "".join(f"{u},{m}\n" for u, m in assign.items()))
    assert J.make_job_list("scr", ["eegnet"], "A", [0], range(5), [0], J.ARMS, a).machine.iloc[0] == "PC3"


# ------------------------------------------------------------------------------------------ progress

def test_progress_round_trip_rng_and_fallback(tmp_path):
    import torch
    p = Progress(tmp_path / "job" / "progress.pt")
    assert p.load() is None
    torch.manual_seed(5)
    np.random.seed(5)
    p.save({"epoch": 1, "w": torch.ones(3)})
    torch.rand(2), np.random.rand(2)
    p.save({"epoch": 2, "w": torch.full((3,), 2.0)})
    after = (torch.rand(2), np.random.rand(2))                           # draws right after the second save
    torch.rand(5), np.random.rand(5)
    st = p.load(restore_rng=True)
    assert st["epoch"] == 2 and torch.equal(st["w"], torch.full((3,), 2.0))
    np.testing.assert_array_equal(torch.rand(2).numpy(), after[0].numpy())   # RNG back to the time of the save
    np.testing.assert_array_equal(np.random.rand(2), after[1])
    # broken main file (crash mid-write of another tool / disk error): the previous resume point is used
    p.path.write_bytes(b"garbage")
    assert p.load()["epoch"] == 1
    assert not list(p.path.parent.glob("*.tmp*"))


# ------------------------------------------------------------------------------------------ run_job end to end

def test_run_job_end_to_end_skip_and_no_codes(pkg, tmp_path):
    res = tmp_path / "res"
    jid = "scr_eegnet_C_r0_f2_s0_scratch"
    r = cli(["--job", jid, "--data", str(pkg), "--results", str(res), "--train-module", "_runner_stub",
             "--machine", "PC3"], tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    out = res / jid
    for f in ("results.json", "fold_metrics.csv", "oof_predictions.csv", "val_predictions.csv", "log.txt",
              "progress.pt"):
        assert (out / f).is_file(), f
    assert not (out / ".running").exists()
    res_json = json.loads((out / "results.json").read_text())
    for k in ("job_id", "cfg", "seeds", "code", "machine", "environment", "minutes", "split_lock_sha256"):
        assert k in res_json
    assert res_json["status"] == "done" and res_json["seeds"]["net_seed"] == 2
    for k in ("gpu", "driver", "cuda", "torch", "python"):
        assert k in res_json["environment"]
    text = (out / "results.json").read_text() + (out / "fold_metrics.csv").read_text() + (out / "log.txt").read_text()
    assert "fake0" not in text                                           # no patient codes outside the oof files
    oof = pd.read_csv(out / "oof_predictions.csv")
    assert list(oof.columns) == R.OOF_COLS
    a = J.assemble(jid, pkg)
    assert (oof.test == "T1").sum() == len(a.t1) and (oof.test == "T2").sum() == len(a.t2)
    assert (oof.test == "T3").sum() == len(a.t3)
    assert oof[R.PROB_COLS].notna().all().all() and oof.prob.between(0, 1).all()
    fm = pd.read_csv(out / "fold_metrics.csv")
    assert set(fm.test) == {"val", "T1", "T2", "T3"} and set(fm.score) == set(R.PROB_COLS)
    assert "auc" not in (out / "log.txt").read_text()                    # no metrics printed (rule 14a)
    # second run: skipped, nothing rewritten
    mtime = (out / "results.json").stat().st_mtime_ns
    r2 = cli(["--job", jid, "--data", str(pkg), "--results", str(res), "--train-module", "_runner_stub"], tmp_path)
    assert r2.returncode == 0 and (out / "results.json").stat().st_mtime_ns == mtime


def test_crash_and_resume_gives_the_same_result(pkg, tmp_path):
    jid = "scr_shallow_B_r0_f1_s0_scratch"
    args = ["--job", jid, "--data", str(pkg), "--train-module", "_runner_stub", "--cfg", "max_epochs=5"]
    ref = cli(args + ["--results", str(tmp_path / "ref")], tmp_path)
    assert ref.returncode == 0, ref.stderr
    crash = cli(args + ["--results", str(tmp_path / "res")], tmp_path, NS_STUB_CRASH_AFTER_EPOCH="2")
    out = tmp_path / "res" / jid
    assert crash.returncode == 3 and (out / "progress.pt").is_file() and not (out / "results.json").exists()
    assert (out / ".running").exists()                                   # left by the dead process: stale
    again = cli(args + ["--results", str(tmp_path / "res")], tmp_path)
    assert again.returncode == 0, again.stdout + again.stderr
    assert json.loads((out / "results.json").read_text())["resumed"] is True
    a = pd.read_csv(tmp_path / "ref" / jid / "oof_predictions.csv")
    b = pd.read_csv(out / "oof_predictions.csv")
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_parallel_jobs_and_refusals(pkg, tmp_path):
    ids = ["scr_eegnet_A_r0_f4_s0_scratch", "scr_eegnet_B_r0_f4_s0_scratch", "scr_eegnet_C_r0_f4_s0_scratch",
           "l0_spectral_lr_A_r0_f4"]
    jl = tmp_path / "jobs.csv"
    pd.DataFrame({"job_id": ids, "unit": ["scr_r0_f4_s0"] * 3 + ["l0_r0_f4"],
                  "machine": ["PC3", "PC3", "PC3", "PC3"]}).to_csv(jl, index=False)
    r = cli(["--jobs", str(jl), "--machine", "PC3", "--parallel", "2", "--data", str(pkg), "--results",
             str(tmp_path / "par"), "--train-module", "_runner_stub"], tmp_path)
    assert r.returncode == 1                                             # the l0 job is refused
    assert "l0_spectral_lr_A_r0_f4" in r.stdout
    for jid in ids[:3]:
        assert json.loads((tmp_path / "par" / jid / "results.json").read_text())["status"] == "done"
    # the same job serially gives byte-identical predictions
    s = cli(["--job", ids[1], "--data", str(pkg), "--results", str(tmp_path / "ser"), "--train-module",
             "_runner_stub"], tmp_path)
    assert s.returncode == 0
    assert (tmp_path / "par" / ids[1] / "oof_predictions.csv").read_bytes() == \
        (tmp_path / "ser" / ids[1] / "oof_predictions.csv").read_bytes()
    # t4 deep jobs run since PC4/23; the Level 0 t4 job is PC4's (level0/run_l0.py) and refused here
    assert R.run_one("t4_spectral_gbm_A_r0_f0_s0_scratch", pkg, tmp_path / "x", "_runner_stub", quiet=True) == "refused"


# ------------------------------------------------------------------ stage 1 through the runner (PC3/03, 3 Dec)

S1_CFG = {"max_epochs": 1, "patience": 99, "batch": 16}


def _s1_cfg(tmp_path):
    return {**S1_CFG, "ms_cache": str(tmp_path / "ms_cache")}


def test_stage1_job_runs_through_the_runner(pkg, tmp_path, monkeypatch):
    monkeypatch.setenv("NS_CKPT", str(tmp_path / "ckpt"))   # never the PC's real checkpoint folder
    res = tmp_path / "res"
    dev = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    assert R.run_one("s1_eegnet_s0", str(pkg), str(res), device=dev, machine="PC3", cfg_overrides=_s1_cfg(tmp_path),
                     quiet=True) == "done"
    out = json.loads((res / "s1_eegnet_s0" / "results.json").read_text())
    assert out["status"] == "done" and out["round"] == "s1" and out["machine"] == "PC3"
    assert out["code"]["commit"] != "unknown"
    assert (tmp_path / "ckpt" / "s1_eegnet_s0.pt").is_file()
    assert not (res / "s1_eegnet_s0" / ".running").exists()
    # finished: skipped, never overwritten
    before = (res / "s1_eegnet_s0" / "results.json").read_bytes()
    assert R.run_one("s1_eegnet_s0", str(pkg), str(res), device=dev, cfg_overrides=_s1_cfg(tmp_path),
                     quiet=True) == "skipped"
    assert (res / "s1_eegnet_s0" / "results.json").read_bytes() == before


def test_stage1_job_held_by_another_machine_is_busy(pkg, tmp_path, monkeypatch):
    monkeypatch.setenv("NS_CKPT", str(tmp_path / "ckpt"))
    out = tmp_path / "res" / "s1_eegnet_s1"
    out.mkdir(parents=True)
    (out / ".running").write_text(json.dumps({"pid": 4242, "host": "PC1-elsewhere", "since": "2026-12-04T10:00:00"}))
    assert R.run_one("s1_eegnet_s1", str(pkg), str(tmp_path / "res"), device="cpu",
                     cfg_overrides=_s1_cfg(tmp_path), quiet=True) == "busy"
    assert not (out / "results.json").exists() and (out / ".running").exists()


def test_stage1_job_from_the_command_line(pkg, tmp_path):
    r = cli(["--job", "s1_eegnet_s0", "--data", str(pkg), "--results", str(tmp_path / "cli"),
             "--cfg", "max_epochs=1", "--cfg", "patience=99", "--cfg", "batch=16",
             "--cfg", f"ms_cache={tmp_path / 'ms_cli'}"], tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert json.loads((tmp_path / "cli" / "s1_eegnet_s0" / "results.json").read_text())["status"] == "done"


# ------------------------------------------------------------------ foundation weights in results.json (5 Dec)

FM_CFG = ["--cfg", "max_epochs=1", "--cfg", "head_epochs=1", "--cfg", "patience=99", "--cfg", "batch=16"]


def _labram_weights_ok():
    try:
        from experiments.epilepsy.models import foundation as F
        p = F.weights_path("labram")
        return p.is_file() and F.sha256_file(p) == F.WEIGHTS["labram"]["sha256"]
    except Exception:
        return False


def _fm_job(pkg, tmp_path, jid, extra_env=None):
    env = {"NS_FM_WEIGHTS": os.environ.get("NS_FM_WEIGHTS") or str(
        Path(os.environ.get("NS_WORKSPACE", tmp_path)) / "epilepsy" / "foundation_weights")}
    env.update(extra_env or {})
    r = cli(["--job", jid, "--data", str(pkg), "--results", str(tmp_path / "res"), *FM_CFG], tmp_path, **env)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return json.loads((tmp_path / "res" / jid / "results.json").read_text())


def test_non_foundation_job_records_foundation_null(pkg, tmp_path):
    assert R.run_one("scr_eegnet_A_r0_f2_s0_scratch", pkg, tmp_path / "res", "_runner_stub", quiet=True) == "done"
    res = json.loads((tmp_path / "res" / "scr_eegnet_A_r0_f2_s0_scratch" / "results.json").read_text())
    assert "foundation" in res and res["foundation"] is None


def test_rand_arm_records_not_pretrained(pkg, tmp_path):
    f = _fm_job(pkg, tmp_path, "scr_labram_A_r0_f0_s0_rand")["foundation"]
    assert f["pretrained"] is False and f["weights_sha256"] is None and f["arm"] == "rand"
    assert f["in_uv"] == 1.0 and f["stage1_checkpoint"] is None


@pytest.mark.skipif(not _labram_weights_ok(), reason="LaBraM weights not on this PC")
def test_scratch_arm_records_the_published_weights(pkg, tmp_path):
    from experiments.epilepsy.models import foundation as F
    f = _fm_job(pkg, tmp_path, "scr_labram_A_r0_f1_s0_scratch")["foundation"]
    assert f["pretrained"] is True and f["weights_file"] == F.WEIGHTS["labram"]["file"]
    assert f["weights_sha256"] == F.WEIGHTS["labram"]["sha256"] and f["stage1_checkpoint"] is None


def test_pre_arm_records_the_stage1_checkpoint(pkg, tmp_path):
    import torch
    from experiments.epilepsy import stage1 as S
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    # a stage 1 LaBraM checkpoint in stage1.save_checkpoint's format (random start: no published weights needed)
    m = S.make_model("labram", fm_pretrained=False)
    start = S.start_weights("labram", m, S.net_seed(0))
    torch.save({"model": m.state_dict(), "maps": None, "info": {"model": "labram", "start_weights": start}},
               ckpt / "s1_labram_s0.pt")
    f = _fm_job(pkg, tmp_path, "scr_labram_A_r0_f3_s0_pre", {"NS_CKPT": str(ckpt)})["foundation"]
    s1 = f["stage1_checkpoint"]
    assert s1["file"] == "s1_labram_s0.pt" and s1["sha256"] == J.sha256(ckpt / "s1_labram_s0.pt")
    assert s1["start_weights"] == json.loads(json.dumps(start, default=str))
    assert f["pretrained"] is False                     # the pre arm starts from stage 1, not the published weights


# ------------------------------------------------------------------ commit without git on the PATH (4 Dec)

def test_code_commit_without_git_reads_dot_git(monkeypatch):
    with_git = R.code_commit()
    if with_git["source"] != "git":
        pytest.skip("git is not available here to compare with")
    monkeypatch.setenv("PATH", "")                     # git hidden from the PATH
    monkeypatch.delenv("NS_GIT", raising=False)
    no_git = R.code_commit()
    assert no_git["commit"] == with_git["commit"] and no_git["commit"] != "unknown"
    assert no_git["branch"] == with_git["branch"] and no_git["source"].startswith(".git")


def test_read_git_head_loose_packed_and_detached(tmp_path):
    g = tmp_path / "repo" / ".git"
    (g / "refs" / "heads").mkdir(parents=True)
    (g / "HEAD").write_text("ref: refs/heads/main\n")
    (g / "refs" / "heads" / "main").write_text("a" * 40 + "\n")
    assert R.read_git_head(tmp_path / "repo") == ("a" * 40, "main")
    (g / "refs" / "heads" / "main").unlink()
    (g / "packed-refs").write_text("# pack-refs with: peeled\n" + "b" * 40 + " refs/heads/main\n")
    assert R.read_git_head(tmp_path / "repo") == ("b" * 40, "main")
    (g / "HEAD").write_text("c" * 40 + "\n")
    assert R.read_git_head(tmp_path / "repo") == ("c" * 40, None)
    assert R.read_git_head(tmp_path / "nothing") == (None, None)


def test_pool_claims_without_git_say_why(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("NS_GIT", raising=False)
    with pytest.raises(RuntimeError, match="pool claims need git"):
        R._git(tmp_path, "status")


def test_pretrained_arm_needs_stage1_checkpoint(pkg, tmp_path, monkeypatch):
    monkeypatch.setenv("NS_CKPT", str(tmp_path / "ckpt"))
    jid = "scr_eegnet_A_r0_f0_s0_pre"
    assert R.run_one(jid, pkg, tmp_path / "res", "_runner_stub", device="cpu", quiet=True) == "failed"
    assert "s1_eegnet_s0.pt" in (tmp_path / "res" / jid / "log.txt").read_text()
    (tmp_path / "ckpt").mkdir()
    (tmp_path / "ckpt" / "s1_eegnet_s0.pt").write_bytes(b"x")
    assert R.run_one(jid, pkg, tmp_path / "res", "_runner_stub", device="cpu", quiet=True) == "done"
    cfg = json.loads((tmp_path / "res" / jid / "results.json").read_text())["cfg"]
    assert cfg["init_ckpt"].endswith("s1_eegnet_s0.pt") and cfg["arm"] == "pre"


def test_hybrid_seqcnn_use_the_study_template(pkg, tmp_path, monkeypatch):
    """5 Dec (PC4/04): hybrid / seqcnn get the pinned study template, the same in every fold; no per-fold fit."""
    import _planted_template as PT
    planted, sha = PT.plant(tmp_path / "tpl", monkeypatch)
    seen = []
    real_fit = STUB.fit
    monkeypatch.setattr(STUB, "fit", lambda name, tr, va, cfg, pr: seen.append(cfg["maps"]) or real_fit(name, tr, va, cfg, pr))
    monkeypatch.setattr(J, "_pc4_map_fitter", lambda: pytest.fail("per-fold map fitting called in a job"))
    for jid in ("scr_hybrid_B_r0_f3_s0_scratch", "scr_seqcnn_A_r0_f1_s0_scratch"):
        assert R.run_one(jid, pkg, tmp_path / "res", "_runner_stub", device="cpu", quiet=True) == "done"
        res = json.loads((tmp_path / "res" / jid / "results.json").read_text())
        assert res["maps"]["sha256"] == sha and res["maps"]["source"] == "study template"
        assert res["cfg"]["maps"] == res["maps"]
    assert len(seen) == 2
    for m in seen:
        np.testing.assert_allclose(m, planted, rtol=1e-6, atol=1e-6)     # the planted maps, unchanged
    assert not (tmp_path / "res" / "maps").exists()                       # nothing fitted, nothing cached


def test_hybrid_job_stops_on_wrong_or_missing_template(pkg, tmp_path, monkeypatch):
    import _planted_template as PT
    PT.plant(tmp_path / "tpl", monkeypatch, pin=False)                    # pinned SHA is the real one: mismatch
    jid = "scr_hybrid_A_r0_f0_s0_scratch"
    assert R.run_one(jid, pkg, tmp_path / "res", "_runner_stub", device="cpu", quiet=True) == "failed"
    assert "SHA-256" in (tmp_path / "res" / jid / "log.txt").read_text()
    monkeypatch.setenv("NS_STUDY_TEMPLATE", str(tmp_path / "missing.json"))
    jid = "scr_seqcnn_A_r0_f0_s0_scratch"
    assert R.run_one(jid, pkg, tmp_path / "res", "_runner_stub", device="cpu", quiet=True) == "failed"
    assert "FileNotFoundError" in (tmp_path / "res" / jid / "log.txt").read_text()


def test_map_stand_in_refused_on_a_real_package(tmp_path):
    from types import SimpleNamespace
    (tmp_path / "PACKAGE_INFO.json").write_text('{"fake": false}')
    with pytest.raises(ValueError, match="fake packages only"):
        J.fold_maps_with_record("scr_hybrid_A_r0_f0_s0_scratch", SimpleNamespace(root=tmp_path, pids=[]),
                                fitter=STUB.fit_maps)


def test_hybrid_stand_in_sees_fit_patients_only(pkg, tmp_path):
    STUB.SEEN_BY_MAPS.clear()
    jid = "scr_hybrid_B_r0_f3_s0_scratch"
    assert R.run_one(jid, pkg, tmp_path / "res", "_runner_stub", device="cpu", map_fitter=STUB.fit_maps,
                     quiet=True) == "done"
    assert STUB.SEEN_BY_MAPS == [J.assemble(jid, pkg).fit.pids]
    assert json.loads((tmp_path / "res" / jid / "results.json").read_text())["maps"]["sha256"] is None


def test_predict_fallback_without_first_minutes(pkg):
    class NoFM:
        @staticmethod
        def predict_patients(fitted, patients):
            return STUB.predict_patients(fitted, patients)
    a = J.assemble("scr_eegnet_A_r0_f0_s0_scratch", pkg)
    fitted = STUB.fit("eegnet", a.fit, a.val, {**STUB.DEFAULTS, "seed": 0}, None)
    got = R.predict(NoFM, fitted, a.t1)
    want = R.predict(STUB, fitted, a.t1)
    pd.testing.assert_frame_equal(got.sort_values("pid").reset_index(drop=True),
                                  want.sort_values("pid").reset_index(drop=True))


# ------------------------------------------------------------------------------------------ pool claims

def _git(cwd, *a):
    subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True, text=True)


def test_pool_claims_earliest_wins(tmp_path, monkeypatch):
    for k, v in (("GIT_AUTHOR_NAME", "t"), ("GIT_AUTHOR_EMAIL", "t@t"), ("GIT_COMMITTER_NAME", "t"),
                 ("GIT_COMMITTER_EMAIL", "t@t")):
        monkeypatch.setenv(k, v)
    remote = tmp_path / "remote.git"
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(remote))
    seed = tmp_path / "seed"
    _git(tmp_path, "clone", "-q", str(remote), str(seed))
    (seed / "README.md").write_text("ops\n")
    _git(seed, "add", ".")
    _git(seed, "commit", "-q", "-m", "init")
    _git(seed, "push", "-q", "origin", "HEAD:main")
    pc3, pc5 = tmp_path / "pc3", tmp_path / "pc5"
    for d in (pc3, pc5):
        _git(tmp_path, "clone", "-q", str(remote), str(d))
    units = ["conf_r2_f0_s4", "conf_r2_f1_s4"]

    def racing_clock():
        # while PC3 is about to claim, PC5 claims the same unit with an earlier time and pushes first
        R._append_and_push(pc5, "PC5", f"- {units[0]}, PC5, 2026-12-01T00:00:00.000001+00:00", "PC5: claim")
        return "2026-12-01T00:00:00.000002+00:00"
    got = R.claim_next_unit(pc3, "PC3", units, clock=racing_clock)
    assert got == units[1]                                               # lost unit 0, took the next one
    claims = R.read_claims(pc3)
    assert R.owner(claims, units[0]) == "PC5" and R.owner(claims, units[1]) == "PC3"
    assert any(pc == "PC3" and u == units[0] and d for _, pc, u, d in claims)   # PC3 dropped its claim
    assert R.claim_next_unit(pc3, "PC3", units) is None                  # nothing left
    _git(pc5, "pull", "-q", "--rebase")
    assert R.read_claims(pc5) == R.read_claims(pc3)
