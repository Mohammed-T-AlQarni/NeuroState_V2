"""package.py: manifest verify on the fake package; a small end-to-end build on synthetic EDF files."""
import json

import numpy as np
import pandas as pd
import pytest

from _fakes import edf_name, fake_pid, write_csv_bi, write_emotiv_csv, write_tuh_edf
from experiments.epilepsy import fake_data as fd
from experiments.epilepsy import labels as L
from experiments.epilepsy import package as PK
from experiments.epilepsy import preprocess as P


@pytest.fixture
def fake_pkg(tmp_path):
    return fd.write_package(tmp_path / "data", seed=0)


def test_verify_ok(fake_pkg):
    assert PK.verify(fake_pkg) == []


def test_verify_one_changed_byte(fake_pkg):
    p = next((fake_pkg / "windows19" / "tuep_epi").glob("*.npz"))
    b = bytearray(p.read_bytes())
    b[len(b) // 2] ^= 0xFF
    p.write_bytes(bytes(b))
    probs = PK.verify(fake_pkg)
    assert len(probs) == 1 and probs[0].startswith("checksum differs")


def test_verify_missing_and_extra(fake_pkg):
    (fake_pkg / "splits" / "t2.csv").unlink()
    (fake_pkg / "extra.txt").write_text("x")
    probs = PK.verify(fake_pkg)
    assert any(p.startswith("missing: splits/t2.csv") for p in probs)
    assert any(p.startswith("not in manifest: extra.txt") for p in probs)


def test_verify_no_manifest(tmp_path):
    assert PK.verify(tmp_path) == ["MANIFEST.sha256 missing"]
    assert PK.verify(tmp_path, core=True) == ["MANIFEST.sha256 missing"]


def test_verify_core_without_seizure(fake_pkg):
    """PC1/07: a PC that unpacked only the core archive (no seizure/) passes with core=True, fails without it."""
    import shutil
    n_seiz = len(list((fake_pkg / "seizure").glob("*.npz")))
    assert n_seiz > 0 and PK.core_skipped(fake_pkg) == n_seiz
    assert PK.verify(fake_pkg, core=True) == []                 # full package: core check passes too
    shutil.rmtree(fake_pkg / "seizure")
    full = PK.verify(fake_pkg)
    assert len(full) == n_seiz and all(p.startswith("missing: seizure/") for p in full)
    assert PK.verify(fake_pkg, core=True) == []
    # the core check still catches problems in the core files
    p = next((fake_pkg / "windows10" / "nigeria").glob("*.npz"))
    b = bytearray(p.read_bytes())
    b[len(b) // 2] ^= 0xFF
    p.write_bytes(bytes(b))
    (fake_pkg / "side_variables.csv").unlink()
    probs = PK.verify(fake_pkg, core=True)
    assert any(q.startswith("checksum differs: windows10/nigeria/") for q in probs)
    assert "missing: side_variables.csv" in probs and len(probs) == 2


def test_verify_core_cli(fake_pkg, monkeypatch, capsys):
    import shutil
    shutil.rmtree(fake_pkg / "seizure")
    monkeypatch.setattr("sys.argv", ["package", "--verify", str(fake_pkg), "--core"])
    PK.main()
    out = capsys.readouterr().out
    assert out.startswith("verify OK (core):") and "seizure/ entries skipped" in out
    monkeypatch.setattr("sys.argv", ["package", "--verify", str(fake_pkg)])
    with pytest.raises(SystemExit):
        PK.main()
    assert "VERIFY FAILED" in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ["package", "--core"])
    with pytest.raises(SystemExit):
        PK.main()


def _core_patch_world(fake_pkg, tmp_path):
    """A patch for the fake package (one windows19 file replaced, one windows10 file deleted, one seizure/ file
    replaced and one deleted; MANIFEST of the whole patched package) and a core-only copy (no seizure/)."""
    import shutil
    target = tmp_path / "target"                     # what the whole package looks like after the patch
    shutil.copytree(fake_pkg, target)
    rep = sorted((target / "windows19" / "tuep_epi").glob("*.npz"))[0]
    dele = sorted((target / "windows10" / "nigeria").glob("*.npz"))[0]
    s_rep, s_del = sorted((target / "seizure").glob("*.npz"))[:2]
    patch = tmp_path / "patch"
    for p in (rep, s_rep):
        p.write_bytes(p.read_bytes() + b"patched")
        dst = patch / p.relative_to(target)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
    gone = [d.relative_to(target).as_posix() for d in (dele, s_del)]
    for d in (dele, s_del):
        d.unlink()
    PK.write_manifest(target)
    shutil.copy2(target / "MANIFEST.sha256", patch / "MANIFEST.sha256")
    (patch / PK.PATCH_DELETED).write_text("".join(f"{r}\n" for r in gone), newline="\n")
    core = tmp_path / "core"
    shutil.copytree(fake_pkg, core, ignore=shutil.ignore_patterns("seizure"))
    return {"patch": patch, "core": core, "target": target, "rep": rep.relative_to(target).as_posix(),
            "gone": gone, "s_rep": s_rep.relative_to(target).as_posix()}


def test_apply_patch_core(fake_pkg, tmp_path):
    """PC4/08 (moved from PC1, 5 Dec): a patch applied to a core-only package keeps it core-only and verifies with
    the core set; without core=True the same package fails (seizure/ missing), as at PC4/06."""
    import shutil
    w = _core_patch_world(fake_pkg, tmp_path)
    full_try = tmp_path / "core_full_mode"
    shutil.copytree(w["core"], full_try)
    probs = PK.apply_patch(full_try, w["patch"])
    assert probs and all(p.startswith("missing: seizure/") for p in probs)
    backup = tmp_path / "backup"
    assert PK.apply_patch(w["core"], w["patch"], backup, core=True) == []
    core = w["core"]
    assert not (core / "seizure").exists()                                           # stays core-only
    assert (core / w["rep"]).read_bytes() == (w["target"] / w["rep"]).read_bytes()   # replaced
    assert not (core / w["gone"][0]).exists()                                        # deleted
    assert (core / "MANIFEST.sha256").read_bytes() == (w["target"] / "MANIFEST.sha256").read_bytes()
    assert (backup / w["rep"]).is_file() and (backup / w["gone"][0]).is_file()
    assert not (backup / "seizure").exists()
    assert PK.verify(core, core=True) == []
    # the core verify still catches a bad core file in the patch
    bad = tmp_path / "bad_patch"
    shutil.copytree(w["patch"], bad)
    (bad / w["rep"]).write_bytes(b"corrupt")
    again = tmp_path / "core2"
    shutil.copytree(fake_pkg, again, ignore=shutil.ignore_patterns("seizure"))
    assert PK.apply_patch(again, bad, core=True) == [f"checksum differs: {w['rep']}"]


def test_apply_patch_core_cli(fake_pkg, tmp_path, monkeypatch, capsys):
    w = _core_patch_world(fake_pkg, tmp_path)
    monkeypatch.setattr("sys.argv", ["package", "--apply-patch", str(w["patch"]), "--to", str(w["core"]), "--core"])
    PK.main()
    out = capsys.readouterr().out
    assert out.startswith("patch applied, verify OK (core):") and "seizure/ entries skipped" in out
    monkeypatch.setattr("sys.argv", ["package", "--core", "--to", str(w["core"])])
    with pytest.raises(SystemExit):
        PK.main()


def _small_cohort(root):
    """10 TUEP patients (5 + 5), 1 TUSZ Y with a seizure, 1 TUAB normal train, 1 eval, 1 stage 1 only, 1 external."""
    rows, recs = [], []

    def add(i, group, label, tusz_split="", seconds=150, seizure=None, has_tuab=False):
        pid = fake_pid(i)
        d = root / group / pid
        d.mkdir(parents=True)
        edf = write_tuh_edf(d / edf_name(pid), seconds=seconds, order_seed=i)
        if seizure:
            write_csv_bi(edf, [seizure])
        rows.append(dict(pid=pid, group=group, label=label, source=L.GROUP_SOURCE[group], tusz_split=tusz_split,
                         tuab_split="", has_tuab_normal=has_tuab, n_recordings=1))
        if group != "tusz_seiz":
            recs.append(dict(pid=pid, group=group, role="diag", split="", ses="s001", tok="t000", year=2010,
                             montage="02_tcp_le", path=str(edf)))
        if tusz_split:
            recs.append(dict(pid=pid, group=group, role="seizure", split=tusz_split, ses="s001", tok="t000",
                             year=2010, montage="02_tcp_le", path=str(edf)))
        return pid

    for i in range(5):
        add(i, "tuep_epi", "epilepsy")
        add(10 + i, "tuep_ctrl", "no_epilepsy")
    add(20, "tusz_y", "epilepsy", tusz_split="train", seconds=300, seizure=(100, 110, "seiz"))
    add(21, "tuab_train", "normal_eeg")
    add(22, "tuab_eval", "normal_eeg")
    # stage 1 and the external set also skip the first 60 s: the seizure lies after it, the CSV is long enough
    add(23, "tusz_seiz", None, tusz_split="dev", seconds=150, seizure=(80, 90, "seiz"))
    ext = write_emotiv_csv(root / "signal-1.csv.gz", seconds=150)
    rows.append(dict(pid="ng0001", group="nigeria", label="epilepsy", source="Nigeria", tusz_split="", tuab_split="",
                     has_tuab_normal=False, n_recordings=1))
    recs.append(dict(pid="ng0001", group="nigeria", role="diag", split="", ses="s001", tok="t000", year=None,
                     montage="emotiv_14", path=str(ext)))
    return pd.DataFrame(rows, columns=L.COHORT_COLS), pd.DataFrame(recs, columns=L.REC_COLS)


def test_end_to_end_build(tmp_path):
    cohort, recs = _small_cohort(tmp_path / "raw")
    out = tmp_path / "pkg"
    st = P.Settings(minutes=1, missing="drop")
    info = PK.run(tmp_path, out, tmp_path / "work", st, workers=1, cohort=cohort, recs=recs, read_headers=True)
    assert PK.verify(out) == []
    lab = pd.read_csv(out / "labels.csv")
    assert list(lab.columns) == L.LABELS_COLS and "tusz_seiz" not in set(lab.group)
    meta = pd.read_csv(out / "meta.csv")
    assert list(meta.columns) == L.META_COLS
    diag = meta[meta.group != "tusz_seiz"]
    assert (diag.n_windows == 15).all()                         # 1 minute = 15 windows for every patient
    for row in diag.itertuples():
        z10 = np.load(out / "windows10" / row.group / f"{row.pid}.npz")
        assert z10["x"].shape == (15, 10, 512) and z10["x"].dtype == np.float16
        if row.group == "nigeria":
            assert not (out / "windows19" / row.group / f"{row.pid}.npz").exists()
            continue
        z = np.load(out / "windows19" / row.group / f"{row.pid}.npz")
        assert set(z.files) == {"x", "x_ms", "start_s", "clip_frac"} and z["x"].shape == (15, 19, 512)
        assert z["clip_frac"].shape == (15,) and z10["clip_frac"].dtype == np.float16
        assert z["start_s"].min() >= 60.0 and np.abs(z["x"].astype(np.float32)).max() <= 800.0
    # TUSZ Y patient: windows around the seizure (40-170 s) removed before the cap
    p = cohort.pid[cohort.group == "tusz_y"].iloc[0]
    s = np.load(out / "windows19" / "tusz_y" / f"{p}.npz")["start_s"]
    assert not ((s > 36) & (s < 170)).any()
    # stage 1 windows for both TUSZ patients, seizure labels present
    for p in cohort.pid[cohort.tusz_split != ""]:
        z = np.load(out / "seizure" / f"{p}.npz")
        assert set(z.files) == {"x", "y", "start_s"} and z["y"].dtype == np.int8 and z["y"].sum() > 0
    pinfo = json.loads((out / "PACKAGE_INFO.json").read_text())
    assert pinfo["preprocessing"]["minutes"] == 1 and pinfo["preprocessing"]["missing"] == "drop"
    pp, sw = pinfo["preprocessing"], pinfo["seizure_windows"]
    assert pp["skip_start_s"] == 60.0 and pp["clip_uv"] == 800.0 and pp["ptp_uv"] is None
    assert sw["skip_start_s"] == 60.0 and sw["clip_uv"] == 800.0 and sw["ptp_uv"] is None
    assert pinfo["stats"]["windows"]["tuep_epi"]["windows_start_skip"] == 5 * 15
    assert "share_samples_clipped" in pinfo["stats"]["windows"]["tuep_epi"]
    for p in cohort.pid[cohort.tusz_split != ""]:
        assert np.load(out / "seizure" / f"{p}.npz")["start_s"].min() >= 60.0
    assert pinfo["stats"]["windows"]["tusz_y"]["windows_seizure"] > 0
    assert (out / "splits" / "t1_r2_f4_val.csv").exists()
    assert (tmp_path / "work" / "recordings.csv").exists()     # local working file, not in the package
    assert not (out / "recordings.csv").exists()
    side = pd.read_csv(out / "side_variables.csv")
    assert list(side.columns) == PK.SIDE_COLS and set(side.pid) == set(diag.pid)
    assert np.allclose(side.duration_min[side.pid.isin(cohort.pid[cohort.group == "tuep_epi"])], 2.5)   # 150 s


def _lock(folder):
    """Hashes as checkpoint 04 records them, for a test package's tables (LOCK.sha256 written here)."""
    sp = folder / "splits"
    names = sorted(p.name for p in sp.glob("*.csv"))
    (sp / "LOCK.sha256").write_text("".join(f"{PK.sha256(sp / n)}  {n}\n" for n in names))
    return {rel: PK.sha256(folder / rel) for rel in ("labels.csv", "meta.csv", "splits/LOCK.sha256")}


def test_reuse_tables(tmp_path):
    cohort, recs = _small_cohort(tmp_path / "raw")
    full = tmp_path / "full"
    st = P.Settings(minutes=1, missing="drop")
    PK.run(tmp_path, full, tmp_path / "work", st, workers=1, cohort=cohort, recs=recs, read_headers=True)
    # a folder with only the tables, as NS_DATA after checkpoint 04 (meta.csv without window counts)
    out = tmp_path / "data"
    (out / "splits").mkdir(parents=True)
    pd.read_csv(full / "labels.csv").to_csv(out / "labels.csv", index=False)
    m = pd.read_csv(full / "meta.csv")
    m["n_windows"], m["minutes"] = None, None
    m.to_csv(out / "meta.csv", index=False)
    for p in (full / "splits").glob("*.csv"):
        (out / "splits" / p.name).write_bytes(p.read_bytes())
    locked = _lock(out)
    before = {rel: (out / rel).read_bytes() for rel in ("labels.csv", "meta.csv")}
    info = PK.run_reuse(out, tmp_path / "work", st, workers=1, locked=locked, recs=recs)
    assert PK.verify(out) == []
    assert all((out / rel).read_bytes() == b for rel, b in before.items())       # tables untouched
    assert info["reuse_tables"] and info["labelled_without_recording"] == 0
    # same windows as the full build
    for p in (full / "windows19").rglob("*.npz"):
        a, b = np.load(p), np.load(out / p.relative_to(full))
        for k in ("x", "x_ms", "start_s", "clip_frac"):
            assert np.array_equal(a[k], b[k]), (p.name, k)
    assert sorted(p.name for p in (out / "seizure").glob("*.npz")) == sorted(p.name for p in (full / "seizure").glob("*.npz"))
    side = pd.read_csv(out / "side_variables.csv")
    assert list(side.columns) == PK.SIDE_COLS and len(side) == len(cohort[cohort.group != "tusz_seiz"])
    tr = info["stage1_splits"]["tusz_train"]
    assert tr["patients"] == 1 and tr["windows_seizure"] > 0
    assert info["stats"]["windows"]["tuep_epi"]["minutes_per_patient"] == dict(min=1.0, median=1.0, max=1.0)
    names = {l.split("  ", 1)[1] for l in (out / "MANIFEST.sha256").read_text().splitlines()}
    assert {"labels.csv", "meta.csv", "splits/LOCK.sha256", "side_variables.csv", "PACKAGE_INFO.json"} <= names
    # a second build into the same folder is refused (it now holds more than the tables)
    with pytest.raises(SystemExit):
        PK.run_reuse(out, tmp_path / "work", st, workers=1, locked=locked, recs=recs)


def _tables_only(full, out):
    (out / "splits").mkdir(parents=True)
    for rel in ("labels.csv", "meta.csv"):
        (out / rel).write_bytes((full / rel).read_bytes())
    for p in (full / "splits").glob("*"):
        (out / "splits" / p.name).write_bytes(p.read_bytes())


def test_detector_patch_one_group(tmp_path):
    """PC1/15: rebuild one group with a detector (seizure_fn), make the patch, apply it to a copy, verify."""
    import shutil
    cohort, recs = _small_cohort(tmp_path / "raw")
    full = tmp_path / "full"
    st = P.Settings(minutes=1, missing="drop")
    PK.run(tmp_path, full, tmp_path / "work", st, workers=1, cohort=cohort, recs=recs, read_headers=True)
    m = pd.read_csv(full / "meta.csv")
    m["n_windows"], m["minutes"] = None, None                        # as the locked meta.csv
    m.to_csv(full / "meta.csv", index=False)
    locked = _lock(full)
    PK.write_manifest(full)
    assert PK.verify(full) == []
    stage = tmp_path / "stage"
    _tables_only(full, stage)
    calls = []

    def stub(w, w_ms, start, flat):                                  # patients in order: 1st all, 2nd late, others none
        calls.append((len(w), float(np.min(start))))
        return [[(60.0, 148.0)], [(136.0, 144.0)]][len(calls) - 1] if len(calls) <= 2 else []

    info = PK.run_reuse(stage, tmp_path / "work", st, groups=["tuep_epi"], workers=4, locked=locked, recs=recs,
                        seizure_fn=stub, extra_info={"detector": {"thr": 0.5}})
    assert len(calls) == 5 and info["workers"] == 1 and info["detector"] == {"thr": 0.5}
    g = info["stats"]["windows"]["tuep_epi"]
    assert g["detector_recordings"] == 5 and g["detector_events"] == 2 and g["windows_seizure"] > 0
    pids = sorted(cohort.pid[cohort.group == "tuep_epi"])
    assert not (stage / "windows19" / "tuep_epi" / f"{pids[0]}.npz").exists()      # no clean window left
    s1 = np.load(stage / "windows19" / "tuep_epi" / f"{pids[1]}.npz")["start_s"]
    assert s1.max() < 76 and len(s1) == 4                                           # cut 76 s onwards (+/- 60 s)
    patch = tmp_path / "patch"
    res = PK.make_patch(full, stage, patch, "tuep_epi", info={"detector": {"thr": 0.5}})
    assert res["files_deleted"] == 2 and res["files_replaced"] == 8 and res["files_added"] == 0
    assert (patch / PK.PATCH_DELETED).read_text().splitlines() == [f"windows10/tuep_epi/{pids[0]}.npz",
                                                                     f"windows19/tuep_epi/{pids[0]}.npz"]
    assert not (patch / "windows19" / "tusz_y").exists() and not (patch / "labels.csv").exists()
    with pytest.raises(SystemExit):
        PK.make_patch(full, stage, patch, "tuep_epi")                               # not empty
    applied, backup = tmp_path / "applied", tmp_path / "backup"
    shutil.copytree(full, applied)
    assert PK.apply_patch(applied, patch, backup) == []
    assert not (applied / "windows19" / "tuep_epi" / f"{pids[0]}.npz").exists()
    assert (backup / "windows19" / "tuep_epi" / f"{pids[0]}.npz").is_file()
    for p in (full / "windows19").rglob("*.npz"):                                   # other groups unchanged
        if "tuep_epi" not in p.parts:
            assert p.read_bytes() == (applied / p.relative_to(full)).read_bytes()
    for rel in ("labels.csv", "meta.csv", "splits/LOCK.sha256"):
        assert (applied / rel).read_bytes() == (full / rel).read_bytes()
    so, sn = pd.read_csv(full / "side_variables.csv"), pd.read_csv(applied / "side_variables.csv")
    other = lambda d: d[~d.pid.isin(pids)].sort_values("pid").reset_index(drop=True)   # noqa: E731
    assert len(so) == len(sn) and other(so).equals(other(sn)) and set(sn.pid) >= set(pids)
    pinfo = json.loads((applied / "PACKAGE_INFO.json").read_text())
    assert pinfo["patches"][0]["group"] == "tuep_epi" and pinfo["patches"][0]["detector"] == {"thr": 0.5}
    assert pinfo["stats"]["windows"]["tuep_epi"]["detector_events"] == 2


def test_reuse_tables_refuses_changed_tables(tmp_path):
    out = tmp_path / "data"
    (out / "splits").mkdir(parents=True)
    (out / "labels.csv").write_text("pid,group,label\n")
    (out / "meta.csv").write_text("pid,group\n")
    (out / "splits" / "t2.csv").write_text("pid\nzqaaaaaa\n")
    locked = _lock(out)
    assert PK.check_tables(out, locked) == ["t2.csv"]
    (out / "splits" / "t2.csv").chmod(0o666)
    (out / "splits" / "t2.csv").write_text("pid\nzqbbbbbb\n")                   # a changed split file
    with pytest.raises(SystemExit):
        PK.check_tables(out, locked)
    (out / "splits" / "t2.csv").write_text("pid\nzqaaaaaa\n")
    PK.check_tables(out, locked)
    (out / "labels.csv").write_text("pid,group,label\nx,y,z\n")                  # a changed label table
    with pytest.raises(SystemExit):
        PK.check_tables(out, locked)
    (out / "labels.csv").write_text("pid,group,label\n")
    (out / "splits" / "extra.csv").write_text("pid\n")                            # an unlocked split file
    with pytest.raises(SystemExit):
        PK.check_tables(out, locked)
    (out / "splits" / "extra.csv").unlink()
    (out / "windows19").mkdir()                                                   # not an empty package folder
    with pytest.raises(SystemExit):
        PK.check_tables(out, locked)
    with pytest.raises(SystemExit):
        PK.check_tables(out, {**locked, "meta.csv": "0" * 64})


def test_build_refuses_non_empty(tmp_path):
    cohort, recs = _small_cohort(tmp_path / "raw")
    out = tmp_path / "pkg"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    with pytest.raises(SystemExit):
        PK.run(tmp_path, out, tmp_path / "work", P.Settings(minutes=1, missing="drop"), workers=1,
               cohort=cohort, recs=recs)


def test_guard_refuses_raw_data(tmp_path):
    root = tmp_path / "NeuroState"
    (root / "Claude_Workspace").mkdir(parents=True)
    with pytest.raises(SystemExit):
        L._guard(root / "TUH" / "out", root)
    L._guard(root / "Claude_Workspace" / "epilepsy" / "data", root)   # allowed
