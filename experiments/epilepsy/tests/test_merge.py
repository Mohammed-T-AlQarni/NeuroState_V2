"""merge.py and report.py (PC4/02) on fake results: PC3's runner with its stub trainer on two fake machines (PCa,
PCb) plus PC4's Level 0 runner (PC4). Every merge check must fire on a planted problem; late fusion must match a hand
calculation; an incomplete comparison is flagged; the screening helper refuses test numbers; the report holds no
patient code. Fake package and fake numbers only."""
import json
import re
import shutil

import numpy as np
import pandas as pd
import pytest

from experiments.epilepsy import fake_data as fd
from experiments.epilepsy import jobs as J
from experiments.epilepsy import merge as MG
from experiments.epilepsy import report as RP
from experiments.epilepsy import run_job as R
from experiments.epilepsy.level0 import run_l0 as RL

import _runner_stub as STUB

COMMIT = "c0ffee" * 6 + "abcd"                    # one commit for every fake job (PC4 has no git on PATH)
MACHINE = {0: "PCa", 1: "PCb"}                    # fold -> machine (a unit stays on one machine)
PRIVACY = re.compile(r"[a-z][a-z][a-z][a-z][a-z][a-z][a-z][a-z]_s[0-9][0-9][0-9]")   # shared/RULES.md
N_BOOT = 200


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    base = tmp_path_factory.mktemp("merge")
    pkg = fd.write_package(base / "data", seed=0)
    J.write_lock(pkg / "splits")
    folds, seeds, runs = [0, 1], [0, 1], ["A", "B"]
    units = {f"scr_r0_f{f}_s{k}": MACHINE[f] for f in folds for k in seeds}
    deep = J.make_job_list("scr", ["eegnet", "hybrid"], runs, [0], folds, seeds=seeds, arms=("scratch",),
                           assignment=units)
    l0 = J.make_job_list("l0", ["microstates_lr"], runs, [0], folds, assignment={f"l0_r0_f{f}": "PC4" for f in folds})
    jobs = pd.concat([deep, l0], ignore_index=True)
    jobs_csv = base / "jobs.csv"
    jobs.to_csv(jobs_csv, index=False)
    res = {m: base / "results" / m for m in ("PCa", "PCb", "PC4")}
    for row in deep.itertuples():
        st = R.run_one(row.job_id, pkg, res[row.machine], "_runner_stub", device="cpu", machine=row.machine,
                       map_fitter=STUB.fit_maps, cfg_overrides={"max_epochs": 2}, quiet=True)
        assert st == "done", row.job_id
    with pytest.MonkeyPatch.context() as mp:
        import _planted_template as PT
        PT.plant(base / "tpl", mp)                # microstates_lr backfits the (planted) study template (5 Dec)
        for jid in l0.job_id:
            RL.run_job(jid, pkg, res["PC4"], cache_dir=base / "features", quiet=True, machine="PC4")
    for folder in res.values():                   # same commit everywhere (the runners read git differently)
        for f in folder.glob("*/results.json"):
            r = json.loads(f.read_text())
            r["code"] = {"commit": COMMIT}
            f.write_text(json.dumps(r))
    return {"pkg": pkg, "jobs": jobs_csv, "res": res, "base": base, "list": jobs}


@pytest.fixture
def copy(world, tmp_path):
    """A private copy of the three results folders to plant problems in."""
    dst = {m: tmp_path / m for m in world["res"]}
    for m, src in world["res"].items():
        shutil.copytree(src, dst[m], ignore=shutil.ignore_patterns("maps", "features"))
    return dst


def _merge(world, folders, **kw):
    return MG.merge(list(folders.values()) if isinstance(folders, dict) else folders, world["jobs"], **kw)


def _checks(m):
    return {p.check for p in m.problems}


def _edit(path, fn):
    r = json.loads(path.read_text())
    fn(r)
    path.write_text(json.dumps(r))


# --------------------------------------------------------------------------- clean merge
def test_clean_merge_has_no_problems(world):
    m = _merge(world, world["res"])
    MG.late_fusion(m)
    assert m.problems == [], [p.as_dict() for p in m.problems]
    assert len(m.entries) == len(world["list"])
    assert all(s["complete"] for s in m.fusion_status) and len(m.fusion) == 4     # 2 runs x 2 folds, scratch arm
    t = MG.long_table(m)
    assert set(t.test) == {"val", "T1", "T2", "T3"} and set(t.model) == {"eegnet", "hybrid", "microstates_lr",
                                                                           "late_fusion"}
    assert t.loc[t.test == "T1", "auc"].between(0, 1).all()


# --------------------------------------------------------------------------- every check fires
def test_missing(world, copy):
    jid = "scr_hybrid_B_r0_f1_s1_scratch"
    shutil.rmtree(copy["PCb"] / jid)
    m = _merge(world, copy)
    assert [p.what for p in m.problems if p.check == "missing"] == [jid]


def test_duplicate(world, copy):
    jid = "scr_eegnet_A_r0_f0_s0_scratch"
    shutil.copytree(copy["PCa"] / jid, copy["PCb"] / jid)
    m = _merge(world, copy)
    assert [p.what for p in m.problems if p.check == "duplicate"] == [jid]


def test_rerun_supersedes_original_at_one_commit(world, copy, tmp_path):
    """PC4/05 (DECISIONS 5 Dec): an original at an older commit next to its _rerun1 is not a problem; the merge
    uses the rerun, so the unit has one commit, and lists the original as superseded."""
    jid = "l0_microstates_lr_A_r0_f0"
    shutil.copytree(copy["PC4"] / jid, copy["PC4"] / (jid + "_rerun1"))
    _edit(copy["PC4"] / jid / "results.json", lambda r: r.update(code={"commit": "0ld" * 13 + "0"}))
    m = _merge(world, copy)
    assert m.problems == [], [p.as_dict() for p in m.problems]
    assert m.entries[jid].id == jid + "_rerun1" and m.entries[jid].commits == (COMMIT,)
    assert m.superseded == [{"job": jid, "used": jid + "_rerun1", "superseded": jid}]
    rep = MG.write_report(m, tmp_path / "rep").read_text(encoding="utf-8")
    assert "Problems (0)" in rep and f"| {jid} | {jid}_rerun1 | {jid} |" in rep
    assert json.loads((tmp_path / "rep" / "merge_report.json").read_text())["superseded"] == m.superseded


def test_latest_of_several_reruns_is_used(world, copy):
    jid = "scr_eegnet_A_r0_f0_s0_scratch"
    for k in (2, 1):
        shutil.copytree(copy["PCa"] / jid, copy["PCa"] / f"{jid}_rerun{k}")
    m = _merge(world, copy)
    assert m.problems == [] and m.entries[jid].id == jid + "_rerun2"
    assert [s["superseded"] for s in m.superseded] == [jid, jid + "_rerun1"]


def test_earlier_run_with_other_commit_still_flagged_if_used(world, copy):
    """Without a rerun the old commit is used and the unit check still fires (rule 11 unchanged)."""
    jid = "l0_microstates_lr_A_r0_f0"
    _edit(copy["PC4"] / jid / "results.json", lambda r: r.update(code={"commit": "0ld" * 13 + "0"}))
    m = _merge(world, copy)
    assert [p.what for p in m.problems if p.check == "commit"] == ["l0_r0_f0"] and m.superseded == []


def test_same_rerun_id_twice_is_a_duplicate(world, copy):
    jid = "scr_eegnet_A_r0_f0_s0_scratch"
    shutil.copytree(copy["PCa"] / jid, copy["PCa"] / (jid + "_rerun1"))
    shutil.copytree(copy["PCa"] / jid, copy["PCb"] / (jid + "_rerun1"))
    m = _merge(world, copy)
    assert [p.what for p in m.problems if p.check == "duplicate"] == [jid]
    assert m.entries[jid].id == jid + "_rerun1"


def _pool_of(m):
    return sorted(p.what for p in m.problems if p.check == "pool")


def test_clean_merge_jobs_record_attention(world):
    """PC4/08: run_job records the pool in results.json; the default is attention."""
    pools = {json.loads(f.read_text())["cfg"]["pool"] for f in world["res"]["PCa"].glob("scr_*/results.json")}
    assert pools == {"attention"}


def test_pool_guard_mean_or_missing(world, copy, tmp_path):
    """PC4/08 (DECISIONS 6 Dec): a deep Study 1 job with cfg.pool "mean", or with no cfg.pool, is a problem, listed
    by job ID; the report names it and holds no score."""
    mean, none = "scr_eegnet_A_r0_f0_s0_scratch", "scr_hybrid_B_r0_f1_s1_scratch"
    _edit(copy["PCa"] / mean / "results.json", lambda r: r["cfg"].update(pool="mean"))
    _edit(copy["PCb"] / none / "results.json", lambda r: r["cfg"].pop("pool"))
    m = _merge(world, copy)
    assert _pool_of(m) == sorted([mean, none]) and _checks(m) == {"pool"}
    detail = {p.what: p.detail for p in m.problems}
    assert "'mean'" in detail[mean] and "no cfg.pool" in detail[none]
    rep = MG.write_report(m, tmp_path / "rep").read_text(encoding="utf-8")
    assert f"| pool | {mean} |" in rep and f"| pool | {none} |" in rep
    assert json.loads((tmp_path / "rep" / "merge_report.json").read_text())["problem_counts"] == {"pool": 2}


def test_pool_guard_superseded_mean_original_is_not_a_problem(world, copy):
    """The mean-pool original next to its attention _rerun1 (the 6 Dec rerun) is superseded, not a problem; a mean
    _rerun1 over an attention original is."""
    jid, jid2 = "scr_eegnet_A_r0_f0_s0_scratch", "scr_hybrid_A_r0_f0_s1_scratch"
    shutil.copytree(copy["PCa"] / jid, copy["PCa"] / (jid + "_rerun1"))
    _edit(copy["PCa"] / jid / "results.json", lambda r: r["cfg"].update(pool="mean"))
    shutil.copytree(copy["PCa"] / jid2, copy["PCa"] / (jid2 + "_rerun1"))
    _edit(copy["PCa"] / (jid2 + "_rerun1") / "results.json", lambda r: r["cfg"].update(pool="mean"))
    m = _merge(world, copy)
    assert _pool_of(m) == [jid2 + "_rerun1"] and _checks(m) == {"pool"}
    assert {"job": jid, "used": jid + "_rerun1", "superseded": jid} in m.superseded


def test_pool_guard_level0_not_checked(world, copy):
    """Level 0 has no pooling: no cfg.pool needed."""
    jid = "l0_microstates_lr_A_r0_f0"
    _edit(copy["PC4"] / jid / "results.json", lambda r: (r.get("cfg") or {}).pop("pool", None))
    assert _merge(world, copy).problems == []


def test_pool_guard_study2(world, copy):
    """Study 2 folders are not merged, but their latest runs get the pool check too."""
    src = copy["PCa"] / "scr_eegnet_A_r0_f0_s0_scratch"
    s2a, s2b = "s2scr_labram_ms_A_r0_f0_s0_scratch", "s2scr_labram_A_r0_f0_s0_pre"
    for name in (s2a, s2b, s2b + "_rerun1"):
        shutil.copytree(src, copy["PCa"] / name)
    _edit(copy["PCa"] / s2a / "results.json", lambda r: r["cfg"].update(pool="mean"))
    _edit(copy["PCa"] / s2b / "results.json", lambda r: r["cfg"].update(pool="mean"))   # superseded by _rerun1
    m = _merge(world, copy)
    assert _pool_of(m) == [s2a] and _checks(m) == {"pool"}
    assert sorted(m.study2) == sorted([s2a, s2b, s2b + "_rerun1"]) and len(m.entries) == len(world["list"])


def test_lock_mismatch(world, copy):
    jid = "scr_hybrid_A_r0_f0_s0_scratch"
    _edit(copy["PCa"] / jid / "results.json", lambda r: r.update(split_lock_sha256="0" * 64))
    m = _merge(world, copy)
    assert [p.what for p in m.problems if p.check == "lock"] == [jid]


def test_unit_on_two_machines(world, copy):
    jid = "scr_hybrid_A_r0_f0_s1_scratch"
    _edit(copy["PCa"] / jid / "results.json", lambda r: r.update(machine="PCb"))
    m = _merge(world, copy)
    assert [p.what for p in m.problems if p.check == "machine"] == ["scr_r0_f0_s1"]


def test_mixed_commits(world, copy):
    jid = "scr_eegnet_B_r0_f1_s0_scratch"
    _edit(copy["PCb"] / jid / "results.json", lambda r: r.update(code={"commit": "1" * 40}))
    m, r = MG.run(list(copy.values()), world["jobs"], copy["PC4"].parent / "out", scores=True, n_boot=N_BOOT)
    what = [p.what for p in m.problems if p.check == "commit"]
    assert "scr_r0_f1_s0" in what                                         # inside the unit
    assert any(w.startswith("scr_late_fusion_B_r0_f1") for w in what)     # inside a late fusion
    c = r["comparisons"].set_index("name")
    assert c.loc["eegnet scratch run B vs A", "status"] == "mixed_commits"
    assert pd.isna(c.loc["eegnet scratch run B vs A"].get("diff_mean", np.nan))


def test_t4_before_final(world, copy):
    jid = "scr_eegnet_A_r0_f1_s0_scratch"
    p = copy["PCb"] / jid / "oof_predictions.csv"
    df = pd.read_csv(p)
    extra = df.head(3).assign(test="T4")
    pd.concat([df, extra]).to_csv(p, index=False)
    assert [q.what for q in _merge(world, copy).problems if q.check == "t4_early"] == [jid]
    assert "t4_early" not in _checks(_merge(world, copy, final=True))


def test_text_labels_are_flagged(world, copy):
    jid = "l0_microstates_lr_A_r0_f0"
    p = copy["PC4"] / jid / "oof_predictions.csv"
    df = pd.read_csv(p)
    df["label"] = np.where(df.label == 1, "epilepsy", "control")
    df.to_csv(p, index=False)
    m = _merge(world, copy)
    assert [q.what for q in m.problems if q.check == "label"] == [jid]
    assert m.entries[jid].preds.label.isin([0, 1]).all()                 # read back as 1 = epilepsy


# --------------------------------------------------------------------------- late fusion
def test_late_fusion_matches_hand_calculation(world):
    m = _merge(world, world["res"])
    MG.late_fusion(m)
    fid = "scr_late_fusion_B_r0_f1_scratch"
    fused = m.fusion[fid].preds.set_index(["pid", "test"])
    res = world["res"]
    e0 = pd.read_csv(res["PCb"] / "scr_eegnet_B_r0_f1_s0_scratch" / "oof_predictions.csv").set_index(["pid", "test"])
    e1 = pd.read_csv(res["PCb"] / "scr_eegnet_B_r0_f1_s1_scratch" / "oof_predictions.csv").set_index(["pid", "test"])
    ms = pd.read_csv(res["PC4"] / "l0_microstates_lr_B_r0_f1" / "oof_predictions.csv").set_index(["pid", "test"])
    for key in [fused.index[0], fused.index[len(fused) // 2], fused.index[-1]]:
        if key[1] == "val":
            continue
        for col in ("prob", "prob_5m"):
            hand = 0.5 * (e0.loc[key, col] + e1.loc[key, col]) / 2 + 0.5 * ms.loc[key, col]
            assert fused.loc[key, col] == pytest.approx(hand, abs=1e-12)
    assert set(m.fusion[fid].parts) == {"scr_eegnet_B_r0_f1_s0_scratch", "scr_eegnet_B_r0_f1_s1_scratch",
                                        "l0_microstates_lr_B_r0_f1"}


def test_late_fusion_incomplete_without_microstates(world, copy):
    shutil.rmtree(copy["PC4"] / "l0_microstates_lr_A_r0_f0")
    m = _merge(world, copy)
    MG.late_fusion(m)
    st = {s["id"]: s for s in m.fusion_status}
    assert not st["scr_late_fusion_A_r0_f0_scratch"]["complete"]
    assert "scr_late_fusion_A_r0_f0_scratch" not in m.fusion


# --------------------------------------------------------------------------- comparisons
def test_comparisons_complete_and_incomplete(world, copy, tmp_path):
    m, r = MG.run(list(world["res"].values()), world["jobs"], tmp_path / "full", scores=True, n_boot=N_BOOT)
    c = r["comparisons"].set_index("name")
    full = c.loc["hybrid vs eegnet run A scratch"]
    assert full.status == "complete" and full.n_folds == 2 and np.isfinite(full.diff_mean)
    assert full.boot_lo <= full.boot_diff <= full.boot_hi
    assert c.loc["microstates_lr run B vs A", "status"] == "complete"
    assert (c.loc[c.family == "level_vs_level_below", "status"] == "incomplete").all()     # no recorded choice
    shutil.rmtree(copy["PCa"] / "scr_hybrid_A_r0_f0_s1_scratch")
    m2, r2 = MG.run(list(copy.values()), world["jobs"], tmp_path / "part", scores=True, n_boot=N_BOOT)
    c2 = r2["comparisons"].set_index("name")
    inc = c2.loc["hybrid vs eegnet run A scratch"]
    assert inc.status == "incomplete" and "seed 1" in " ".join(inc.missing)
    assert pd.isna(inc.get("diff_mean", np.nan))                          # never computed, never reported
    md = RP.comparisons_markdown(r2["comparisons"])
    assert "incomplete: not reported" in md


def test_level_comparison_with_a_recorded_choice(world, tmp_path):
    choice = {"0": {"model": "microstates_lr", "run": "A", "arm": None},
              "1": {"model": "eegnet", "run": "A", "arm": "scratch"},
              "2": {"model": "late_fusion", "run": "A", "arm": "scratch"}}
    _, r = MG.run(list(world["res"].values()), world["jobs"], tmp_path, scores=True, choice=choice, n_boot=N_BOOT)
    lv = r["comparisons"][r["comparisons"].family == "level_vs_level_below"]
    assert len(lv) == 2 and (lv.status == "complete").all()


# --------------------------------------------------------------------------- screening choice
def test_screening_choice_uses_validation_only(world, tmp_path):
    _, r = MG.run(list(world["res"].values()), world["jobs"], tmp_path, scores=True, n_boot=N_BOOT)
    t = r["table"]
    ch = MG.screening_choice(t)
    assert set(ch) == {"0", "1", "2"} and all(v["n_folds"] == 2 for v in ch.values())
    with pytest.raises(ValueError):
        MG.screening_choice(t, test="T1")
    with pytest.raises(ValueError):
        MG.screening_choice(t, metric="flagged_share")
    # changing every test number leaves the choice unchanged; changing validation numbers can change it
    t2 = t.copy()
    test_rows = t2.test != "val"
    t2.loc[test_rows, "auc"] = np.random.default_rng(0).random(test_rows.sum())
    assert MG.screening_choice(t2) == ch


# --------------------------------------------------------------------------- report
def test_report_table_and_privacy(world, tmp_path):
    out = tmp_path / "report"
    b = RP.build(list(world["res"].values()), world["jobs"], out, round_="scr", n_boot=N_BOOT)
    tab = b["table"]
    assert list(tab.columns) == RP.TABLE_COLS
    assert set(tab.model) == {"eegnet", "hybrid", "microstates_lr", "late_fusion"}
    assert (tab["T4 AUC"] == "not opened").all()
    md = (out / "results_table.md").read_text(encoding="utf-8")
    assert "FAKE DATA" in md
    for f in ("roc_level0.png", "roc_level1.png", "roc_level2.png", "forest_comparisons.png"):
        assert (out / f).is_file(), f
    pids = set(pd.read_csv(world["pkg"] / "labels.csv").pid)
    for f in [p for p in out.rglob("*") if p.is_file() and p.suffix in (".md", ".csv", ".json")
              and "late_fusion" not in p.parts]:              # late_fusion/ holds patient-level predictions
        text = f.read_text(encoding="utf-8")
        assert not PRIVACY.search(text), f
        assert not any(p in text for p in pids), f
