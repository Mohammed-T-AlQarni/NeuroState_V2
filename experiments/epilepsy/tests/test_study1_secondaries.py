"""PC4/26: study1_secondaries.py on planted fake jobs (test_final_analysis' world), checked by hand. No real data."""
import json
import shutil
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from experiments.epilepsy import jobs as J
from experiments.epilepsy import study1_secondaries as S
from experiments.epilepsy.tests.test_final_analysis import E4, FOLDS, hand_auc, plant_job

N_BOOT = 60


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    base = tmp_path_factory.mktemp("sec_world")
    jobs = pd.concat([J.make_job_list("scr", ["labram"], ["A", "B", "C"], [0], range(5), (0,),
                                      arms=("scratch", "pre", "rand")),
                      J.make_job_list("l0", ["microstates_lr", "microstates_koenig_lr"], ["A", "B", "C"], [0],
                                      range(5))], ignore_index=True)
    jobs.to_csv(base / "jobs.csv", index=False)
    for jid in jobs.job_id:
        plant_job(replace(J.parse_job_id(jid), rerun="rerun1"), base / "res")
    assert len(jobs) == 75
    return base


@pytest.fixture
def copy(world, tmp_path):
    shutil.copytree(world / "res", tmp_path / "res")
    shutil.copy(world / "jobs.csv", tmp_path / "jobs.csv")
    return tmp_path


def _rows(world, jid):
    return (pd.read_csv(world / "res" / jid / "oof_predictions.csv"),
            pd.read_csv(world / "res" / jid / "val_predictions.csv"))


def test_gather_then_scores(world, tmp_path):
    _, jobs, res = S.run([world / "res"], world / "jobs.csv", tmp_path / "g")
    assert res is None and len(jobs) == 15 and sum(map(len, jobs.values())) == 75
    assert sorted(p.name for p in (tmp_path / "g").iterdir()) == ["gather_report.json", "gather_report.md"]

    assert S.main(["--results", str(world / "res"), "--jobs", str(world / "jobs.csv"), "--out", str(tmp_path / "s"),
                   "--scores", "--n-boot", str(N_BOOT)]) == 0
    for name in ("secondaries_t1.csv", "secondaries_t2_t3.csv"):
        assert (tmp_path / "s" / name).read_text().splitlines()[0] == f"# {S.LABEL}"
    rep = (tmp_path / "s" / "secondaries_report.md").read_text()
    assert rep.count(S.LABEL) == 2 and "t01" not in rep and "nan" not in rep
    t1, t23 = (S.read_table(tmp_path / "s" / f) for f in ("secondaries_t1.csv", "secondaries_t2_t3.csv"))
    assert len(t1) == len(t23) == 15 and (t1.n_patients == 20).all() and (t1.n_boot == N_BOOT).all()
    assert (t1.role == "secondary").sum() == 6 and not [c for c in t1 if c.startswith("p_") or c == "p"]

    for model, arm, pat in (("labram", "rand", "scr_labram_B_r0_f{}_s0_rand_rerun1"),
                            ("microstates_koenig_lr", None, "l0_microstates_koenig_lr_B_r0_f{}_rerun1")):
        y, s, t2, held, tuep = [], [], [], [], []
        for f in range(5):
            oof, _ = _rows(world, pat.format(f))
            a, thr = oof[oof.test == "T1"], 0.50 + 0.01 * f              # planted 90% specificity threshold
            assert sorted(a.pid) == FOLDS[0][f]
            y += list(a.label)
            s += list(a.prob)
            t2.append((oof[oof.test == "T2"].prob >= thr).mean())
            t3 = oof[oof.test == "T3"]
            held.append((t3[t3.pid.str.startswith("h")].prob >= thr).mean())
            tuep += list(t3[t3.pid.str.startswith("t")].prob >= thr)
        pick = lambda d: d[(d.model == model) & (d.run == "B") & (d.arm.isna() if arm is None else d.arm == arm)].iloc[0]
        r, q = pick(t1), pick(t23)
        assert r.auc == pytest.approx(hand_auc(y, s)) and r.auc_lo <= r.auc <= r.auc_hi
        assert q.t2_share == pytest.approx(np.mean(t2)) and q.t3_heldout_share == pytest.approx(np.mean(held))
        assert q.t3_share == pytest.approx((sum(tuep) + 3 * np.mean(held)) / 5)


def test_refusals(copy):
    d = copy / "res" / "scr_labram_A_r0_f1_s0_rand_rerun1"
    go = lambda: S.gather([copy / "res"], copy / "jobs.csv")
    go()
    f = d / "results.json"
    good = json.loads(f.read_text())
    for change, word in (({"code": {"commit": E4}}, "problems|commit"), ({"cfg": {"pool": "mean"}}, "pool"),
                         ({"status": "running"}, "missing")):
        f.write_text(json.dumps({**good, **change}))
        with pytest.raises(S.Refused, match=word):
            go()
    f.write_text(json.dumps(good))
    # a Level 0 job at e4ea966 counts as 62a949d for Study 1, but not here
    k = copy / "res" / "l0_microstates_koenig_lr_A_r0_f1_rerun1" / "results.json"
    g0 = json.loads(k.read_text())
    k.write_text(json.dumps({**g0, "code": {"commit": E4}}))
    with pytest.raises(S.Refused, match="not at 62a949d"):
        go()
    k.write_text(json.dumps(g0))
    d.rename(d.with_name("scr_labram_A_r0_f1_s0_rand"))
    with pytest.raises(S.Refused, match="not from a _rerun1"):
        go()


def test_out_folder_must_be_new(world, tmp_path):
    with pytest.raises(S.Refused, match="must be new"):
        S.run([world / "res"], world / "jobs.csv", tmp_path)
