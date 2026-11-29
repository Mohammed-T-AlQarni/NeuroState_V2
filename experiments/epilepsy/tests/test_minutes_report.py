"""minutes_report.py: the M rule, the lock check, and a small count on synthetic EDF files (no real data)."""
import hashlib

import numpy as np
import pandas as pd
import pytest

from _fakes import edf_name, fake_pid, write_csv_bi, write_tuh_edf
from experiments.epilepsy import minutes_report as MR
from experiments.epilepsy import preprocess as P


def test_propose_m_rule():
    g = pd.Series(["a"] * 10 + ["b"] * 10)
    # group a: 9 of 10 reach 20; group b: 9 of 10 reach 12, all reach 8
    a = [20.0] * 9 + [3.0]
    b = [12.0] * 9 + [8.0]
    assert MR.propose_m(pd.Series(a + b), g) == 12
    # one more patient below 12 in b: 80% at 12 -> the rule falls to 8 (100% of b, 90% of a)
    b2 = [12.0] * 8 + [8.0, 8.0]
    assert MR.propose_m(pd.Series(a + b2), g) == 8
    # nobody reaches 5 in one group -> no value in 5-20
    assert MR.propose_m(pd.Series(a + [4.9] * 10), g) is None
    # capped at 20 even if everyone has 60
    assert MR.propose_m(pd.Series([60.0] * 20), g) == 20


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_check_lock(tmp_path):
    sp = tmp_path / "splits"
    sp.mkdir()
    (sp / "t2.csv").write_text("pid\nzqaaaaaa\n")
    (sp / "LOCK.sha256").write_text(f"{_sha(sp / 't2.csv')}  t2.csv\n")
    (tmp_path / "labels.csv").write_text("pid,group,label\n")
    MR.check_lock(tmp_path, _sha(sp / "LOCK.sha256"), _sha(tmp_path / "labels.csv"))      # passes
    with pytest.raises(SystemExit):
        MR.check_lock(tmp_path, "0" * 64, None)                                          # wrong lock hash
    (sp / "t2.csv").write_text("pid\nzqbbbbbb\n")                                        # a leak injected
    with pytest.raises(SystemExit):
        MR.check_lock(tmp_path, _sha(sp / "LOCK.sha256"), None)
    (sp / "LOCK.sha256").unlink()
    with pytest.raises(SystemExit):
        MR.check_lock(tmp_path, None, None)


def test_small_count(tmp_path):
    rows, recs = [], []
    for i, (group, seconds) in enumerate([("tuep_epi", 390), ("tuep_epi", 390), ("tuep_ctrl", 390),
                                          ("tuab_train", 390), ("tuab_train", 200)]):
        pid = fake_pid(40 + i)
        edf = write_tuh_edf(tmp_path / edf_name(pid), seconds=seconds, order_seed=i)
        if i == 0:
            write_csv_bi(edf, [(200, 210, "seiz")])                   # cut +/- 60 s first
        rows.append(dict(pid=pid, group=group, label="x"))
        recs.append(dict(pid=pid, group=group, role="diag", split="", ses="s001", tok="t000", year=2010,
                         montage="02_tcp_le", path=str(edf)))
    tasks = MR.build_tasks(pd.DataFrame(rows), pd.DataFrame(recs), P.Settings(minutes=None))
    assert len(tasks) == 5 and tasks[0]["n_seizure_recordings"] == 1
    res = MR.run_tasks(tasks, workers=1)
    rep, df = MR.report(res, seconds=10, stage1_hours=1.0)
    n = df.set_index("pid").n_windows
    # 390 s = 97 windows, minus the first 15 (start skip) = 82; patient 0 also loses 140-268 s (33 windows)
    assert n[fake_pid(41)] == 82 and n[fake_pid(40)] == 82 - 33 and n[fake_pid(44)] == 50 - 15
    # tuab_train: 82 and 35 windows = 5.5 and 2.3 min -> only 50% reach 5 min -> no M in 5-20
    assert rep["proposed_M"] is None
    assert rep["groups"]["tuep_ctrl"]["clean_minutes"]["max"] == round(82 / 15, 1)
    assert rep["removals"]["tuep_epi"]["windows_start_skip"] == 30
    assert rep["removals"]["tuep_epi"]["windows_seizure"] == 33
    assert rep["patients_with_timed_seizures_cut"]["tuep_epi"] == 1
    # without the short patient the rule gives 5 (everyone has 82 windows = 5.5 min, or 3.3 for the cut one)
    res2 = [r for r in res if r["pid"] not in (fake_pid(44), fake_pid(40))]
    rep2, _ = MR.report(res2, seconds=10, stage1_hours=1.0)
    assert rep2["proposed_M"] == 5 and rep2["groups"]["tuab_train"]["below_M"]["patients"] == 0
    c = rep2["cost_at_M"]
    assert c["diagnosis_windows"] == 3 * 75 and c["stage1_gb_upper_bound"] == round(900 * (19 * 512 * 2 + 5) / 1e9, 1)
    assert not any("zq" in str(k) for k in rep2["groups"])            # aggregate only: no patient codes
