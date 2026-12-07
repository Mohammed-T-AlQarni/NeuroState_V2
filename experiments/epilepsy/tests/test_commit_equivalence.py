"""Rule 12 exception (DECISIONS 7 Dec, "PC4/12 question, option (a)"; PC4/13): a Level 0 job at e4ea966 counts as
62a949d. Only that pair, only Level 0 jobs; everything else stays a `commit` problem. Fake predictions only."""
import json

import numpy as np
import pandas as pd
import pytest

from experiments.epilepsy import merge as M

E4 = "e4ea966c9f4fdae86078a3c586d8d7906f9d5ec8"       # Level 0 confirmation (PC4/12)
C62 = "62a949dd288a06b5516c199418c777c286b813c1"      # deep confirmation
OTHER = "1" * 40
PIDS = [f"p{i:02d}" for i in range(30)]
LABELS = {p: i % 2 for i, p in enumerate(PIDS)}


def _preds(rng, pids, tests=("T1",)):
    rows = [{"pid": p, "test": t, "label": LABELS[p], "prob": float(rng.uniform())} for t in tests for p in pids]
    return pd.DataFrame(rows)


def _entry(round_, model, run, arm, r, f, seed, commit, preds, unit=None):
    return M.Entry(id=f"{round_}_{model}_{run}_r{r}_f{f}_s{seed}_{arm}", round=round_, model=model, run=run, repeat=r,
                   fold=f, seed=seed, arm=arm, machine="PCx", commits=(commit,), lock="L", n_train=100,
                   unit=unit or f"{round_}_r{r}_f{f}_s{seed}", preds=preds)


def _merge(expected_rows, entries):
    ex = pd.DataFrame(expected_rows, columns=["job_id", "round", "model", "run", "repeat", "fold", "seed", "arm"])
    return M.Merge(expected=ex.astype(object), entries={e.id: e for e in entries})


def _conf_world(deep_commit, l0_commit):
    """Level 1 shallow A scratch vs Level 0 spectral_gbm A, confirmation round, 2 repeats x 3 folds, seed 0."""
    rng = np.random.default_rng(0)
    rows, entries = [], []
    for r in range(2):
        order = np.random.default_rng(10 + r).permutation(PIDS)
        for f in range(3):
            pids = sorted(order[f::3])
            for model, arm, commit in (("shallow", "scratch", deep_commit), ("spectral_gbm", None, l0_commit)):
                e = _entry("conf", model, "A", arm, r, f, 0, commit, _preds(rng, pids))
                entries.append(e)
                rows.append([e.id, "conf", model, "A", str(r), str(f), "0", arm if arm else np.nan])
    return _merge(rows, entries)


SPEC = M.Spec("level_vs_level_below", "level 1 (shallow) vs level 0 (spectral_gbm)", "conf",
              ("shallow", "A", "scratch"), ("spectral_gbm", "A", None))


def test_the_list_holds_only_the_decided_pair():
    assert len(M.EQUIVALENT_COMMITS) == 1
    eq = M.EQUIVALENT_COMMITS[0]
    assert (eq["commit"], eq["same_as"], tuple(eq["levels"]), eq["decided"]) == (E4, C62, (0,), "2026-12-07")
    assert eq["reason"]


@pytest.mark.parametrize("commit,level,counted", [
    (E4, 0, C62),          # Level 0 at e4ea966: counts as 62a949d
    (C62, 0, C62),
    (E4, 1, E4), (E4, 2, E4), (E4, 3, E4),    # a deep job at e4ea966 stays e4ea966
    (OTHER, 0, OTHER),     # any other commit stays itself
    (E4[:7], 0, E4[:7]),   # only full hashes are listed
    ("unknown", 0, "unknown")])
def test_rule12_commit(commit, level, counted):
    assert M.rule12_commit(commit, level) == counted


def test_level0_at_e4ea966_vs_deep_at_62a949d_is_complete():
    m = _conf_world(deep_commit=C62, l0_commit=E4)
    out = M.run_comparison(m, SPEC, n_boot=50)
    assert out["status"] == "complete" and m.problems == []
    assert out["commit"] == C62[:12] and out["commits_equivalent"] == f"{C62[:12]}+{E4[:12]}"
    assert m.equivalent == [{"what": SPEC.name, "commits": [C62[:12], E4[:12]]}]


def test_one_commit_everywhere_needs_no_equivalence():
    m = _conf_world(deep_commit=C62, l0_commit=C62)
    out = M.run_comparison(m, SPEC, n_boot=50)
    assert out["status"] == "complete" and "commits_equivalent" not in out and m.equivalent == []


@pytest.mark.parametrize("deep,l0", [(E4, C62),       # a deep job at e4ea966 is still a commit problem
                                     (E4, E4),        # deep at e4ea966 vs Level 0 counted as 62a949d
                                     (C62, OTHER),    # Level 0 at any other commit
                                     (OTHER, E4)])    # deep at another commit
def test_other_mismatches_stay_mixed_commits(deep, l0):
    m = _conf_world(deep_commit=deep, l0_commit=l0)
    out = M.run_comparison(m, SPEC, n_boot=50)
    assert out["status"] == "mixed_commits" and "diff_mean" not in out
    assert [p.check for p in m.problems] == ["commit"] and m.equivalent == []


def test_unit_check():
    rng = np.random.default_rng(1)
    p = _preds(rng, PIDS[:4])
    ok = _merge([], [_entry("conf", "spectral_gbm", "A", None, 0, 0, 0, E4, p, unit="u"),
                     _entry("conf", "shallow", "A", "scratch", 0, 0, 0, C62, p, unit="u")])
    M._check_units(ok)
    assert ok.problems == [] and ok.equivalent == [{"what": "u", "commits": [C62[:12], E4[:12]]}]
    for a, b in (("shallow", "hybrid"), ("spectral_gbm", "spectral_gbm")):   # deep at e4ea966 / Level 0 vs other
        bad = _merge([], [_entry("conf", a, "A", "scratch", 0, 0, 0, E4 if a == "shallow" else OTHER, p, unit="u"),
                          _entry("conf", b, "A", "pre", 0, 0, 1, C62 if a == "shallow" else E4, p, unit="u")])
        M._check_units(bad)
        assert [q.what for q in bad.problems if q.check == "commit"] == ["u"]


def _fusion_world(eeg_commit, ms_commit):
    rng = np.random.default_rng(2)
    pids = PIDS[:10]
    eeg = _entry("scr", "eegnet", "A", "scratch", 0, 0, 0, eeg_commit, _preds(rng, pids, ("val", "T1")))
    ms = M.Entry(id="l0_microstates_lr_A_r0_f0", round="l0", model="microstates_lr", run="A", repeat=0, fold=0,
                 seed=None, arm=None, machine="PC4", commits=(ms_commit,), lock="L", n_train=100, unit="l0_r0_f0",
                 preds=_preds(rng, pids, ("val", "T1")))
    rows = [[eeg.id, "scr", "eegnet", "A", "0", "0", "0", "scratch"],
            [ms.id, "l0", "microstates_lr", "A", "0", "0", np.nan, np.nan]]
    m = _merge(rows, [eeg, ms])
    M.late_fusion(m)
    return m


def test_late_fusion_level0_part_counts_as_62a949d():
    m = _fusion_world(eeg_commit=C62, ms_commit=E4)
    st = m.fusion_status[0]
    assert m.problems == [] and st["complete"]
    fused = m.fusion[st["id"]]
    assert fused.commits == (C62, E4) and fused.rule12 == (C62,)      # raw commits kept; counted as one
    assert M._rule12_commits([fused]) == [C62]


@pytest.mark.parametrize("eeg,ms", [(E4, C62), (C62, OTHER)])
def test_late_fusion_other_mismatch_is_a_problem(eeg, ms):
    m = _fusion_world(eeg_commit=eeg, ms_commit=ms)
    assert [p.check for p in m.problems] == ["commit"] and not m.fusion_status[0]["complete"]


def test_report_lists_the_equivalence(tmp_path):
    m = _conf_world(deep_commit=C62, l0_commit=E4)
    M.run_comparison(m, SPEC, n_boot=50)
    rep = M.write_report(m, tmp_path).read_text(encoding="utf-8")
    assert "Problems (0)" in rep and "Commits counted as one (1; Level 0 only" in rep and E4[:12] in rep
    js = json.loads((tmp_path / "merge_report.json").read_text(encoding="utf-8"))
    assert js["equivalent_commits"] == m.equivalent
