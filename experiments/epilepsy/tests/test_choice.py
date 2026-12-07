"""choice.py (PC4/09): the screening choice from validation patients only, on the fake results of test_merge.py
(PC3's runner with its stub trainer on two fake machines + PC4's Level 0 runner).

No output holds a T1-T4 row or column; a planted T1 value never reaches an output (and oof_predictions.csv is never
read beyond its `test` column); the choice equals merge.screening_choice on the full long table; late fusion is
chosen on validation too; any problem stops the run; the command line refuses --scores, --final, --test.
"""
import json
import shutil

import pandas as pd
import pytest

from experiments.epilepsy import choice as CH
from experiments.epilepsy import merge as MG

from test_merge import COMMIT, N_BOOT, _edit, copy, world  # noqa: F401  (fixtures)

TESTS = ("T1", "T2", "T3", "T4")
PLANT = 0.987654321


def _texts(out):
    return {p.name: p.read_text(encoding="utf-8") for p in out.iterdir() if p.is_file()}


def test_choice_matches_screening_choice_on_full_table(world, tmp_path):
    full_m, full = MG.run(list(world["res"].values()), world["jobs"], tmp_path / "full", scores=True, n_boot=N_BOOT)
    assert full_m.problems == []
    c = CH.run(list(world["res"].values()), world["jobs"], tmp_path / "choice")
    assert c["by_level"] == full["screening"]["by_level"] and c["by_model"] == full["screening"]["by_model"]
    assert set(c["by_level"]) == {"0", "1", "2"} and c["commits"] == [COMMIT[:12]]
    on_disk = json.loads((tmp_path / "choice" / "choice.json").read_text())
    assert on_disk["by_level"] == c["by_level"]
    for v in c["by_level"].values():
        assert set(v) == {"level", "model", "run", "arm", "val_auc", "n_folds"} and v["n_folds"] == 2


def test_late_fusion_chosen_on_validation(world, tmp_path):
    c = CH.run(list(world["res"].values()), world["jobs"], tmp_path)
    assert c["late_fusion"] == 4                                      # 2 runs x 2 folds, scratch arm
    t = pd.read_csv(tmp_path / "val_table.csv")
    fused = t[t.model == "late_fusion"]
    assert len(fused) and set(fused.test) == {"val"} and set(fused.level) == {2}
    assert "late_fusion" in c["by_model"] and c["by_model"]["late_fusion"]["n_folds"] == 2
    assert not (tmp_path / "late_fusion").exists()                    # nothing patient-level written


def test_outputs_hold_no_test_row_or_column(world, tmp_path):
    CH.run(list(world["res"].values()), world["jobs"], tmp_path)
    t = pd.read_csv(tmp_path / "val_table.csv")
    assert set(t.test) == {"val"} and list(t.columns) == CH.VAL_COLS
    assert not any(x in c for c in t.columns for x in ("flagged", "thr", "T1", "T2", "T3", "T4"))
    for name, text in _texts(tmp_path).items():
        assert not any(x in text for x in TESTS), name


def test_planted_t1_value_never_reaches_an_output(world, copy, tmp_path, monkeypatch):
    """T1 predictions of one job set to the label (a perfect T1 AUC) and to a planted value: the choice is unchanged,
    the value appears in no output, and no oof_predictions.csv is read beyond its `test` column."""
    base = CH.run(list(copy.values()), world["jobs"], tmp_path / "before")
    for jid, folder in (("scr_hybrid_B_r0_f1_s1_scratch", copy["PCb"]), ("scr_eegnet_A_r0_f0_s0_scratch", copy["PCa"])):
        f = folder / jid / "oof_predictions.csv"
        df = pd.read_csv(f, dtype={"pid": str})
        t1 = df.test == "T1"
        df.loc[t1, "prob"] = df.loc[t1, "label"].astype(float)
        df.loc[t1 & (df.label == 1), "prob"] = PLANT
        df.to_csv(f, index=False)
    reads = []
    real = pd.read_csv

    def spy(path, *a, **kw):
        reads.append((str(path), kw.get("usecols")))
        return real(path, *a, **kw)
    monkeypatch.setattr(pd, "read_csv", spy)
    after = CH.run(list(copy.values()), world["jobs"], tmp_path / "after")
    monkeypatch.undo()
    assert after["by_level"] == base["by_level"] and after["by_model"] == base["by_model"]
    oof = [(p, u) for p, u in reads if p.endswith("oof_predictions.csv")]
    assert oof and all(u == ["test"] for _, u in oof)
    for name, text in _texts(tmp_path / "after").items():
        assert str(PLANT) not in text and "0.98765" not in text, name


@pytest.mark.parametrize("plant", ["missing", "mean_pool", "no_val_file", "t4_rows", "commit"])
def test_problems_stop_the_run(world, copy, tmp_path, plant):
    jid = "scr_eegnet_A_r0_f0_s0_scratch"
    folder = copy["PCa"] / jid
    if plant == "missing":
        shutil.rmtree(folder)
    elif plant == "mean_pool":
        _edit(folder / "results.json", lambda r: r["cfg"].update(pool="mean"))
    elif plant == "no_val_file":
        (folder / "val_predictions.csv").unlink()
    elif plant == "t4_rows":
        df = pd.read_csv(folder / "oof_predictions.csv", dtype={"pid": str})
        df.loc[df.test == "T3", "test"] = "T4"
        df.to_csv(folder / "oof_predictions.csv", index=False)
    else:
        _edit(folder / "results.json", lambda r: r.update(code={"commit": "1" * 40}))
    with pytest.raises(CH.ChoiceRefused):
        CH.run(list(copy.values()), world["jobs"], tmp_path)
    assert not (tmp_path / "choice.json").exists() and not (tmp_path / "val_table.csv").exists()
    rep = json.loads((tmp_path / "merge_report.json").read_text())
    want = {"missing": "missing", "mean_pool": "pool", "no_val_file": "val", "t4_rows": "t4_early",
            "commit": "commit"}[plant]
    assert want in rep["problem_counts"]


def _val_rows(model, level, run, arm, aucs):
    return [{"test": "val", "score": "prob", "round": "l0" if level == 0 else "scr", "level": level, "model": model,
             "run": run, "arm": arm, "repeat": 0, "fold": f, "seed": None if level == 0 else 0, "auc": a}
            for f, a in enumerate(aucs)]


def test_secondary_versions_are_not_level_candidates():
    """PC4/11 (preregistration): Koenig 2002 features and LaBraM rand are secondary. Even when they have the best
    validation AUC they win no level and are not their model's pick; by model they are listed separately."""
    t = pd.DataFrame(
        _val_rows("microstates_lr", 0, "A", None, [0.70, 0.70]) +
        _val_rows("microstates_koenig_lr", 0, "B", None, [0.90, 0.90]) +             # best at level 0, secondary
        _val_rows("spectral_lr", 0, "C", None, [0.60, 0.60]) +
        _val_rows("labram", 3, "A", "scratch", [0.75, 0.75]) +
        _val_rows("labram", 3, "B", "pre", [0.80, 0.80]) +
        _val_rows("labram", 3, "C", "rand", [0.95, 0.95]))                          # best labram, secondary
    lv = MG.screening_choice(t)
    assert (lv["0"]["model"], lv["0"]["run"]) == ("microstates_lr", "A")
    assert (lv["3"]["model"], lv["3"]["run"], lv["3"]["arm"]) == ("labram", "B", "pre")
    bm = MG.screening_choice(t, by="model")
    assert bm["labram"]["arm"] == "pre" and bm["labram"]["secondary"] is False
    assert bm["labram_rand"] == {"level": 3, "model": "labram", "run": "C", "arm": "rand", "val_auc": 0.95,
                                 "n_folds": 2, "secondary": True}
    assert bm["microstates_koenig_lr"]["secondary"] is True and bm["microstates_koenig_lr"]["run"] == "B"
    assert bm["microstates_lr"]["secondary"] is False and set(bm) == {
        "microstates_lr", "microstates_koenig_lr", "spectral_lr", "labram", "labram_rand"}


def test_cli(world, tmp_path, capsys):
    args = ["--results", *map(str, world["res"].values()), "--jobs", str(world["jobs"]), "--out", str(tmp_path)]
    assert CH.main(args) == 0
    assert capsys.readouterr().out.startswith("choice written to")
    for bad in (["--scores"], ["--final"], ["--test", "T1"]):
        with pytest.raises(SystemExit):
            CH.main(args + bad)


def test_cli_refused_on_problem(world, copy, tmp_path, capsys):
    shutil.rmtree(copy["PCb"] / "scr_hybrid_B_r0_f1_s1_scratch")
    args = ["--results", *map(str, copy.values()), "--jobs", str(world["jobs"]), "--out", str(tmp_path)]
    assert CH.main(args) == 1 and capsys.readouterr().out.startswith("CHOICE REFUSED")
