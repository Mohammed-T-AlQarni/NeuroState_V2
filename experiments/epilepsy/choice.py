"""Screening choice from VALIDATION patients only (PC4; ops prompt PC4/09, 7 Dec).

    python -m experiments.epilepsy.choice --results <folder> [<folder> ...] --jobs jobs.csv --out <dir>

Picks the best setting per level, and per model for the report, by mean validation AUC over the screening folds
(merge.screening_choice; Level 0 jobs and late fusion included), without any T1, T2, T3 or T4 number ever being
computed or written:

  1. merge.merge(..., val_only=True): every job's predictions are read from val_predictions.csv only; its
     oof_predictions.csv (T1-T3) is never loaded (only its `test` column is read, for the T4 check). The merge's
     checks run as usual: completeness (`missing`), duplicates, split lock, machine and commit per unit, T4, labels,
     the pool check (PC4/08), plus `val` (a job without val_predictions.csv).
  2. merge.late_fusion(m): late fusion per EEGNet arm from the saved validation predictions (Study 1's rule:
     0.5 x EEGNet seed ensemble + 0.5 x microstates_lr of the same run, repeat and fold); its checks run too.
     Nothing patient-level is written.
  3. ANY problem stops the run: merge_report.md / .json are written, no choice.
  4. The validation metric table (merge.job_rows on the validation rows) and merge.screening_choice by level and
     by model. Outputs: choice.json and val_table.csv (validation rows only, aggregate per job, no patient code),
     plus the merge report.

Refused: --scores, --final, --test (anything but validation patients). Run it only when shared/DECISIONS.md allows
the screening choice (Study 1: after Study 2 is dated, 6-7 Dec).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from experiments.epilepsy import merge as MG

ROUNDS = ("scr", "l0")
VAL_COLS = ["job_id", "round", "model", "level", "run", "repeat", "fold", "seed", "arm", "machine", "commit",
            "test", "score", "n_test", "n_train", "auc", "bal_acc", "sens_at_90spec", "brier"]


class ChoiceRefused(RuntimeError):
    """The choice was not made: the merge found problems (listed in merge_report.md)."""


def val_table(m: MG.Merge) -> pd.DataFrame:
    """Validation metrics per job (late fusion included). Every entry holds only validation rows already; this is
    checked again before and after the metrics, so a non-validation row can never reach the table."""
    for e in m.all_entries():
        if not (e.preds["test"] == "val").all():
            raise AssertionError(f"{e.id}: a non-validation row reached the choice")
    t = pd.DataFrame([r for e in m.all_entries() for r in MG.job_rows(e)], columns=MG.LONG_COLS)
    if not (t["test"] == "val").all():
        raise AssertionError("a non-validation row reached the validation table")
    return t[VAL_COLS]


def run(folders, jobs_csv, out_dir, rounds=ROUNDS) -> dict:
    """Validation-only screening choice. Returns {"by_level", "by_model"}; raises ChoiceRefused on any problem."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    m = MG.merge(folders, jobs_csv, final=False, val_only=True)
    MG.late_fusion(m)                                   # no out_dir: no patient-level file
    MG.write_report(m, out)
    if m.problems:
        raise ChoiceRefused(f"{len(m.problems)} problem(s): no choice made; see {out / 'merge_report.md'}")
    table = val_table(m)
    choice = {"by_level": MG.screening_choice(table, rounds=rounds),
              "by_model": MG.screening_choice(table, rounds=rounds, by="model"),
              "rule": "mean validation AUC over the screening folds (seeds averaged per fold first); "
                      "validation patients only", "rounds": list(rounds), "metric": "auc", "score": "prob",
              "jobs": int(len(m.entries)), "late_fusion": int(len(m.fusion)), "fake": m.fake,
              "commits": sorted({c[:12] for e in m.all_entries() for c in e.commits})}
    table.to_csv(out / "val_table.csv", index=False)
    (out / "choice.json").write_text(json.dumps(choice, indent=1), encoding="utf-8")
    return choice


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+", required=True, help="results folders (one per machine)")
    ap.add_argument("--jobs", required=True, help="jobs.csv of the screening round and Level 0")
    ap.add_argument("--out", required=True)
    # refused on purpose: the choice never computes a test number
    for flag in ("--scores", "--final"):
        ap.add_argument(flag, action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--test", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.scores or a.final or (a.test is not None and a.test != "val"):
        ap.error("choice.py uses validation patients only: --scores, --final and --test are refused "
                 "(test numbers come from merge.py --scores when rule 14a allows)")
    try:
        c = run(a.results, a.jobs, a.out)
    except ChoiceRefused as e:
        print(f"CHOICE REFUSED: {e}")
        return 1
    print(f"choice written to {Path(a.out) / 'choice.json'}: " +
          "; ".join(f"level {k} {v['model']} {v['run']} {v['arm'] or ''}".strip() for k, v in c["by_level"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
