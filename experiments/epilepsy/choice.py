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

Study 2 (--study 2; PC4/18; shared/STUDY2_PREREGISTRATION.md, *Rounds*, step 2):

    python -m experiments.epilepsy.choice --study 2 --results <folder> [...] --jobs s2scr_jobs.csv --out <dir>
        [--date YYYY-MM-DD]

The run and arm with the highest mean VALIDATION AUC of labram_ms over the screening folds (seeds averaged per fold
first); the baseline labram uses the same run and arm. Ties (means within TIE_TOL) go to the smaller run letter, then
to `scratch`, and are listed in the output. The merge is merge.merge(..., val_only=True, study=2): Study 2 jobs only,
validation predictions only, every Study 2 check; jobs.csv must list only s2scr_ jobs. Outputs:
choice_s2scr_<date>.json (rule, choice, ties, the mean validation AUC per model, run and arm), val_table_s2scr.csv
(validation rows per job) and the merge report. No T1-T4 number is computed or written.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import pandas as pd

from experiments.epilepsy import jobs as J
from experiments.epilepsy import merge as MG

ROUNDS = ("scr", "l0")
S2_ROUND = "s2scr"
S2_MODEL, S2_BASELINE = "labram_ms", "labram"
TIE_TOL = 1e-9                     # two mean validation AUCs closer than this are a tie (float sums of 5 values)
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


# ------------------------------------------------------------------------------------------------ Study 2
def study2_table(val: pd.DataFrame) -> pd.DataFrame:
    """Mean validation AUC per (model, run, arm) over the Study 2 screening folds; seeds averaged per fold first.
    Columns: model, run, arm, val_auc, n_folds; ordered model (labram_ms first), run, arm (scratch first)."""
    sub = val.loc[(val["test"] == "val") & (val["score"] == "prob") & (val["round"] == S2_ROUND),
                  ["test", "model", "run", "arm", "repeat", "fold", "seed", "auc"]]
    if not (sub["test"] == "val").all():
        raise AssertionError("the Study 2 choice read a non-validation row")
    per = (sub.groupby(["model", "run", "arm", "repeat", "fold"])["auc"].mean()
           .groupby(["model", "run", "arm"]).agg(["mean", "count"]).reset_index()
           .rename(columns={"mean": "val_auc", "count": "n_folds"}))
    order = {S2_MODEL: 0, S2_BASELINE: 1}
    per["_k"] = [(order.get(m, 2), r, J.ARMS.index(a) if a in J.ARMS else 9) for m, r, a in
                 zip(per["model"], per["run"], per["arm"])]
    return per.sort_values("_k").drop(columns="_k").reset_index(drop=True)


def study2_choice(table: pd.DataFrame) -> dict:
    """The preregistered rule on study2_table's output: labram_ms's best run and arm; ties within TIE_TOL to the
    smaller run letter, then scratch; the baseline (labram) at the same run and arm."""
    ms = table[table["model"] == S2_MODEL]
    if ms.empty:
        raise ChoiceRefused(f"no {S2_MODEL} validation rows")
    best = float(ms["val_auc"].max())
    tied = ms[ms["val_auc"] >= best - TIE_TOL].copy()
    tied["_k"] = [(r, J.ARMS.index(a)) for r, a in zip(tied["run"], tied["arm"])]
    tied = tied.sort_values("_k")
    pick = tied.iloc[0]
    base = table[(table["model"] == S2_BASELINE) & (table["run"] == pick["run"]) & (table["arm"] == pick["arm"])]
    if len(base) != 1:
        raise ChoiceRefused(f"the baseline {S2_BASELINE} has no validation rows at run {pick['run']} {pick['arm']}")
    return {"run": pick["run"], "arm": pick["arm"],
            S2_MODEL: {"model": S2_MODEL, "run": pick["run"], "arm": pick["arm"],
                       "val_auc": float(pick["val_auc"]), "n_folds": int(pick["n_folds"])},
            S2_BASELINE: {"model": S2_BASELINE, "run": pick["run"], "arm": pick["arm"],
                          "val_auc": float(base.iloc[0]["val_auc"]), "n_folds": int(base.iloc[0]["n_folds"])},
            "ties": [{"run": r["run"], "arm": r["arm"], "val_auc": float(r["val_auc"])} for _, r in tied.iterrows()]
            if len(tied) > 1 else []}


def run_study2(folders, jobs_csv, out_dir, date=None) -> dict:
    """The Study 2 screening choice (validation only). Raises ChoiceRefused on any merge problem."""
    date = date or dt.date.today().isoformat()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    m = MG.merge(folders, jobs_csv, final=False, val_only=True, study=2)
    rounds = sorted(set(m.expected["round"]))
    if rounds != [S2_ROUND]:
        m.problem("study", "jobs.csv", f"rounds {rounds}: the Study 2 choice reads the screening round ({S2_ROUND}) "
                                       "only")
    MG.write_report(m, out)
    if m.problems:
        raise ChoiceRefused(f"{len(m.problems)} problem(s): no choice made; see {out / 'merge_report.md'}")
    val = val_table(m)
    table = study2_table(val)
    pick = study2_choice(table)
    choice = {"study": 2, "date": date,
              "rule": f"the run and arm with the highest mean validation AUC of {S2_MODEL} over the screening folds "
                      f"(seeds averaged per fold first); {S2_BASELINE} uses the same run and arm; ties (within "
                      f"{TIE_TOL:g}) to the smaller run letter, then scratch; validation patients only",
              "preregistration": "shared/STUDY2_PREREGISTRATION.md, Rounds, step 2",
              "chosen": {"run": pick["run"], "arm": pick["arm"]}, "by_model": {k: pick[k] for k in
                                                                              (S2_MODEL, S2_BASELINE)},
              "ties": pick["ties"], "table": table.to_dict(orient="records"), "rounds": [S2_ROUND], "metric": "auc",
              "score": "prob", "test": "val", "jobs": int(len(m.entries)), "fake": m.fake,
              "commits": sorted({c[:12] for e in m.entries.values() for c in e.commits})}
    val.to_csv(out / "val_table_s2scr.csv", index=False)
    (out / f"choice_s2scr_{date}.json").write_text(json.dumps(choice, indent=1), encoding="utf-8")
    return choice


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+", required=True, help="results folders (one per machine)")
    ap.add_argument("--jobs", required=True, help="jobs.csv of the screening round and Level 0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--study", type=int, choices=MG.STUDIES, default=1, help="2: the Study 2 choice (PC4/18)")
    ap.add_argument("--date", help="Study 2: date in the output name (default today)")
    # refused on purpose: the choice never computes a test number
    for flag in ("--scores", "--final"):
        ap.add_argument(flag, action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--test", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.scores or a.final or (a.test is not None and a.test != "val"):
        ap.error("choice.py uses validation patients only: --scores, --final and --test are refused "
                 "(test numbers come from merge.py --scores when rule 14a allows)")
    if a.study == 2:
        try:
            c = run_study2(a.results, a.jobs, a.out, a.date)
        except ChoiceRefused as e:
            print(f"CHOICE REFUSED: {e}")
            return 1
        print(f"Study 2 choice written to {Path(a.out) / ('choice_s2scr_' + c['date'] + '.json')}: run "
              f"{c['chosen']['run']} {c['chosen']['arm']}" + (f" (tie broken: {len(c['ties'])} tied)" if c["ties"] else ""))
        return 0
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
