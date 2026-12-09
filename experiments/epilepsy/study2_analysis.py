"""The preregistered Study 2 analysis (ops repo shared/STUDY2_PREREGISTRATION.md, *Outcome, comparison and
statistics*; PC4/19), from saved predictions only: LaBraM-MS vs LaBraM.

    python -m experiments.epilepsy.study2_analysis --results <folder> [...] --jobs s2_jobs.csv
        --choice choice_s2scr_<date>.json --side-variables oof_side_variables.csv --out <new dir>
        [--scores] [--n-boot 2000]

Gathering (always): merge.merge(..., study=2) over the folders (Study 2 mode: only s2scr_ / s2conf_ jobs, every job at
62a949d, gated attention, one machine and one commit per unit, no T4 row, no Study 1 or exploratory job or folder).
Refused (Refused, exit 2, nothing written) on ANY merge problem and if
    - the choice file is not a Study 2 choice, or
    - jobs.csv is not exactly the confirmation jobs of the chosen run and arm (both models, 3 repeats x 5 folds x
      5 seeds = 150), optionally with the 60 screening jobs (both models, runs A-C, both arms, repeat 0, folds 0-4,
      seed 0), all or none; with --scores the screening jobs are required (a preregistered secondary). A job of
      another run or arm in confirmation is refused (in jobs.csv, or as a finished folder: `unexpected`).
Without --scores only gather_report.md / .json are written: counts, machines, commits; no metric.

With --scores (only after the team's go in shared/DECISIONS.md; PC4/20), into <out> (a new folder):
    s2_primary.csv           THE primary test (one test, no correction): T1 AUC, labram_ms minus labram, at the chosen
                             run and arm, confirmation; merge.run_comparison: seeds averaged per fold, 15 fold-repeats,
                             corrected resampled t-test two-sided, paired patient bootstrap 95% interval.
    s2_t1.csv                secondary, no test: each model's T1 row (final_analysis.t1_row: AUC pooled per repeat,
                             mean over repeats, patient bootstrap 95% interval; balanced accuracy, sensitivity and
                             specificity at the validation threshold; sensitivity at 90% specificity; ECE) and the
                             side-variable reference row of the chosen run (final_analysis.reference_rows).
    s2_short_recordings.csv  secondary: the 1, 2, 5, 10 and 14-minute scores (final_analysis.t1_short_rows).
    s2_t2_t3.csv             secondary: T2 share of normals flagged; T3 combined share of the 52 with its parts
                             (final_analysis.t2_t3_row, Study 1's rule of DECISIONS 8 Dec).
    s2_screening_t1.csv      secondary: both arms in screening for both models (runs A-C, 5 folds, 1 seed, repeat 0):
                             T1 AUC with the patient bootstrap interval; no test. Run C carries Study 1's TUAB caveat.
    study2_report.md / study2.json
T4 is not computed (it opens with Study 1's T4); a T4 row anywhere is refused (merge `t4_early`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.epilepsy import final_analysis as FA
from experiments.epilepsy import jobs as J
from experiments.epilepsy import merge as M
from experiments.epilepsy import stats

MODEL, BASELINE = "labram_ms", "labram"
CONF, SCR = "s2conf", "s2scr"
SCR_RUNS = ("A", "B", "C")
TUAB_RUN = "C"
Refused = FA.Refused


# ------------------------------------------------------------------------------------------------ gathering
def chosen(choice: dict) -> tuple:
    """(run, arm) of the recorded Study 2 screening choice (choice.py --study 2)."""
    if choice.get("study") != 2 or "chosen" not in choice:
        raise Refused("the choice file is not a Study 2 screening choice (choice_s2scr_<date>.json)")
    c = choice["chosen"]
    if c.get("run") not in SCR_RUNS or c.get("arm") not in J.ARMS:
        raise Refused(f"the Study 2 choice names an unknown setting: {c}")
    return c["run"], c["arm"]


def expected_jobs(run, arm, screening=True) -> pd.DataFrame:
    """The 150 confirmation jobs of the chosen setting [and the 60 screening jobs] (jobs.csv layout)."""
    conf = J.make_job_list(CONF, list(J.S2_MODELS), [run], range(3), range(5), range(5), arms=(arm,))
    if not screening:
        return conf
    scr = J.make_job_list(SCR, list(J.S2_MODELS), list(SCR_RUNS), [0], range(5), [0], J.ARMS)
    return pd.concat([conf, scr], ignore_index=True)


def gather(folders, jobs_csv, choice: dict, scores=False) -> M.Merge:
    """merge.merge(study=2) + every refusal of the module docstring. Reads no metric."""
    run, arm = chosen(choice)
    ex = M.read_expected(jobs_csv)
    have = set(ex.job_id)
    with_scr = bool(set(ex["round"]) & {SCR})
    want = set(expected_jobs(run, arm, screening=with_scr).job_id)
    if have != want or len(ex) != len(want):
        bad = sorted(have - want)
        raise Refused(f"jobs.csv is not the Study 2 list for run {run} {arm} (150 confirmation jobs"
                      f"{' + 60 screening jobs' if with_scr else ''}): {len(bad)} extra (e.g. {', '.join(bad[:2]) or '-'}),"
                      f" {len(want - have)} missing")
    if scores and not with_scr:
        raise Refused("--scores needs the 60 screening jobs in jobs.csv and their folders (preregistered secondary: "
                      "both arms in screening)")
    m = M.merge(folders, jobs_csv, final=False, study=2)
    if m.problems:
        counts = pd.Series([p.check for p in m.problems]).value_counts().to_dict()
        first = "; ".join(f"{p.check} {p.what}" for p in m.problems[:3])
        raise Refused("merge problems (no table written): " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
                      + f". First: {first}")
    return m


def gather_summary(m: M.Merge, choice: dict) -> dict:
    run, arm = chosen(choice)
    ex = m.expected
    by = {}
    for e in m.entries.values():
        k = f"{e.round}/{e.model}/{e.machine}"
        by[k] = by.get(k, 0) + 1
    conf_units = {e.unit for e in m.entries.values() if e.round == CONF}
    unit_machines = {}
    for e in m.entries.values():
        unit_machines.setdefault(e.unit, set()).add(e.machine)
    return {"fake": m.fake, "chosen": {"run": run, "arm": arm}, "jobs_expected": int(len(ex)),
            "jobs_finished": len(m.entries),
            "by_round": {r: int((ex["round"] == r).sum()) for r in sorted(ex["round"].unique())},
            "confirmation_units": len(conf_units),
            "units_on_one_machine": sum(len(v) == 1 for v in unit_machines.values()),
            "by_round_model_machine": dict(sorted(by.items())), "problems": len(m.problems),
            "superseded": len(m.superseded),
            "commits": sorted({c[:12] for e in m.entries.values() for c in e.commits}),
            "pool": M.POOL_REQUIRED}                 # merge's `pool` check passed for every job (a problem otherwise)


# ------------------------------------------------------------------------------------------------ tables
def primary(m: M.Merge, run, arm, n_boot=stats.N_BOOT) -> pd.DataFrame:
    """The one preregistered test: labram_ms minus labram, T1 AUC, confirmation, chosen run and arm."""
    spec = M.Spec("study2_primary", f"{MODEL} vs {BASELINE} run {run} {arm}", CONF, (MODEL, run, arm),
                  (BASELINE, run, arm))
    try:
        r = M.run_comparison(m, spec, n_boot=n_boot)
    except ValueError as err:
        raise Refused(f"primary: {err}") from err
    if r["status"] != "complete" or m.problems:
        raise Refused(f"primary comparison is {r['status']}: {'; '.join(r.get('missing', [])[:3])}")
    r["ci_excludes_0"] = bool(r["boot_lo"] > 0 or r["boot_hi"] < 0)
    r["significant_0.05"] = bool(r["corrected_p"] < 0.05)
    first = ["family", "name", "a", "b", "status", "n_folds", "auc_a", "auc_b", "diff_mean", "better", "worse",
             "corrected_t", "corrected_p", "significant_0.05", "boot_diff", "boot_lo", "boot_hi", "ci_excludes_0",
             "boot_p", "n_boot", "commit"]
    df = pd.DataFrame([r])
    return df[[c for c in first if c in df] + [c for c in df if c not in first and c != "missing"]]


def analyse(m: M.Merge, choice: dict, side_csv=None, n_boot=stats.N_BOOT) -> dict:
    run, arm = chosen(choice)
    t1, short, t23 = [], [], []
    for model in (MODEL, BASELINE):
        folds = FA.fold_ensembles(m, CONF, (model, run, arm))
        base = {"model": model, "round": CONF, "run": run, "arm": arm}
        t1.append({**base, **FA.t1_row(folds, n_boot)})
        short += [{**base, **r} for r in FA.t1_short_rows(folds, n_boot)]
        t23.append({**base, **FA.t2_t3_row(folds)})
    ref = [{**{k: v for k, v in r.items() if k not in ("level", "chosen")}, "round": "reference"}
           for r in FA.reference_rows(side_csv, n_boot) if r["run"] == run]
    t1 += ref
    short += [{"model": r["model"], "round": "reference", "run": r["run"], "arm": None,
               "score": "side variables (no EEG)", "minutes": None,
               **{k: r[k] for k in ("auc", "auc_lo", "auc_hi", "n_patients", "n_repeats", "n_folds")}} for r in ref]
    t1 = pd.DataFrame(t1)
    t1["ci_excludes_0.5"] = (t1["auc_lo"] > 0.5) | (t1["auc_hi"] < 0.5)
    scr = []
    for model in (MODEL, BASELINE):
        for r in SCR_RUNS:
            for a in J.ARMS:
                folds = FA.fold_ensembles(m, SCR, (model, r, a))
                row = FA._auc_with_ci({k: FA._t1(v) for k, v in folds.items()}, n_boot)
                scr.append({"model": model, "round": SCR, "run": r, "arm": a, "chosen": (r, a) == (run, arm),
                            "tuab_caveat": r == TUAB_RUN, **{k: row[k] for k in
                            ("auc", "auc_lo", "auc_hi", "n_patients", "n_repeats", "n_folds", "n_boot")}})
    return {"s2_primary": primary(m, run, arm, n_boot), "s2_t1": t1, "s2_short_recordings": pd.DataFrame(short),
            "s2_t2_t3": pd.DataFrame(t23), "s2_screening_t1": pd.DataFrame(scr)}


# ------------------------------------------------------------------------------------------------ outputs
def _f(x, nd=3):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def write_gather(m: M.Merge, choice: dict, out: Path) -> dict:
    g = gather_summary(m, choice)
    (out / "gather_report.json").write_text(json.dumps(g, indent=1), encoding="utf-8")
    fake = " (FAKE DATA)" if m.fake else ""
    lines = [f"# Study 2 gathering (no scores){fake}", "",
             f"Chosen setting (screening, validation only): run {g['chosen']['run']} {g['chosen']['arm']}", "",
             f"Jobs finished: {g['jobs_finished']} / {g['jobs_expected']}; problems: {g['problems']}; confirmation units:"
             f" {g['confirmation_units']}; units on one machine: {g['units_on_one_machine']}", ""]
    lines += [f"- {k}: {v}" for k, v in g["by_round_model_machine"].items()]
    lines += ["", f"Commits: {', '.join(g['commits'])}; pool: {g['pool']}; superseded: {g['superseded']}",
              ""]
    (out / "gather_report.md").write_text("\n".join(lines), encoding="utf-8")
    return g


def write_tables(res: dict, m: M.Merge, choice: dict, out: Path, n_boot) -> None:
    for name, df in res.items():
        df.to_csv(out / f"{name}.csv", index=False)
    p = res["s2_primary"].iloc[0]
    meta = {**gather_summary(m, choice), "n_boot": n_boot, "boot_seed": stats.BOOT_SEED,
            "primary": {k: (p[k].item() if hasattr(p[k], "item") else p[k]) for k in
                        ("diff_mean", "boot_diff", "boot_lo", "boot_hi", "corrected_t", "corrected_p", "better",
                         "worse", "n_folds", "auc_a", "auc_b")}}
    (out / "study2.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    fake = " (FAKE DATA)" if m.fake else ""
    t1 = res["s2_t1"]
    lines = [f"# Study 2 preregistered analysis: LaBraM-MS vs LaBraM{fake}", "",
             f"Confirmation, run {p['a'].split('/')[1]} {p['a'].split('/')[2]}; seeds averaged per fold; bootstrap "
             f"{n_boot} resamples, seed {stats.BOOT_SEED}. T4 not computed.", "",
             "## Primary (one test, no correction)", "",
             "| T1 AUC difference, labram_ms minus labram | 95% CI (paired patient bootstrap) | t | p | folds better / "
             "worse |", "|---|---|---|---|---|",
             f"| {_f(p['diff_mean'])} (bootstrap {_f(p['boot_diff'])}) | [{_f(p['boot_lo'])}, {_f(p['boot_hi'])}] | "
             f"{_f(p['corrected_t'], 2)} | {_f(p['corrected_p'])} | {int(p['better'])} / {int(p['worse'])} |", "",
             "## T1 (secondary, no test)", "", "| model | T1 AUC [95% CI] | bal. acc. at thr | sens at 90% spec | ECE |",
             "|---|---|---|---|---|"]
    for _, r in t1.iterrows():
        lines.append(f"| {r['model']} | {_f(r['auc'])} [{_f(r['auc_lo'])}, {_f(r['auc_hi'])}] | "
                     f"{_f(r.get('bal_acc_at_thr'))} | {_f(r.get('sens_at_90spec'))} | {_f(r.get('ece'))} |")
    lines += ["", "Other secondary tables: s2_t2_t3.csv, s2_short_recordings.csv, s2_screening_t1.csv (run C: Study 1's "
              "TUAB caveat).", ""]
    (out / "study2_report.md").write_text("\n".join(lines), encoding="utf-8")


def run(folders, jobs_csv, choice: dict, out_dir, side_csv=None, scores=False, n_boot=stats.N_BOOT):
    out = Path(out_dir)
    if out.exists():
        raise Refused(f"{out} exists: the output folder must be new (nothing is overwritten)")
    m = gather(folders, jobs_csv, choice, scores)
    res = analyse(m, choice, side_csv, n_boot) if scores else None
    out.mkdir(parents=True)
    write_gather(m, choice, out)
    if res is not None:
        write_tables(res, m, choice, out, n_boot)
    return m, res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+", required=True, help="Study 2 folders (s2conf_ and s2scr_ jobs)")
    ap.add_argument("--jobs", required=True, help="the 150 confirmation + 60 screening jobs (expected_jobs())")
    ap.add_argument("--choice", required=True, help="choice_s2scr_<date>.json (choice.py --study 2)")
    ap.add_argument("--out", required=True, help="a new folder")
    ap.add_argument("--side-variables", help="oof_side_variables.csv (reference row of the chosen run)")
    ap.add_argument("--scores", action="store_true", help="compute the tables (only after the team's go; PC4/20)")
    ap.add_argument("--n-boot", type=int, default=stats.N_BOOT)
    a = ap.parse_args(argv)
    choice = json.loads(Path(a.choice).read_text(encoding="utf-8"))
    try:
        m, res = run(a.results, a.jobs, choice, a.out, a.side_variables, a.scores, a.n_boot)
    except Refused as err:
        print(f"REFUSED: {err}")
        return 2
    g = gather_summary(m, choice)
    print(f"gathered {g['jobs_finished']} / {g['jobs_expected']} Study 2 jobs ({g['confirmation_units']} confirmation "
          f"units), 0 problems; " + ("tables written" if res else "no score computed (no --scores)")
          + f"; report in {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
