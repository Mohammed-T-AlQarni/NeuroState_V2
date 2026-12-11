"""Two preregistered Study 1 secondaries that were never scored on T1 (ops repo PC4/26; DECISIONS 11 Dec): LaBraM from
random weights (`labram` `rand`) and the Koenig 2002 microstate features (`microstates_koenig_lr`). **Descriptive
only**: no test, nothing added to the 41 Holm comparisons; every output carries LABEL.

    python -m experiments.epilepsy.study1_secondaries --results <Study 1 folders> --jobs jobs.csv --out <new folder>
        [--scores] [--n-boot 2000]

Data: the Study 1 screening jobs (repeat 0, folds 0-4, seed 0, runs A-C), gathered exactly as final_analysis.gather
(same folders and jobs.csv as the Study 1 analysis; refused on any merge problem, commit, pool, Study 2 or T4 row).
Versions (VERSIONS): labram rand, beside labram scratch and pre; microstates_koenig_lr, beside microstates_lr. Each
must hold exactly its 5 jobs, at 62a949d itself (no equivalent commit) and from the `_rerun1` folder (75 jobs).

With --scores, all from final_analysis (its functions, unchanged):
    secondaries_t1.csv      T1 AUC pooled over the 5 folds, patient bootstrap 95% interval (_auc_with_ci)
    secondaries_t2_t3.csv   T2 share flagged and T3 combined share at each fold's validation threshold (t2_t3_row)
    secondaries_report.md   both tables
Without --scores: gather_report.md / .json only (counts, commits; no metric).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from experiments.epilepsy import final_analysis as FA
from experiments.epilepsy import merge as M
from experiments.epilepsy import stats

LABEL = ("Preregistered secondary, descriptive, scored 11 Dec after T1-T4 were opened; "
         "screening jobs (1 repeat, 1 seed)")
ROUND = "scr"
COMMIT = "62a949dd288a06b5516c199418c777c286b813c1"
RERUN = "_rerun1"
FOLDS = [(0, f) for f in range(5)]
RUNS = ("A", "B", "C")
# (model, arm, role): the two secondaries and the rows beside them
VERSIONS = (("labram", "rand", "secondary"), ("labram", "scratch", "beside"), ("labram", "pre", "beside"),
            ("microstates_koenig_lr", None, "secondary"), ("microstates_lr", None, "beside"))
Refused = FA.Refused


def versions() -> list:
    """[((model, run, arm), role)] in table order."""
    return [((model, run, arm), role) for model, arm, role in VERSIONS for run in RUNS]


def gather(folders, jobs_csv) -> tuple:
    """(merge, {version: its 5 entries}); refuses as final_analysis.gather, and on any missing or different job."""
    m = FA.gather(folders, jobs_csv)
    jobs = {}
    for v, _ in versions():
        es = sorted(M._version_entries(m, ROUND, v), key=lambda e: (e.repeat, e.fold))
        name = FA._vstr(v)
        if [(e.repeat, e.fold) for e in es] != FOLDS:
            raise Refused(f"{name}: {len(es)} screening jobs, expected repeat 0, folds 0-4 with one seed")
        if any(e.seed not in (None, 0) for e in es):
            raise Refused(f"{name}: a seed other than 0")
        bad = [e.id for e in es if e.commits != (COMMIT,)]
        if bad:
            raise Refused(f"{name}: {len(bad)} job(s) not at {COMMIT[:7]}, e.g. {bad[0]}")
        bad = [e.id for e in es if not e.id.endswith(RERUN)]
        if bad:
            raise Refused(f"{name}: {len(bad)} job(s) not from a {RERUN} folder, e.g. {bad[0]}")
        jobs[v] = es
    return m, jobs


def analyse(m: M.Merge, n_boot=stats.N_BOOT) -> dict:
    t1, t23 = [], []
    for v, role in versions():
        folds = FA.fold_ensembles(m, ROUND, v)
        base = {"model": v[0], "run": v[1], "arm": v[2], "role": role}
        a = FA._auc_with_ci({k: FA._t1(e) for k, e in folds.items()}, n_boot)
        t1.append({**base, **{k: a[k] for k in ("auc", "auc_lo", "auc_hi", "n_patients", "n_repeats", "n_folds",
                                                "n_boot")}})
        t23.append({**base, **FA.t2_t3_row(folds)})
    return {"secondaries_t1": pd.DataFrame(t1), "secondaries_t2_t3": pd.DataFrame(t23)}


# ------------------------------------------------------------------------------------------------ outputs
def _csv(df: pd.DataFrame, path: Path):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(f"# {LABEL}\n")
        df.to_csv(fh, index=False, lineterminator="\n")


def read_table(path) -> pd.DataFrame:
    return pd.read_csv(path, comment="#")


def gather_summary(m: M.Merge, jobs: dict) -> dict:
    return {"label": LABEL, "study1": FA.gather_summary(m), "jobs_used": sum(len(v) for v in jobs.values()),
            "versions": {FA._vstr(v): {"jobs": [e.id for e in es], "commit": es[0].commits[0],
                                       "machines": sorted({e.machine for e in es})} for v, es in jobs.items()}}


def write_gather(g: dict, out: Path):
    (out / "gather_report.json").write_text(json.dumps(g, indent=1), encoding="utf-8")
    s = g["study1"]
    lines = ["# Study 1 secondaries: gathering (no scores)" + (" (FAKE DATA)" if s["fake"] else ""), "",
             f"**{LABEL}**", "",
             f"Study 1 jobs: {s['jobs_finished']} / {s['jobs_expected']}, problems {s['problems']}", "",
             f"Jobs used here: {g['jobs_used']}", "", "| version | jobs | commit | machines |", "|---|---|---|---|"]
    lines += [f"| {k} | {len(v['jobs'])} | {v['commit'][:7]} | {', '.join(v['machines'])} |"
              for k, v in g["versions"].items()]
    (out / "gather_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tables(res: dict, fake: bool, out: Path, n_boot):
    for name, df in res.items():
        _csv(df, out / f"{name}.csv")
    write_report(res, fake, out, n_boot)


def write_report(res: dict, fake: bool, out: Path, n_boot):
    """secondaries_report.md from the two tables (also as read back by read_table: an empty arm is NaN there)."""
    vs = [r["model"] + (f" {r['arm']}" if isinstance(r["arm"], str) else "")
          + (" (secondary)" if r["role"] == "secondary" else "") for _, r in res["secondaries_t1"].iterrows()]
    lines = ["# Two preregistered Study 1 secondaries" + (" (FAKE DATA)" if fake else ""), "",
             "No test; not among the 41 Holm comparisons. AUC pooled over the 5 folds of repeat 0; patient bootstrap "
             f"{n_boot} resamples (seed {stats.BOOT_SEED}). Shares at each fold's validation threshold.", "",
             f"**T1. {LABEL}**", "", "| model | run | T1 AUC [95% CI] | patients |", "|---|---|---|---|"]
    lines += [f"| {n} | {r['run']} | {r['auc']:.3f} [{r['auc_lo']:.3f}, {r['auc_hi']:.3f}] | {r['n_patients']} |"
              for n, (_, r) in zip(vs, res["secondaries_t1"].iterrows())]
    lines += ["", f"**T2 and T3. {LABEL}**", "",
              "| model | run | T2 share flagged (min-max over folds) | T3 combined share | T3 held-out | T3 TUEP |",
              "|---|---|---|---|---|---|"]
    lines += [f"| {n} | {r['run']} | {r['t2_share']:.3f} ({r['t2_share_min']:.3f}-{r['t2_share_max']:.3f}) | "
              f"{r['t3_share']:.3f} | {r['t3_heldout_share']:.3f} | {r['t3_tuep_share']:.3f} |"
              for n, (_, r) in zip(vs, res["secondaries_t2_t3"].iterrows())]
    (out / "secondaries_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(folders, jobs_csv, out_dir, scores=False, n_boot=stats.N_BOOT):
    out = Path(out_dir)
    if out.exists():
        raise Refused(f"{out} exists: the output folder must be new")
    m, jobs = gather(folders, jobs_csv)
    res = analyse(m, n_boot) if scores else None
    out.mkdir(parents=True)
    write_gather(gather_summary(m, jobs), out)
    if res is not None:
        write_tables(res, m.fake, out, n_boot)
    return m, jobs, res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+", required=True, help="Study 1 results folders (as final_analysis)")
    ap.add_argument("--jobs", required=True, help="Study 1 jobs.csv")
    ap.add_argument("--out", required=True, help="a new folder")
    ap.add_argument("--scores", action="store_true")
    ap.add_argument("--n-boot", type=int, default=stats.N_BOOT)
    a = ap.parse_args(argv)
    try:
        _, jobs, res = run(a.results, a.jobs, a.out, a.scores, a.n_boot)
    except Refused as err:
        print(f"REFUSED: {err}")
        return 2
    print(f"gathered {sum(len(v) for v in jobs.values())} jobs of {len(jobs)} versions; "
          + ("tables written" if res else "no score computed (no --scores)") + f"; report in {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
