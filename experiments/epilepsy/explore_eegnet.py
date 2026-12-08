"""Exploratory EEGNet pair: hybrid vs eegnet, run B, both arms (ops repo shared/DECISIONS.md, 8 Dec 2026,
"Exploratory EEGNet pair approved", point 5; PC4/16). Exploratory, added after Study 1 was unblinded (PC4/15).

    python -m experiments.epilepsy.explore_eegnet --study1-results <folder> [...] --explore-results <folder> [...]
        --jobs pair_jobs.csv --side-variables oof_side_variables.csv --out <new dir>
        [--pc3-hybrid <folder> [...]] [--scores] [--n-boot 2000]

Pairs per unit (conf_r<r>_f<f>_s<k>; 3 repeats x 5 folds x 5 seeds = 75 units, 4 jobs each):
    seeds 0-1   hybrid from the Study 1 results (machine PC1, PC1/21) + eegnet from the explore results (PC1, PC1/22)
    seeds 2-4   hybrid and eegnet both from the explore results (machine PC2, PC2/09)
PC3's Study 1 hybrid seeds 2-4 are never used in the pair; they are only compared with PC2's in the machine check.

--jobs is the pair list (pair_job_list(): conf_{hybrid,eegnet}_B_r<r>_f<f>_s<k>_{scratch,pre}, 300 jobs). Explore folders
must lie in a folder named `results_explore_eegnet`, Study 1 folders must not. Refuses (Refused, no table written) if
    - jobs.csv is not exactly the pair list,
    - any of the 75 units x 2 models x 2 arms is missing, or present twice in one source,
    - an explore folder holds any other job (another run, a hybrid seed 0-1, ...), or a Study 1 folder a conf_eegnet job,
    - a unit's jobs differ in machine (or a job is not on its unit's machine: PC1 for seeds 0-1, PC2 for seeds 2-4),
      in commit (every job must be at 62a949d; no commit equivalence), in cfg.pool (must be attention), lock or label,
    - any T4 prediction is present.
In the Study 1 folders every job other than hybrid B seeds 0-1 is ignored (counted in the report); the latest
_rerun<k> of a job is used, as in merge.py.

Without --scores: gather report only (counts, sources, machines, commits, pool); no number from predictions.
With --scores, for each arm: T1 numbers of each model with final_analysis.t1_row (seed ensemble per fold, AUC pooled per
repeat, mean over repeats, patient bootstrap 95% interval; balanced accuracy, sensitivity, specificity at the
validation threshold; sensitivity at 90% specificity; ECE), hybrid vs eegnet with merge.run_comparison (corrected
resampled t-test, two-sided, 15 fold-repeats; paired patient bootstrap 95% interval), Holm over these 2 comparisons
only (stats.holm), and the side-variable reference row of run B (final_analysis.reference_rows).

Machine check (no labels; with or without --scores, when --pc3-hybrid is given): PC2 vs PC3 hybrid B seeds 2-4, per
job (90 job pairs), the per-patient predicted probability (`prob`, every row of oof and val predictions; only the pid,
test and prob columns are read): max and median absolute difference, Pearson r; summary over the 90.

Outputs (in <out>, a new folder): explore_report.md / explore_report.json, explore_t1.csv and explore_comparisons.csv
(--scores), machine_check.csv (--pc3-hybrid). Every table starts with the line
"# Exploratory, added after unblinding (DECISIONS 8 Dec)" (read the CSVs with pandas.read_csv(path, comment="#")).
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

LABEL = "Exploratory, added after unblinding (DECISIONS 8 Dec)"
COMMIT = "62a949dd288a06b5516c199418c777c286b813c1"
POOL = M.POOL_REQUIRED                                   # attention
RUN = "B"
MODELS = ("hybrid", "eegnet")
ROUND = "conf"
REPEATS, FOLDS, SEEDS = range(3), range(5), range(5)
STUDY1_SEEDS = (0, 1)                                     # hybrid of these seeds comes from the Study 1 results
MACHINE = {0: "PC1", 1: "PC1", 2: "PC2", 3: "PC2", 4: "PC2"}
PC3_MACHINE = "PC3"
EXPLORE_FOLDER = FA.EXPLORE_FOLDER                        # results_explore_eegnet
Refused = FA.Refused


# ------------------------------------------------------------------------------------------------ the pair
def pair_job_list(out=None) -> pd.DataFrame:
    """The 300 jobs of the pair: conf_{hybrid,eegnet}_B_r<r>_f<f>_s<k>_{scratch,pre} (jobs.csv layout)."""
    return J.make_job_list(ROUND, list(MODELS), [RUN], REPEATS, FOLDS, SEEDS, out=out)


def source(job: J.Job) -> str:
    """Where a pair job is taken from: 'study1' (hybrid seeds 0-1) or 'explore' (everything else)."""
    return "study1" if job.model == "hybrid" and job.seed in STUDY1_SEEDS else "explore"


def _in_explore(folder) -> bool:
    return any(part.lower() == EXPLORE_FOLDER for part in Path(folder).resolve().parts)


def _check_folders(study1, explore, pc3=()):
    for f in study1:
        if _in_explore(f):
            raise Refused(f"Study 1 results folder {f} lies in {EXPLORE_FOLDER}")
    for f in explore:
        if not _in_explore(f):
            raise Refused(f"explore results folder {f} does not lie in a folder named {EXPLORE_FOLDER} (DECISIONS 8 Dec"
                          " point 4: exploratory jobs live in their own results folder)")
    for f in pc3:
        if _in_explore(f):
            raise Refused(f"--pc3-hybrid folder {f} lies in {EXPLORE_FOLDER}: PC3's hybrid is a Study 1 result")
    for f in list(study1) + list(explore) + list(pc3):
        if not Path(f).is_dir():
            raise Refused(f"{f} is not a folder")


def _scan(folders) -> dict:
    """{base job ID: [(Job, folder)]} of every finished job folder (merge.find_jobs); a folder that is not a job ID is
    listed under None."""
    out = {}
    for name, folder in M.find_jobs(folders):
        try:
            job = J.parse_job_id(name)
        except ValueError:
            out.setdefault(None, []).append((None, folder))
            continue
        out.setdefault(M._base(job), []).append((job, folder))
    return out


def _take(m: M.Merge, found, base) -> tuple:
    """(job, folder, results.json) of the run used (the latest _rerun<k>); duplicates are a problem."""
    ids = [j.id for j, _ in found]
    if len(set(ids)) < len(ids):
        m.problem("duplicate", base, f"present {len(found)} times: " + "; ".join(str(f) for _, f in found))
    job, folder = M._latest(found)
    for old in sorted({i for i in ids if i != job.id}):
        m.superseded.append({"job": base, "used": job.id, "superseded": old})
    return job, folder, json.loads((folder / "results.json").read_text(encoding="utf-8"))


def gather(study1, explore, jobs_csv, pc3=()) -> tuple:
    """(Merge of the 300 pair jobs, info). Every refusal of the module docstring; reads no metric."""
    _check_folders(study1, explore, pc3)
    ex = M.read_expected(jobs_csv)
    want = set(pair_job_list().job_id)
    if set(ex.job_id) != want or len(ex) != len(want):
        raise Refused(f"jobs.csv is not the pair list ({len(want)} jobs conf_{{hybrid,eegnet}}_B_..., "
                      f"pair_job_list()): {len(set(ex.job_id) - want)} extra, {len(want - set(ex.job_id))} missing")
    m = M.Merge(expected=ex, entries={})
    info = {"study1_ignored": 0, "folders": {"study1": [str(f) for f in study1], "explore": [str(f) for f in explore]}}
    s1, xp = _scan(study1), _scan(explore)
    if None in xp:
        m.problem("unexpected", "explore folder", f"{len(xp[None])} finished folder(s) not a job ID, e.g. "
                  f"{xp[None][0][1].name}")
    info["study1_ignored"] += len(s1.get(None, []))
    for base, found in sorted((k, v) for k, v in s1.items() if k is not None):
        job = found[0][0]
        if job.round == ROUND and job.model == "eegnet":
            m.problem("unexpected", base, "a confirmation eegnet job in the Study 1 results (it belongs to the explore "
                                          "results only)")
        elif base in want and source(job) == "study1":
            _add(m, found, base)
        else:
            info["study1_ignored"] += 1
    for base, found in sorted((k, v) for k, v in xp.items() if k is not None):
        job = found[0][0]
        if base not in want or source(job) != "explore":
            m.problem("unexpected", base, "an explore folder may hold only conf_eegnet_B (seeds 0-4) and conf_hybrid_B "
                                          "seeds 2-4 jobs")
            continue
        _add(m, found, base)
    for jid in sorted(want - set(m.entries)):
        m.problem("missing", jid, "no finished job folder in its source (" + source(J.parse_job_id(jid)) + ")")
    M._check_locks(m)
    M._check_units(m)                                     # machine and commit inside each unit (rule 11, rule 12)
    M._check_t4(m)
    for base, e in sorted(m.entries.items()):
        if e.machine != MACHINE[e.seed]:
            m.problem("machine", base, f"machine {e.machine}, expected {MACHINE[e.seed]} for seed {e.seed}")
        if e.commits != (COMMIT,):
            m.problem("commit", base, f"commit {', '.join(c[:12] for c in e.commits)}, expected {COMMIT[:12]}")
        if e.run != RUN:
            m.problem("run", base, f"run {e.run}, expected {RUN}")
    if m.problems:
        counts = pd.Series([p.check for p in m.problems]).value_counts().to_dict()
        first = "; ".join(f"{p.check} {p.what}: {p.detail}" for p in m.problems[:3])
        raise Refused("pair problems (no table written): " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
                      + f". First: {first}")
    info["sources"] = {s: sorted({e.machine for b, e in m.entries.items() if source(J.parse_job_id(b)) == s})
                       for s in ("study1", "explore")}
    return m, info


def _add(m: M.Merge, found, base):
    job, folder, res = _take(m, found, base)
    M._check_pool(m, job, res)
    e = M._entry(job, folder, res)
    e.folder = folder                                     # for the machine check (prediction files only)
    M._check_labels(m, e)
    m.entries[base] = e


def gather_summary(m: M.Merge, info: dict) -> dict:
    rows = {}
    for base, e in sorted(m.entries.items()):
        key = f"{e.model}/{e.arm}/{source(J.parse_job_id(base))}/{e.machine}"
        rows[key] = rows.get(key, 0) + 1
    pools = sorted({str(p) for p in (_pool_of(e) for e in m.entries.values())})
    return {"label": LABEL, "fake": m.fake, "jobs_expected": int(len(m.expected)), "jobs_finished": len(m.entries),
            "units": len({e.unit for e in m.entries.values()}), "by_model_arm_source_machine": rows,
            "commits": sorted({c[:12] for e in m.entries.values() for c in e.commits}), "pool": pools,
            "superseded": len(m.superseded), "study1_jobs_ignored": info["study1_ignored"], "problems": len(m.problems)}


def _pool_of(e) -> str:
    res = json.loads((e.folder / "results.json").read_text(encoding="utf-8"))
    return (res.get("cfg") or {}).get("pool")


# ------------------------------------------------------------------------------------------------ machine check
def _read_probs(folder: Path) -> pd.Series:
    """prob per (pid, test) from oof and val predictions; only the pid, test and prob columns are read (no labels)."""
    parts = [pd.read_csv(folder / n, usecols=["pid", "test", "prob"], dtype={"pid": str})
             for n in ("oof_predictions.csv", "val_predictions.csv") if (folder / n).is_file()]
    df = pd.concat(parts, ignore_index=True)
    df["test"] = M._norm_test(df["test"])
    return df.set_index(["pid", "test"])["prob"].astype(float).sort_index()


def machine_check(m: M.Merge, pc3_folders) -> pd.DataFrame:
    """PC2 vs PC3 hybrid B seeds 2-4, per job pair: n rows, max and median |difference|, Pearson r of `prob`.
    PC3's jobs: the latest run of each, machine PC3, commit 62a949d; all 90 needed. Reads no label."""
    pc3 = _scan(pc3_folders)
    rows, bad = [], []
    for base, e in sorted(m.entries.items()):
        if e.model != "hybrid" or e.seed in STUDY1_SEEDS:
            continue
        if base not in pc3:
            bad.append(f"{base}: not in the --pc3-hybrid folders")
            continue
        job, folder = M._latest(pc3[base])
        res = json.loads((folder / "results.json").read_text(encoding="utf-8"))
        if str(res.get("machine")) != PC3_MACHINE or M._commit(res) != COMMIT:
            bad.append(f"{job.id}: machine {res.get('machine')}, commit {M._commit(res)[:12]} (expected "
                       f"{PC3_MACHINE}, {COMMIT[:12]})")
            continue
        a, b = _read_probs(e.folder), _read_probs(folder)
        if not a.index.equals(b.index):
            bad.append(f"{base}: PC2 and PC3 predictions cover different rows")
            continue
        d = np.abs(a.to_numpy() - b.to_numpy())
        r = float(np.corrcoef(a.to_numpy(), b.to_numpy())[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
        rows.append({"job_id": base, "arm": e.arm, "repeat": e.repeat, "fold": e.fold, "seed": e.seed,
                     "pc2_job": e.id, "pc3_job": job.id, "n_rows": int(len(a)), "max_abs_diff": float(d.max()),
                     "median_abs_diff": float(np.median(d)), "pearson_r": r})
    if bad:
        raise Refused(f"machine check: {len(bad)} job pair(s) not usable, e.g. " + "; ".join(bad[:3]))
    return pd.DataFrame(rows)


def machine_summary(mc: pd.DataFrame) -> dict:
    def one(d):
        return {"n_job_pairs": int(len(d)), "identical": int((d.max_abs_diff == 0).sum()),
                "max_abs_diff_max": float(d.max_abs_diff.max()), "max_abs_diff_median": float(d.max_abs_diff.median()),
                "median_abs_diff_median": float(d.median_abs_diff.median()),
                "median_abs_diff_max": float(d.median_abs_diff.max()),
                "pearson_r_min": float(d.pearson_r.min()), "pearson_r_median": float(d.pearson_r.median())}
    return {"all": one(mc), **{arm: one(d) for arm, d in sorted(mc.groupby("arm"))}}


# ------------------------------------------------------------------------------------------------ scores
def specs() -> list:
    return [M.Spec("hybrid_vs_eegnet", f"hybrid vs eegnet run {RUN} {arm}", ROUND, ("hybrid", RUN, arm),
                   ("eegnet", RUN, arm)) for arm in J.ARMS]


def t1_table(m: M.Merge, side_csv=None, n_boot=stats.N_BOOT) -> pd.DataFrame:
    rows = []
    for arm in J.ARMS:
        for model in MODELS:
            folds = FA.fold_ensembles(m, ROUND, (model, RUN, arm))
            rows.append({"model": model, "level": J.LEVEL[model], "run": RUN, "arm": arm, **FA.t1_row(folds, n_boot)})
    rows += [r for r in FA.reference_rows(side_csv, n_boot) if r["run"] == RUN]
    t1 = pd.DataFrame(rows).drop(columns=["chosen"], errors="ignore")
    t1["ci_excludes_0.5"] = (t1["auc_lo"] > 0.5) | (t1["auc_hi"] < 0.5)
    return t1


def comparison_table(m: M.Merge, n_boot=stats.N_BOOT) -> pd.DataFrame:
    rows = []
    for spec in specs():
        try:
            r = M.run_comparison(m, spec, n_boot=n_boot)
        except ValueError as err:                         # the two versions tested on different patients
            raise Refused(f"{spec.name}: {err}") from err
        if r["status"] != "complete":
            raise Refused(f"{spec.name}: {r['status']} ({'; '.join(r.get('missing', [])[:3])})")
        rows.append(r)
    if m.problems:
        raise Refused("comparison problems: " + "; ".join(f"{p.check} {p.what}" for p in m.problems))
    df = pd.DataFrame(rows)
    df["p_holm"] = stats.holm(df["corrected_p"])          # Holm over these 2 only (DECISIONS 8 Dec, point 5)
    first = ["family", "name", "a", "b", "status", "n_folds", "auc_a", "auc_b", "diff_mean", "better", "worse",
             "corrected_t", "corrected_p", "p_holm", "boot_diff", "boot_lo", "boot_hi", "boot_p", "n_boot", "commit"]
    return df[[c for c in first if c in df] + [c for c in df if c not in first and c != "missing"]]


# ------------------------------------------------------------------------------------------------ outputs
def _csv(df: pd.DataFrame, path: Path):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(f"# {LABEL}\n")
        df.to_csv(fh, index=False, lineterminator="\n")


def read_table(path) -> pd.DataFrame:
    return pd.read_csv(path, comment="#")


def _f(x, nd=3):
    return "nan" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def write_report(out: Path, m: M.Merge, info: dict, t1=None, comp=None, mc=None, n_boot=None) -> dict:
    g = gather_summary(m, info)
    rep = {"gather": g}
    fake = " (FAKE DATA)" if m.fake else ""
    lines = [f"# Exploratory EEGNet pair: hybrid vs eegnet, run {RUN}{fake}", "", f"**{LABEL}.** Not preregistered; "
             "prompted by the hybrid `pre` result after Study 1 was unblinded (PC4/15). Same T1 patients as the rest "
             "of Study 1.", "", f"## Gather ({LABEL})", "",
             f"Jobs: {g['jobs_finished']} / {g['jobs_expected']} ({g['units']} units); problems: {g['problems']}; "
             f"commits: {', '.join(g['commits'])}; pool: {', '.join(g['pool'])}; superseded earlier runs: "
             f"{g['superseded']}; other Study 1 jobs ignored: {g['study1_jobs_ignored']}", "",
             "| model / arm / source / machine | jobs |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in g["by_model_arm_source_machine"].items()]
    if t1 is not None:
        rep.update(n_boot=n_boot, boot_seed=stats.BOOT_SEED)
        lines += ["", f"## T1 ({LABEL})", "", f"Seeds averaged per fold; AUC pooled per repeat, mean over 3 repeats; "
                  f"patient bootstrap {n_boot} resamples, seed {stats.BOOT_SEED}.", "",
                  "| model | arm | T1 AUC [95% CI] | bal. acc. at thr | sens at 90% spec | ECE |", "|---|---|---|---|---|---|"]
        for _, r in t1.iterrows():
            lines.append(f"| {r['model']} | {r['arm'] if isinstance(r['arm'], str) else '-'} | {_f(r['auc'])} "
                         f"[{_f(r['auc_lo'])}, {_f(r['auc_hi'])}] | {_f(r.get('bal_acc_at_thr'))} | "
                         f"{_f(r.get('sens_at_90spec'))} | {_f(r.get('ece'))} |")
    if comp is not None:
        lines += ["", f"## hybrid vs eegnet ({LABEL})", "", "Corrected resampled t-test (two-sided, 15 fold-repeats); "
                  "paired patient bootstrap 95% interval; Holm over these 2 comparisons.", "",
                  "| comparison | difference (mean per fold) | bootstrap difference [95% CI] | p | Holm p |",
                  "|---|---|---|---|---|"]
        for _, r in comp.iterrows():
            lines.append(f"| {r['name']} | {_f(r['diff_mean'])} | {_f(r['boot_diff'])} [{_f(r['boot_lo'])}, "
                         f"{_f(r['boot_hi'])}] | {_f(r['corrected_p'])} | {_f(r['p_holm'])} |")
    if mc is not None:
        s = machine_summary(mc)
        rep["machine_check"] = s
        lines += ["", f"## Machine check: PC2 vs PC3 hybrid B seeds 2-4 ({LABEL})", "",
                  "Per job pair, per-patient predicted probability (no labels read).", "",
                  "| arm | job pairs | identical | max abs diff (max / median) | median abs diff (median / max) | "
                  "Pearson r (min / median) |", "|---|---|---|---|---|---|"]
        for k, v in s.items():
            lines.append(f"| {k} | {v['n_job_pairs']} | {v['identical']} | {_f(v['max_abs_diff_max'], 4)} / "
                         f"{_f(v['max_abs_diff_median'], 4)} | {_f(v['median_abs_diff_median'], 4)} / "
                         f"{_f(v['median_abs_diff_max'], 4)} | {_f(v['pearson_r_min'], 4)} / "
                         f"{_f(v['pearson_r_median'], 4)} |")
    (out / "explore_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    (out / "explore_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rep


def run(study1, explore, jobs_csv, out_dir, side_csv=None, pc3=None, scores=False, n_boot=stats.N_BOOT):
    """Gather (always), machine check (if pc3), and with scores=True the T1 rows and the 2 comparisons."""
    out = Path(out_dir)
    if out.exists():
        raise Refused(f"{out} exists: the output folder must be new (nothing is overwritten)")
    m, info = gather(study1, explore, jobs_csv, pc3 or ())
    mc = machine_check(m, pc3) if pc3 else None
    t1 = comp = None
    if scores:
        t1 = t1_table(m, side_csv, n_boot)
        comp = comparison_table(m, n_boot)
    out.mkdir(parents=True)
    if mc is not None:
        _csv(mc, out / "machine_check.csv")
    if scores:
        _csv(t1, out / "explore_t1.csv")
        _csv(comp, out / "explore_comparisons.csv")
    rep = write_report(out, m, info, t1, comp, mc, n_boot if scores else None)
    return m, {"report": rep, "t1": t1, "comparisons": comp, "machine_check": mc}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study1-results", nargs="+", required=True, help="Study 1 folders with PC1's hybrid B seeds 0-1")
    ap.add_argument("--explore-results", nargs="+", required=True, help="folders inside results_explore_eegnet")
    ap.add_argument("--jobs", required=True, help="the pair list (pair_job_list(), 300 jobs)")
    ap.add_argument("--out", required=True, help="a new folder")
    ap.add_argument("--side-variables", help="oof_side_variables.csv (reference row, run B)")
    ap.add_argument("--pc3-hybrid", nargs="+", help="PC3's Study 1 folders with hybrid B seeds 2-4 (machine check)")
    ap.add_argument("--scores", action="store_true", help="compute the T1 rows and comparisons (PC4/17 only)")
    ap.add_argument("--n-boot", type=int, default=stats.N_BOOT)
    a = ap.parse_args(argv)
    try:
        m, res = run(a.study1_results, a.explore_results, a.jobs, a.out, a.side_variables, a.pc3_hybrid, a.scores,
                     a.n_boot)
    except Refused as err:
        print(f"REFUSED: {err}")
        return 2
    g = res["report"]["gather"]
    print(f"gathered {g['jobs_finished']} / {g['jobs_expected']} pair jobs ({g['units']} units), 0 problems; "
          + ("machine check written; " if res["machine_check"] is not None else "")
          + ("tables written" if a.scores else "no score computed (no --scores)") + f"; report in {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
