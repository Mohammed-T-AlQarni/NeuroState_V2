"""T4 analysis: the 10-channel copies on the Nigeria and Guinea-Bissau patients (DECISIONS 10 Dec; PC4/23).

    python -m experiments.epilepsy.t4_analysis --results <folder> [<folder> ...] --data <package> --out <new dir>
        [--jobs t4_jobs.csv] [--commit <sha>] [--scores] [--n-boot 2000]

Gathering (always). Reads results.json, the validation rows and only the `pid` and `test` columns of the T4 rows
(no label, no probability). It refuses, with no table written, if
    - a job folder in the results folders is not a t4 job (any other round, or a name that is not a job ID), or the
      job list (--jobs, default jobs.t4_job_list(): the 125 jobs) holds a non-t4 job,
    - a job of the list is missing or not done, a t4 job is not on the list, or a job is in two results folders,
    - the jobs are at more than one code commit, at a commit other than --commit, or at a dirty checkout,
    - a unit (jobs.Job.unit: the Study 2 pair labram + labram_ms shares one per fold x seed) is split over machines,
    - a job's results.json does not match its folder (job ID, round, model), the split lock differs between jobs,
      a job records another matching job than jobs.matching_job, or hybrid / labram_ms used maps other than the
      pinned 10-channel template (study_template.TEMPLATE10_SHA256),
    - predictions: rows other than T4 in oof_predictions.csv or other than the validation patients in
      val_predictions.csv, a T4 patient set that differs between jobs or holds a non-T4 patient of the package,
      or validation patients that differ between the jobs of one fold.
A job rerun under <id>_rerun<k> (rule 15) replaces the lower ones; the replaced folders are listed.
Without --scores only gather_report.md / .json are written (counts, machines, commit; no T4 number).

With --scores (ONLY in PC4/25, after the T1-T3 drafts and the team's go: DECISIONS 10 Dec (6)), per model
(DECISIONS 10 Dec (4)):
    patient probability  mean over the model's 25 jobs of the patient's `prob` (all of the patient's clean windows:
                         each patient scored on what it has, DECISIONS 30 Nov); jobs without a value left out
    threshold            mean of the 25 jobs' validation thresholds; each = scoring.threshold_at_specificity (90%
                         specificity) on that job's own 10-channel validation predictions
    t4_scores.csv        AUC with patient bootstrap 95% interval (stats.bootstrap_ci, stratified), balanced accuracy,
                         sensitivity and specificity at the threshold, for nigeria, guinea_bissau and both
    t4_pair.csv          Study 2 pair: AUC(labram_ms) - AUC(labram) on the patients both score, paired patient
                         bootstrap 95% interval (stats.bootstrap_diff_ci); secondary, descriptive: no test, no p
    t4_report.md / t4_analysis.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.epilepsy import jobs as J
from experiments.epilepsy import scoring, stats
from experiments.epilepsy import study_template as ST

SUBSETS = ("nigeria", "guinea_bissau", "both")
MAP_MODELS = ("hybrid", "labram_ms")
_RERUN = re.compile(r"_rerun(\d+)$")


class Refused(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ gathering
def _commit(res: dict) -> tuple:
    """(commit, dirty) of a results.json: run_job writes {"commit", "dirty", ...}; Level 0 writes {"commit"} (and
    for t4 the same record as run_job)."""
    c = res.get("code")
    if isinstance(c, dict):
        return c.get("commit"), c.get("dirty")
    return (c or res.get("code_commit")), None


def _job_folders(folders) -> dict:
    """{job ID with its rerun suffix: folder}; refuses non-t4 job folders and a job in two folders."""
    found = {}
    for root in map(Path, folders):
        if not root.is_dir():
            raise Refused(f"results folder {root} not found")
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            try:
                job = J.parse_job_id(d.name)
            except J.JobIdError:
                if (d / "results.json").exists() or d.name.startswith(("t4_", "conf_", "scr_", "l0_", "s1_", "s2")):
                    raise Refused(f"{d}: not a t4 job (T4 analysis reads t4 jobs only)") from None
                continue                                     # e.g. the Level 0 feature cache
            if job.round != "t4":
                raise Refused(f"{d.name}: a {job.round} job; the T4 analysis reads t4 jobs only")
            if d.name in found:
                raise Refused(f"{d.name} is in two results folders: {found[d.name]} and {d}")
            found[d.name] = d
    return found


def expected_jobs(jobs_csv=None) -> list:
    ids = (pd.read_csv(jobs_csv, dtype=str)["job_id"].tolist() if jobs_csv else J.t4_job_list()["job_id"].tolist())
    for i in ids:
        try:
            j = J.parse_job_id(i)
        except J.JobIdError:
            raise Refused(f"job list: {i!r} is not a t4 job ID") from None
        if j.round != "t4" or j.rerun is not None:
            raise Refused(f"job list: {i} is not a t4 job (base ID, no rerun suffix)")
    if len(set(ids)) != len(ids):
        raise Refused("job list: duplicate job IDs")
    return ids


def _package_groups(data) -> dict:
    lab = pd.read_csv(Path(data) / "labels.csv", dtype=str, usecols=["pid", "group"])
    return dict(zip(lab.pid, lab.group))


def gather(folders, data, jobs_csv=None, commit=None) -> dict:
    """All checks of the module docstring; returns {"jobs": {id: {...}}, "summary": {...}} (no T4 number)."""
    want = expected_jobs(jobs_csv)
    found = _job_folders(folders)
    by_base, superseded = {}, []
    rerun = lambda n: int(_RERUN.search(n).group(1)) if _RERUN.search(n) else -1
    for name in sorted(found, key=lambda n: (_RERUN.sub("", n), rerun(n))):
        base = _RERUN.sub("", name)
        if base in by_base:
            superseded.append(by_base[base].name)
        by_base[base] = found[name]
    extra = sorted(set(by_base) - set(want))
    if extra:
        raise Refused(f"{len(extra)} t4 job(s) not in the job list: {', '.join(extra[:5])}")
    missing = [j for j in want if j not in by_base or not (by_base[j] / "results.json").is_file()]
    if missing:
        raise Refused(f"{len(missing)} job(s) missing or unfinished: {', '.join(missing[:5])}")

    groups = _package_groups(data)
    t4_package = {p for p, g in groups.items() if g in J.T4_GROUPS}
    jobs, commits, locks, units = {}, set(), set(), {}
    t4_sets, val_sets = {}, {}
    for jid in want:
        d = by_base[jid]
        job = J.parse_job_id(jid)
        res = json.loads((d / "results.json").read_text(encoding="utf-8"))
        if res.get("status") != "done":
            raise Refused(f"{d.name}: status {res.get('status')!r}, not done")
        if _RERUN.sub("", str(res.get("job_id"))) != jid or res.get("round") != "t4" or res.get("model") != job.model:
            raise Refused(f"{d.name}: results.json is for {res.get('job_id')!r} ({res.get('round')}, {res.get('model')})")
        c, dirty = _commit(res)
        if dirty:
            raise Refused(f"{d.name}: run from a dirty checkout")
        commits.add(c)
        locks.add(res.get("split_lock_sha256"))
        units.setdefault(job.unit, set()).add(res.get("machine"))
        t4i = res.get("t4") or {}
        if t4i.get("matching_job") != J.matching_job(job).id:
            raise Refused(f"{d.name}: matching job {t4i.get('matching_job')!r}, expected {J.matching_job(job).id}")
        if job.model in MAP_MODELS:
            sha10 = (res.get("maps") or {}).get("sha256_10")
            if sha10 != ST.TEMPLATE10_SHA256:
                raise Refused(f"{d.name}: maps {str(sha10)[:12]} are not the pinned 10-channel template")
        oof = pd.read_csv(d / "oof_predictions.csv", usecols=["pid", "test"], dtype=str)   # no label, no prob
        if set(oof.test) != {"T4"}:
            raise Refused(f"{d.name}: oof_predictions.csv has rows {sorted(set(oof.test) - {'T4'})} besides T4")
        if oof.pid.duplicated().any() or not set(oof.pid) <= t4_package:
            raise Refused(f"{d.name}: T4 rows with a duplicate or non-T4 patient")
        t4_sets[jid] = frozenset(oof.pid)
        val = pd.read_csv(d / "val_predictions.csv", usecols=["pid", "test"], dtype=str)
        if set(val.test.str.lower()) != {"val"}:
            raise Refused(f"{d.name}: val_predictions.csv has rows other than the validation patients")
        val_sets.setdefault(job.fold, {})[jid] = frozenset(val.pid)
        if set(val.pid) & t4_package:
            raise Refused(f"{d.name}: a T4 patient among the validation rows")
        jobs[jid] = {"folder": str(d), "model": job.model, "fold": job.fold, "seed": job.seed, "unit": job.unit,
                     "machine": res.get("machine"), "commit": c, "n_val": len(val),
                     "t4_without_windows": t4i.get("t4_without_windows")}
    if len(commits) != 1:
        raise Refused(f"mixed commits: {sorted(map(str, commits))}")
    (the_commit,) = commits
    if commit and the_commit != commit:
        raise Refused(f"jobs at {the_commit}, not the required {commit}")
    if len(locks) != 1:
        raise Refused("the jobs were run on packages with different split locks")
    split = {u: sorted(map(str, m)) for u, m in units.items() if len(m) > 1}
    if split:
        u = sorted(split)[0]
        raise Refused(f"{len(split)} unit(s) split over machines (rule 11), e.g. {u}: {split[u]}")
    if len(set(t4_sets.values())) != 1:
        raise Refused("the T4 patient sets differ between jobs")
    for f, v in val_sets.items():
        if len(set(v.values())) != 1:
            raise Refused(f"fold {f}: the validation patients differ between jobs")
    t4_pids = sorted(next(iter(t4_sets.values())))
    models = sorted({j["model"] for j in jobs.values()}, key=list(J.T4_VERSIONS).index)
    without = sorted({j["t4_without_windows"] for j in jobs.values()} - {None})
    summary = {
        "n_jobs": len(jobs), "commit": the_commit, "split_lock_sha256": next(iter(locks)),
        "models": {m: {"run": J.T4_VERSIONS[m][0], "arm": J.T4_VERSIONS[m][1],
                       "n_jobs": sum(j["model"] == m for j in jobs.values()),
                       "machines": sorted({str(j["machine"]) for j in jobs.values() if j["model"] == m})}
                   for m in models},
        "n_units": len(units), "n_t4_patients": len(t4_pids),
        "n_t4_patients_by_group": {g: sum(groups[p] == g for p in t4_pids) for g in J.T4_GROUPS},
        "n_t4_in_package": len(t4_package), "t4_without_windows": without,
        "template10_sha256": ST.TEMPLATE10_SHA256 if set(models) & set(MAP_MODELS) else None,
        "superseded_by_rerun": sorted(superseded)}
    return {"jobs": jobs, "summary": summary, "t4_pids": t4_pids, "groups": {p: groups[p] for p in t4_pids}}


# ------------------------------------------------------------------------------------------------ scores
def job_threshold(folder) -> float:
    v = pd.read_csv(Path(folder) / "val_predictions.csv")
    return scoring.threshold_at_specificity(v["label"].to_numpy(int), v["prob"].to_numpy(float), scoring.SPEC_TARGET)


def model_predictions(g: dict, model) -> tuple:
    """(DataFrame pid, group, label, prob = mean over the model's jobs; threshold = mean of the jobs' validation
    thresholds; per-job thresholds)."""
    ids = sorted(j for j, r in g["jobs"].items() if r["model"] == model)
    thr = {j: job_threshold(g["jobs"][j]["folder"]) for j in ids}
    parts, labels = [], {}
    for j in ids:
        o = pd.read_csv(Path(g["jobs"][j]["folder"]) / "oof_predictions.csv")
        for p, y in zip(o.pid, o.label.astype(int)):
            if labels.setdefault(p, y) != y:
                raise Refused(f"{j}: patient label differs between jobs")
        parts.append(o.set_index("pid")["prob"].rename(j))
    probs = pd.concat(parts, axis=1)
    df = pd.DataFrame({"pid": probs.index, "prob": probs.mean(axis=1, skipna=True).to_numpy(),
                       "n_jobs": probs.notna().sum(axis=1).to_numpy()})
    df["label"] = df.pid.map(labels).astype(int)
    df["group"] = df.pid.map(g["groups"])
    return df.sort_values("pid").reset_index(drop=True), float(np.mean(list(thr.values()))), thr


def _subset(df, s):
    d = df[df.prob.notna()]
    return d if s == "both" else d[d.group == s]


def score_rows(df, thr, model, n_boot) -> list:
    rows = []
    for s in SUBSETS:
        d = _subset(df, s)
        y, p = d.label.to_numpy(int), d.prob.to_numpy(float)
        row = {"model": model, "run": J.T4_VERSIONS[model][0], "arm": J.T4_VERSIONS[model][1], "subset": s,
               "n": len(d), "n_epilepsy": int(y.sum()), "n_other": int(len(y) - y.sum()), "threshold": thr}
        if y.min(initial=1) == y.max(initial=0) or len(d) == 0:
            row.update(auc=np.nan, auc_lo=np.nan, auc_hi=np.nan, bal_acc=np.nan, sens=np.nan, spec=np.nan)
        else:
            ci = stats.bootstrap_ci(y, p, "auc", n=n_boot)
            flag = p >= thr
            row.update(auc=ci["point"], auc_lo=ci["lo"], auc_hi=ci["hi"],
                       bal_acc=scoring.balanced_accuracy(y, p, thr),
                       sens=float(flag[y == 1].mean()), spec=float((~flag[y == 0]).mean()))
        row["n_boot"] = n_boot
        rows.append(row)
    return rows


def pair_rows(preds: dict, n_boot) -> list:
    a, b = J.T4_PAIR[1], J.T4_PAIR[0]                       # labram_ms - labram
    if a not in preds or b not in preds:
        return []
    m = preds[a].merge(preds[b], on=["pid", "label", "group"], suffixes=("_a", "_b"))
    rows = []
    for s in SUBSETS:
        d = m[m.prob_a.notna() & m.prob_b.notna()]
        d = d if s == "both" else d[d.group == s]
        y = d.label.to_numpy(int)
        row = {"a": a, "b": b, "subset": s, "n": len(d), "n_epilepsy": int(y.sum()), "n_other": int(len(y) - y.sum())}
        if len(d) == 0 or y.min() == y.max():
            row.update(diff=np.nan, lo=np.nan, hi=np.nan)
        else:
            r = stats.bootstrap_diff_ci(y, d.prob_a.to_numpy(float), d.prob_b.to_numpy(float), "auc", n=n_boot)
            row.update(diff=r["point"], lo=r["lo"], hi=r["hi"])      # secondary: no test, no p (DECISIONS 10 Dec (4))
        row["n_boot"] = n_boot
        rows.append(row)
    return rows


def analyse(g: dict, n_boot=stats.N_BOOT) -> dict:
    preds, thresholds, rows = {}, {}, []
    for model in g["summary"]["models"]:
        df, thr, per = model_predictions(g, model)
        preds[model], thresholds[model] = df, {"mean": thr, "per_job": per}
        rows += score_rows(df, thr, model, n_boot)
    return {"scores": pd.DataFrame(rows), "pair": pd.DataFrame(pair_rows(preds, n_boot)),
            "thresholds": thresholds, "n_unscored": {m: int(d.prob.isna().sum()) for m, d in preds.items()}}


# ------------------------------------------------------------------------------------------------ output
def _f(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def write_gather(g: dict, out: Path) -> None:
    s = g["summary"]
    (out / "gather_report.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    lines = ["# T4 gather report (no T4 number)", "", f"- jobs: {s['n_jobs']} at commit `{s['commit']}`",
             f"- units: {s['n_units']} (none split over machines)",
             f"- T4 patients with predictions: {s['n_t4_patients']} of {s['n_t4_in_package']} in the package "
             f"({', '.join(f'{k} {v}' for k, v in s['n_t4_patients_by_group'].items())}); "
             f"without windows per job: {s['t4_without_windows']}",
             f"- 10-channel template: `{s['template10_sha256']}`", "", "| model | run | arm | jobs | machines |",
             "|---|---|---|---|---|"]
    lines += [f"| {m} | {v['run']} | {v['arm']} | {v['n_jobs']} | {', '.join(v['machines'])} |"
              for m, v in s["models"].items()]
    if s["superseded_by_rerun"]:
        lines += ["", f"Replaced by reruns: {', '.join(s['superseded_by_rerun'])}"]
    (out / "gather_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_scores(res: dict, g: dict, out: Path, n_boot) -> None:
    res["scores"].to_csv(out / "t4_scores.csv", index=False, float_format="%.6f")
    res["pair"].to_csv(out / "t4_pair.csv", index=False, float_format="%.6f")
    js = {"summary": g["summary"], "n_boot": n_boot, "scores": res["scores"].to_dict("records"),
          "pair": res["pair"].to_dict("records"), "n_unscored": res["n_unscored"],
          "thresholds": {m: {"mean": t["mean"], "per_job": t["per_job"]} for m, t in res["thresholds"].items()}}
    (out / "t4_analysis.json").write_text(json.dumps(js, indent=2, default=float), encoding="utf-8")
    lines = ["# T4 (10-channel copies; DECISIONS 10 Dec (4))", "",
             "| model | subset | n (epilepsy / other) | AUC [95% CI] | bal. acc. | sens | spec | threshold |",
             "|---|---|---|---|---|---|---|---|"]
    for r in res["scores"].to_dict("records"):
        lines.append(f"| {r['model']} {r['run']} {r['arm']} | {r['subset']} | {r['n']} ({r['n_epilepsy']} / "
                     f"{r['n_other']}) | {_f(r['auc'])} [{_f(r['auc_lo'])}, {_f(r['auc_hi'])}] | {_f(r['bal_acc'])} "
                     f"| {_f(r['sens'])} | {_f(r['spec'])} | {_f(r['threshold'], 4)} |")
    if len(res["pair"]):
        lines += ["", "Study 2 pair (secondary, descriptive, no test): AUC labram_ms - labram", "",
                  "| subset | n | difference [95% CI] |", "|---|---|---|"]
        lines += [f"| {r['subset']} | {r['n']} | {_f(r['diff'])} [{_f(r['lo'])}, {_f(r['hi'])}] |"
                  for r in res["pair"].to_dict("records")]
    (out / "t4_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(folders, data, out_dir, jobs_csv=None, commit=None, scores=False, n_boot=stats.N_BOOT) -> dict:
    out = Path(out_dir)
    if out.exists():
        raise Refused(f"{out} exists: write into a new folder")
    g = gather(folders, data, jobs_csv, commit)               # refuses before anything is written
    out.mkdir(parents=True)
    write_gather(g, out)
    if not scores:
        return {"gather": g}
    res = analyse(g, n_boot)
    write_scores(res, g, out, n_boot)
    return {"gather": g, "result": res}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--data", required=True, help="the package (labels.csv: patient groups)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", default=None, help="job list CSV (default: the 125 t4 jobs of jobs.t4_job_list)")
    ap.add_argument("--commit", default=None, help="the commit every job must be at (the PC4/23 commit)")
    ap.add_argument("--scores", action="store_true", help="compute T4 numbers: ONLY in PC4/25 (DECISIONS 10 Dec (6))")
    ap.add_argument("--n-boot", type=int, default=stats.N_BOOT)
    a = ap.parse_args(argv)
    try:
        r = run(a.results, a.data, a.out, a.jobs, a.commit, a.scores, a.n_boot)
    except Refused as e:
        raise SystemExit(f"refused: {e}")
    s = r["gather"]["summary"]
    print(f"gathered {s['n_jobs']} t4 jobs at {s['commit'][:12]}; written to {a.out}"
          + ("" if a.scores else " (no T4 number: --scores only in PC4/25)"))


if __name__ == "__main__":
    main()
