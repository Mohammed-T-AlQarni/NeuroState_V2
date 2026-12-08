"""The preregistered Study 1 analysis (ops repo shared/PREREGISTRATION.md: *Outcomes and metrics*, *Preregistered
comparisons and statistics*, amendments 1-3; PC4/14), from saved predictions only (no training).

    python -m experiments.epilepsy.final_analysis --results <folder> [<folder> ...] --jobs jobs.csv
        --choice choice.json --side-variables oof_side_variables.csv --out <new dir> [--scores] [--n-boot 2000]

Gathering (always): merge.merge over the folders and jobs.csv, then refuses (no table written) if
    - a results folder lies in, or contains, an exploratory folder `results_explore_eegnet`, or holds a
      `conf_eegnet_*` job folder, or jobs.csv lists a confirmation `eegnet` job (the exploratory EEGNet pair, DECISIONS
      8 Dec "Exploratory EEGNet pair approved" point 4: kept apart from the locked Study 1 analysis; PC4/16),
    - jobs.csv lists anything but Study 1 screening / Level 0 / confirmation jobs (t4_, s1_, s2scr_, s2conf_),
    - a Study 2 job folder (s2scr_ / s2conf_) is among the folders,
    - the merge has any problem: missing, duplicate, unexpected, lock, machine, commit, label, a T4 row or t4 job
      (t4_early), a deep job without gated attention (pool; mean-pool originals superseded by their _rerun<k> are
      not used and not a problem),
    - a job used is not at an allowed commit: ALLOWED_COMMITS, with merge.EQUIVALENT_COMMITS (a Level 0 job at
      e4ea966 counts as 62a949d, DECISIONS 7 Dec).
Without --scores only gather_report.md / .json are written: counts, versions, commits; no metric is computed.

With --scores (only when the team has said so: opening T1-T3 is its own prompt), into <out> (a new folder):
    t1_primary.csv           per confirmation version (each level's chosen model and run; deep levels both arms):
                             T1 AUC pooled over the 5 folds of each repeat, mean over the 3 repeats, patient bootstrap
                             95% interval (stats.bootstrap_ci over patients x repeats); balanced accuracy,
                             sensitivity and specificity at the validation threshold; sensitivity at 90% specificity;
                             calibration (ECE). Reference rows: the side-variable model (no EEG), runs A-C
                             (amendment 1), from its out-of-fold scores with the same code.
    t1_short_recordings.csv  the same T1 AUC from prob_1m, prob_2m, prob_5m, prob_10m and prob (14 min), plus the
                             reference rows.
    t2_t3.csv                per confirmation version at the validation threshold: T2 share of the normals
                             flagged (mean over the fold-repeats); T3 headline = the combined share of the 52
                             (per repeat: TUEP T3 patients flagged + 23 x the repeat's mean held-out share, over 52;
                             mean over repeats; DECISIONS 8 Dec), beside its parts: the held-out share (mean over
                             the fold-repeats) and the TUEP share, each patient in its own fold (pooled per repeat,
                             mean over repeats).
    comparisons.csv          comparisons 1-5 (5 = hybrid vs EEGNet both at hybrid's chosen run and arm, DECISIONS
                             8 Dec; merge.run_comparison: seeds averaged per fold first, corrected
                             resampled t-test on the per-fold T1 AUC differences, paired patient bootstrap of the
                             difference, two-sided), Holm across all of them (stats.holm) beside the uncorrected p.
    analysis_report.md / analysis.json

Seed ensemble: per (model, run, arm, repeat, fold) every probability is the mean over the seeds of the fold (merge's
_ensemble); headline numbers use it. Validation threshold: per fold, scoring.threshold_at_specificity on that fold's
seed-ensembled TUEP validation predictions only (val_predictions.csv), applied to that fold's T1, T2 and T3 patients.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.epilepsy import jobs as J
from experiments.epilepsy import merge as M
from experiments.epilepsy import scoring, stats
from experiments.epilepsy.run_job import PROB_COLS

# the commit of every Study 1 job used (DECISIONS 6-8 Dec); a Level 0 job at e4ea966 counts as it (M.EQUIVALENT_COMMITS)
ALLOWED_COMMITS = ("62a949dd288a06b5516c199418c777c286b813c1",)
STUDY1_ROUNDS = ("scr", "l0", "conf")
SHORT_COLS = ("prob_1m", "prob_2m", "prob_5m", "prob_10m", "prob")          # prob = all 14 clean minutes
MINUTES = {"prob_1m": 1, "prob_2m": 2, "prob_5m": 5, "prob_10m": 10, "prob": 14}
TESTS = ("val", "T1", "T2", "T3")
COMPARISON_NUMBER = {"run_B_vs_A": 1, "run_C_vs_B": 2, "pre_vs_scratch": 3, "level_vs_level_below": 4,
                     "hybrid_vs_eegnet": 5}
REFERENCE = "side_variables"
# the exploratory EEGNet pair (DECISIONS 8 Dec, point 4): its own results folder; never analysed here
EXPLORE_FOLDER = "results_explore_eegnet"
EXPLORE_PREFIX = "conf_eegnet_"


class Refused(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ gathering
def refuse_exploratory(folders, expected: pd.DataFrame | None = None) -> None:
    """Refuses (Refused) if any results folder is, lies in, or directly contains a `results_explore_eegnet` folder,
    holds a `conf_eegnet_*` job folder (finished or not, any rerun), or if jobs.csv lists a confirmation `eegnet` job.
    Reads folder names only."""
    for f in folders:
        p = Path(f).resolve()
        if any(part.lower() == EXPLORE_FOLDER for part in p.parts):
            raise Refused(f"{f} is in an exploratory folder ({EXPLORE_FOLDER}): the exploratory EEGNet pair is never "
                          "part of the locked Study 1 analysis (DECISIONS 8 Dec)")
        if p.is_dir():
            names = [d.name for d in p.iterdir() if d.is_dir()]
            if any(n.lower() == EXPLORE_FOLDER for n in names):
                raise Refused(f"{f} contains an exploratory folder ({EXPLORE_FOLDER}): refused (DECISIONS 8 Dec)")
            bad = sorted(n for n in names if n.startswith(EXPLORE_PREFIX))
            if bad:
                raise Refused(f"{len(bad)} {EXPLORE_PREFIX}* job folder(s) in {f}, e.g. {bad[0]}: confirmation EEGNet "
                              "jobs are the exploratory pair, never part of the locked Study 1 analysis (DECISIONS 8 Dec)")
    if expected is not None:
        n = int(((expected["round"] == "conf") & (expected["model"] == "eegnet")).sum())
        if n:
            raise Refused(f"jobs.csv lists {n} confirmation eegnet job(s): the exploratory pair is never part of the "
                          "locked Study 1 analysis (DECISIONS 8 Dec)")


def gather(folders, jobs_csv) -> M.Merge:
    """merge.merge + late fusion + every refusal of the module docstring. Reads no metric."""
    ex = M.read_expected(jobs_csv)
    refuse_exploratory(folders, ex)
    other = sorted(set(ex["round"]) - set(STUDY1_ROUNDS))
    if other:
        raise Refused(f"jobs.csv lists jobs of round(s) {', '.join(other)}: only Study 1 {STUDY1_ROUNDS} are analysed")
    m = M.merge(folders, jobs_csv, final=False)
    if m.study2:
        raise Refused(f"{len(m.study2)} Study 2 job folder(s) among the results folders: Study 2 is never analysed here")
    M.late_fusion(m)
    if m.problems:
        counts = pd.Series([p.check for p in m.problems]).value_counts().to_dict()
        raise Refused("merge problems (no table written): " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    bad = sorted({(e.id, c[:12]) for e in m.entries.values() for c in e.commits
                  if M.rule12_commit(c, e.level) not in ALLOWED_COMMITS})
    if bad:
        raise Refused(f"{len(bad)} job(s) not at an allowed commit, e.g. " + ", ".join(f"{j} at {c}" for j, c in bad[:3]))
    return m


def gather_summary(m: M.Merge) -> dict:
    ex = m.expected
    by_round = {r: int((ex["round"] == r).sum()) for r in sorted(ex["round"].unique())}
    commits = sorted({f"{c[:12]} (level {e.level})" for e in m.entries.values() for c in e.commits})
    return {"fake": m.fake, "jobs_expected": int(len(ex)), "jobs_finished": len(m.entries), "by_round": by_round,
            "late_fusion_folds": len(m.fusion), "problems": len(m.problems), "superseded": len(m.superseded),
            "commit_equivalence_used": len(m.equivalent), "commits": commits}


# ------------------------------------------------------------------------------------------------ fold ensembles
def fold_ensembles(m: M.Merge, round_, version) -> dict:
    """{(repeat, fold): seed-ensembled predictions (pid, test, label, prob ...)} of a version; every expected seed
    of every expected fold must be present."""
    exp = M._expected_folds(m, round_, version)
    if not exp:
        raise Refused(f"{version} has no expected jobs in round {round_}")
    have = {}
    for e in M._version_entries(m, round_, version):
        have.setdefault((e.repeat, e.fold), []).append(e)
    out = {}
    for key, seeds in sorted(exp.items()):
        ents = sorted(have.get(key, []), key=lambda e: (e.seed is None, e.seed))
        if {e.seed for e in ents} != seeds:
            raise Refused(f"{version} r{key[0]} f{key[1]}: seeds {sorted(e.seed for e in ents if e.seed is not None)}"
                          f" present, {sorted(s for s in seeds if s is not None)} expected")
        ens = M._ensemble(ents) if len(ents) > 1 else ents[0].preds.copy()
        if not set(ens["test"]) <= set(TESTS):
            raise Refused(f"{version} r{key[0]} f{key[1]}: test rows {sorted(set(ens['test']) - set(TESTS))} refused")
        out[key] = ens
    return out


def fold_threshold(ens: pd.DataFrame, col="prob") -> float:
    """Validation threshold of a fold: 90% specificity on its seed-ensembled VALIDATION patients only."""
    v = ens[ens["test"] == "val"]
    if v.empty:
        raise Refused("no validation predictions: the threshold is fixed on validation patients only")
    return scoring.threshold_at_specificity(v["label"].to_numpy(int), v[col].to_numpy(float))


def _t1(ens, col="prob") -> pd.DataFrame:
    t = ens[ens["test"] == "T1"]
    return t[["pid", "label"]].assign(prob=t[col].to_numpy(float))


def _repeats(folds: dict) -> list:
    return sorted({r for r, _ in folds})


# ------------------------------------------------------------------------------------------------ T1
def _auc_with_ci(preds: dict, n_boot) -> dict:
    """preds {(repeat, fold): pid, label, prob}: AUC pooled over the folds of each repeat, mean over repeats, with
    the patient bootstrap over patients x repeats. Patients with a missing score are left out."""
    preds = {k: v.dropna(subset=["prob"]) for k, v in preds.items()}
    per = {}
    for r in sorted({r for r, _ in preds}):
        p = pd.concat([v for (rr, _), v in sorted(preds.items()) if rr == r])
        per[r] = scoring.patient_metrics(p["label"].to_numpy(int), p["prob"].to_numpy(float))["auc"]
    common = set.intersection(*[set(pd.concat([v for (rr, _), v in preds.items() if rr == r]).pid) for r in per])
    sub = {k: v[v.pid.isin(common)] for k, v in preds.items()}
    y, S, _ = M._patient_matrix(sub)
    ci = stats.bootstrap_ci(y, S, "auc", n=n_boot)
    return {"auc": float(np.mean(list(per.values()))), "auc_lo": ci["lo"], "auc_hi": ci["hi"],
            "auc_per_repeat": [round(per[r], 6) for r in sorted(per)], "n_patients": int(len(y)),
            "n_repeats": len(per), "n_folds": len(preds), "n_boot": ci["n"]}


def t1_row(folds: dict, n_boot) -> dict:
    """The T1 primary numbers of one version from its seed-ensembled folds."""
    out = _auc_with_ci({k: _t1(v) for k, v in folds.items()}, n_boot)
    bal, sens, spec, s90, ece = [], [], [], [], []
    for r in _repeats(folds):
        parts = []
        for (rr, f), ens in sorted(folds.items()):
            if rr == r:
                t = _t1(ens)
                parts.append(t.assign(flag=t["prob"] >= fold_threshold(ens)))
        p = pd.concat(parts)
        y, s, fl = p["label"].to_numpy(int), p["prob"].to_numpy(float), p["flag"].to_numpy(bool)
        se, sp = float(fl[y == 1].mean()), float((~fl[y == 0]).mean())
        sens.append(se), spec.append(sp), bal.append((se + sp) / 2)
        s90.append(scoring.sens_at_specificity(y, s)), ece.append(scoring.expected_calibration_error(y, s))
    out.update(bal_acc_at_thr=float(np.mean(bal)), sens_at_thr=float(np.mean(sens)), spec_at_thr=float(np.mean(spec)),
               sens_at_90spec=float(np.mean(s90)), ece=float(np.mean(ece)))
    return out


def t1_short_rows(folds: dict, n_boot) -> list:
    rows = []
    for col in SHORT_COLS:
        a = _auc_with_ci({k: _t1(v, col) for k, v in folds.items()}, n_boot)
        rows.append({"score": col, "minutes": MINUTES[col], **{k: a[k] for k in
                     ("auc", "auc_lo", "auc_hi", "n_patients", "n_repeats", "n_folds")}})
    return rows


def reference_rows(side_csv, n_boot) -> list:
    """Side-variable model (no EEG; PC4/03), runs A-C: the same pooled T1 AUC and bootstrap as the model rows."""
    if side_csv is None:
        return []
    d = pd.read_csv(side_csv, dtype={"pid": str})
    rows = []
    for run, dr in sorted(d.groupby("run")):
        preds = {(int(r), int(f)): g.rename(columns={"y": "label"})[["pid", "label", "prob"]]
                 for (r, f), g in dr.groupby(["repeat", "fold"])}
        rows.append({"model": REFERENCE, "level": "reference", "run": run, "arm": None, "chosen": False,
                     **_auc_with_ci(preds, n_boot)})
    return rows


# ------------------------------------------------------------------------------------------------ T2 / T3
def t2_t3_row(folds: dict) -> dict:
    """T2 and T3 shares at each fold's validation threshold. Headline T3 (DECISIONS 8 Dec, answer 3): per repeat,
    (TUEP T3 patients flagged + n_held x the repeat's mean held-out share) / (n_tuep + n_held), mean over repeats."""
    t2, held, held_n, t2_n = [], [], set(), set()
    tuep, held_r = {}, {}
    for (r, f), ens in sorted(folds.items()):
        thr = fold_threshold(ens)
        t1_pids = set(ens.loc[ens["test"] == "T1", "pid"])
        a = ens[ens["test"] == "T2"]
        t3 = ens[ens["test"] == "T3"]
        h, tu = t3[~t3["pid"].isin(t1_pids)], t3[t3["pid"].isin(t1_pids)]
        t2.append(scoring.flagged_share(a["prob"], thr)["share"]), t2_n.add(len(a))
        held.append(scoring.flagged_share(h["prob"], thr)["share"]), held_n.add(len(h))
        held_r.setdefault(r, []).append(held[-1])
        k, n = tuep.get(r, (0, 0))
        fs = scoring.flagged_share(tu["prob"], thr)
        tuep[r] = (k + fs["flagged"], n + fs["n"])
    if len(held_n) != 1:
        raise Refused(f"the held-out T3 set differs between folds ({sorted(held_n)} patients)")
    nh = held_n.pop()
    comb = [(k + nh * float(np.mean(held_r[r]))) / (n + nh) for r, (k, n) in sorted(tuep.items())]
    return {"t2_share": float(np.mean(t2)), "t2_share_min": float(np.min(t2)), "t2_share_max": float(np.max(t2)),
            "t2_n": "/".join(str(x) for x in sorted(t2_n)),
            "t3_share": float(np.mean(comb)), "t3_n": "/".join(str(n + nh) for _, (_, n) in sorted(tuep.items())),
            "t3_heldout_share": float(np.mean(held)), "t3_heldout_n": str(nh),
            "t3_tuep_share": float(np.mean([k / n for k, n in tuep.values()])),
            "t3_tuep_n": "/".join(str(n) for _, (_, n) in sorted(tuep.items())), "n_folds": len(folds)}


# ------------------------------------------------------------------------------------------------ versions, comparisons
def _secondary(model, arm) -> bool:
    return model in M.SECONDARY_MODELS or arm in M.SECONDARY_ARMS


def confirmation_versions(choice: dict) -> list:
    """[(level, (model, run, arm), chosen)]: each level's chosen model and run; deep levels both arms."""
    out = []
    for lv, c in sorted(choice["by_level"].items(), key=lambda kv: int(kv[0])):
        if int(lv) == 0 or c.get("arm") is None:
            out.append((int(lv), (c["model"], c["run"], None), True))
        else:
            out += [(int(lv), (c["model"], c["run"], arm), arm == c["arm"]) for arm in J.ARMS]
    return out


def comparison_specs(m: M.Merge, choice: dict) -> list:
    """The preregistered comparisons 1-5 (PREREGISTRATION table), in order."""
    specs = []
    vs = M._versions(m, "scr")
    for model, run, arm in sorted(vs, key=str):                      # 1, 2: screening, per model and arm
        if _secondary(model, arm):
            continue
        for hi, lo in (("B", "A"), ("C", "B")):
            if run == hi and (model, lo, arm) in vs:
                specs.append(M.Spec(f"run_{hi}_vs_{lo}", f"{model} {arm or ''} run {hi} vs {lo}".replace("  ", " "),
                                    "scr", (model, hi, arm), (model, lo, arm)))
    lv = {int(k): v for k, v in choice["by_level"].items()}
    for k in sorted(lv):                                              # 3: pre vs scratch, each deep level winner
        c = lv[k]
        if k >= 1 and c["model"] in J.DEEP_MODELS:
            specs.append(M.Spec("pre_vs_scratch", f"level {k} {c['model']} run {c['run']} pre vs scratch", "conf",
                                (c["model"], c["run"], "pre"), (c["model"], c["run"], "scratch")))
    for hi, lo in zip(sorted(lv)[1:], sorted(lv)[:-1]):               # 4: each level vs the level below
        a, b = lv[hi], lv[lo]
        specs.append(M.Spec("level_vs_level_below", f"level {hi} ({a['model']}) vs level {lo} ({b['model']})",
                            "conf", (a["model"], a["run"], a.get("arm")), (b["model"], b["run"], b.get("arm"))))
    # 5: hybrid vs EEGNet at HYBRID's chosen run and arm, both models (DECISIONS 8 Dec, answer 1: hypothesis 4 is
    # "adding microstates to EEGNet", so only the microstates differ). Confirmation if EEGNet is also a level winner
    # at that run and arm, else screening.
    winners = {c["model"]: c for c in lv.values()}
    h = winners.get("hybrid") or choice.get("by_model", {}).get("hybrid")
    if h:
        e = winners.get("eegnet")
        rnd = "conf" if "hybrid" in winners and e and (e["run"], e.get("arm")) == (h["run"], h.get("arm")) else "scr"
        specs.append(M.Spec("hybrid_vs_eegnet", f"hybrid vs eegnet run {h['run']} {h['arm']}", rnd,
                            ("hybrid", h["run"], h["arm"]), ("eegnet", h["run"], h["arm"])))
    return specs


def comparisons(m: M.Merge, choice: dict, n_boot) -> pd.DataFrame:
    rows = []
    for spec in comparison_specs(m, choice):
        r = M.run_comparison(m, spec, n_boot=n_boot)
        r["number"] = COMPARISON_NUMBER[spec.family]
        r["round_label"] = "screening" if spec.round == "scr" else "confirmation"
        rows.append(r)
    df = pd.DataFrame(rows)
    if m.problems:
        raise Refused("comparison problems: " + "; ".join(f"{p.check} {p.what}" for p in m.problems))
    df["p_holm"] = stats.holm(df["corrected_p"]) if "corrected_p" in df else np.nan
    first = ["number", "family", "name", "round_label", "a", "b", "status", "n_folds", "auc_a", "auc_b", "diff_mean",
             "better", "worse", "corrected_t", "corrected_p", "p_holm", "boot_diff", "boot_lo", "boot_hi", "boot_p",
             "n_boot", "commit"]
    return df[[c for c in first if c in df] + [c for c in df if c not in first]]


# ------------------------------------------------------------------------------------------------ run
def _vstr(v):
    return "/".join(x if isinstance(x, str) and x else "-" for x in v)


def analyse(m: M.Merge, choice: dict, side_csv=None, n_boot=stats.N_BOOT) -> dict:
    """Every table of the module docstring from a gathered merge (in memory; nothing written)."""
    prim, short, t23 = [], [], []
    for lv, v, chosen in confirmation_versions(choice):
        folds = fold_ensembles(m, "conf", v)
        base = {"model": v[0], "level": lv, "run": v[1], "arm": v[2], "chosen": chosen}
        prim.append({**base, **t1_row(folds, n_boot)})
        short += [{**base, **r} for r in t1_short_rows(folds, n_boot)]
        t23.append({**base, **t2_t3_row(folds)})
    ref = reference_rows(side_csv, n_boot)
    prim += ref
    short += [{**{k: r[k] for k in ("model", "level", "run", "arm", "chosen")}, "score": "side variables (no EEG)",
               "minutes": None, **{k: r[k] for k in ("auc", "auc_lo", "auc_hi", "n_patients", "n_repeats", "n_folds")}}
              for r in ref]
    t1 = pd.DataFrame(prim)
    t1["ci_excludes_0.5"] = (t1["auc_lo"] > 0.5) | (t1["auc_hi"] < 0.5)
    return {"t1_primary": t1, "t1_short_recordings": pd.DataFrame(short), "t2_t3": pd.DataFrame(t23),
            "comparisons": comparisons(m, choice, n_boot)}


def write_gather(m: M.Merge, out: Path) -> dict:
    g = gather_summary(m)
    (out / "gather_report.json").write_text(json.dumps(g, indent=1), encoding="utf-8")
    lines = ["# Study 1 gathering (no scores)" + (" (FAKE DATA)" if m.fake else ""), "",
             f"Jobs finished: {g['jobs_finished']} / {g['jobs_expected']}; problems: {g['problems']}", ""]
    lines += [f"- round {r}: {n} expected" for r, n in g["by_round"].items()]
    lines += ["", f"Late-fusion folds (screening): {g['late_fusion_folds']}",
              f"Superseded earlier runs (not used): {g['superseded']}",
              f"Commit equivalence used (Level 0 only): {g['commit_equivalence_used']}",
              "Commits: " + ", ".join(g["commits"]), ""]
    (out / "gather_report.md").write_text("\n".join(lines), encoding="utf-8")
    return g


def write_tables(res: dict, m: M.Merge, out: Path, n_boot) -> None:
    for name, df in res.items():
        df.to_csv(out / f"{name}.csv", index=False)
    meta = {**gather_summary(m), "n_boot": n_boot, "boot_seed": stats.BOOT_SEED,
            "versions": sorted({_vstr((r["model"], r["run"], r["arm"])) for _, r in res["t2_t3"].iterrows()}),
            "comparisons": int(len(res["comparisons"]))}
    (out / "analysis.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    fake = " (FAKE DATA)" if m.fake else ""
    lines = [f"# Study 1 preregistered analysis{fake}", "",
             "Tables: t1_primary.csv, t1_short_recordings.csv, t2_t3.csv, comparisons.csv. "
             f"Bootstrap {n_boot} resamples, seed {stats.BOOT_SEED}. Seeds averaged per fold first.", "",
             f"Comparisons: {len(res['comparisons'])} (Holm across all of them; the primary hypothesis is not corrected).",
             ""]
    (out / "analysis_report.md").write_text("\n".join(lines), encoding="utf-8")


def run(folders, jobs_csv, out_dir, choice=None, side_csv=None, scores=False, n_boot=stats.N_BOOT):
    """Gather (always) and, with scores=True, every table. The out folder must be new (nothing is overwritten)."""
    out = Path(out_dir)
    if out.exists():
        raise Refused(f"{out} exists: the output folder must be new (nothing is overwritten)")
    m = gather(folders, jobs_csv)
    out.mkdir(parents=True)
    write_gather(m, out)
    if not scores:
        return m, None
    if choice is None:
        raise Refused("--scores needs the recorded screening choice (--choice)")
    res = analyse(m, choice, side_csv, n_boot)
    write_tables(res, m, out, n_boot)
    return m, res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--jobs", required=True, help="jobs.csv of every Study 1 screening and confirmation job")
    ap.add_argument("--out", required=True, help="a new folder")
    ap.add_argument("--choice", help="recorded screening choice (choice.py output: by_level, by_model)")
    ap.add_argument("--side-variables", help="oof_side_variables.csv of checks/side_variables.py (reference rows)")
    ap.add_argument("--scores", action="store_true", help="compute the tables (only on the team's go)")
    ap.add_argument("--n-boot", type=int, default=stats.N_BOOT)
    a = ap.parse_args(argv)
    choice = json.loads(Path(a.choice).read_text(encoding="utf-8")) if a.choice else None
    try:
        m, res = run(a.results, a.jobs, a.out, choice, a.side_variables, a.scores, a.n_boot)
    except Refused as err:
        print(f"REFUSED: {err}")
        return 2
    g = gather_summary(m)
    print(f"gathered {g['jobs_finished']} / {g['jobs_expected']} jobs, 0 problems; "
          + ("tables written" if res else "no score computed (no --scores)") + f"; report in {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
