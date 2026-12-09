"""hybrid next to LaBraM: PC1's 9 Dec follow-up (ops repo PC1/proposals/hybrid_vs_labram_followup.md; DECISIONS
9 Dec). **Exploratory, added after unblinding (DECISIONS 9 Dec)**: every output carries this label.

    python -m experiments.epilepsy.hybrid_vs_labram --results <Study 1 folders> --jobs jobs.csv
        --side-variables oof_side_variables.csv --out <new folder> [--ablation <folders with <job id>_msoff>]
        [--cost cost_table.csv] [--scores] [--n-boot 2000]

Data: the Study 1 confirmation jobs only, gathered exactly as final_analysis.gather (refused on any merge problem,
any job not at 62a949d, any exploratory folder or job, any Study 2 job, any T4 row). `hybrid` B `pre` must be the
Study 1 jobs of PC1 (seeds 0-1) and PC3 (seeds 2-4): any other machine (e.g. PC2's exploratory reruns) is refused.
Both versions must hold all 75 jobs (3 repeats x 5 folds x 5 seeds).

Fixed before any number (DECISIONS 9 Dec), T1, Study 1 method (seeds averaged per fold, 15 fold-repeats, corrected
resampled t-test two-sided, paired patient bootstrap 95% interval), Holm over the comparisons that exist:
  (1) hybrid B pre  vs  labram A pre                                   (merge.run_comparison, as Study 1)
  (2) side variables + hybrid B pre  vs  side variables alone, run B
  (3) side variables + labram A pre  vs  side variables alone, run A
  (4) hybrid B pre with its microstate input set to zero  vs  as trained   (only with --ablation: all 75
      <job id>_msoff folders of ablation_msoff.py; without it comparison 4 is "not possible" and Holm is over 3)
"+ side variables" = Study 1's late-fusion rule: 0.5 x model ensemble probability + 0.5 x side-variable probability of
the same run, repeat, fold and patient; nothing fitted. The corrected t-test uses the model jobs' training sizes.
Descriptive, no test: T1 AUC [95% CI] of every compared version and of the two models' average; each model's T1
row (final_analysis.t1_row); T2 and T3 shares side by side (final_analysis.t2_t3_row); agreement per repeat (Pearson r
of the two models' T1 patient probabilities; patients flagged at each model's own validation threshold by both, by
one only, by neither, per label); the cost table (cost_table.py, measured without labels).

Without --scores: gather_report.md / .json only (counts, machines, commits, ablation folders; no metric).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from experiments.epilepsy import final_analysis as FA
from experiments.epilepsy import merge as M
from experiments.epilepsy import scoring
from experiments.epilepsy import stats

LABEL = "Exploratory, added after unblinding (DECISIONS 9 Dec)"
ROUND = "conf"
HYBRID = ("hybrid", "B", "pre")
LABRAM = ("labram", "A", "pre")
REPEATS, FOLDS, SEEDS = range(3), range(5), range(5)
STUDY1_MACHINE = {0: "PC1", 1: "PC1", 2: "PC3", 3: "PC3", 4: "PC3"}       # hybrid, Study 1 confirmation (PC1/21, PC3/07)
MSOFF = "_msoff"
SIDE = "side_variables"
Refused = FA.Refused


# ------------------------------------------------------------------------------------------------ gathering
def _vname(v) -> str:
    return f"{v[0]} {v[1]} {v[2]}"


def _entries(m: M.Merge, version) -> list:
    exp = M._expected_folds(m, ROUND, version)
    want = {(r, f): set(SEEDS) for r in REPEATS for f in FOLDS}
    if exp != want:
        raise Refused(f"jobs.csv does not list {_vname(version)} for 3 repeats x 5 folds x 5 seeds")
    ents = M._version_entries(m, ROUND, version)
    if len(ents) != 75:
        raise Refused(f"{_vname(version)}: {len(ents)} finished jobs, 75 expected")
    return ents


def _msoff_folders(folders) -> dict:
    found = {}
    for root in folders:
        root = Path(root)
        for d in [root] + [p for p in root.iterdir() if p.is_dir()]:
            for c in ([d] if d.name.endswith(MSOFF) else [p for p in d.iterdir() if p.is_dir()]):
                if c.name.endswith(MSOFF) and (c / "msoff.json").is_file():
                    if c.name in found and found[c.name] != c:
                        raise Refused(f"{c.name} found twice ({found[c.name]} and {c})")
                    found[c.name] = c
    return found


def read_ablation(folders, hybrid_entries) -> list:
    """The 75 <job id>_msoff folders of the hybrid B pre jobs, as entries with .preds (no metric)."""
    found = _msoff_folders(folders)
    want = {e.id + MSOFF: e for e in hybrid_entries}
    missing, extra = sorted(set(want) - set(found)), sorted(set(found) - set(want))
    if missing or extra:
        raise Refused(f"ablation folders: {len(missing)} missing (e.g. {', '.join(missing[:2]) or '-'}), {len(extra)} "
                      f"not of a Study 1 hybrid B pre job (e.g. {', '.join(extra[:2]) or '-'}); all 75 or none")
    out = []
    for name, e in sorted(want.items()):
        d = found[name]
        meta = json.loads((d / "msoff.json").read_text(encoding="utf-8"))
        src_commit = (meta.get("source_commit") or {}).get("commit")
        if meta.get("source_job") != e.id or meta.get("source_machine") != e.machine or src_commit not in e.commits:
            raise Refused(f"{name}: msoff.json does not match the Study 1 job (job, machine or commit)")
        if meta.get("machine") != e.machine:
            raise Refused(f"{name}: written on {meta.get('machine')}, the job ran on {e.machine} (rule 11)")
        if not meta.get("model_code_62a949d"):
            raise Refused(f"{name}: no record of the 62a949d model code check")
        preds = M._read_preds(d)
        key = lambda p: p.set_index(["pid", "test"])["label"].astype(int).sort_index()   # noqa: E731
        if not key(preds).equals(key(e.preds)):
            raise Refused(f"{name}: patients or labels differ from the Study 1 job")
        out.append(SimpleNamespace(id=name, repeat=e.repeat, fold=e.fold, seed=e.seed, machine=e.machine,
                                   preds=preds))
    return out


def gather(folders, jobs_csv, ablation=None) -> tuple:
    m = FA.gather(folders, jobs_csv)
    hyb, lab = _entries(m, HYBRID), _entries(m, LABRAM)
    wrong = sorted(e.id for e in hyb if e.machine != STUDY1_MACHINE[e.seed])
    if wrong:
        raise Refused(f"{len(wrong)} hybrid B pre job(s) not from the Study 1 machine of their seed (PC1 seeds 0-1, "
                      f"PC3 seeds 2-4), e.g. {wrong[0]}: PC2's exploratory reruns are never used")
    abl = read_ablation(ablation, hyb) if ablation else None
    return m, {"hybrid": hyb, "labram": lab, "ablation": abl}


def gather_summary(m: M.Merge, info: dict, side_csv=None, cost_csv=None) -> dict:
    by = lambda es: dict(sorted(pd.Series([f"s{e.seed} {e.machine}" for e in es]).value_counts().items()))  # noqa
    g = {"label": LABEL, "fake": m.fake, "study1": FA.gather_summary(m),
         "hybrid_B_pre": {"jobs": len(info["hybrid"]), "seed_machine": by(info["hybrid"])},
         "labram_A_pre": {"jobs": len(info["labram"]), "seed_machine": by(info["labram"])},
         "ablation": None if info["ablation"] is None else {"folders": len(info["ablation"]),
                                                            "seed_machine": by(info["ablation"])},
         "comparisons": 4 if info["ablation"] is not None else 3}
    if side_csv is not None:
        d = pd.read_csv(side_csv, dtype={"pid": str})
        g["side_variables_rows"] = {r: int((d.run == r).sum()) for r in ("A", "B")}
    g["cost_table"] = cost_csv is not None
    return g


# ------------------------------------------------------------------------------------------------ predictions
def model_t1(m: M.Merge, version) -> tuple:
    """({(r, f): pid, label, prob}, {(r, f): n_train}) of a version, seeds averaged per fold."""
    preds, missing, ents = M._fold_predictions(m, ROUND, version)
    if missing:
        raise Refused(f"{_vname(version)}: missing {missing[:3]}")
    return {k: v.reset_index(drop=True) for k, v in preds.items()}, {(e.repeat, e.fold): e.n_train for e in ents}


def side_t1(side_csv, run) -> dict:
    d = pd.read_csv(side_csv, dtype={"pid": str})
    d = d[d.run == run]
    return {(int(r), int(f)): g.rename(columns={"y": "label"})[["pid", "label", "prob"]].reset_index(drop=True)
            for (r, f), g in d.groupby(["repeat", "fold"])}


def fuse(a: dict, b: dict, what="") -> dict:
    """0.5 x a + 0.5 x b per fold and patient (Study 1's late-fusion rule); the same patients and labels in both."""
    if set(a) != set(b):
        raise Refused(f"{what}: the folds differ")
    out = {}
    for k in sorted(a):
        x = a[k].set_index("pid").sort_index()
        y = b[k].set_index("pid").sort_index()
        if not x.index.equals(y.index) or not (x.label.astype(int) == y.label.astype(int)).all():
            raise Refused(f"{what} r{k[0]} f{k[1]}: patients or labels differ")
        out[k] = pd.DataFrame({"pid": x.index, "label": x.label.astype(int).to_numpy(),
                               "prob": 0.5 * x.prob.to_numpy(float) + 0.5 * y.prob.to_numpy(float)})
    return out


def msoff_t1(abl: list) -> dict:
    by = {}
    for e in abl:
        by.setdefault((e.repeat, e.fold), []).append(e)
    out = {}
    for k, es in sorted(by.items()):
        if sorted(e.seed for e in es) != list(SEEDS):
            raise Refused(f"ablation r{k[0]} f{k[1]}: seeds {sorted(e.seed for e in es)}")
        ens = M._ensemble(es)
        out[k] = ens[ens.test == "T1"][["pid", "label", "prob"]].reset_index(drop=True)
    return out


# ------------------------------------------------------------------------------------------------ statistics
def compare(name, pa: dict, pb: dict, n_train: dict, n_boot=stats.N_BOOT, number=None) -> dict:
    """The Study 1 comparison (merge.run_comparison's statistics) on two {(r, f): pid, label, prob} sets."""
    if set(pa) != set(pb) or not pa:
        raise Refused(f"{name}: the two sides have different folds")
    rows = []
    for tag, preds in (("a", pa), ("b", pb)):
        for (r, f), p in preds.items():
            rows.append({"version": tag, "repeat": r, "fold": f, "n_test": len(p), "n_train": n_train[(r, f)],
                         "auc": scoring.patient_metrics(p.label, p.prob)["auc"]})
    pf = stats.paired_fold_diffs(pd.DataFrame(rows), "a", "b", metric="auc", by="version")
    ya, sa, ida = M._patient_matrix(pa)
    yb, sb, idb = M._patient_matrix(pb)
    if ida != idb or not (ya == yb).all():
        raise Refused(f"{name}: the two sides were tested on different patients")
    bs = stats.bootstrap_diff_ci(ya, sa, sb, metric="auc", n=n_boot)
    return {"number": number, "name": name, "status": "complete", "n_folds": pf["n_folds"],
            "auc_a": float(np.mean([r["auc"] for r in rows if r["version"] == "a"])),
            "auc_b": float(np.mean([r["auc"] for r in rows if r["version"] == "b"])),
            "diff_mean": pf["diff_mean"], "better": pf["better"], "worse": pf["worse"],
            "corrected_t": pf["corrected_t"], "corrected_p": pf["corrected_p"], "boot_diff": bs["point"],
            "boot_lo": bs["lo"], "boot_hi": bs["hi"], "boot_p": bs["p_two_sided"], "n_boot": bs["n"]}


def comparisons(m: M.Merge, info: dict, side_csv, n_boot=stats.N_BOOT) -> tuple:
    hyb, n_hyb = model_t1(m, HYBRID)
    lab, n_lab = model_t1(m, LABRAM)
    side_b, side_a = side_t1(side_csv, "B"), side_t1(side_csv, "A")
    fused_b, fused_a = fuse(hyb, side_b, "side B + hybrid"), fuse(lab, side_a, "side A + labram")
    r1 = M.run_comparison(m, M.Spec("followup", "hybrid B pre vs labram A pre", ROUND, HYBRID, LABRAM), n_boot)
    if r1["status"] != "complete":
        raise Refused(f"comparison 1 is {r1['status']}")
    r1 = {"number": 1, **{k: r1[k] for k in ("name", "status", "n_folds", "auc_a", "auc_b", "diff_mean", "better",
                                             "worse", "corrected_t", "corrected_p", "boot_diff", "boot_lo",
                                             "boot_hi", "boot_p", "n_boot")}}
    rows = [r1, compare("side variables + hybrid B pre vs side variables alone (run B)", fused_b, side_b, n_hyb,
                        n_boot, 2),
            compare("side variables + labram A pre vs side variables alone (run A)", fused_a, side_a, n_lab, n_boot, 3)]
    t1 = {"hybrid B pre": hyb, "labram A pre": lab, "side variables B": side_b, "side variables A": side_a,
          "side variables B + hybrid B pre": fused_b, "side variables A + labram A pre": fused_a,
          "average of hybrid B pre and labram A pre": fuse(hyb, lab, "average")}
    name4 = "hybrid B pre, microstate input set to zero, vs as trained"
    if info["ablation"] is not None:
        off = msoff_t1(info["ablation"])
        rows.append(compare(name4, off, hyb, n_hyb, n_boot, 4))
        t1["hybrid B pre, microstate input zero"] = off
    else:
        rows.append({"number": 4, "name": name4, "status": "not possible"})
    df = pd.DataFrame(rows)
    ok = df["status"] == "complete"
    df["p_holm"] = np.nan
    df.loc[ok, "p_holm"] = stats.holm(df.loc[ok, "corrected_p"].to_numpy(float))
    df["holm_family"] = int(ok.sum())
    df["ci_excludes_0"] = (df["boot_lo"] > 0) | (df["boot_hi"] < 0)
    df.insert(0, "a", ["hybrid B pre", "side variables B + hybrid B pre", "side variables A + labram A pre",
                       "hybrid B pre (microstate input zero)"])
    df.insert(1, "b", ["labram A pre", "side variables B", "side variables A", "hybrid B pre"])
    return df, t1


def t1_table(t1: dict, m: M.Merge, n_boot) -> pd.DataFrame:
    rows = []
    for name, preds in t1.items():
        a = FA._auc_with_ci(preds, n_boot)
        rows.append({"version": name, **{k: a[k] for k in ("auc", "auc_lo", "auc_hi", "n_patients", "n_repeats",
                                                            "n_folds", "n_boot")}})
    for v in (HYBRID, LABRAM):
        row = FA.t1_row(FA.fold_ensembles(m, ROUND, v), n_boot)
        r = next(x for x in rows if x["version"] == _vname(v))
        r.update({k: row[k] for k in ("bal_acc_at_thr", "sens_at_thr", "spec_at_thr", "sens_at_90spec", "ece")})
    return pd.DataFrame(rows)


def t2_t3_table(m: M.Merge) -> pd.DataFrame:
    return pd.DataFrame([{"version": _vname(v), **FA.t2_t3_row(FA.fold_ensembles(m, ROUND, v))}
                         for v in (HYBRID, LABRAM)])


def agreement(m: M.Merge) -> pd.DataFrame:
    """Per repeat: Pearson r of the two models' T1 patient probabilities and who flags whom at each model's own
    validation threshold (90% specificity on its fold's validation patients); last row: mean over repeats."""
    ens = {v: FA.fold_ensembles(m, ROUND, v) for v in (HYBRID, LABRAM)}
    rows = []
    for r in REPEATS:
        parts = []
        for f in FOLDS:
            one = []
            for tag, v in (("h", HYBRID), ("l", LABRAM)):
                e = ens[v][(r, f)]
                t = FA._t1(e)
                one.append(t.assign(**{f"flag_{tag}": t.prob >= FA.fold_threshold(e)})
                           .rename(columns={"prob": f"prob_{tag}"}).set_index(["pid", "label"]))
            parts.append(pd.concat(one, axis=1).reset_index())
        d = pd.concat(parts, ignore_index=True)
        row = {"repeat": r, "n_patients": len(d), "pearson_r": float(np.corrcoef(d.prob_h, d.prob_l)[0, 1])}
        for lab, nm in ((1, "epilepsy"), (0, "control")):
            s = d[d.label == lab]
            row.update({f"{nm}_both": int((s.flag_h & s.flag_l).sum()),
                        f"{nm}_hybrid_only": int((s.flag_h & ~s.flag_l).sum()),
                        f"{nm}_labram_only": int((~s.flag_h & s.flag_l).sum()),
                        f"{nm}_neither": int((~s.flag_h & ~s.flag_l).sum())})
        rows.append(row)
    df = pd.DataFrame(rows)
    mean = df.drop(columns="repeat").mean().to_dict()
    return pd.concat([df, pd.DataFrame([{"repeat": "mean", **mean}])], ignore_index=True)


def analyse(m: M.Merge, info: dict, side_csv, cost_csv=None, n_boot=stats.N_BOOT) -> dict:
    comp, t1 = comparisons(m, info, side_csv, n_boot)
    out = {"hvl_comparisons": comp, "hvl_t1": t1_table(t1, m, n_boot), "hvl_t2_t3": t2_t3_table(m),
           "hvl_agreement": agreement(m)}
    if cost_csv is not None:
        out["hvl_cost"] = pd.read_csv(cost_csv)
    return out


# ------------------------------------------------------------------------------------------------ outputs
def _csv(df: pd.DataFrame, path: Path):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(f"# {LABEL}\n")
        df.to_csv(fh, index=False, lineterminator="\n")


def read_table(path) -> pd.DataFrame:
    return pd.read_csv(path, comment="#")


def _f(x, nd=3):
    try:
        return "-" if x is None or not np.isfinite(float(x)) else f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "-"


def write_gather(g: dict, out: Path):
    (out / "gather_report.json").write_text(json.dumps(g, indent=1, default=str), encoding="utf-8")
    fake = " (FAKE DATA)" if g["fake"] else ""
    s = g["study1"]
    lines = [f"# hybrid vs LaBraM follow-up: gathering (no scores){fake}", "", f"**{LABEL}**", "",
             f"Study 1 jobs: {s['jobs_finished']} / {s['jobs_expected']}, problems {s['problems']}", "",
             f"- hybrid B pre: {g['hybrid_B_pre']['jobs']} jobs; {g['hybrid_B_pre']['seed_machine']}",
             f"- labram A pre: {g['labram_A_pre']['jobs']} jobs; {g['labram_A_pre']['seed_machine']}",
             "- ablation: " + ("not given (comparison 4 not possible; Holm over 3)" if g["ablation"] is None else
                               f"{g['ablation']['folders']} folders; {g['ablation']['seed_machine']}"),
             f"- comparisons in the Holm family: {g['comparisons']}", ""]
    (out / "gather_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_tables(res: dict, g: dict, out: Path, n_boot):
    for name, df in res.items():
        _csv(df, out / f"{name}.csv")
    c = res["hvl_comparisons"]
    meta = {**g, "n_boot": n_boot, "boot_seed": stats.BOOT_SEED,
            "comparisons": json.loads(c.to_json(orient="records"))}
    (out / "hvl.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    fake = " (FAKE DATA)" if g["fake"] else ""
    lines = [f"# hybrid next to LaBraM{fake}", "", f"**{LABEL}.** T1, Study 1 confirmation jobs; seeds averaged per "
             f"fold; corrected resampled t-test; paired patient bootstrap {n_boot} resamples (seed {stats.BOOT_SEED});"
             f" Holm over {int(c['holm_family'].iloc[0])}.", "",
             "| # | comparison | diff | bootstrap diff [95% CI] | t | p | Holm p | folds better / worse |",
             "|---|---|---|---|---|---|---|---|"]
    for _, r in c.iterrows():
        if r["status"] != "complete":
            lines.append(f"| {r['number']} | {r['name']} | {r['status']} | | | | | |")
            continue
        lines.append(f"| {r['number']} | {r['name']} | {_f(r['diff_mean'])} | {_f(r['boot_diff'])} "
                     f"[{_f(r['boot_lo'])}, {_f(r['boot_hi'])}] | {_f(r['corrected_t'], 2)} | "
                     f"{_f(r['corrected_p'])} | {_f(r['p_holm'])} | {int(r['better'])} / {int(r['worse'])} |")
    lines += ["", "| version | T1 AUC [95% CI] |", "|---|---|"]
    for _, r in res["hvl_t1"].iterrows():
        lines.append(f"| {r['version']} | {_f(r['auc'])} [{_f(r['auc_lo'])}, {_f(r['auc_hi'])}] |")
    lines += ["", "Descriptive tables: hvl_t1.csv, hvl_t2_t3.csv, hvl_agreement.csv"
              + (", hvl_cost.csv." if "hvl_cost" in res else "."), ""]
    (out / "hvl_report.md").write_text("\n".join(lines), encoding="utf-8")


def run(folders, jobs_csv, out_dir, side_csv=None, ablation=None, cost_csv=None, scores=False, n_boot=stats.N_BOOT):
    out = Path(out_dir)
    if out.exists():
        raise Refused(f"{out} exists: the output folder must be new")
    if scores and side_csv is None:
        raise Refused("--scores needs --side-variables (comparisons 2 and 3)")
    m, info = gather(folders, jobs_csv, ablation)
    g = gather_summary(m, info, side_csv, cost_csv)
    res = analyse(m, info, side_csv, cost_csv, n_boot) if scores else None
    out.mkdir(parents=True)
    write_gather(g, out)
    if res is not None:
        write_tables(res, g, out, n_boot)
    return m, info, res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+", required=True, help="Study 1 results folders (as final_analysis)")
    ap.add_argument("--jobs", required=True, help="Study 1 jobs.csv")
    ap.add_argument("--side-variables", help="oof_side_variables.csv (Study 1)")
    ap.add_argument("--ablation", nargs="+", help="folders holding the 75 <job id>_msoff folders")
    ap.add_argument("--cost", help="cost_table.csv (cost_table.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scores", action="store_true")
    ap.add_argument("--n-boot", type=int, default=stats.N_BOOT)
    a = ap.parse_args(argv)
    try:
        m, info, res = run(a.results, a.jobs, a.out, a.side_variables, a.ablation, a.cost, a.scores, a.n_boot)
    except Refused as err:
        print(f"REFUSED: {err}")
        return 2
    print(f"gathered: hybrid B pre {len(info['hybrid'])}, labram A pre {len(info['labram'])}, ablation "
          f"{'none' if info['ablation'] is None else len(info['ablation'])}; "
          + ("tables written" if res else "no score computed (no --scores)") + f"; report in {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
