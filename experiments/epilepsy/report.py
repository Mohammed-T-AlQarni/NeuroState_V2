"""Results table and figures of the Final Epilepsy Plan, section 7 (PC4; ops prompt PC4/02 step 6).

    python -m experiments.epilepsy.report --results <folder> [...] --jobs jobs.csv --out <dir>
                                          [--round conf] [--final] [--choice choice.json] [--n-boot 2000]

One row per model, at its best setting (run, arm) chosen on VALIDATION AUC only (merge.screening_choice, by model):

    T1 AUC [95% CI]       patients x repeats, ensemble over seeds, stats.bootstrap_ci (patient bootstrap)
    balanced accuracy     at the threshold fixed on the fold's validation patients (90% specificity), mean over jobs
    sens at 90% spec      from the pooled T1 scores (mean over repeats)
    T2 false alarms       share of T2 normals flagged at the validation threshold, mean over jobs
    T3 found              share of T3 epilepsy patients flagged, mean over jobs
    T4 AUC                round t4, only with --final (T4 is opened once); otherwise "not opened"

Written: results_table.md / .csv, roc_level<k>.png (pooled T1 ROC of every model of a level), forest_comparisons.png
(complete comparisons only), comparisons.md, plus merge.py's merge report. Aggregate numbers only: safe to commit.
Rule 14a: run it on confirmation results only when every confirmation unit of every level is done.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.epilepsy import merge as MG
from experiments.epilepsy import stats

TABLE_COLS = ["level", "model", "run", "arm", "n_folds", "T1 AUC [95% CI]", "balanced accuracy",
              "sens at 90% spec", "T2 false alarms", "T3 found", "T4 AUC"]


def _fmt(x, nd=3):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def _pct(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.1f}%"


def model_row(m: MG.Merge, table: pd.DataFrame, round_, setting: dict, n_boot) -> dict:
    version = (setting["model"], setting["run"], setting["arm"])
    preds, missing, ents = MG._fold_predictions(m, round_, version)
    row = {"level": setting["level"], "model": setting["model"], "run": setting["run"],
           "arm": setting["arm"] or "-", "n_folds": len(preds), "complete": not missing}
    if not preds:
        return row
    y, S, _ = MG._patient_matrix(preds)
    ci = stats.bootstrap_ci(y, S, "auc", n=n_boot)
    sens = float(np.mean([stats.METRICS["sens_at_90spec"](y, S[:, c]) for c in range(S.shape[1])]))
    ids = {e.id for e in ents}
    t = table[table.job_id.isin(ids) & (table.score == "prob")]
    row.update({"auc": ci["point"], "auc_lo": ci["lo"], "auc_hi": ci["hi"],
                "bal_acc": float(t.loc[t.test == "T1", "bal_acc_at_thr"].mean()), "sens_at_90spec": sens,
                "t2_false_alarms": float(t.loc[t.test == "T2", "flagged_share"].mean()),
                "t3_found": float(t.loc[t.test == "T3", "flagged_share"].mean())})
    if m.final:
        t4 = [e for e in m.entries.values() if e.round == "t4" and e.version == version]
        if t4:
            p = pd.concat([e.preds[e.preds.test == "T4"] for e in t4]).groupby("pid").agg(
                label=("label", "first"), prob=("prob", "mean"))
            row["t4_auc"] = stats.METRICS["auc"](p.label.to_numpy(int), p.prob.to_numpy(float))
    return row


def results_table(m: MG.Merge, table: pd.DataFrame, round_="conf", n_boot=stats.N_BOOT) -> pd.DataFrame:
    best = MG.screening_choice(table, rounds=(round_, "l0"), by="model")
    rows = [model_row(m, table, round_, s, n_boot) for s in sorted(best.values(), key=lambda s: (s["level"], s["model"]))]
    return pd.DataFrame(rows)


def to_display(df: pd.DataFrame, final=False) -> pd.DataFrame:
    out = []
    for r in df.to_dict("records"):
        g = r.get
        auc = "n/a" if g("auc") is None else f"{_fmt(g('auc'))} [{_fmt(g('auc_lo'))}, {_fmt(g('auc_hi'))}]"
        if not g("complete", True):
            auc += " (incomplete)"
        out.append({"level": r["level"], "model": r["model"], "run": r["run"], "arm": r["arm"],
                    "n_folds": r["n_folds"], "T1 AUC [95% CI]": auc, "balanced accuracy": _fmt(g("bal_acc")),
                    "sens at 90% spec": _fmt(g("sens_at_90spec")), "T2 false alarms": _pct(g("t2_false_alarms")),
                    "T3 found": _pct(g("t3_found")),
                    "T4 AUC": _fmt(g("t4_auc")) if final else "not opened"})
    return pd.DataFrame(out, columns=TABLE_COLS)


def markdown(df: pd.DataFrame, title, fake=False) -> str:
    head = f"# {title}" + (" (FAKE DATA: test numbers only, not results)" if fake else "")
    cols = list(df.columns)
    lines = [head, "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def fig_roc(m: MG.Merge, settings: list, round_, out: Path) -> list:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    files = []
    for lv in sorted({s["level"] for s in settings}):
        fig, ax = plt.subplots(figsize=(4.2, 4.2))
        for s in [s for s in settings if s["level"] == lv]:
            preds, _, _ = MG._fold_predictions(m, round_, (s["model"], s["run"], s["arm"]))
            if not preds:
                continue
            y, S, _ = MG._patient_matrix(preds)
            fpr, tpr, _ = roc_curve(np.tile(y, S.shape[1]), S.T.ravel())     # pooled over repeats
            ax.plot(fpr, tpr, label=f"{s['model']} ({s['run']}{'/' + s['arm'] if s['arm'] else ''})")
        ax.plot([0, 1], [0, 1], color="0.7", lw=0.8, ls="--")
        ax.set(xlabel="1 - specificity", ylabel="sensitivity", title=f"Level {lv}: T1 ROC" + (" (fake)" if m.fake else ""))
        ax.legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        f = out / f"roc_level{lv}.png"
        fig.savefig(f, dpi=150)
        plt.close(fig)
        files.append(f)
    return files


def fig_forest(comp: pd.DataFrame, out: Path, fake=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = comp[comp.status == "complete"] if "status" in comp else comp.iloc[0:0]
    if c.empty:
        return None
    fig, ax = plt.subplots(figsize=(6, 0.35 * len(c) + 1.2))
    yy = np.arange(len(c))[::-1]
    ax.errorbar(c.boot_diff, yy, xerr=[c.boot_diff - c.boot_lo, c.boot_hi - c.boot_diff], fmt="o", ms=4, capsize=2)
    ax.axvline(0, color="0.6", lw=0.8)
    ax.set_yticks(yy, c["name"].tolist(), fontsize=7)
    ax.set(xlabel="T1 AUC difference (a - b), patient bootstrap 95% CI",
           title="Preregistered comparisons" + (" (fake)" if fake else ""))
    fig.tight_layout()
    f = out / "forest_comparisons.png"
    fig.savefig(f, dpi=150)
    plt.close(fig)
    return f


def comparisons_markdown(comp: pd.DataFrame, fake=False) -> str:
    rows = []
    for r in comp.to_dict("records"):
        if r.get("status") == "complete":
            res = (f"{_fmt(r['diff_mean'])} (t = {_fmt(r['corrected_t'], 2)}, p = {_fmt(r['corrected_p'])}); "
                   f"bootstrap {_fmt(r['boot_diff'])} [{_fmt(r['boot_lo'])}, {_fmt(r['boot_hi'])}]")
        else:
            res = f"{r.get('status')}: not reported"
        rows.append({"family": r["family"], "comparison": r["name"], "round": r.get("round", ""),
                     "folds": r.get("n_folds", "") if r.get("status") == "complete" else "",
                     "T1 AUC difference (corrected t-test); bootstrap 95% CI": res})
    return markdown(pd.DataFrame(rows), "Preregistered comparisons", fake)


def build(folders, jobs_csv, out_dir, round_="conf", final=False, choice=None, n_boot=stats.N_BOOT) -> dict:
    out = Path(out_dir)
    m, r = MG.run(folders, jobs_csv, out, scores=True, final=final, choice=choice, n_boot=n_boot)
    raw = results_table(m, r["table"], round_, n_boot)
    disp = to_display(raw, final)
    disp.to_csv(out / "results_table.csv", index=False)
    title = f"Results table, round {round_}"
    (out / "results_table.md").write_text(markdown(disp, title, m.fake), encoding="utf-8")
    (out / "comparisons.md").write_text(comparisons_markdown(r["comparisons"], m.fake), encoding="utf-8")
    settings = list(MG.screening_choice(r["table"], rounds=(round_, "l0"), by="model").values())
    figs = fig_roc(m, settings, round_, out)
    forest = fig_forest(r["comparisons"], out, m.fake)
    return {"merge": m, "table": disp, "raw": raw, "comparisons": r["comparisons"],
            "figures": figs + ([forest] if forest else [])}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--round", default="conf", choices=MG.ANALYSIS_ROUNDS)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--choice")
    ap.add_argument("--n-boot", type=int, default=stats.N_BOOT)
    a = ap.parse_args(argv)
    choice = json.loads(Path(a.choice).read_text(encoding="utf-8")) if a.choice else None
    b = build(a.results, a.jobs, a.out, a.round, a.final, choice, a.n_boot)
    print(f"wrote {Path(a.out) / 'results_table.md'} and {len(b['figures'])} figure(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
