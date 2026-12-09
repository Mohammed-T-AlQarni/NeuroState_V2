"""Microstates in seizure detection: PC1's 9 Dec follow-up (ops repo PC1/proposals/
seizure_detection_microstates_followup.md, option B plus LaBraM-MS; DECISIONS 9 Dec). **Exploratory, added after
unblinding (DECISIONS 9 Dec)**: every output carries this label.

    python -m experiments.epilepsy.seizure_followup --predictions <folders> --out <new folder> [--scores]
        [--n-boot 2000]

Input: the 20 folders s1_<model>_s<k>_tusz_eval of stage1_eval_predictions.py, models eegnet, hybrid, labram,
labram_ms, seeds 0-4 (TUSZ eval window predictions; found directly in the given folders or one level below). Refused
unless all 20 are there exactly once, from the same split lock, with the same windows (pid, window, start_s, label).

Fixed now (DECISIONS 9 Dec), two comparisons, with microstates minus without: hybrid - eegnet, labram_ms - labram.
  - Window AUC (seizure vs background, all TUSZ eval windows) per seed; the model's score is the mean over its 5 seeds.
  - Difference of the means; paired patient bootstrap 95% interval and two-sided bootstrap p (TUSZ eval patients
    resampled with replacement, stratified by whether the patient has a seizure window; all of a patient's windows go
    with the patient; stats.N_BOOT resamples, seed stats.BOOT_SEED; p as stats.bootstrap_diff_ci). Holm over the 2.
Descriptive, no test (event settings of 2 Dec: 8 s minimum, any overlap, no merging, per patient and summed,
scoring.seizure_event_metrics):
  - event sensitivity and false alarms per 24 h at threshold 0.5, per seed and mean;
  - matched sensitivity: target = the without-microstates model's mean event sensitivity at 0.5. For each model of the
    pair and each seed, scanning thresholds down from 0.99 in steps of 0.01, the first one whose event sensitivity
    reaches the target; its false alarms per 24 h (NaN if none down to 0.01);
  - matched false alarms: target = the without-microstates model's mean false alarms per 24 h at 0.5. For each model
    and seed, scanning down from 0.99, the last threshold before the false alarms per 24 h first exceed the target;
    its event sensitivity (NaN if 0.99 already exceeds it).
Without --scores: gather_report.md / .json only (counts, commits, machines, checkpoint SHA-256s; no metric).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.epilepsy import scoring
from experiments.epilepsy import stats
from experiments.epilepsy.stage1_eval_predictions import COLS, SUFFIX

LABEL = "Exploratory, added after unblinding (DECISIONS 9 Dec)"
PAIRS = (("hybrid", "eegnet"), ("labram_ms", "labram"))          # (with microstates, without)
MODELS = ("eegnet", "hybrid", "labram", "labram_ms")
SEEDS = range(5)
THR = 0.5
MIN_EVENT_S, MERGE_GAP_S, WIN_S = 8.0, 0.0, 4.0
GRID = np.round(np.arange(0.99, 0.0, -0.01), 2)                  # 0.99, 0.98, ..., 0.01 (scanned downwards)
_NAME = re.compile(rf"^s1_({'|'.join(MODELS)})_s(\d+){SUFFIX}$")


class Refused(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ gathering
def _find(folders) -> dict:
    found = {}
    for root in folders:
        root = Path(root)
        cands = [root] + [p for p in root.iterdir() if p.is_dir()]
        cands += [q for p in cands[1:] if not _NAME.match(p.name) for q in p.iterdir() if q.is_dir()]
        for d in cands:
            mm = _NAME.match(d.name)
            if mm and (d / "predictions.json").is_file():
                key = (mm.group(1), int(mm.group(2)))
                if key in found and found[key] != d:
                    raise Refused(f"{d.name} found twice")
                found[key] = d
    return found


def gather(folders) -> dict:
    found = _find(folders)
    want = {(m, k) for m in MODELS for k in SEEDS}
    missing, extra = sorted(want - set(found)), sorted(set(found) - want)
    if missing or extra:
        raise Refused(f"prediction folders: {len(missing)} missing (e.g. {missing[:2]}), {len(extra)} unexpected "
                      f"(e.g. {extra[:2]}); all 20 are needed")
    base, probs, meta = None, {}, {}
    for key in sorted(want):
        d = found[key]
        info = json.loads((d / "predictions.json").read_text(encoding="utf-8"))
        if (info.get("model"), info.get("seed")) != key:
            raise Refused(f"{d.name}: predictions.json says {info.get('model')} seed {info.get('seed')}")
        df = pd.read_csv(d / "window_predictions.csv", dtype={"pid": str})
        if list(df.columns) != COLS:
            raise Refused(f"{d.name}: columns {list(df.columns)}")
        frame = df[["pid", "window", "start_s", "label"]]
        if base is None:
            base = frame.reset_index(drop=True)
        elif not frame.reset_index(drop=True).equals(base):
            raise Refused(f"{d.name}: other windows than {found[sorted(want)[0]].name}")
        p = df["prob"].to_numpy(float)
        if not np.isfinite(p).all():
            raise Refused(f"{d.name}: non-finite probabilities")
        probs[key], meta[key] = p, info
    locks = {m.get("split_lock_sha256") for m in meta.values()}
    if len(locks) != 1 or None in locks:
        raise Refused(f"the prediction folders come from {len(locks)} split lock(s) (one recorded lock needed)")
    return {"base": base, "probs": probs, "meta": meta, "folders": {k: found[k] for k in sorted(want)}}


def gather_summary(g: dict) -> dict:
    b = g["base"]
    rows = [{"model": m, "seed": k, "folder": g["folders"][(m, k)].name,
             "checkpoint_sha256": g["meta"][(m, k)]["checkpoint"]["sha256"],
             "prediction_commit": (g["meta"][(m, k)].get("code") or {}).get("commit"),
             "machine": g["meta"][(m, k)].get("machine")} for m, k in sorted(g["probs"])]
    return {"label": LABEL, "folders": len(g["probs"]), "n_patients": int(b.pid.nunique()), "n_windows": int(len(b)),
            "split_lock_sha256": next(iter({m["split_lock_sha256"] for m in g["meta"].values()})),
            "per_folder": rows}


# ------------------------------------------------------------------------------------------------ window AUC
def _groups(s: np.ndarray) -> tuple:
    u, inv = np.unique(s, return_inverse=True)
    return inv, len(u)


def weighted_auc(y: np.ndarray, inv: np.ndarray, n_groups: int, w: np.ndarray) -> float:
    """Mann-Whitney AUC of window weights w (ties count half); inv = rank group of each window's score."""
    pos = np.bincount(inv, weights=w * y, minlength=n_groups)
    neg = np.bincount(inv, weights=w * (1 - y), minlength=n_groups)
    P, N = pos.sum(), neg.sum()
    if P <= 0 or N <= 0:
        return float("nan")
    below = np.cumsum(neg) - neg
    return float((pos * (below + 0.5 * neg)).sum() / (P * N))


def window_aucs(g: dict, n_boot=stats.N_BOOT) -> tuple:
    """(per-seed AUC table, comparison table)."""
    b = g["base"]
    y = b.label.to_numpy(int)
    pids = b.pid.to_numpy()
    upid, pidx = np.unique(pids, return_inverse=True)
    ypat = np.zeros(len(upid), dtype=np.int64)
    np.maximum.at(ypat, pidx, y)
    grp = {k: _groups(p) for k, p in g["probs"].items()}
    ones = np.ones(len(y))
    point = {k: weighted_auc(y, *grp[k], ones) for k in g["probs"]}
    per = pd.DataFrame([{"model": m, "seed": k, "window_auc": point[(m, k)]} for m, k in sorted(point)])
    mean = {m: float(np.mean([point[(m, k)] for k in SEEDS])) for m in MODELS}
    boots = {pair: [] for pair in PAIRS}
    for idx in stats._draws(ypat, n_boot, stats.BOOT_SEED, True):
        w = np.bincount(idx, minlength=len(upid))[pidx].astype(float)
        mm = {m: np.mean([weighted_auc(y, *grp[(m, k)], w) for k in SEEDS]) for m in MODELS}
        for a, c in PAIRS:
            boots[(a, c)].append(mm[a] - mm[c])
    rows = []
    for a, c in PAIRS:
        v = np.round(np.asarray(boots[(a, c)], float), 12)          # a difference that is 0 counts in both tails
        lo, hi = np.nanpercentile(v, [2.5, 97.5])
        rows.append({"with_microstates": a, "without": c, "auc_with": mean[a], "auc_without": mean[c],
                     "diff": mean[a] - mean[c], "boot_lo": float(lo), "boot_hi": float(hi),
                     "boot_p": float(min(1.0, 2 * min(np.nanmean(v <= 0), np.nanmean(v >= 0)))),
                     "seeds_with_above_best_without": int(sum(point[(a, k)] > max(point[(c, j)] for j in SEEDS)
                                                             for k in SEEDS)),
                     "n_boot": int(n_boot), "boot_seed": stats.BOOT_SEED, "n_patients": int(len(upid)),
                     "n_windows": int(len(y))})
    comp = pd.DataFrame(rows)
    comp["p_holm"] = stats.holm(comp["boot_p"].to_numpy(float))
    comp["ci_excludes_0"] = (comp.boot_lo > 0) | (comp.boot_hi < 0)
    per = pd.concat([per, pd.DataFrame([{"model": m, "seed": "mean", "window_auc": mean[m]} for m in MODELS])],
                    ignore_index=True)
    return per, comp


# ------------------------------------------------------------------------------------------------ events
class Events:
    """scoring.seizure_event_metrics per patient (stored window order), summed; cached per (model, seed, thr)."""

    def __init__(self, g: dict):
        b = g["base"]
        y_all, st_all = b.label.to_numpy(int), b.start_s.to_numpy(float)
        self.parts = []
        for _, d in b.groupby("pid", sort=True):
            idx = d.sort_values("window").index.to_numpy()
            self.parts.append((idx, y_all[idx], st_all[idx]))
        self.probs = g["probs"]
        self.cache = {}

    def __call__(self, key, thr) -> dict:
        thr = round(float(thr), 2)
        if (key, thr) not in self.cache:
            tot = dict(n_ref_events=0, detected=0, false_alarms=0, background_hours=0.0)
            p = self.probs[key]
            for idx, y, st in self.parts:
                m = scoring.seizure_event_metrics(y, p[idx], st, thr, MIN_EVENT_S, MERGE_GAP_S, WIN_S)
                for k in tot:
                    tot[k] += m[k]
            tot["event_sensitivity"] = tot["detected"] / tot["n_ref_events"] if tot["n_ref_events"] else np.nan
            tot["fa_per_24h"] = tot["false_alarms"] / tot["background_hours"] * 24 if tot["background_hours"] else np.nan
            self.cache[(key, thr)] = tot
        return self.cache[(key, thr)]

    def at_sensitivity(self, key, target) -> tuple:
        for t in GRID:
            if self(key, t)["event_sensitivity"] >= target - 1e-12:
                return float(t), self(key, t)
        return np.nan, None

    def at_false_alarms(self, key, target) -> tuple:
        last = (np.nan, None)
        for t in GRID:
            e = self(key, t)
            if e["fa_per_24h"] > target + 1e-12:
                return last
            last = (float(t), e)
        return last


def event_tables(g: dict) -> tuple:
    ev = Events(g)
    rows = []
    for m in MODELS:
        for k in SEEDS:
            e = ev((m, k), THR)
            rows.append({"model": m, "seed": k, "thr": THR, **{c: e[c] for c in
                         ("n_ref_events", "detected", "event_sensitivity", "false_alarms", "background_hours",
                          "fa_per_24h")}})
    at05 = pd.DataFrame(rows)
    means = at05.groupby("model")[["event_sensitivity", "fa_per_24h"]].mean()
    at05 = pd.concat([at05, means.reset_index().assign(seed="mean", thr=THR)], ignore_index=True)
    mrows = []
    for a, c in PAIRS:
        ts, tf = float(means.loc[c, "event_sensitivity"]), float(means.loc[c, "fa_per_24h"])
        for m in (a, c):
            for k in SEEDS:
                t1, e1 = ev.at_sensitivity((m, k), ts)
                t2, e2 = ev.at_false_alarms((m, k), tf)
                mrows.append({"pair": f"{a} vs {c}", "model": m, "seed": k,
                              "target_sensitivity": ts, "thr_at_sensitivity": t1,
                              "sensitivity_at_thr": e1["event_sensitivity"] if e1 else np.nan,
                              "fa_per_24h_at_matched_sensitivity": e1["fa_per_24h"] if e1 else np.nan,
                              "target_fa_per_24h": tf, "thr_at_false_alarms": t2,
                              "fa_per_24h_at_thr": e2["fa_per_24h"] if e2 else np.nan,
                              "sensitivity_at_matched_false_alarms": e2["event_sensitivity"] if e2 else np.nan})
    matched = pd.DataFrame(mrows)
    mm = matched.groupby(["pair", "model"], sort=False)[["fa_per_24h_at_matched_sensitivity",
                                                         "sensitivity_at_matched_false_alarms"]].mean().reset_index()
    matched = pd.concat([matched, mm.assign(seed="mean")], ignore_index=True)
    return at05, matched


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


def analyse(g: dict, n_boot=stats.N_BOOT) -> dict:
    per, comp = window_aucs(g, n_boot)
    at05, matched = event_tables(g)
    return {"seizure_window_auc": per, "seizure_comparisons": comp, "seizure_events_thr05": at05,
            "seizure_matched": matched}


def run(folders, out_dir, scores=False, n_boot=stats.N_BOOT):
    out = Path(out_dir)
    if out.exists():
        raise Refused(f"{out} exists: the output folder must be new")
    g = gather(folders)
    s = gather_summary(g)
    res = analyse(g, n_boot) if scores else None
    out.mkdir(parents=True)
    (out / "gather_report.json").write_text(json.dumps(s, indent=1, default=str), encoding="utf-8")
    lines = ["# Seizure follow-up: gathering (no scores)", "", f"**{LABEL}**", "",
             f"Folders: {s['folders']} / 20; TUSZ eval patients {s['n_patients']}, windows {s['n_windows']}; split "
             f"lock {s['split_lock_sha256'][:12]}", "", "| model | seed | checkpoint SHA-256 | commit | machine |",
             "|---|---|---|---|---|"]
    lines += [f"| {r['model']} | {r['seed']} | {r['checkpoint_sha256'][:12]} | {(r['prediction_commit'] or '-')[:12]} "
              f"| {r['machine']} |" for r in s["per_folder"]]
    (out / "gather_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if res is not None:
        for name, df in res.items():
            _csv(df, out / f"{name}.csv")
        c = res["seizure_comparisons"]
        (out / "seizure.json").write_text(json.dumps({**s, "comparisons": json.loads(c.to_json(orient="records"))},
                                                     indent=1, default=str), encoding="utf-8")
        rep = [f"# Microstates in seizure detection (TUSZ eval)", "", f"**{LABEL}.** Window AUC per seed, mean over "
               f"seeds 0-4; paired patient bootstrap {n_boot} resamples; Holm over 2.", "",
               "| with vs without | AUC with | AUC without | diff [95% CI] | p | Holm p |", "|---|---|---|---|---|---|"]
        rep += [f"| {r['with_microstates']} vs {r['without']} | {_f(r['auc_with'])} | {_f(r['auc_without'])} | "
                f"{_f(r['diff'])} [{_f(r['boot_lo'])}, {_f(r['boot_hi'])}] | {_f(r['boot_p'])} | {_f(r['p_holm'])} |"
                for _, r in c.iterrows()]
        rep += ["", "Descriptive tables: seizure_window_auc.csv, seizure_events_thr05.csv, seizure_matched.csv.", ""]
        (out / "seizure_report.md").write_text("\n".join(rep), encoding="utf-8")
    return g, res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scores", action="store_true")
    ap.add_argument("--n-boot", type=int, default=stats.N_BOOT)
    a = ap.parse_args(argv)
    try:
        g, res = run(a.predictions, a.out, a.scores, a.n_boot)
    except Refused as err:
        print(f"REFUSED: {err}")
        return 2
    print(f"gathered {len(g['probs'])} / 20 prediction folders; "
          + ("tables written" if res else "no score computed (no --scores)") + f"; report in {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
