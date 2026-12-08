"""Merge every PC's job folders, check them, late fusion, preregistered comparisons (PC4; ops prompt PC4/02).

    python -m experiments.epilepsy.merge --results <folder> [<folder> ...] --jobs jobs.csv --out <dir>
                                         [--scores] [--final] [--choice choice.json] [--n-boot 2000]

Reads every finished job folder <results>/<job_id>/ (results.json, oof_predictions.csv, val_predictions.csv;
fold_metrics.csv is not needed: every metric is recomputed the same way for every job from the saved predictions with
PC3's scoring.py / stats.py) and checks, writing every problem to merge_report.md / merge_report.json:

    missing        a job of jobs.csv has no finished folder
    duplicate      the same job ID is present twice (two folders with one name, e.g. in two results folders)
    (not a problem) an original or earlier _rerun<k> next to a later _rerun<k>: the latest run is used and the
                   earlier ones are listed under "superseded" in the report (DECISIONS 5 Dec; PC4/05)
    (not a problem) Study 2 folders (s2scr_ / s2conf_, 6 Dec) are never merged with Study 1: only counted (but
                   their latest runs get the pool check below)
    pool           a deep job of Study 1 (scr_, conf_, t4_) or Study 2 (s2scr_, s2conf_) whose results.json has
                   cfg.pool other than "attention", or no cfg.pool (DECISIONS 6 Dec, PC4/08). Only the run used is
                   checked: an original superseded by its _rerun<k> is not a problem. Listed by job ID, no scores.
    unexpected     a finished job that jobs.csv does not list
    lock           split-lock hash differs from the other jobs (or is not recorded)
    machine        the versions of one unit (fold x repeat x seed, rule 11) come from more than one machine
    commit         more than one NeuroState_V2 commit inside one unit, one late fusion or one comparison (rule 12).
                   Exception, EQUIVALENT_COMMITS (DECISIONS 7 Dec, PC4/13): a Level 0 job at e4ea966 counts as
                   62a949d. Only that listed pair and only for Level 0 jobs; the report lists where it was used.
    t4_early       T4 predictions (or t4 jobs) present before the final round (--final not given; rule 9)
    label          oof / val `label` is not an integer 0 / 1 (1 = epilepsy; 3 Dec)
    val            (validation-only merges of choice.py) a finished job has no val_predictions.csv
    fusion         late-fusion parts cover different patients or labels

Study 2 mode (--study 2; PC4/18, answering PC2/08's question): merges ONLY Study 2 jobs (s2scr_ / s2conf_) with the
same checks (missing, duplicate, unexpected, lock, unit machine and commit, pool, label, t4_early), plus
    commit         every job at STUDY2_COMMIT (62a949d; Study 2 preregistration, DECISIONS 6-7 Dec)
    study          a Study 1 job folder (scr_, l0_, conf_, t4_, s1_: also the exploratory conf_eegnet / conf_hybrid
                   jobs), a results folder in or containing `results_explore_eegnet`, or a jobs.csv row that is not a
                   Study 2 job
Completeness only: --scores and --final are refused in Study 2 mode (the Study 2 choice is choice.py --study 2;
confirmation scores have their own prompt). Study 1 mode (the default) is unchanged.

Rule 14a: without --scores only completeness and problems are written (rolling merges). --scores adds the long
table (one row per job x test x score: aggregate metrics, no patient codes), late fusion, the comparisons and the
screening choice. Patient-level fused predictions go to <out>/late_fusion/<id>/oof_predictions.csv (NEVER in git).

Late fusion (`late_fusion`, level 2): per patient and fold, 0.5 x EEGNet ensemble probability (mean over the seeds of
the fold) + 0.5 x microstates_lr probability (Level 0 job of the same run, repeat and fold), for every score column
and every test, from saved predictions only. One fused version per EEGNet arm.

Comparisons (shared/PLAN.md, stats.PREREGISTERED): run B vs A and C vs B (per model and arm), pretrained vs scratch
(per deep model and run), each level vs the level below (the chosen settings, --choice), hybrid vs EEGNet (per run and
arm). Paired over the (repeat, fold) folds with stats.paired_fold_diffs (corrected resampled t-test on T1 AUC) and a
paired patient bootstrap of the AUC difference (stats.bootstrap_diff_ci, patients x repeats). A comparison is
`complete` only if every expected job of both versions is present; otherwise `incomplete` and no number is computed.
A complete comparison with mixed commits is `mixed_commits` and has no numbers either.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.epilepsy import jobs as J
from experiments.epilepsy import scoring, stats
from experiments.epilepsy.run_job import PROB_COLS

FUSION_MODEL = "late_fusion"
FUSION_PARTS = ("eegnet", "microstates_lr")
FUSION_WEIGHTS = (0.5, 0.5)
LEVEL = dict(J.LEVEL, **{FUSION_MODEL: 2})
TEST_ORDER = ("val", "T1", "T2", "T3", "T4")
SCREEN_METRICS = ("auc", "bal_acc", "sens_at_90spec", "brier")
ANALYSIS_ROUNDS = ("scr", "conf")
# preregistered patient pooling of every deep model (Study 1 and Study 2; DECISIONS 6 Dec, PC4/08)
POOL_REQUIRED = "attention"
POOL_ROUNDS = ANALYSIS_ROUNDS + ("t4",) + J.S2_ROUNDS
# Rule 12 exception (DECISIONS 7 Dec, "PC4/12 question, option (a)"; PC4/13): commits that count as one commit, for
# jobs of the listed levels only. Any other pair, and a job of another level at a listed commit, stays a `commit`
# problem. Full hashes only (results.json records the full hash).
EQUIVALENT_COMMITS = (
    {"commit": "e4ea966c9f4fdae86078a3c586d8d7906f9d5ec8",          # Level 0 confirmation (PC4/12)
     "same_as": "62a949dd288a06b5516c199418c777c286b813c1",         # deep confirmation
     "levels": (0,), "decided": "2026-12-07",
     "reason": "level0/ changed only job ID, seed and unit handling in run_l0.py; seed 0 reproduces screening"},
)
# Study 2 mode (PC4/18): the commit of every Study 2 job, and the exploratory folder it never reads (DECISIONS 8 Dec)
STUDY2_COMMIT = "62a949dd288a06b5516c199418c777c286b813c1"
EXPLORE_FOLDER = "results_explore_eegnet"
STUDIES = (1, 2)


# ------------------------------------------------------------------------------------------------ entries
@dataclass
class Entry:
    """One finished job, or one late-fusion version of a fold (preds: pid, test, label, prob ... prob_10m)."""
    id: str
    round: str
    model: str
    run: str
    repeat: int
    fold: int
    seed: int | None
    arm: str | None
    machine: str
    commits: tuple
    lock: str | None
    n_train: int | None
    unit: str
    preds: pd.DataFrame
    fake: bool = False
    parts: tuple = ()
    oof_tests: tuple = ()        # val_only merges: the test names in oof_predictions.csv (its values are not read)
    rule12: tuple = ()           # late fusion: its parts' commits as rule 12 counts them (EQUIVALENT_COMMITS)

    @property
    def level(self) -> int:
        return LEVEL[self.model]

    @property
    def version(self) -> tuple:
        """What a comparison compares: (model, run, arm). Level 0 has no arm."""
        return (self.model, self.run, self.arm)


@dataclass
class Problem:
    check: str
    what: str
    detail: str

    def as_dict(self):
        return {"check": self.check, "what": self.what, "detail": self.detail}


@dataclass
class Merge:
    expected: pd.DataFrame
    entries: dict                            # job_id (base, without _rerun) -> Entry
    problems: list = field(default_factory=list)
    final: bool = False
    fusion: dict = field(default_factory=dict)          # fusion id -> Entry
    fusion_status: list = field(default_factory=list)
    superseded: list = field(default_factory=list)      # {"job", "used", "superseded"}: earlier runs not used
    study2: list = field(default_factory=list)          # Study 2 job folders (s2scr_ / s2conf_): never merged here
    equivalent: list = field(default_factory=list)      # {"what", "commits"}: commits counted as one (EQUIVALENT_COMMITS)
    study: int = 1                                      # 2: Study 2 mode (only s2scr_ / s2conf_ jobs; PC4/18)

    @property
    def fake(self) -> bool:
        return any(e.fake for e in self.entries.values())

    def problem(self, check, what, detail):
        self.problems.append(Problem(check, what, detail))

    def all_entries(self) -> list:
        return list(self.entries.values()) + list(self.fusion.values())


def _commit(res) -> str:
    c = res.get("code")
    if isinstance(c, dict) and c.get("commit"):
        return str(c["commit"])
    return str(res.get("code_commit") or "unknown")


def rule12_commit(commit: str, level: int) -> str:
    """The commit a job counts as for rule 12: its own, or the listed equivalent if the job's level is in scope."""
    for eq in EQUIVALENT_COMMITS:
        if commit == eq["commit"] and level in eq["levels"]:
            return eq["same_as"]
    return commit


def _rule12_commits(entries) -> list:
    """The commits of the entries as rule 12 counts them (a late fusion carries its parts' counted commits)."""
    return sorted({c for e in entries for c in (e.rule12 or tuple(rule12_commit(x, e.level) for x in e.commits))})


def _check_commits(m: Merge, entries, what, message) -> list:
    """Counted commits of the entries; a `commit` problem if more than one (the raw commits are listed). If the raw
    commits differ but count as one, the use of EQUIVALENT_COMMITS is recorded for the report."""
    raw = sorted({c for e in entries for c in e.commits})
    counted = _rule12_commits(entries)
    if len(counted) > 1:
        m.problem("commit", what, message + ", ".join(c[:12] for c in raw))
    elif len(raw) > 1:
        m.equivalent.append({"what": what, "commits": [c[:12] for c in raw]})
    return counted


def _lock(res):
    return res.get("split_lock_sha256") or (res.get("package") or {}).get("lock_sha256")


def _n_train(res):
    c = (res.get("counts") or {}).get("fit") or {}
    return int(c["n"]) if "n" in c else None


def _norm_test(s: pd.Series) -> pd.Series:
    return s.astype(str).map(lambda t: "val" if t.lower() == "val" else t.upper())


def _read_preds(folder: Path, val_only=False) -> pd.DataFrame:
    """A job's predictions. val_only (the screening choice, PC4/09): only val_predictions.csv is read, so no T1-T4
    prediction is ever loaded; a row of it that is not "val" is dropped before anything else sees it."""
    if val_only:
        df = pd.read_csv(folder / "val_predictions.csv", dtype={"pid": str})
        df["test"] = _norm_test(df["test"])
        return df[df["test"] == "val"].reset_index(drop=True)
    parts = [pd.read_csv(folder / "oof_predictions.csv", dtype={"pid": str})]
    if (folder / "val_predictions.csv").is_file():
        parts.append(pd.read_csv(folder / "val_predictions.csv", dtype={"pid": str}))
    df = pd.concat(parts, ignore_index=True)
    df["test"] = _norm_test(df["test"])
    return df


def _oof_tests(folder: Path) -> tuple:
    """Only the test names of oof_predictions.csv (for the T4 check of a val_only merge); no other column is read."""
    f = folder / "oof_predictions.csv"
    return tuple(sorted(set(_norm_test(pd.read_csv(f, usecols=["test"])["test"])))) if f.is_file() else ()


def _base(job: J.Job) -> str:
    return J.build_job_id(replace(job, rerun=None))


def find_jobs(folders) -> list:
    """[(job_id, folder)] of every finished job folder (results.json with status done) under the folders."""
    out = []
    for root in folders:
        for d in sorted(p for p in Path(root).iterdir() if p.is_dir()):
            f = d / "results.json"
            if not f.is_file():
                continue
            try:
                st = json.loads(f.read_text(encoding="utf-8")).get("status", "done")
            except ValueError:
                continue
            if st == "done":
                out.append((d.name, d))
    return out


def _entry(job: J.Job, folder: Path, res: dict, val_only=False) -> Entry:
    return Entry(id=job.id, round=job.round, model=job.model, run=job.run, repeat=job.repeat, fold=job.fold,
                 seed=job.seed, arm=job.arm, machine=str(res.get("machine") or "unknown"), commits=(_commit(res),),
                 lock=_lock(res), n_train=_n_train(res), unit=job.unit, preds=_read_preds(folder, val_only),
                 fake=bool((res.get("package") or {}).get("fake", False)),
                 oof_tests=_oof_tests(folder) if val_only else ())


# ------------------------------------------------------------------------------------------------ merge + checks
def read_expected(jobs_csv) -> pd.DataFrame:
    df = pd.read_csv(jobs_csv, dtype=str)
    if "job_id" not in df:
        raise ValueError("jobs.csv needs a job_id column")
    return df


def _check_study2_inputs(m: Merge, folders):
    """Study 2 mode: a `study` problem for a results folder in or containing the exploratory folder, and for every
    jobs.csv row that is not a Study 2 job."""
    for f in folders:
        p = Path(f).resolve()
        inside = any(part.lower() == EXPLORE_FOLDER for part in p.parts)
        holds = p.is_dir() and any(d.is_dir() and d.name.lower() == EXPLORE_FOLDER for d in p.iterdir())
        if inside or holds:
            m.problem("study", str(f), f"{'in' if inside else 'contains'} {EXPLORE_FOLDER}: never part of Study 2")
    other = m.expected[~m.expected["round"].isin(J.S2_ROUNDS)]
    for jid in other.job_id:
        m.problem("study", jid, "jobs.csv lists a job that is not a Study 2 job (s2scr_ / s2conf_)")


def merge(folders, jobs_csv, final=False, val_only=False, study=1) -> Merge:
    """All checks on the finished job folders. val_only=True (choice.py, PC4/09): every entry holds only its
    validation predictions (val_predictions.csv); a job without that file is a `val` problem. study=2 (PC4/18):
    Study 2 mode, see the module docstring."""
    if study not in STUDIES:
        raise ValueError(f"study must be one of {STUDIES}")
    expected = read_expected(jobs_csv)
    exp_ids = set(expected.job_id)
    m = Merge(expected=expected, entries={}, final=final, study=study)
    if study == 2:
        _check_study2_inputs(m, folders)
    seen, seen_s2 = {}, {}
    for name, folder in find_jobs(folders):
        try:
            job = J.parse_job_id(name)
        except ValueError:
            m.problem("unexpected", name, f"folder {folder} is not a job ID")
            continue
        if study == 2:                                 # Study 2 mode: Study 2 jobs only, everything else refused
            if job.round not in J.S2_ROUNDS:
                m.problem("study", name, "a Study 1 or exploratory job folder in a Study 2 merge")
            else:
                seen.setdefault(_base(job), []).append((job, folder))
            continue
        if job.round in J.S2_ROUNDS:                   # Study 2 has its own merge (6 Dec): ignored, only counted
            m.study2.append(name)
            seen_s2.setdefault(_base(job), []).append((job, folder))
            continue
        seen.setdefault(_base(job), []).append((job, folder))
    for base, found in sorted(seen_s2.items()):        # Study 2: only the pool check, on the run that counts
        job, folder = _latest(found)
        _check_pool(m, job, json.loads((folder / "results.json").read_text(encoding="utf-8")))
    for base, found in sorted(seen.items()):
        ids = [j.id for j, _ in found]
        if len(set(ids)) < len(ids):
            m.problem("duplicate", base, f"present {len(found)} times: " + "; ".join(str(f) for _, f in found))
        # the latest run of each job is used (DECISIONS 5 Dec); earlier runs are listed, not merged
        job, folder = _latest(found)
        for old in sorted({i for i in ids if i != job.id}):
            m.superseded.append({"job": base, "used": job.id, "superseded": old})
        if job.round == "s1":
            continue                                   # stage 1 checkpoints are not merged
        res = json.loads((folder / "results.json").read_text(encoding="utf-8"))
        _check_pool(m, job, res)
        if base not in exp_ids:
            m.problem("unexpected", base, "finished but not in jobs.csv")
        if val_only and not (folder / "val_predictions.csv").is_file():
            m.problem("val", job.id, "no val_predictions.csv (the screening choice reads only these)")
            continue
        e = _entry(job, folder, res, val_only)
        _check_labels(m, e)
        m.entries[base] = e
    not_s2 = set(expected.job_id[~expected["round"].isin(J.S2_ROUNDS)]) if study == 2 else set()
    for jid in sorted(exp_ids - set(m.entries) - not_s2):        # (Study 2 mode: those are `study` problems)
        m.problem("missing", jid, "no finished job folder")
    _check_locks(m)
    _check_units(m)
    _check_t4(m)
    if study == 2:
        for k, e in sorted(m.entries.items()):
            if e.commits != (STUDY2_COMMIT,):
                m.problem("commit", k, f"commit {', '.join(c[:12] for c in e.commits)}, Study 2 jobs must be at "
                                       f"{STUDY2_COMMIT[:12]}")
    return m


def _latest(found):
    """(job, folder) of the latest run among one job's folders: the highest _rerun<k> (original = 0)."""
    return max(found, key=lambda jf: (int(jf[0].rerun[5:]) if jf[0].rerun else 0, str(jf[1])))


def _pool(res):
    return (res.get("cfg") or {}).get("pool")


def _check_pool(m: Merge, job: J.Job, res: dict):
    """Deep Study 1 / Study 2 jobs must have trained with gated attention pooling (DECISIONS 6 Dec, PC4/08)."""
    if job.round not in POOL_ROUNDS or J.LEVEL.get(job.model, 0) < 1:
        return
    pool = _pool(res)
    if pool is None:
        m.problem("pool", job.id, f"no cfg.pool recorded (must be {POOL_REQUIRED})")
    elif pool != POOL_REQUIRED:
        m.problem("pool", job.id, f"cfg.pool is {pool!r}, not {POOL_REQUIRED}")


def _check_labels(m: Merge, e: Entry):
    lab = e.preds.get("label")
    if lab is None or lab.dtype.kind not in "iu" or not set(lab.unique()) <= {0, 1}:
        m.problem("label", e.id, "label is not an integer 0 / 1 (1 = epilepsy)")
        e.preds["label"] = pd.to_numeric(e.preds["label"].map(
            lambda v: 1 if str(v) in ("1", J.POSITIVE) else 0 if str(v) in ("0", "control", "not") else np.nan))


def _check_locks(m: Merge):
    locks = pd.Series({k: e.lock for k, e in m.entries.items()})
    if locks.empty:
        return
    for k in locks[locks.isna()].index:
        m.problem("lock", k, "no split-lock hash recorded")
    known = locks.dropna()
    if known.nunique() > 1:
        major = known.value_counts().index[0]
        for k, v in known[known != major].items():
            m.problem("lock", k, f"split lock {str(v)[:12]} differs from the others ({str(major)[:12]})")


def _check_units(m: Merge):
    by_unit = {}
    for e in m.entries.values():
        by_unit.setdefault(e.unit, []).append(e)
    for unit, es in sorted(by_unit.items()):
        machines = sorted({e.machine for e in es})
        if len(machines) > 1:
            m.problem("machine", unit, f"versions of the unit come from {len(machines)} machines: {', '.join(machines)}")
        _check_commits(m, es, unit, "versions of the unit use different commits: ")


def _check_t4(m: Merge):
    if m.final:
        return
    for k, e in m.entries.items():
        if e.round == "t4" or (e.preds.test == "T4").any() or "T4" in e.oof_tests:
            m.problem("t4_early", k, "T4 predictions present before the final round")


# ------------------------------------------------------------------------------------------------ late fusion
def _expected_seeds(m: Merge, round_, model, run, arm, repeat, fold) -> set:
    e = m.expected
    sel = e[(e["round"] == round_) & (e["model"] == model) & (e["run"] == run) & (e["repeat"] == str(repeat)) &
            (e["fold"] == str(fold))]
    if arm is not None:
        sel = sel[sel["arm"] == arm]
    return {int(s) for s in sel["seed"].dropna()}


def _ensemble(entries) -> pd.DataFrame:
    """Mean of the score columns over seeds, per (pid, test); every seed must have the same patients."""
    keys = None
    frames = []
    for e in entries:
        p = e.preds.set_index(["pid", "test"]).sort_index()
        if keys is None:
            keys = p.index
        elif not p.index.equals(keys):
            raise ValueError(f"{e.id}: patients differ from the other seeds of the fold")
        frames.append(p)
    lab = frames[0]["label"]
    cols = [c for c in PROB_COLS if c in frames[0]]
    mean = sum(f[cols].astype(float) for f in frames) / len(frames)
    return pd.concat([lab, mean], axis=1).reset_index()


def late_fusion(m: Merge, out_dir=None) -> dict:
    """Late-fusion entries for every (round, run, repeat, fold, EEGNet arm) whose parts are present."""
    eeg, ms = {}, {}
    for e in m.entries.values():
        if e.model == FUSION_PARTS[0] and e.round in ANALYSIS_ROUNDS + ("t4",):
            eeg.setdefault((e.round, e.run, e.repeat, e.fold, e.arm), []).append(e)
        elif e.model == FUSION_PARTS[1] and e.round == "l0":
            ms[(e.run, e.repeat, e.fold)] = e
    # every expected EEGNet fold version gets a status line, also when nothing of it is present yet
    ex = m.expected
    exp_keys = {(r.round, r.run, int(r.repeat), int(r.fold), r.arm) for r in
                ex[(ex["model"] == FUSION_PARTS[0]) & ex["round"].isin(ANALYSIS_ROUNDS + ("t4",))].itertuples()}
    w_e, w_m = FUSION_WEIGHTS
    for key in sorted(set(eeg) | exp_keys, key=str):
        round_, run, r, f, arm = key
        fid = f"{round_}_{FUSION_MODEL}_{run}_r{r}_f{f}_{arm}"
        parts = sorted(eeg.get(key, []), key=lambda e: e.seed)
        need = _expected_seeds(m, round_, FUSION_PARTS[0], run, arm, r, f)
        have = {e.seed for e in parts}
        msj = ms.get((run, r, f))
        missing = [f"eegnet seed {s}" for s in sorted(need - have)] + ([] if msj else [f"l0 microstates_lr {run} r{r} f{f}"])
        status = {"id": fid, "round": round_, "run": run, "repeat": r, "fold": f, "arm": arm,
                  "seeds": sorted(have), "missing": missing, "complete": not missing and bool(parts)}
        m.fusion_status.append(status)
        if not parts or msj is None:
            continue
        commits = tuple(sorted({c for e in parts + [msj] for c in e.commits}))
        counted = tuple(_check_commits(m, parts + [msj], fid, "late fusion parts use different commits: "))
        ens = _ensemble(parts).set_index(["pid", "test"])
        mp = msj.preds.set_index(["pid", "test"])
        if not mp.index.sort_values().equals(ens.index.sort_values()):
            m.problem("fusion", fid, "EEGNet and microstates_lr predictions cover different patients")
            continue
        mp = mp.loc[ens.index]
        if not (mp["label"].to_numpy() == ens["label"].to_numpy()).all():
            m.problem("fusion", fid, "labels differ between EEGNet and microstates_lr")
            continue
        fused = ens[["label"]].copy()
        for c in PROB_COLS:
            if c in ens and c in mp:
                fused[c] = w_e * ens[c].astype(float) + w_m * mp[c].astype(float)
        fused = fused.reset_index()
        e = Entry(id=fid, round=round_, model=FUSION_MODEL, run=run, repeat=r, fold=f, seed=None, arm=arm,
                  machine="+".join(sorted({p.machine for p in parts + [msj]})), commits=commits,
                  lock=msj.lock, n_train=msj.n_train, unit=f"{round_}_r{r}_f{f}", preds=fused,
                  fake=msj.fake or any(p.fake for p in parts),
                  parts=tuple(p.id for p in parts) + (msj.id,), rule12=counted)
        m.fusion[fid] = e
        status["complete"] = status["complete"] and len(counted) == 1
        if out_dir is not None:
            d = Path(out_dir) / "late_fusion" / fid
            d.mkdir(parents=True, exist_ok=True)
            fused.to_csv(d / "oof_predictions.csv", index=False)          # patient level: NEVER in git
    return m.fusion


# ------------------------------------------------------------------------------------------------ long table
LONG_COLS = ["job_id", "round", "model", "level", "run", "repeat", "fold", "seed", "arm", "machine", "commit",
             "test", "score", "n_test", "n_train", "thr_val90", "auc", "bal_acc", "sens_at_90spec", "brier",
             "bal_acc_at_thr", "flagged_share"]


def _threshold(e: Entry, col):
    v = e.preds[e.preds.test == "val"]
    if v.empty or not (v.label == 0).any():
        return float("nan")
    return scoring.threshold_at_specificity(v.label.to_numpy(), v[col].to_numpy(float))


def job_rows(e: Entry) -> list:
    base = {"job_id": e.id, "round": e.round, "model": e.model, "level": e.level, "run": e.run,
            "repeat": e.repeat, "fold": e.fold, "seed": e.seed, "arm": e.arm, "machine": e.machine,
            "commit": "+".join(c[:12] for c in e.commits), "n_train": e.n_train}
    rows = []
    for col in [c for c in PROB_COLS if c in e.preds]:
        thr = _threshold(e, col)
        for test in [t for t in TEST_ORDER if (e.preds.test == t).any()]:
            p = e.preds[(e.preds.test == test) & e.preds[col].notna()]
            y, s = p.label.to_numpy(int), p[col].to_numpy(float)
            row = {**base, "test": test, "score": col, "n_test": len(p), "thr_val90": thr}
            if test in ("T2", "T3"):
                row["flagged_share"] = scoring.flagged_share(s, thr)["share"] if np.isfinite(thr) else np.nan
            else:
                mt = scoring.patient_metrics(y, s)
                row.update({k: mt[k] for k in ("auc", "bal_acc", "sens_at_90spec", "brier")})
                row["bal_acc_at_thr"] = scoring.balanced_accuracy(y, s, thr) if np.isfinite(thr) else np.nan
            rows.append(row)
    return rows


def long_table(m: Merge) -> pd.DataFrame:
    rows = [r for e in m.all_entries() for r in job_rows(e)]
    return pd.DataFrame(rows, columns=LONG_COLS)


# ------------------------------------------------------------------------------------------------ screening choice
# Secondary analyses (preregistration: Koenig 2002 features; LaBraM `rand`, screening only): never a candidate for a
# level, and not part of their model's own pick; by="model" lists them separately with "secondary": true (PC4/11).
SECONDARY_MODELS = ("microstates_koenig_lr",)
SECONDARY_ARMS = ("rand",)


def _is_secondary(d: pd.DataFrame) -> pd.Series:
    return d["model"].isin(SECONDARY_MODELS) | d["arm"].isin(SECONDARY_ARMS)


def screening_choice(table: pd.DataFrame, rounds=("scr", "l0"), metric="auc", score="prob", test="val",
                     by="level") -> dict:
    """Best setting per level (or per model, by="model") by mean VALIDATION metric over the folds of the screening
    round. Refuses anything but the validation patients: T1, T2, T3 and T4 numbers are never read for this choice.
    Secondary versions (SECONDARY_MODELS, SECONDARY_ARMS) are not candidates for a level; by="model" picks each
    model among its primary versions and lists the secondary ones under their own key (labram rand: "labram_rand")."""
    if test != "val":
        raise ValueError("the screening choice uses validation patients only (test='val')")
    if metric not in SCREEN_METRICS:
        raise ValueError(f"metric {metric!r} is not a validation metric column ({', '.join(SCREEN_METRICS)})")
    sub = table.loc[(table["test"] == "val") & (table["score"] == score) & table["round"].isin(rounds),
                    ["test", "level", "model", "run", "arm", "repeat", "fold", "seed", metric]]
    assert (sub["test"] == "val").all(), "screening choice read a non-validation row"
    sub = sub.drop(columns="test").fillna({"arm": "-"})
    keys = ["level", "model", "run", "arm"]
    per = (sub.groupby(keys + ["repeat", "fold"], dropna=False)[metric].mean()      # mean over seeds of a fold
           .groupby(keys, dropna=False).agg(["mean", "count"]).reset_index())
    sec = _is_secondary(per)
    if by == "level":
        groups = [(str(int(g)), d) for g, d in per[~sec].groupby("level")]
    else:
        groups = [(str(g), d) for g, d in per[~sec].groupby("model")]
        groups += [(str(m) if a == "-" or m in SECONDARY_MODELS else f"{m}_{a}", d)
                   for (m, a), d in per[sec].groupby(["model", "arm"])]
    out = {}
    for key, d in groups:
        d = d.sort_values(["mean", "model", "run", "arm"], ascending=[metric == "brier", True, True, True])
        best = d.iloc[0]
        out[key] = {
            "level": int(best["level"]), "model": best["model"], "run": best["run"],
            "arm": None if best["arm"] == "-" else best["arm"], f"val_{metric}": round(float(best["mean"]), 4),
            "n_folds": int(best["count"])}
        if by == "model":
            out[key]["secondary"] = bool(_is_secondary(d.iloc[[0]]).iloc[0])
    return out


# ------------------------------------------------------------------------------------------------ comparisons
@dataclass(frozen=True)
class Spec:
    family: str
    name: str
    round: str
    a: tuple            # (model, run, arm)
    b: tuple


def _versions(m: Merge, round_) -> set:
    """(model, run, arm) versions expected in an analysis round, Level 0 and late fusion included."""
    ex = m.expected
    out = set()
    for r in ex[ex["round"].isin([round_, _l0_round(round_)])].itertuples():
        arm = r.arm if isinstance(r.arm, str) and r.arm else None
        out.add((r.model, r.run, arm))
    if any(v[0] == FUSION_PARTS[1] for v in out):
        out |= {(FUSION_MODEL, v[1], v[2]) for v in out if v[0] == FUSION_PARTS[0]}
    return out


def comparison_specs(m: Merge, round_, choice=None) -> list:
    vs = _versions(m, round_)
    specs = []
    for model, run, arm in sorted(vs, key=str):
        for hi, lo in (("B", "A"), ("C", "B")):
            if run == hi and (model, lo, arm) in vs:
                specs.append(Spec("run_" + hi + "_vs_" + lo, f"{model} {arm or ''} run {hi} vs {lo}".replace("  ", " "),
                                  round_, (model, hi, arm), (model, lo, arm)))
        if model in J.DEEP_MODELS and arm == "pre" and (model, run, "scratch") in vs:
            specs.append(Spec("pre_vs_scratch", f"{model} run {run} pre vs scratch", round_,
                              (model, run, "pre"), (model, run, "scratch")))
        if model == "hybrid" and ("eegnet", run, arm) in vs:
            specs.append(Spec("hybrid_vs_eegnet", f"hybrid vs eegnet run {run} {arm}", round_,
                              (model, run, arm), ("eegnet", run, arm)))
    if choice:
        lv = sorted(int(k) for k in choice)
        for hi, lo in zip(lv[1:], lv[:-1]):
            a, b = choice[str(hi)], choice[str(lo)]
            specs.append(Spec("level_vs_level_below", f"level {hi} ({a['model']}) vs level {lo} ({b['model']})",
                              round_, (a["model"], a["run"], a.get("arm")), (b["model"], b["run"], b.get("arm"))))
    return specs


def _l0_round(round_) -> str:
    """The round Level 0 jobs have in an analysis round: l0_ jobs in screening, conf_ jobs (with seeds) in
    confirmation (7 Dec, PC4/12)."""
    return "l0" if round_ == "scr" else round_


def _version_entries(m: Merge, round_, version) -> list:
    model, run, arm = version
    rnd = _l0_round(round_) if LEVEL[model] == 0 else round_
    return [e for e in m.all_entries() if e.round == rnd and e.version == (model, run, arm)]


def _expected_folds(m: Merge, round_, version) -> dict:
    """{(repeat, fold): set(seeds)} expected for a version (late fusion: those of its EEGNet arm)."""
    model, run, arm = version
    src = FUSION_PARTS[0] if model == FUSION_MODEL else model
    rnd = _l0_round(round_) if LEVEL[model] == 0 else round_
    ex = m.expected
    sel = ex[(ex["round"] == rnd) & (ex["model"] == src) & (ex["run"] == run)]
    if arm is not None:
        sel = sel[sel["arm"] == arm]
    out = {}
    for r in sel.itertuples():
        seed = None if model == FUSION_MODEL or not isinstance(r.seed, str) or r.seed == "" else int(r.seed)
        out.setdefault((int(r.repeat), int(r.fold)), set()).add(seed)
    return out


def _fold_predictions(m: Merge, round_, version):
    """{(repeat, fold): T1 preds (pid, label, prob) ensembled over seeds}, missing list, entries used."""
    exp = _expected_folds(m, round_, version)
    es = _version_entries(m, round_, version)
    have = {}
    for e in es:
        have.setdefault((e.repeat, e.fold), []).append(e)
    missing = []
    for k, seeds in sorted(exp.items()):
        got = {e.seed for e in have.get(k, [])}
        if not seeds <= got:
            missing += [f"{version[0]} {version[1]} {version[2] or ''} r{k[0]} f{k[1]} seed {s}".strip()
                        for s in sorted(seeds - got, key=str)]
    if version[0] == FUSION_MODEL:
        for st in m.fusion_status:
            if st["round"] == round_ and (st["run"], st["arm"]) == version[1:] and not st["complete"]:
                missing += [f"late_fusion r{st['repeat']} f{st['fold']}: {x}" for x in st["missing"]] or \
                           [f"late_fusion r{st['repeat']} f{st['fold']}: mixed commits"]
    if not exp:
        missing.append(f"{' '.join(str(v) for v in version if v)}: no expected jobs")
    preds = {}
    for k, ents in have.items():
        if k in exp:
            p = _ensemble(ents) if len(ents) > 1 else ents[0].preds
            preds[k] = p[p.test == "T1"][["pid", "label", "prob"]]
    return preds, sorted(set(missing)), [e for k in exp for e in have.get(k, [])]


def _patient_matrix(preds: dict):
    """T1 patients x repeats: each patient is tested once per repeat (pooled over the folds of the repeat)."""
    reps = sorted({r for r, _ in preds})
    cols, y = [], None
    for r in reps:
        p = pd.concat([v for (rr, _), v in sorted(preds.items()) if rr == r]).set_index("pid").sort_index()
        if y is None:
            y, idx = p["label"], p.index
        elif not p.index.equals(idx):
            raise ValueError(f"repeat {r} tests other patients than repeat {reps[0]}")
        cols.append(p["prob"].to_numpy(float))
    return y.to_numpy(int), np.column_stack(cols), list(idx)


def run_comparison(m: Merge, spec: Spec, n_boot=stats.N_BOOT) -> dict:
    pa, miss_a, ea = _fold_predictions(m, spec.round, spec.a)
    pb, miss_b, eb = _fold_predictions(m, spec.round, spec.b)
    out = {"family": spec.family, "name": spec.name, "round": spec.round,
           "a": "/".join(x or "-" for x in spec.a), "b": "/".join(x or "-" for x in spec.b),
           "missing": miss_a + miss_b}
    if miss_a or miss_b or set(pa) != set(pb) or not pa:
        out["status"] = "incomplete"
        return out
    raw = sorted({c for e in ea + eb for c in e.commits})
    commits = _check_commits(m, ea + eb, spec.name, "comparison mixes commits: ")
    if len(commits) > 1:
        out.update(status="mixed_commits", commits=[c[:12] for c in raw])
        return out
    if len(raw) > 1:
        out["commits_equivalent"] = "+".join(c[:12] for c in raw)        # EQUIVALENT_COMMITS (Level 0 only)
    n_train = {(e.repeat, e.fold): e.n_train for e in ea}
    rows = []
    for tag, preds in (("a", pa), ("b", pb)):
        for (r, f), p in preds.items():
            rows.append({"version": tag, "repeat": r, "fold": f, "n_test": len(p),
                         "n_train": n_train.get((r, f)) or np.nan,
                         "auc": scoring.patient_metrics(p.label, p.prob)["auc"]})
    pf = stats.paired_fold_diffs(pd.DataFrame(rows), "a", "b", metric="auc", by="version")
    ya, sa, ida = _patient_matrix(pa)
    yb, sb, idb = _patient_matrix(pb)
    if ida != idb or not (ya == yb).all():
        raise ValueError(f"{spec.name}: the two versions were tested on different patients")
    bs = stats.bootstrap_diff_ci(ya, sa, sb, metric="auc", n=n_boot)
    out.update(status="complete", n_folds=pf["n_folds"], auc_a=float(np.mean([r["auc"] for r in rows if r["version"] == "a"])),
               auc_b=float(np.mean([r["auc"] for r in rows if r["version"] == "b"])),
               diff_mean=pf["diff_mean"], better=pf["better"], worse=pf["worse"], corrected_t=pf["corrected_t"],
               corrected_p=pf["corrected_p"], boot_diff=bs["point"], boot_lo=bs["lo"], boot_hi=bs["hi"],
               boot_p=bs["p_two_sided"], n_boot=bs["n"], commit=commits[0][:12])
    return out


def comparisons(m: Merge, choice=None, rounds=ANALYSIS_ROUNDS, n_boot=stats.N_BOOT) -> pd.DataFrame:
    res = []
    for rnd in rounds:
        if not (m.expected["round"] == rnd).any():
            continue
        for spec in comparison_specs(m, rnd, choice):
            res.append(run_comparison(m, spec, n_boot=n_boot))
    if choice is None or not any(r["family"] == "level_vs_level_below" for r in res):
        res.append({"family": "level_vs_level_below", "name": "each level vs the level below", "round": "conf",
                    "status": "incomplete", "missing": ["no recorded screening choice (--choice)"]})
    return pd.DataFrame(res)


# ------------------------------------------------------------------------------------------------ outputs
def completeness(m: Merge) -> dict:
    ex = m.expected
    done = ex.job_id.isin(m.entries)
    by_round = {r: {"expected": int((ex["round"] == r).sum()), "finished": int((done & (ex["round"] == r)).sum())}
                for r in ex["round"].unique()}
    return {"expected": int(len(ex)), "finished": int(done.sum()), "by_round": by_round,
            "fusion_complete": int(sum(s["complete"] for s in m.fusion_status)),
            "fusion_expected": len(m.fusion_status)}


def write_report(m: Merge, out_dir) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    comp = completeness(m)
    rep = {"fake": m.fake, "final": m.final, "completeness": comp,
           "problems": [p.as_dict() for p in m.problems],
           "problem_counts": pd.Series([p.check for p in m.problems], dtype=str).value_counts().to_dict(),
           "superseded": m.superseded, "study2_ignored": len(m.study2), "equivalent_commits": m.equivalent}
    if m.study == 2:                                   # (Study 1 reports unchanged)
        rep["study"] = 2
    (out / "merge_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    title = "# Merge report" + (" (Study 2 mode)" if m.study == 2 else "")
    lines = [title + (" (FAKE DATA)" if m.fake else ""), "",
             f"Jobs finished: {comp['finished']} / {comp['expected']}", ""]
    lines += [f"- round {r}: {v['finished']} / {v['expected']}" for r, v in sorted(comp["by_round"].items())]
    if m.study2:
        lines += ["", f"Study 2 job folders ignored (not part of this merge): {len(m.study2)}"]
    lines += ["", f"Late fusion folds complete: {comp['fusion_complete']} / {comp['fusion_expected']}", "",
              f"## Problems ({len(m.problems)})", ""]
    lines += ["| check | what | detail |", "|---|---|---|"] if m.problems else ["None."]
    lines += [f"| {p.check} | {p.what} | {p.detail} |" for p in m.problems]
    if m.superseded:
        lines += ["", f"## Superseded by a later rerun ({len(m.superseded)}, not used)", "",
                  "| job | used | superseded |", "|---|---|---|"]
        lines += [f"| {s['job']} | {s['used']} | {s['superseded']} |" for s in m.superseded]
    if m.equivalent:
        lines += ["", f"## Commits counted as one ({len(m.equivalent)}; Level 0 only, DECISIONS 7 Dec)", "",
                  "| what | commits |", "|---|---|"]
        lines += [f"| {q['what']} | {', '.join(q['commits'])} |" for q in m.equivalent]
    (out / "merge_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out / "merge_report.md"


def run(folders, jobs_csv, out_dir, scores=False, final=False, choice=None, n_boot=stats.N_BOOT, study=1):
    """Merge, check, and (with scores=True) late fusion, long table, comparisons, screening choice. study=2:
    completeness only (scores and final refused)."""
    if study == 2 and (scores or final):
        raise ValueError("Study 2 mode is completeness only: --scores and --final are refused (the Study 2 choice is "
                         "choice.py --study 2)")
    if study == 2:
        m = merge(folders, jobs_csv, final=final, study=2)
        write_report(m, Path(out_dir))
        return m, None
    m = merge(folders, jobs_csv, final=final)
    out = Path(out_dir)
    if not scores:
        late_fusion(m)                                   # completeness and commit checks only
        write_report(m, out)
        return m, None
    late_fusion(m, out)
    table = long_table(m)
    if not final:
        table = table[table.test != "T4"]
    table.to_csv(out / "long_table.csv", index=False)
    screen = {"by_level": screening_choice(table), "by_model": screening_choice(table, by="model")}
    (out / "screening_choice.json").write_text(json.dumps(screen, indent=1), encoding="utf-8")
    comp = comparisons(m, choice, n_boot=n_boot)
    comp.to_csv(out / "comparisons.csv", index=False)
    write_report(m, out)
    return m, {"table": table, "screening": screen, "comparisons": comp}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+", required=True, help="results folders (one per machine)")
    ap.add_argument("--jobs", required=True, help="jobs.csv (jobs.make_job_list)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scores", action="store_true", help="compute metrics (only when rule 14a allows)")
    ap.add_argument("--final", action="store_true", help="final round: T4 predictions allowed")
    ap.add_argument("--choice", help="screening choice JSON {level: {model, run, arm}} for level comparisons")
    ap.add_argument("--n-boot", type=int, default=stats.N_BOOT)
    ap.add_argument("--study", type=int, choices=STUDIES, default=1,
                    help="2: Study 2 mode, only s2scr_ / s2conf_ jobs, completeness only (PC4/18)")
    a = ap.parse_args(argv)
    if a.study == 2 and (a.scores or a.final):
        ap.error("--study 2 is completeness only: --scores and --final are refused")
    choice = json.loads(Path(a.choice).read_text(encoding="utf-8")) if a.choice else None
    m, _ = run(a.results, a.jobs, a.out, scores=a.scores, final=a.final, choice=choice, n_boot=a.n_boot,
               study=a.study)
    c = completeness(m)
    print(f"jobs finished {c['finished']} / {c['expected']}; problems: {len(m.problems)}; report in {a.out}")
    return 0 if not m.problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
