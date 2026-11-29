"""LOCAL STAND-IN for PC3's `jobs.py` and `scoring.py` (ops prompt PC4/01, step 4: "use it once it exists;
until then a local copy in tests/ only").

Level 0 code and the shortcut checks import `experiments.epilepsy.jobs` / `experiments.epilepsy.scoring` when they
exist and fall back to this file otherwise (see `level0/common.py: job_api()`); the results record which was used.
Delete this file once PC3's modules are in the repo.

Patient assembly follows shared/INTERFACES.md and shared/PLAN.md:
  - T1 test patients  = TUEP patients with `fold == f` in splits/t1_r{r}.csv
  - validation        = splits/t1_r{r}_f{f}_val.csv (inside the training folds)
  - fit (training)    = the other TUEP training-fold patients, plus run_B_extra / run_C_extra for runs B / C
  - T2                = splits/t2.csv; T3 = t3_heldout.csv (all) + the t3_tuep.csv patients in this fold's T1 test set
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score, roc_curve

JOB_RE = re.compile(r"^(?P<round>scr|conf|l0|s1|t4)_(?P<model>[a-z0-9_]+?)_(?P<run>[ABC])_r(?P<repeat>\d+)_f(?P<fold>\d+)"
                    r"(?:_s(?P<seed>\d+)_(?P<arm>scratch|pre))?(?P<rerun>_rerun\d+)?$")
LABEL_POS = "epilepsy"


def parse_job_id(job_id: str) -> dict:
    m = JOB_RE.match(job_id)
    if not m:
        raise ValueError(f"not a valid job ID: {job_id}")
    d = m.groupdict()
    for k in ("repeat", "fold", "seed"):
        d[k] = None if d[k] is None else int(d[k])
    if d["round"] == "l0" and d["seed"] is not None:
        raise ValueError("Level 0 job IDs have no seed and no arm")
    d["job_id"] = job_id
    return d


class PatientSet:
    """List of pids + lazy loader of their windows from NS_DATA (float16 on disk -> float32)."""

    def __init__(self, data, pids, labels_df):
        self.data = Path(data)
        self.pids = list(pids)
        lab = labels_df.set_index("pid")
        self._label = lab.label.reindex(self.pids).tolist()
        self._group = lab.group.reindex(self.pids).tolist()
        self.labels = np.array([1 if lb == LABEL_POS else 0 for lb in self._label], dtype=int)

    def __len__(self):
        return len(self.pids)

    def label_str(self, pid):
        return self._label[self.pids.index(pid)]

    def group(self, pid):
        return self._group[self.pids.index(pid)]

    def path(self, pid, kind="windows19"):
        return self.data / kind / self.group(pid) / f"{pid}.npz"

    def windows(self, pid, band="x", kind="windows19"):
        with np.load(self.path(pid, kind)) as z:
            return z[band].astype(np.float32)

    def start_s(self, pid, kind="windows19"):
        with np.load(self.path(pid, kind)) as z:
            return z["start_s"].astype(np.float64)


def _pids(data, name):
    return pd.read_csv(Path(data) / "splits" / f"{name}.csv").pid.tolist()


def assemble(job: dict, data) -> dict:
    """PatientSets for one T1 job: fit, val, t1, t2, t3. Raises if any test patient leaks into fit or val."""
    data = Path(data)
    labels = pd.read_csv(data / "labels.csv")
    r, f, run = job["repeat"], job["fold"], job["run"]
    t1 = pd.read_csv(data / "splits" / f"t1_r{r}.csv")
    test = sorted(t1.pid[t1.fold == f])
    val = sorted(_pids(data, f"t1_r{r}_f{f}_val"))
    fit = sorted(set(t1.pid[t1.fold != f]) - set(val))
    if run in ("B", "C"):
        fit = sorted(set(fit) | set(_pids(data, f"run_{run}_extra")))
    t2 = sorted(_pids(data, "t2"))
    t3_tuep = set(_pids(data, "t3_tuep"))
    t3 = sorted(set(_pids(data, "t3_heldout")) | (t3_tuep & set(test)))
    held = set(test) | set(t2) | set(_pids(data, "t3_heldout"))
    if held & set(fit) or held & set(val) or set(fit) & set(val):
        raise SystemExit("leak check failed: a test or validation patient is in the training set")
    return {k: PatientSet(data, v, labels) for k, v in
            (("fit", fit), ("val", val), ("t1", test), ("t2", t2), ("t3", t3))}


# ------------------------------------------------------------------ scoring stand-ins (PC3 owns scoring.py)
def threshold_at_specificity(y, s, spec=0.90):
    y, s = np.asarray(y), np.asarray(s)
    neg = np.sort(s[y == 0])
    if len(neg) == 0:
        return float("nan")
    return float(np.quantile(neg, spec, method="higher"))


def patient_metrics(y_true, y_score) -> dict:
    y, s = np.asarray(y_true, int), np.asarray(y_score, float)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    both = n_pos > 0 and n_neg > 0
    out = {"auc": float(roc_auc_score(y, s)) if both else float("nan"),
           "bal_acc": float(balanced_accuracy_score(y, s >= 0.5)) if both else float("nan"),
           "brier": float(brier_score_loss(y, s)), "n_pos": n_pos, "n_neg": n_neg}
    if both:
        fpr, tpr, _ = roc_curve(y, s)
        ok = fpr <= 0.10 + 1e-12
        out["sens_at_90spec"] = float(tpr[ok].max()) if ok.any() else 0.0
    else:
        out["sens_at_90spec"] = float("nan")
    return out


def bootstrap_ci(y_true, y_score, metric="auc", n=2000, seed=12345, stratified=True):
    y, s = np.asarray(y_true, int), np.asarray(y_score, float)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    vals = []
    for _ in range(n):
        if stratified:
            idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        else:
            idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], s[idx]) if metric == "auc" else patient_metrics(y[idx], s[idx])[metric])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
