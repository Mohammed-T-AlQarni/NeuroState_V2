"""Stand-ins for PC3's PatientSet (jobs.py) and progress (progress.py), for PC2's tests on the fake package only.

PatientSet here reads windows19/<group>/<pid>.npz of a fake package; the real one is PC3's (memory-mapped).
Progress keeps the last saved state in memory, and can raise after a given epoch to simulate a crash.
"""
import copy
from pathlib import Path

import numpy as np
import pandas as pd


class FakePatientSet:
    def __init__(self, root, pids, label_of, group_of, n_chans=19):
        self.root = Path(root)
        self.pids = list(pids)
        self.labels = np.array([label_of[p] for p in self.pids], dtype=np.int64)
        self._group = group_of
        self._sub = "windows19" if n_chans == 19 else "windows10"
        self._cache = {}

    def group(self, pid):
        return self._group[pid]

    def windows(self, pid, band="x"):
        key = (pid, band)
        if key not in self._cache:
            with np.load(self.root / self._sub / self._group[pid] / f"{pid}.npz") as z:
                self._cache[key] = z[band]  # float16 on disk, as the real package
        return self._cache[key].astype(np.float32)

    def n_windows(self, pid):
        return len(self.windows(pid, "x"))


def fold_sets(root, r=0, f=0):
    """T1 run A of repeat r, fold f of the fake package: (train minus validation, validation, test)."""
    root = Path(root)
    lab = pd.read_csv(root / "labels.csv")
    label_of = dict(zip(lab.pid, (lab.label == "epilepsy").astype(int)))
    group_of = dict(zip(lab.pid, lab.group))
    t1 = pd.read_csv(root / "splits" / f"t1_r{r}.csv")
    val = set(pd.read_csv(root / "splits" / f"t1_r{r}_f{f}_val.csv").pid)
    train = [p for p in t1.pid[t1.fold != f] if p not in val]
    test = list(t1.pid[t1.fold == f])
    mk = lambda ps: FakePatientSet(root, sorted(ps), label_of, group_of)  # noqa: E731
    return mk(train), mk(sorted(val)), mk(test)


class Crash(RuntimeError):
    pass


class MemoryProgress:
    """progress.save / progress.load in memory. crash_after=n raises Crash right after saving epoch n."""

    def __init__(self, crash_after=None):
        self.state, self.crash_after, self.saves = None, crash_after, 0

    def save(self, state):
        self.state = copy.deepcopy(state)
        self.saves += 1
        if self.crash_after is not None and self.saves == self.crash_after:
            self.crash_after = None
            raise Crash(f"simulated crash after epoch {self.saves}")

    def load(self):
        return copy.deepcopy(self.state)
