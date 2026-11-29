"""Which windows each training step sees (decided 29 Nov: same number of windows per patient, balanced by label).

Window mode (mean pooling): every epoch draws the SAME number of windows from every patient of a class, and the
two classes get the same total, so batches hold equal numbers of epilepsy and negative windows:
    total per class  T = windows_per_patient * n_patients / 2
    per patient      T / n_patients_in_class        (spread exactly: the first patients of a seeded order get +1)
With balanced classes (run A) every patient gets windows_per_patient (default 64, as the crops of
experiments/run_experiment.py). Windows are drawn without replacement while a patient has enough, then the
patient's windows are cycled in a new random order. A patient never gets more draws for having more windows.

Bag mode (attention pooling): each step takes `bag_patients` patients, half from each label (classes cycled in
seeded random order, so every patient of the larger class appears once per epoch and the smaller class repeats),
and up to `bag_k` windows per patient (all of them if fewer), drawn without replacement.

Everything is drawn from one numpy Generator, so a saved Generator state resumes the same epoch plan.
"""
import math

import numpy as np


def _per_class_counts(n_pos, n_neg, windows_per_patient):
    total = windows_per_patient * (n_pos + n_neg) // 2
    return total, total


def _spread(total, n, rng):
    """Split `total` draws over n patients as evenly as possible; which patients get the +1 is random."""
    base, extra = divmod(total, n)
    counts = np.full(n, base, dtype=np.int64)
    counts[rng.permutation(n)[:extra]] += 1
    return counts


def _draw(n_avail, k, rng):
    """k window indices out of n_avail: without replacement while possible, then cycling new permutations."""
    reps = math.ceil(k / n_avail)
    idx = np.concatenate([rng.permutation(n_avail) for _ in range(reps)])[:k]
    return idx


def window_epoch(pids, labels, n_windows, rng, windows_per_patient=64, batch=64):
    """One epoch plan for window mode.

    pids: list of patient ids; labels: 1 = epilepsy, 0 = negative; n_windows: windows per patient.
    Returns a list of batches; each batch is an int array [batch, 2] of (patient position, window index),
    half epilepsy and half negative windows (the last batch may be smaller, still half / half).
    """
    labels = np.asarray(labels)
    n_windows = np.asarray(n_windows)
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("window mode needs patients of both labels")
    if (n_windows[np.r_[pos, neg]] < 1).any():
        raise ValueError("a patient has no windows")
    t_pos, t_neg = _per_class_counts(len(pos), len(neg), windows_per_patient)
    streams = []
    for members, total in ((pos, t_pos), (neg, t_neg)):
        counts = _spread(total, len(members), rng)
        draws = [np.stack([np.full(c, p), _draw(int(n_windows[p]), int(c), rng)], 1) for p, c in zip(members, counts)]
        d = np.concatenate(draws)
        streams.append(d[rng.permutation(len(d))])
    half = batch // 2
    n = min(len(streams[0]), len(streams[1]))
    return [np.concatenate([streams[0][i:i + half], streams[1][i:i + half]])[rng.permutation(2 * len(streams[0][i:i + half]))]
            for i in range(0, n, half)]


def bag_epoch(pids, labels, n_windows, rng, bag_patients=8, bag_k=32):
    """One epoch plan for bag mode: a list of steps; each step is a list of (patient position, window indices).

    Every step has bag_patients // 2 patients of each label. The epoch has enough steps to show every patient of
    the larger class once; the smaller class is cycled in new random orders.
    """
    labels = np.asarray(labels)
    n_windows = np.asarray(n_windows)
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("bag mode needs patients of both labels")
    half = max(bag_patients // 2, 1)
    n_steps = math.ceil(max(len(pos), len(neg)) / half)
    need = n_steps * half

    def order(members):
        reps = math.ceil(need / len(members))
        return np.concatenate([rng.permutation(members) for _ in range(reps)])[:need]

    op, on = order(pos), order(neg)
    steps = []
    for s in range(n_steps):
        chosen = np.concatenate([op[s * half:(s + 1) * half], on[s * half:(s + 1) * half]])
        chosen = chosen[rng.permutation(len(chosen))]
        steps.append([(int(p), np.sort(rng.permutation(int(n_windows[p]))[:bag_k])) for p in chosen])
    return steps
