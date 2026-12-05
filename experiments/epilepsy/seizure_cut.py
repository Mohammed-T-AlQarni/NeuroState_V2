"""Seizure removal: drop every window that overlaps a seizure +/- 60 s.

Seizure intervals come from the TUH `.csv_bi` files next to each EDF (TUSZ, TUEP), or later from the stage 1
detector (TUEG Y) as a CSV with columns `path, start_s, stop_s`. preprocess.py calls `window_mask()` per recording
before the minute cap, so a patient still gets the same number of clean minutes.

Report (aggregate only):
    python -m experiments.epilepsy.seizure_cut --recordings <work>/recordings.csv [--intervals detector.csv]
prints, per group, the recordings and patients with seizures and the minutes inside seizure +/- 60 s.

TUEG Y detector rule (preregistration amendment 2, 5 Dec 2026; PC1/15):
  - window probabilities of the stage 1 detector (LaBraM seed 0) are smoothed by the mean of 3 consecutive windows
    (12 s): centred, over back-to-back windows of one recording only; at a run edge the mean of the windows there;
  - events: smoothed probability >= thr, consecutive windows joined, events shorter than 8 s dropped, no merging
    (the same event definition as the TUSZ dev scoring: scoring.seizure_events);
  - thr: the lowest value on the grid 0.30, 0.35, ..., 0.95 whose TUSZ dev false-alarm rate is <= 24 per 24 h
    (any-overlap, min 8 s); TUSZ eval is never used;
  - the detector sees the windows the package looks at (after the 60 s skip, before the minute cap, flat windows
    left out, clipped at +/- 800 uV); preprocess.process_patient calls it per recording (`Detector`), and every
    event is cut +/- MARGIN_S like a timed seizure, before the cap, so a patient still gets its M clean minutes;
  - stop rule: if the cut removes more than 15% of the TUEG Y clean windows looked at, stop before any training.
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict

import numpy as np

MARGIN_S = 60.0
# amendment 2 (5 Dec 2026)
SMOOTH_WINDOWS = 3
MIN_EVENT_S = 8.0
FA_TARGET_PER_24H = 24.0
THR_GRID = tuple(round(0.30 + 0.05 * i, 2) for i in range(14))      # 0.30 ... 0.95
STOP_SHARE = 0.15


def read_csv_bi(path) -> list[tuple[float, float]]:
    """TUH .csv_bi (term-based): rows `channel,start_time,stop_time,label,confidence`; every label other than
    'bckg' is a seizure. Returns merged (start, stop) intervals in seconds."""
    ivs = []
    with open(path, encoding="utf-8", errors="replace") as f:
        rows = [r for r in f if r.strip() and not r.lstrip().startswith("#")]
    for r in csv.reader(rows[1:] if rows and rows[0].lower().startswith("channel") else rows):
        if len(r) >= 4 and r[3].strip().lower() != "bckg":
            try:
                ivs.append((float(r[1]), float(r[2])))
            except ValueError:
                continue
    return merge(ivs)


def merge(ivs):
    out = []
    for s, e in sorted(ivs):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def intervals_for_edf(edf_path) -> list[tuple[float, float]]:
    """Seizures of one recording from the sibling .csv_bi, or [] when there is none."""
    p = os.path.splitext(str(edf_path))[0] + ".csv_bi"
    return read_csv_bi(p) if os.path.exists(p) else []


def read_interval_table(path) -> dict[str, list[tuple[float, float]]]:
    """CSV with columns path, start_s, stop_s (e.g. stage 1 detector output) -> {normalised path: intervals}."""
    d = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d[os.path.normcase(r["path"])].append((float(r["start_s"]), float(r["stop_s"])))
    return {k: merge(v) for k, v in d.items()}


def window_mask(start_s, intervals, margin_s=MARGIN_S, win_s=4.0) -> np.ndarray:
    """True for every window [start, start + win_s) that overlaps any seizure widened by margin_s on both sides."""
    start = np.asarray(start_s, dtype=float)
    m = np.zeros(len(start), bool)
    for s, e in intervals:
        m |= (start < e + margin_s) & (start + win_s > s - margin_s)
    return m


def window_overlap(start_s, intervals, win_s=4.0) -> np.ndarray:
    """Share of each window inside a seizure (0-1). Intervals should be merged."""
    start = np.asarray(start_s, dtype=float)
    ov = np.zeros(len(start))
    for s, e in intervals:
        ov += np.clip(np.minimum(start + win_s, e) - np.maximum(start, s), 0, None)
    return np.clip(ov / win_s, 0, 1)


def removed_seconds(intervals, duration_s, margin_s=MARGIN_S) -> float:
    """Seconds of a recording inside seizure +/- margin (clipped to the recording)."""
    widened = merge([(max(0.0, s - margin_s), min(duration_s, e + margin_s)) for s, e in intervals])
    return float(sum(max(0.0, e - s) for s, e in widened))


# ----------------------------------------------------------------------------------------------- detector rule

def _segments(start_s, win_s=4.0):
    """Index arrays of runs of back-to-back windows (start steps of win_s) inside one recording; start_s restarting
    (a step <= 0) begins a new recording, as in scoring._recordings."""
    st = np.asarray(start_s, dtype=np.float64)
    if not len(st):
        return []
    cut = np.flatnonzero(np.abs(np.diff(st) - win_s) > 1e-6) + 1
    return np.split(np.arange(len(st)), cut)


def smooth_probs(prob, start_s, n=SMOOTH_WINDOWS, win_s=4.0) -> np.ndarray:
    """Centred mean of n consecutive windows (n odd), over back-to-back windows only; at a run edge the mean of the
    windows available."""
    if n % 2 != 1:
        raise ValueError("n must be odd (a centred mean)")
    p = np.asarray(prob, dtype=np.float64)
    out = p.copy()
    if n == 1:
        return out
    k, h = np.ones(n), (n - 1) // 2
    for idx in _segments(start_s, win_s):
        L = len(idx)                                    # "full" then the centred slice: also right for L < n
        num = np.convolve(p[idx], k, mode="full")[h:h + L]
        den = np.convolve(np.ones(L), k, mode="full")[h:h + L]
        out[idx] = num / den
    return out


def detected_intervals(prob, start_s, thr, min_dur_s=MIN_EVENT_S, win_s=4.0, smooth=SMOOTH_WINDOWS) -> list:
    """[(start, stop)] seconds of the detector events of ONE recording (no margin: window_mask adds MARGIN_S)."""
    from experiments.epilepsy import scoring
    ps = smooth_probs(prob, start_s, smooth, win_s)
    return [(float(a), float(b)) for _, a, b in scoring.seizure_events(ps, start_s, thr, min_dur_s, 0.0, win_s)]


def threshold_table(patients, grid=THR_GRID, smooth=SMOOTH_WINDOWS, min_dur_s=MIN_EVENT_S, win_s=4.0) -> list:
    """patients: iterable of (y, prob, start_s) per patient (stored order). For every threshold: any-overlap event
    sensitivity and false alarms per 24 h, summed over patients (events never join across patients). Aggregate."""
    from experiments.epilepsy import scoring
    pats = [(np.asarray(y), smooth_probs(p, s, smooth, win_s), np.asarray(s)) for y, p, s in patients]
    rows = []
    for thr in grid:
        tot = dict(n_ref_events=0, n_hyp_events=0, detected=0, false_alarms=0, background_hours=0.0)
        for y, ps, s in pats:
            m = scoring.seizure_event_metrics(y, ps, s, thr, min_dur_s, 0.0, win_s)
            for k in tot:
                tot[k] += m[k]
        tot["event_sensitivity"] = tot["detected"] / tot["n_ref_events"] if tot["n_ref_events"] else float("nan")
        tot["fa_per_24h"] = tot["false_alarms"] / tot["background_hours"] * 24 if tot["background_hours"] else float("nan")
        rows.append({"thr": float(thr), **tot})
    return rows


def choose_threshold(rows, max_fa=FA_TARGET_PER_24H):
    """The lowest threshold whose false-alarm rate is <= max_fa per 24 h, or None if no grid value reaches it."""
    ok = [r["thr"] for r in rows if r["fa_per_24h"] <= max_fa + 1e-12]
    return min(ok) if ok else None


class Detector:
    """Per-recording seizure detector for preprocess.process_patient(seizure_fn=...): called with the recording's
    windows (unclipped, as process_patient makes them), their start_s and the per-window flat mask; returns the
    event intervals. It sees the windows after the start skip, without flat windows, clipped at clip_uv (as the
    stage 1 windows the threshold was chosen on). `predict(x, x_ms) -> prob` (stage1.predict_windows bound to a
    model). Counts are aggregate."""

    def __init__(self, predict, thr, skip_start_s=60.0, clip_uv=800.0, smooth=SMOOTH_WINDOWS, min_dur_s=MIN_EVENT_S,
                 win_s=4.0):
        self.predict, self.thr, self.skip_start_s, self.clip_uv = predict, float(thr), skip_start_s, clip_uv
        self.smooth, self.min_dur_s, self.win_s = smooth, min_dur_s, win_s
        self.stats = dict(recordings=0, windows=0, events=0, event_seconds=0.0, recordings_with_events=0)

    def __call__(self, w, w_ms, start_s, flat):
        start_s = np.asarray(start_s, dtype=np.float64)
        keep = (start_s >= self.skip_start_s) & ~np.asarray(flat, bool)[: len(start_s)]
        self.stats["recordings"] += 1
        if not keep.any():
            return []
        x = np.asarray(w[keep], dtype=np.float32).copy()
        x_ms = np.asarray(w_ms[keep], dtype=np.float32).copy()
        if self.clip_uv:
            np.clip(x, -self.clip_uv, self.clip_uv, out=x)
            np.clip(x_ms, -self.clip_uv, self.clip_uv, out=x_ms)
        # float16 round trip: the stage 1 windows were stored at half precision and loaded as 32-bit
        x, x_ms = x.astype(np.float16).astype(np.float32), x_ms.astype(np.float16).astype(np.float32)
        p = np.asarray(self.predict(x, x_ms), dtype=np.float64)
        ivs = detected_intervals(p, start_s[keep], self.thr, self.min_dur_s, self.win_s, self.smooth)
        self.stats["windows"] += int(keep.sum())
        self.stats["events"] += len(ivs)
        self.stats["event_seconds"] += float(sum(b - a for a, b in ivs))
        self.stats["recordings_with_events"] += int(bool(ivs))
        return ivs


def report(recordings_csv, intervals_csv=None, margin_s=MARGIN_S):
    """Aggregate per group: recordings / patients with seizures, minutes removed. Reads only the label files."""
    extra = read_interval_table(intervals_csv) if intervals_csv else {}
    agg = defaultdict(lambda: dict(recordings=0, recordings_with_seizure=0, patients=set(), patients_with_seizure=set(),
                                   seizures=0, seizure_min=0.0, removed_min=0.0))
    with open(recordings_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("role", "diag") != "diag":
                continue
            a = agg[r["group"]]
            a["recordings"] += 1
            a["patients"].add(r["pid"])
            ivs = merge(intervals_for_edf(r["path"]) + extra.get(os.path.normcase(r["path"]), [])) \
                if r["path"].lower().endswith(".edf") else []
            if ivs:
                dur = float(r.get("duration_s") or max(e for _, e in ivs))
                a["recordings_with_seizure"] += 1
                a["patients_with_seizure"].add(r["pid"])
                a["seizures"] += len(ivs)
                a["seizure_min"] += sum(e - s for s, e in ivs) / 60
                a["removed_min"] += removed_seconds(ivs, dur, margin_s) / 60
    out = {}
    for g, a in sorted(agg.items()):
        out[g] = dict(recordings=a["recordings"], recordings_with_seizure=a["recordings_with_seizure"],
                      patients=len(a["patients"]), patients_with_seizure=len(a["patients_with_seizure"]),
                      seizures=a["seizures"], seizure_minutes=round(a["seizure_min"], 1),
                      minutes_removed_with_margin=round(a["removed_min"], 1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recordings", required=True, help="recordings.csv written by labels.py (local, never in git)")
    ap.add_argument("--intervals", help="optional CSV path,start_s,stop_s (stage 1 detector)")
    ap.add_argument("--margin", type=float, default=MARGIN_S)
    a = ap.parse_args()
    res = report(a.recordings, a.intervals, a.margin)
    print(f"{'group':<14}{'recs':>7}{'recs w/ seiz':>13}{'patients':>9}{'pts w/ seiz':>12}{'seizures':>9}"
          f"{'seiz min':>9}{'removed min':>12}")
    for g, d in res.items():
        print(f"{g:<14}{d['recordings']:>7}{d['recordings_with_seizure']:>13}{d['patients']:>9}"
              f"{d['patients_with_seizure']:>12}{d['seizures']:>9}{d['seizure_minutes']:>9}"
              f"{d['minutes_removed_with_margin']:>12}")


if __name__ == "__main__":
    main()
