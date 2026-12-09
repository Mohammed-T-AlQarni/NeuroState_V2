"""PC4/21: seizure_followup.py (PC1's 9 Dec seizure-detection follow-up) on planted TUSZ eval window predictions; the
window AUC, the patient bootstrap, the event counts and the matched-sensitivity / matched-false-alarm scans are
recomputed here by hand (sklearn AUC, an own event counter). No real data."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from experiments.epilepsy import seizure_followup as SF

N_BOOT = 50
LOCK = "ab" * 32
# patient: recordings, each a list of window labels (4 s windows; start_s restarts at 0 for a new recording)
PATIENTS = {"p1": [[0, 0, 0, 1, 1, 1, 1, 0, 0, 0]],
            "p2": [[0, 1, 1, 0, 0, 0], [0, 0, 0, 0, 1, 1]],
            "p3": [[0] * 10],
            "p4": [[0] * 5, [0] * 3],
            "p5": [[0, 0, 1, 1, 1, 0, 0, 0, 1, 0]]}


def base_frame():
    rows = []
    for pid, recs in PATIENTS.items():
        w = 0
        for rec in recs:
            for i, y in enumerate(rec):
                rows.append({"pid": pid, "window": w, "start_s": 4.0 * i, "label": y})
                w += 1
    return pd.DataFrame(rows)


def probs(model, seed):
    b = base_frame()
    rng = np.random.default_rng(1000 * SF.MODELS.index(model) + seed)
    lift = {"eegnet": 0.35, "hybrid": 0.45, "labram": 0.4, "labram_ms": 0.38}[model]
    p = 0.25 + lift * b.label.to_numpy() + rng.normal(0, 0.18, len(b))
    return np.round(np.clip(p, 0.001, 0.999), 4) + 0.00003                  # never exactly on a 0.01 threshold


def plant(root, model, seed, lock=LOCK, frame=None):
    d = root / f"s1_{model}_s{seed}{SF.SUFFIX}"
    d.mkdir(parents=True)
    df = (base_frame() if frame is None else frame).assign(prob=probs(model, seed))
    df.to_csv(d / "window_predictions.csv", index=False)
    meta = {"model": model, "seed": seed, "checkpoint": {"file": f"s1_{model}_s{seed}.pt", "sha256": f"{seed}" * 64},
            "split_lock_sha256": lock, "code": {"commit": "c" * 40}, "machine": "PC1" if model != "labram_ms" else "PC3"}
    (d / "predictions.json").write_text(json.dumps(meta))
    return d


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("sz_world")
    for m in SF.MODELS:
        for k in SF.SEEDS:
            plant(root / ("pc3" if m == "labram_ms" else "pc1") / "pred_x", m, k)    # one level below the root
    return root


@pytest.fixture(scope="module")
def result(world):
    return SF.analyse(SF.gather([world / "pc1", world / "pc3"]), N_BOOT)


@pytest.fixture
def copy(world, tmp_path):
    shutil.copytree(world, tmp_path / "w")
    return tmp_path / "w"


# ------------------------------------------------------------------------------------------------ hand versions
def hand_events(model, seed, thr):
    """Own counter: hypothesis runs of >= 2 windows with prob >= thr, any overlap with a reference run."""
    p = probs(model, seed)
    det = fa = n_ref = bg = 0
    k = 0
    for recs in PATIENTS.values():
        for rec in recs:
            y = np.array(rec)
            h = p[k:k + len(rec)] >= round(thr, 2) - 0.0
            k += len(rec)

            def runs(v):
                out, i = [], 0
                while i < len(v):
                    if v[i]:
                        j = i
                        while j + 1 < len(v) and v[j + 1]:
                            j += 1
                        out.append((i, j))
                        i = j + 1
                    else:
                        i += 1
                return out
            ref = runs(y)
            hyp = [r for r in runs(h) if r[1] - r[0] + 1 >= 2]
            ov = lambda a, b: a[0] <= b[1] and b[0] <= a[1]                       # noqa: E731
            n_ref += len(ref)
            det += sum(any(ov(r, q) for q in hyp) for r in ref)
            fa += sum(not any(ov(q, r) for r in ref) for q in hyp)
            bg += int((y == 0).sum())
    hours = bg * 4 / 3600
    return {"sens": det / n_ref, "fa24": fa / hours * 24, "det": det, "fa": fa, "n_ref": n_ref}


def hand_auc(model):
    y = base_frame().label.to_numpy()
    per = [roc_auc_score(y, probs(model, k)) for k in SF.SEEDS]
    return per, float(np.mean(per))


def hand_boot(a, c):
    b = base_frame()
    upid = sorted(b.pid.unique())
    ypat = np.array([int(b[b.pid == p].label.max()) for p in upid])
    pos, neg = np.flatnonzero(ypat == 1), np.flatnonzero(ypat == 0)
    rng = np.random.default_rng(12345)
    P = {m: [probs(m, k) for k in SF.SEEDS] for m in (a, c)}
    vals = []
    for _ in range(N_BOOT):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        rows = np.concatenate([np.flatnonzero(b.pid.to_numpy() == upid[i]) for i in idx])
        y = b.label.to_numpy()[rows]
        mm = {m: np.mean([roc_auc_score(y, P[m][k][rows]) for k in SF.SEEDS]) for m in (a, c)}
        vals.append(mm[a] - mm[c])
    v = np.round(np.array(vals), 12)
    lo, hi = np.percentile(v, [2.5, 97.5])
    return lo, hi, min(1.0, 2 * min(np.mean(v <= 0), np.mean(v >= 0)))


# ------------------------------------------------------------------------------------------------ tests
def test_gather_without_scores(world, tmp_path):
    out = tmp_path / "out"
    g, res = SF.run([world / "pc1", world / "pc3"], out)
    assert res is None and sorted(p.name for p in out.iterdir()) == ["gather_report.json", "gather_report.md"]
    s = json.loads((out / "gather_report.json").read_text())
    assert s["folders"] == 20 and s["n_patients"] == 5 and s["n_windows"] == len(base_frame())
    text = (out / "gather_report.md").read_text() + json.dumps(s)
    assert SF.LABEL in text and "auc" not in text.lower() and "sensitiv" not in text.lower()


def test_window_auc_per_seed_and_mean(result):
    per = result["seizure_window_auc"]
    for m in SF.MODELS:
        seeds, mean = hand_auc(m)
        got = per[per.model == m].set_index("seed").window_auc
        assert [got[k] for k in SF.SEEDS] == pytest.approx(seeds) and got["mean"] == pytest.approx(mean)


@pytest.mark.parametrize("a, c", SF.PAIRS)
def test_comparison_against_hand(result, a, c):
    r = result["seizure_comparisons"].set_index("with_microstates").loc[a]
    assert r.without == c
    assert r["diff"] == pytest.approx(hand_auc(a)[1] - hand_auc(c)[1])
    lo, hi, p = hand_boot(a, c)
    assert (r.boot_lo, r.boot_hi, r.boot_p) == pytest.approx((lo, hi, p))
    assert r.n_boot == N_BOOT and r.boot_seed == 12345 and r.n_patients == 5


def test_holm_over_two(result):
    c = result["seizure_comparisons"]
    p = c.boot_p.to_numpy()
    lo, hi = np.argmin(p), np.argmax(p)
    assert c.p_holm[lo] == pytest.approx(min(1, 2 * p[lo]))
    assert c.p_holm[hi] == pytest.approx(min(1, max(2 * p[lo], p[hi])))


def test_events_at_05(result):
    t = result["seizure_events_thr05"]
    for m in SF.MODELS:
        for k in SF.SEEDS:
            r = t[(t.model == m) & (t.seed == k)].iloc[0]
            h = hand_events(m, k, 0.5)
            assert (r.n_ref_events, r.detected) == (h["n_ref"], h["det"]) == (5, h["det"])
            assert r.event_sensitivity == pytest.approx(h["sens"]) and r.fa_per_24h == pytest.approx(h["fa24"])
        mean = t[(t.model == m) & (t.seed == "mean")].iloc[0]
        assert mean.event_sensitivity == pytest.approx(np.mean([hand_events(m, k, 0.5)["sens"] for k in SF.SEEDS]))


def test_planted_event_counts():
    """The counter on a hand-written case: p1's seizure found, one 2-window false alarm in p3, a 1-window blip
    in p4 too short, a run across p4's recording boundary split into two 1-window runs (no event)."""
    b = base_frame()
    p = np.full(len(b), 0.1)
    p[(b.pid == "p1") & b.window.isin([2, 3])] = 0.9                    # overlaps the seizure at windows 3-6
    p[(b.pid == "p3") & b.window.isin([4, 5])] = 0.9                    # false alarm, 8 s
    p[(b.pid == "p4") & b.window.isin([0])] = 0.9                       # 4 s: dropped
    p[(b.pid == "p4") & b.window.isin([4, 5])] = 0.9                    # last of rec 1 + first of rec 2: no event
    g = {"base": b, "probs": {("x", 0): p}}
    e = SF.Events(g)(("x", 0), 0.5)
    assert (e["n_ref_events"], e["detected"], e["false_alarms"]) == (5, 1, 1)
    assert e["fa_per_24h"] == pytest.approx(1 / ((b.label == 0).sum() * 4 / 3600) * 24)


def test_matched_scans_against_hand(result):
    t = result["seizure_matched"]
    at05 = result["seizure_events_thr05"]
    grid = [round(0.99 - 0.01 * i, 2) for i in range(99)]
    for a, c in SF.PAIRS:
        means = at05[(at05.model == c) & (at05.seed == "mean")].iloc[0]
        for m in (a, c):
            for k in SF.SEEDS:
                r = t[(t.pair == f"{a} vs {c}") & (t.model == m) & (t.seed == k)].iloc[0]
                assert r.target_sensitivity == pytest.approx(means.event_sensitivity)
                assert r.target_fa_per_24h == pytest.approx(means.fa_per_24h)
                hit = next((x for x in grid if hand_events(m, k, x)["sens"] >= means.event_sensitivity - 1e-12), None)
                if hit is None:
                    assert np.isnan(r.thr_at_sensitivity)
                else:
                    assert r.thr_at_sensitivity == pytest.approx(hit)
                    assert r.fa_per_24h_at_matched_sensitivity == pytest.approx(hand_events(m, k, hit)["fa24"])
                last = None
                for x in grid:
                    if hand_events(m, k, x)["fa24"] > means.fa_per_24h + 1e-12:
                        break
                    last = x
                if last is None:
                    assert np.isnan(r.thr_at_false_alarms)
                else:
                    assert r.thr_at_false_alarms == pytest.approx(last)
                    assert r.sensitivity_at_matched_false_alarms == pytest.approx(hand_events(m, k, last)["sens"])
            mean = t[(t.pair == f"{a} vs {c}") & (t.model == m) & (t.seed == "mean")].iloc[0]
            rows = t[(t.pair == f"{a} vs {c}") & (t.model == m) & (t.seed != "mean")]
            assert mean.fa_per_24h_at_matched_sensitivity == pytest.approx(rows.fa_per_24h_at_matched_sensitivity.mean())


def test_without_model_matches_itself_at_05(result):
    """The without-microstates model reaches its own mean sensitivity at some threshold (sanity of the scan)."""
    t = result["seizure_matched"]
    for a, c in SF.PAIRS:
        rows = t[(t.pair == f"{a} vs {c}") & (t.model == c) & (t.seed != "mean")]
        assert rows.thr_at_sensitivity.notna().any()


def test_outputs_labelled(world, tmp_path):
    out = tmp_path / "out"
    SF.run([world / "pc1", world / "pc3"], out, scores=True, n_boot=N_BOOT)
    csvs = sorted(p.name for p in out.glob("*.csv"))
    assert csvs == ["seizure_comparisons.csv", "seizure_events_thr05.csv", "seizure_matched.csv",
                    "seizure_window_auc.csv"]
    for f in csvs:
        assert (out / f).read_text().splitlines()[0] == f"# {SF.LABEL}" and len(SF.read_table(out / f)) > 0
    assert SF.LABEL in (out / "seizure_report.md").read_text()
    assert len(json.loads((out / "seizure.json").read_text())["comparisons"]) == 2


# ------------------------------------------------------------------------------------------------ refusals
def _one(c, model="labram", seed=3):
    return next(c.rglob(f"s1_{model}_s{seed}{SF.SUFFIX}"))


def test_refused_missing(copy):
    shutil.rmtree(_one(copy))
    with pytest.raises(SF.Refused, match="1 missing"):
        SF.gather([copy / "pc1", copy / "pc3"])


def test_refused_twice(copy):
    shutil.copytree(_one(copy), copy / "pc3" / _one(copy).name)
    with pytest.raises(SF.Refused, match="found twice"):
        SF.gather([copy / "pc1", copy / "pc3"])


def test_refused_other_windows(copy):
    d = _one(copy)
    df = pd.read_csv(d / "window_predictions.csv", dtype={"pid": str})
    df.loc[3, "label"] = 1 - df.loc[3, "label"]
    df.to_csv(d / "window_predictions.csv", index=False)
    with pytest.raises(SF.Refused, match="other windows"):
        SF.gather([copy / "pc1", copy / "pc3"])


def test_refused_other_lock(copy):
    d = _one(copy, "labram_ms", 0)
    meta = json.loads((d / "predictions.json").read_text())
    (d / "predictions.json").write_text(json.dumps({**meta, "split_lock_sha256": "cd" * 32}))
    with pytest.raises(SF.Refused, match="2 split lock"):
        SF.gather([copy / "pc1", copy / "pc3"])


def test_refused_wrong_model_in_json(copy):
    d = _one(copy, "hybrid", 1)
    meta = json.loads((d / "predictions.json").read_text())
    (d / "predictions.json").write_text(json.dumps({**meta, "model": "eegnet"}))
    with pytest.raises(SF.Refused, match="predictions.json says"):
        SF.gather([copy / "pc1", copy / "pc3"])


def test_refused_existing_out_and_cli(world, tmp_path, capsys):
    (tmp_path / "o").mkdir()
    with pytest.raises(SF.Refused, match="must be new"):
        SF.run([world / "pc1"], tmp_path / "o")
    assert SF.main(["--predictions", str(world / "pc1"), "--out", str(tmp_path / "p")]) == 2
    assert "REFUSED" in capsys.readouterr().out and not (tmp_path / "p").exists()
    assert SF.main(["--predictions", str(world / "pc1"), str(world / "pc3"), "--out", str(tmp_path / "q")]) == 0
    assert "no score computed" in capsys.readouterr().out
