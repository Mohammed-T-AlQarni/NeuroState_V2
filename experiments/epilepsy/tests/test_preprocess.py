"""preprocess.py and seizure_cut.py on synthetic EDF / Emotiv files (no real data)."""
import numpy as np
import pytest

from _fakes import (dominant_freq, edf_name, fake_pid, write_csv_bi, write_emotiv_csv, write_tuh_edf)
from experiments.epilepsy import preprocess as P
from experiments.epilepsy import seizure_cut as SC


def test_norm_channel():
    assert P.norm_channel("EEG FP1-REF") == "FP1"
    assert P.norm_channel("EEG T3-LE") == "T3"
    assert P.norm_channel("EEG T7-REF") == "T3"
    assert P.norm_channel("EEG P8-LE") == "T6"
    assert P.norm_channel("EEG EKG1-REF") == "EKG1"
    assert P.norm_channel(" eeg fz-avg ") == "FZ"


def test_map_channels_le_and_extra():
    names = [f"EEG {c}-LE" for c in reversed(P.CH19)] + ["EEG EKG1-LE", "EEG T1-LE", "PHOTIC-REF"]
    mapping, missing = P.map_channels(names)
    assert missing == [] and set(mapping) == set(P.CH19)
    assert mapping["FP1"] == "EEG FP1-LE"
    mapping, missing = P.map_channels([n for n in names if "CZ" not in n])
    assert missing == ["CZ"]


@pytest.fixture
def settings():
    # team defaults (interpolate 1-2, clip 800 uV, photic removal), except the 60 s start skip, which has its own
    # tests: the other rules are checked from second 0 of the short synthetic files
    return P.Settings(minutes=2, skip_start_s=0)


@pytest.mark.parametrize("suffix", ["-LE", "-REF"])
def test_windows_shapes_order_and_cap(tmp_path, settings, suffix):
    edf = write_tuh_edf(tmp_path / edf_name(fake_pid(1)), seconds=600, suffix=suffix)
    res = P.process_patient([{"path": str(edf)}], settings)
    assert res.n_windows == 30                                   # 2 minutes = 30 windows of 4 s
    assert res.x.shape == res.x_ms.shape == (30, 19, 512) and res.x.dtype == np.float16
    assert res.x10.shape == res.x10_ms.shape == (30, 10, 512) and res.x10.dtype == np.float16
    assert res.start_s.dtype == np.float32 and np.allclose(res.start_s, np.arange(30) * 4)
    # channel k carries 2 + k Hz in CH19 order: the output must be in the fixed order
    assert np.allclose(dominant_freq(res.x), 2 + np.arange(19), atol=0.3)
    assert np.allclose(dominant_freq(res.x10), [2 + P.CH19.index(c) for c in P.CH10], atol=0.3)
    # average reference: 19 channels and the 10-channel copy each sum to ~0
    assert np.abs(res.x.astype(np.float32).mean(axis=1)).max() < 0.05
    assert np.abs(res.x10.astype(np.float32).mean(axis=1)).max() < 0.05
    assert res.sfreq_orig == 256
    assert res.stats["recordings_used"] == 1


def test_bands_differ_but_aligned(tmp_path, settings):
    edf = write_tuh_edf(tmp_path / edf_name(fake_pid(2)), seconds=300)
    res = P.process_patient([{"path": str(edf)}], settings)
    # electrode O2 (k = 18) carries 20 Hz: inside 1-40, at the edge of 2-20 (attenuated)
    p_x = np.abs(res.x[:, 18].astype(np.float32)).mean()
    p_ms = np.abs(res.x_ms[:, 18].astype(np.float32)).mean()
    assert p_ms < p_x
    assert res.x.shape == res.x_ms.shape


def test_no_amplitude_rejection_by_default(tmp_path, settings):
    # 29 Nov: a 500 uV artefact no longer drops its window
    edf = write_tuh_edf(tmp_path / edf_name(fake_pid(3)), seconds=600, spike_at=(30.0, 0))
    res = P.process_patient([{"path": str(edf)}], settings)
    assert res.n_windows == 30 and 28.0 in set(res.start_s.tolist())
    assert res.stats["windows_bad_amplitude"] == 0


def test_optional_amplitude_limit_300(tmp_path):
    # the 28 Nov rule is still available as an option: a 200 uV burst is kept, a 400 uV burst is dropped
    st = P.Settings(minutes=2, skip_start_s=0, ptp_uv=300)
    e1 = write_tuh_edf(tmp_path / edf_name(fake_pid(14)), seconds=300, spike_at=(30.0, 0), spike_uv=200)
    e2 = write_tuh_edf(tmp_path / edf_name(fake_pid(15)), seconds=300, spike_at=(30.0, 0), spike_uv=400)
    r1 = P.process_patient([{"path": str(e1)}], st)
    r2 = P.process_patient([{"path": str(e2)}], st)
    assert 28.0 in set(r1.start_s.tolist()) and r1.stats["windows_bad_amplitude"] == 0
    assert 28.0 not in set(r2.start_s.tolist()) and r2.stats["windows_bad_amplitude"] >= 1


def test_clip_800_keeps_the_window(tmp_path, settings):
    # a 2,400 uV peak-to-peak burst (+/- 1,200 uV) is clipped to +/- 800 uV and its window is kept
    edf = write_tuh_edf(tmp_path / edf_name(fake_pid(22)), seconds=300, spike_at=(30.0, 0), spike_uv=2400)
    res = P.process_patient([{"path": str(edf)}], settings)
    assert res.n_windows == 30 and 28.0 in set(res.start_s.tolist())
    i = res.start_s.tolist().index(28.0)
    w = res.x[i].astype(np.float32)
    assert np.abs(w).max() <= 800.0 and np.isclose(np.abs(w).max(), 800.0, atol=1.0)   # reached and clipped
    for arr in (res.x, res.x_ms, res.x10, res.x10_ms):
        assert np.abs(arr.astype(np.float32)).max() <= 800.0
    assert res.stats["samples_clipped"] > 0 and res.stats["windows_bad_amplitude"] == 0
    assert 0 < res.stats["samples_clipped"] < res.stats["samples_clean"]
    # clip_frac (30 Nov): one float16 value per window, > 0 only where the burst was clipped
    for cf in (res.clip_frac, res.clip_frac10):
        assert cf.dtype == np.float16 and cf.shape == (res.n_windows,)
    # the burst is on FP1, which is not one of the 10 shared channels: nothing to clip in the 10-channel copy
    assert res.clip_frac[i] > 0 and (res.clip_frac10 == 0).all()
    assert res.clip_frac.astype(np.float32).sum() * 19 * 512 == pytest.approx(res.stats["samples_clipped"], rel=0.01)
    others = np.delete(res.clip_frac, i)
    assert (others == 0).all()
    # clip off: the burst passes through above 800 uV
    r2 = P.process_patient([{"path": str(edf)}], P.Settings(minutes=2, skip_start_s=0, clip_uv=None))
    assert np.abs(r2.x.astype(np.float32)).max() > 800.0 and r2.stats["samples_clipped"] == 0
    assert (r2.clip_frac == 0).all()


def test_clip_fraction_helper():
    w = np.zeros((2, 2, 4))
    w[1, 0, :2] = 900.0
    assert P.clip_fraction(w, 800.0).tolist() == [0.0, 0.25]
    assert P.clip_fraction(w, None).tolist() == [0.0, 0.0]


def test_clip_helper():
    a = np.array([[-1200.0, -800.0, 0.0, 799.9, 1200.0]])
    assert P.clip(a, 800.0) == 2 and a.tolist() == [[-800.0, -800.0, 0.0, 799.9, 800.0]]
    b = np.array([1200.0])
    assert P.clip(b, None) == 0 and b[0] == 1200.0


def test_first_60_s_never_used(tmp_path):
    edf = write_tuh_edf(tmp_path / edf_name(fake_pid(23)), seconds=300)
    res = P.process_patient([{"path": str(edf)}], P.Settings(minutes=10))   # defaults: skip 60 s
    assert res.start_s.min() == 60.0 and res.n_windows == 60                # 75 windows minus the first 15
    assert res.stats["windows_start_skip"] == 15 and res.stats["windows_seen"] == 75
    # a flat start inside the first minute is not counted as flat: it is skipped first
    z = write_tuh_edf(tmp_path / edf_name(fake_pid(24)), seconds=300, zero_start_s=6)
    rz = P.process_patient([{"path": str(z)}], P.Settings(minutes=10))
    assert rz.stats["windows_flat"] == 0 and rz.n_windows == 60
    # a recording of 1-2 minutes keeps only what lies after the first minute
    short = write_tuh_edf(tmp_path / edf_name(fake_pid(25)), seconds=80)
    rs = P.process_patient([{"path": str(short)}], P.Settings(minutes=10))
    assert rs.n_windows == 5 and rs.start_s.min() == 60.0


def test_no_cap_count_only(tmp_path):
    a = write_tuh_edf(tmp_path / edf_name(fake_pid(26), 1), seconds=300)
    b = write_tuh_edf(tmp_path / edf_name(fake_pid(26), 2), seconds=200)
    recs = [{"path": str(p)} for p in (a, b)]
    full = P.process_patient(recs, P.Settings(minutes=None))
    cnt = P.process_patient(recs, P.Settings(minutes=None), keep_arrays=False)
    assert full.n_windows == 60 + 35 and cnt.n_windows == 0 and cnt.x is None
    assert cnt.stats == full.stats and cnt.stats["windows_kept"] == 95
    assert cnt.stats["recordings_read"] == 2


def test_whole_recording_flat_electrode_is_interpolated(tmp_path, settings):
    # a flat F4 is not flat after the average reference; it is found before it and treated as missing
    edf = write_tuh_edf(tmp_path / edf_name(fake_pid(11)), seconds=300, flat=("F4",))
    res = P.process_patient([{"path": str(edf)}], settings)
    assert res.n_windows == 30 and res.stats["electrodes_interpolated"] == 1
    assert res.stats["recordings_interpolated"] == 1 and res.stats["windows_flat"] == 0
    # a flat electrode with missing="drop" drops the recording
    r2 = P.process_patient([{"path": str(edf)}], P.Settings(minutes=2, missing="drop"))
    assert r2.n_windows == 0 and r2.stats["skip_missing_electrode"] == 1


def test_three_missing_or_flat_electrodes_drop_the_recording(tmp_path, settings):
    e1 = write_tuh_edf(tmp_path / edf_name(fake_pid(16)), seconds=300, flat=("F4", "C3", "O1"))
    e2 = write_tuh_edf(tmp_path / edf_name(fake_pid(17)), seconds=300, drop=("CZ",), flat=("F4", "O1"))
    for e in (e1, e2):
        res = P.process_patient([{"path": str(e)}], settings)
        assert res.n_windows == 0 and res.stats["skip_too_many_missing"] == 1
    e3 = write_tuh_edf(tmp_path / edf_name(fake_pid(18)), seconds=300, drop=("CZ",), flat=("F4",))
    res = P.process_patient([{"path": str(e3)}], P.Settings(minutes=2, skip_start_s=0))
    assert res.n_windows == 30 and res.stats["electrodes_interpolated"] == 2


def test_photic_windows_dropped_only_when_active(tmp_path):
    st = P.Settings(minutes=10, skip_start_s=0)    # look at every window of the 5-minute file
    stim = write_tuh_edf(tmp_path / edf_name(fake_pid(19)), seconds=300, photic=(100, 130))
    idle = write_tuh_edf(tmp_path / edf_name(fake_pid(20)), seconds=300, photic="idle")
    none = write_tuh_edf(tmp_path / edf_name(fake_pid(21)), seconds=300)
    r = P.process_patient([{"path": str(stim)}], st)
    s = r.start_s
    assert not ((s > 86) & (s < 140)).any()       # stimulation 100-130 s, +/- 10 s
    assert r.stats["windows_photic"] == 13 and r.stats["recordings_with_stimulation"] == 1
    r = P.process_patient([{"path": str(idle)}], st)
    assert r.stats["windows_photic"] == 0 and r.stats["recordings_with_photic_channel"] == 1
    assert r.stats["recordings_with_stimulation"] == 0 and r.n_windows == 75
    r = P.process_patient([{"path": str(none)}], st)
    assert r.stats["windows_photic"] == 0 and r.stats["recordings_with_photic_channel"] == 0
    r = P.process_patient([{"path": str(stim)}], P.Settings(minutes=10, skip_start_s=0, photic=False))
    assert r.stats["windows_photic"] == 0 and r.n_windows == 75


def test_zero_padded_start_dropped(tmp_path, settings):
    edf = write_tuh_edf(tmp_path / edf_name(fake_pid(12)), seconds=300, zero_start_s=6)
    res = P.process_patient([{"path": str(edf)}], settings)
    assert res.n_windows == 30
    assert res.start_s[0] >= 8.0                                 # windows 0-4 s and 4-8 s hold flat pieces
    assert res.stats["windows_flat"] == 2


def test_common_signal_stretch_dropped(tmp_path, settings):
    # not flat before the reference, but (almost) nothing left after it
    edf = write_tuh_edf(tmp_path / edf_name(fake_pid(13)), seconds=300, common_start_s=10)
    res = P.process_patient([{"path": str(edf)}], settings)
    assert res.n_windows == 30 and res.start_s[0] >= 8.0
    assert res.stats["windows_flat"] >= 2


def test_short_recording_skipped(tmp_path, settings):
    edf = write_tuh_edf(tmp_path / edf_name(fake_pid(4)), seconds=50)
    res = P.process_patient([{"path": str(edf)}], settings)
    assert res.n_windows == 0 and res.stats["skip_under_1_min"] == 1


def test_missing_electrode_drop_or_interpolate(tmp_path):
    edf = write_tuh_edf(tmp_path / edf_name(fake_pid(5)), seconds=300, drop=("CZ",))
    r1 = P.process_patient([{"path": str(edf)}], P.Settings(minutes=2, missing="drop", skip_start_s=0))
    assert r1.n_windows == 0 and r1.stats["skip_missing_electrode"] == 1
    r2 = P.process_patient([{"path": str(edf)}], P.Settings(minutes=2, missing="interpolate", skip_start_s=0))
    assert r2.n_windows == 30 and r2.x.shape[1] == 19 and r2.stats["recordings_interpolated"] == 1
    assert np.isfinite(r2.x.astype(np.float32)).all()


def test_minutes_across_recordings(tmp_path):
    a = write_tuh_edf(tmp_path / edf_name(fake_pid(6), 1), seconds=80)     # 20 windows
    b = write_tuh_edf(tmp_path / edf_name(fake_pid(6), 2), seconds=300)
    c = write_tuh_edf(tmp_path / edf_name(fake_pid(6), 3), seconds=300)
    res = P.process_patient([{"path": str(p)} for p in (a, b, c)],
                            P.Settings(minutes=2, missing="drop", skip_start_s=0))
    assert res.n_windows == 30
    assert res.stats["recordings_used"] == 2 and res.stats["recordings_read"] == 2  # third not opened


def test_settings_defaults_are_the_team_decisions():
    s = P.Settings()
    assert (s.missing, s.max_interp, s.ptp_uv, s.clip_uv, s.skip_start_s, s.flat_uv, s.photic, s.photic_margin_s) == \
        ("interpolate", 2, None, 800.0, 60.0, 0.5, True, 10.0)
    assert s.max_load_min == 62.0 and P.Settings(minutes=20).max_load_min == 62.0   # 3 x 20 + 2, whatever M is
    d = s.as_dict()
    assert d["ptp_uv"] is None and d["clip_uv"] == 800.0 and d["skip_start_s"] == 60.0
    assert d["photic_removal"] is True and d["max_interp"] == 2 and d["max_load_min"] == 62.0
    assert P.Settings(minutes=None).n_windows is None and P.Settings(minutes=15).n_windows == 225
    with pytest.raises(ValueError):
        P.Settings(minutes=5, missing="maybe")
    with pytest.raises(ValueError):
        P.Settings(minutes=0)


def test_emotiv_csv(tmp_path):
    p = write_emotiv_csv(tmp_path / "signal-1.csv.gz", seconds=120)
    res = P.process_patient([{"path": str(p)}], P.Settings(minutes=1, missing="drop"), kind="emotiv")
    assert res.x is None and res.start_s.min() == 60.0          # the start skip applies to every recording
    assert res.x10.shape == (15, 10, 512) and res.x10.dtype == np.float16
    assert np.allclose(dominant_freq(res.x10), 2 + np.arange(10), atol=0.3)
    assert np.abs(res.x10.astype(np.float32).mean(axis=1)).max() < 0.05


# ------------------------------------------------------------------------------------------------ seizure cut
def test_read_csv_bi(tmp_path):
    edf = tmp_path / edf_name(fake_pid(7))
    write_csv_bi(edf, [(0, 100, "bckg"), (100, 110, "seiz"), (108, 120, "fnsz"), (200, 300, "bckg")])
    assert SC.intervals_for_edf(edf) == [(100.0, 120.0)]
    assert SC.intervals_for_edf(tmp_path / "none.edf") == []


def test_window_mask_margin():
    start = np.arange(0, 400, 4.0)
    m = SC.window_mask(start, [(100.0, 110.0)], margin_s=60)
    removed = start[m]
    assert removed.min() == 40.0 and removed.max() == 168.0
    assert 168.0 in removed and 36.0 not in removed and 172.0 not in removed


def test_seizure_cut_before_minute_cap(tmp_path):
    edf = write_tuh_edf(tmp_path / edf_name(fake_pid(8)), seconds=600)
    write_csv_bi(edf, [(100, 110, "seiz")])
    st = P.Settings(minutes=5, missing="drop", skip_start_s=0)
    res = P.process_patient([{"path": str(edf), "seizures": SC.intervals_for_edf(edf)}], st)
    assert res.n_windows == 75                                   # still 5 minutes after the cut
    s = res.start_s
    assert not ((s > 36) & (s < 170)).any()
    assert res.stats["windows_seizure"] == 33                    # windows starting 40 ... 168


def test_smooth_probs_runs_and_edges():
    st = np.array([60, 64, 68, 72, 80, 84, 0, 4], float)            # a gap after 72; a new recording at 0
    p = np.array([0, 3, 0, 3, 1, 2, 5, 7], float)
    s = SC.smooth_probs(p, st)
    assert np.allclose(s, [1.5, 1.0, 2.0, 1.5, 1.5, 1.5, 6.0, 6.0])
    assert np.array_equal(SC.smooth_probs(p, st, n=1), p)
    with pytest.raises(ValueError):
        SC.smooth_probs(p, st, n=2)


def test_detected_intervals_smoothing_and_min_event():
    st = np.arange(60, 160, 4.0)
    p = np.zeros(len(st))
    p[5] = 0.99                                                    # one window at 80 s: 0.33 at 76, 80 and 84 s
    assert SC.detected_intervals(p, st, thr=0.30) == [(76.0, 88.0)]
    assert SC.detected_intervals(p, st, thr=0.35) == []
    p2 = np.zeros(len(st))
    p2[5:7] = 0.6                                                  # 2 windows: 0.2 / 0.4 / 0.4 / 0.2
    assert SC.detected_intervals(p2, st, thr=0.3) == [(80.0, 88.0)]                 # 8 s: kept
    assert SC.detected_intervals(p2, st, thr=0.3, min_dur_s=12.0) == []
    p[12:15] = 0.9                                                 # 3 windows high: a 12-20 s event
    ivs = SC.detected_intervals(p, st, thr=0.5)
    assert ivs == [(108.0, 120.0)]


def test_threshold_table_and_choice():
    st = np.arange(0, 3600 * 24, 4.0)                              # one day of windows, one recording
    y = np.zeros(len(st), int)
    y[1000:1010] = 1                                               # one seizure
    p = np.zeros(len(st))
    p[1000:1010] = 0.9
    for k in range(30):                                            # 30 false alarms of 5 windows at 0.4 and 0.6
        p[5000 + 500 * k:5005 + 500 * k] = 0.4 if k < 20 else 0.6
    rows = SC.threshold_table([(y, p, st)], grid=(0.3, 0.5, 0.7))
    by = {r["thr"]: r for r in rows}
    assert by[0.3]["false_alarms"] == 30 and by[0.5]["false_alarms"] == 10 and by[0.7]["false_alarms"] == 0
    assert all(r["detected"] == 1 and r["event_sensitivity"] == 1.0 for r in rows)
    assert by[0.5]["fa_per_24h"] == pytest.approx(10 / ((len(st) - 10) * 4 / 3600) * 24)
    assert SC.choose_threshold(rows, max_fa=24) == 0.5
    assert SC.choose_threshold(rows, max_fa=5) == 0.7
    assert SC.choose_threshold([dict(thr=0.3, fa_per_24h=99.0)]) is None
    assert SC.THR_GRID[0] == 0.30 and SC.THR_GRID[-1] == 0.95 and len(SC.THR_GRID) == 14


def test_detector_cut_before_minute_cap(tmp_path):
    """Amendment 2: the detector sees the windows after the 60 s skip (no flat ones), clipped; its events are cut
    +/- 60 s like timed seizures, before the cap, so the patient keeps M minutes."""
    edf = write_tuh_edf(tmp_path / edf_name(fake_pid(30)), seconds=900, spike_at=(300.0, 3), spike_uv=2400)
    seen = {}

    def predict(x, x_ms):
        seen["n"], seen["max"] = len(x), float(np.abs(x).max())
        return np.zeros(len(x))

    starts = {}

    def predict_event(x, x_ms):
        p = np.zeros(len(x))
        p[(starts["s"] >= 400) & (starts["s"] < 412)] = 0.9        # 3 windows: 400-412 s
        return p

    det0 = SC.Detector(predict, thr=0.5)
    st = P.Settings(minutes=5, missing="drop")                     # default 60 s skip
    r0 = P.process_patient([{"path": str(edf)}], st, seizure_fn=det0)
    assert seen["n"] == (900 - 60) // 4 and seen["max"] <= 800.0    # after the skip; clipped
    assert r0.stats["detector_recordings"] == 1 and r0.stats["detector_events"] == 0 and r0.n_windows == 75

    class Det(SC.Detector):
        def __call__(self, w, w_ms, start_s, flat):
            keep = (np.asarray(start_s) >= self.skip_start_s) & ~np.asarray(flat, bool)
            starts["s"] = np.asarray(start_s)[keep]
            return super().__call__(w, w_ms, start_s, flat)

    det = Det(predict_event, thr=0.5)
    st2 = P.Settings(minutes=None, missing="drop")
    r = P.process_patient([{"path": str(edf)}], st2, seizure_fn=det)
    s = r.start_s
    assert not ((s > 336) & (s < 472)).any() and (s == 336).any() and (s == 472).any()   # 400-412 +/- 60 s
    assert r.stats["windows_seizure"] == 33 and det.stats["events"] == 1          # windows 340 ... 468
    assert r.stats["detector_events"] == 1


def test_seizure_windows_labels(tmp_path):
    edf = write_tuh_edf(tmp_path / edf_name(fake_pid(9)), seconds=300)
    write_csv_bi(edf, [(100, 110, "seiz")])
    recs = [{"path": str(edf), "seizures": SC.intervals_for_edf(edf)}]
    x, y, start, st = P.seizure_windows(recs, "drop", skip_start_s=0)
    assert x.shape[1:] == (19, 512) and x.dtype == np.float16 and y.dtype == np.int8
    assert sorted(start[y == 1].tolist()) == [100.0, 104.0, 108.0]   # >= half of the window inside
    assert len(y) == 75 and st["windows_ambiguous"] == 0


def test_seizure_windows_skip_and_clip(tmp_path):
    # stage 1 defaults (29 Nov): first 60 s skipped, every sample clipped at +/- 800 uV, no window dropped for amplitude
    edf = write_tuh_edf(tmp_path / edf_name(fake_pid(27)), seconds=300, spike_at=(150.0, 3), spike_uv=2400)
    write_csv_bi(edf, [(100, 110, "seiz")])
    x, y, start, st = P.seizure_windows([{"path": str(edf), "seizures": SC.intervals_for_edf(edf)}], "drop")
    assert start.min() == 60.0 and len(y) == 60 and st["windows_start_skip"] == 15
    assert 148.0 in start.tolist() and st["windows_bad"] == 0          # the burst's window is kept ...
    assert np.abs(x.astype(np.float32)).max() <= 800.0 and st["samples_clipped"] > 0   # ... and clipped
    assert sorted(start[y == 1].tolist()) == [100.0, 104.0, 108.0]
