import numpy as np

from frame_multitask.taxonomy import LESION_TYPES, LOCATIONS
from frame_multitask.temporal import (format_segment, label_samples, lesion_levels, merge_segments, per_second,
                                      smooth_mean, vote_binary, window_size)

L, TYPES = list(LOCATIONS), list(LESION_TYPES)
CUT = dict(lesion=dict(f1=0.4, precision=0.8),
           types={n: dict(f1=0.4, precision=0.8) for n in TYPES})


def test_window_size_is_odd():
    assert window_size(3, 0.5) == 7
    assert window_size(1, 1) == 1


def test_vote_removes_single_spike_and_keeps_runs():
    prob = np.array([0.1, 0.1, 0.9, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9, 0.1])
    out = vote_binary(prob, np.ones(10, bool), 0.5, 3)
    assert not out[2] and out[6] and out[7]


def test_smooth_mean_ignores_unusable_frames():
    prob = np.array([0.2, 0.9, 0.2])
    valid = np.array([True, False, True])
    assert np.allclose(smooth_mean(prob, valid, 3), 0.2)
    assert np.isnan(smooth_mean(prob, np.zeros(3, bool), 3)).all()


def test_lone_high_frame_becomes_peak_not_lesion():
    prob = np.array([0.1, 0.1, 0.1, 0.95, 0.1, 0.1, 0.1])
    for mode in ("mean", "vote"):
        level, peak = lesion_levels(prob, np.ones(7, bool), 0.4, 0.8, 5, mode)
        assert level.max() < 2 and peak[3]


def _pred(names, lesion):
    p = np.full((len(names), len(L)), 0.01)
    for t, n in enumerate(names):
        p[t, L.index(n)] = 0.88
    return dict(location=p / p.sum(1, keepdims=True), lesion=np.array(lesion, float),
                types=np.zeros((len(names), len(TYPES))))


def test_seconds_merge_into_segments():
    # 2 samples per second; 4 s trachea, 4 s main carina, lesion in the last 2 s
    names = ["trachea"] * 8 + ["main_carina"] * 8
    lesion = [0.05] * 12 + [0.95] * 4
    pred = _pred(names, lesion)
    times = np.arange(16) * 0.5
    valid = np.ones(16, bool)
    labels = label_samples(pred, valid, 0.5, L, TYPES, CUT, window_seconds=1.0)
    rows = per_second(times, valid, pred, labels, L, TYPES)
    assert len(rows) == 8
    segs = merge_segments(rows)
    got = [(s["start"], s["end"], s["location"], s["lesion"], s["review"]) for s in segs]
    assert got[0] == (0, 3, "trachea", "no", "no")
    assert got[-1][2:] == ("main_carina", "yes", "yes") and got[-1][1] == 7
    assert "lesion" in segs[-1]["review_reason"]
    assert "main_carina" in format_segment(segs[-1])
