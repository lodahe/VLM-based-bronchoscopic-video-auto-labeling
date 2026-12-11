import numpy as np

from frame_multitask.taxonomy import LESION_TYPES, LOCATIONS
from frame_multitask.temporal import (format_segment, label_samples, merge_segments, per_second,
                                      vote_binary, vote_lesion, window_size)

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


def test_lone_high_precision_frame_becomes_review():
    prob = np.array([0.1, 0.1, 0.1, 0.95, 0.1, 0.1, 0.1])
    level = vote_lesion(prob, np.ones(7, bool), 0.4, 0.8, 5)
    assert level[3] == 1 and level.max() == 1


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
    labels = label_samples(pred, valid, 0.5, L, TYPES, CUT, vote_seconds=1.0)
    rows = per_second(times, valid, pred, labels, L, TYPES)
    assert len(rows) == 8
    segs = merge_segments(rows)
    assert [(s["start"], s["end"], s["location"], s["lesion_flag"]) for s in segs] == [
        (0, 3, "trachea", "-"), (4, 5, "main_carina", "-"), (6, 7, "main_carina", "LESION")]
    assert "main_carina" in format_segment(segs[-1])
