import numpy as np

from frame_multitask.metrics import auroc, binary_stats, calibrate_binary


def test_auroc():
    assert auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auroc([0, 1], [0.5, 0.5]) == 0.5
    assert np.isnan(auroc([1, 1], [0.1, 0.2]))


def test_binary_stats():
    truth = np.array([1, 1, 0, 0], bool)
    pred = np.array([1, 0, 1, 0], bool)
    s = binary_stats(truth, pred)
    assert (s["tp"], s["fp"], s["fn"]) == (1, 1, 1)
    assert s["f1"] == 0.5


def test_calibrate_binary_reaches_target_precision():
    truth = np.array([0] * 50 + [1] * 50, bool)
    score = np.linspace(0, 1, 100)
    cut = calibrate_binary(truth, score, 0.9)
    pred = score >= cut["precision"]
    assert binary_stats(truth, pred)["precision"] >= 0.9
