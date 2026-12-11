import numpy as np
import pytest

from frame_multitask.anatomy import (count_impossible_jumps, decode_locations, hop_distances,
                                     transition_matrix, TransitionConfig)
from frame_multitask.taxonomy import LOCATIONS

L = list(LOCATIONS)
I = {n: i for i, n in enumerate(L)}


def test_graph_is_connected_and_sides_are_far_apart():
    d = hop_distances(L)
    assert (d == d.T).all()
    assert d[I["right_upper_lobe"], I["left_upper_lobe"]] == 5
    assert d[I["right_lower_lobe"], I["left_lower_lobe"]] == 7
    assert d[I["main_carina"], I["right_secondary_carina"]] == 2
    assert d[I["larynx"], I["trachea"]] == 1


def test_transition_matrix_forbids_far_jumps():
    a = transition_matrix(L, TransitionConfig(step_seconds=0.5, dwell_seconds=3, max_hops=2))
    assert np.allclose(a.sum(1), 1)
    d = hop_distances(L)
    assert (a[d > 2] == 0).all()
    for i in range(len(L)):  # in every row a 1-hop move is likelier than a 2-hop skip
        assert a[i, d[i] == 1].min() > a[i, d[i] == 2].max()
    assert a[I["right_upper_lobe"], I["left_upper_lobe"]] == 0


def _onehot_probs(names, peak=0.9):
    n = len(L)
    p = np.full((len(names), n), (1 - peak) / (n - 1))
    for t, name in enumerate(names):
        p[t] = (1 - peak) / (n - 1)
        p[t, I[name]] = peak
    return p


def test_isolated_wrong_side_frame_is_corrected():
    names = ["right_lower_lobe"] * 6 + ["left_lower_lobe"] + ["right_lower_lobe"] * 6
    out = decode_locations(_onehot_probs(names), np.ones(len(names), bool), L)
    assert set(out["path"].tolist()) == {I["right_lower_lobe"]}


def test_impossible_jump_goes_through_the_carina():
    names = ["right_upper_lobe"] * 8 + ["left_upper_lobe"] * 8
    out = decode_locations(_onehot_probs(names, 0.95), np.ones(len(names), bool), L)
    path = out["path"]
    d = hop_distances(L)
    assert all(d[a, b] <= 2 for a, b in zip(path[:-1], path[1:]))
    assert path[0] == I["right_upper_lobe"] and path[-1] == I["left_upper_lobe"]
    assert I["main_carina"] in path.tolist()


def test_invalid_frames_carry_no_evidence():
    names = ["trachea"] * 5 + ["left_lower_lobe"] + ["trachea"] * 5
    valid = np.ones(len(names), bool)
    valid[5] = False
    out = decode_locations(_onehot_probs(names, 0.99), valid, L)
    assert (out["path"] == I["trachea"]).all()
    assert np.allclose(out["posterior"].sum(1), 1)


def test_count_impossible_jumps():
    states = np.array([I["right_upper_lobe"], I["left_upper_lobe"], I["left_upper_lobe"]])
    assert count_impossible_jumps(states, np.ones(3, bool), L) == 1


def test_unknown_edge_name_is_rejected():
    with pytest.raises(ValueError):
        hop_distances(L, (("trachea", "nowhere"),))
