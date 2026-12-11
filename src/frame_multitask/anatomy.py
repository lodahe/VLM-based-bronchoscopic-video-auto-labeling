"""Airway adjacency graph and anatomy-constrained decoding of per-frame location probabilities.

A bronchoscope moves continuously through the airway tree, so between two frames a fraction of a
second apart the location can only stay the same or move to a neighbouring location. Jumping from
the right upper lobe to the left upper lobe without passing the right main bronchus, the main
carina and the left main bronchus is physically impossible.

The 13 locations are the states of a hidden Markov model (HMM):

  * transitions come from the airway graph below: stay, move one hop (common), move two hops
    (fast motion or a short bronchus such as the right main bronchus seen only briefly), and
    nothing further (probability 0, i.e. forbidden);
  * emissions are the frame model's softmax probabilities (tempered, since a single-frame
    classifier is over-confident); frames that failed the quality check emit nothing;
  * Viterbi gives the most likely physically valid path, forward-backward gives per-frame
    posterior probabilities used as the confidence of the decoded location.

Everything here is numpy only, so it runs on CPU and is unit-tested.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

# Undirected edges between the 13 locations of taxonomy.LOCATIONS. A "carina" state is the view of
# a bifurcation, so it neighbours both branches it splits into.
AIRWAY_EDGES = (
    ("larynx", "trachea"),
    ("trachea", "main_carina"),
    ("main_carina", "right_main_bronchus"),
    ("main_carina", "left_main_bronchus"),
    # right side: RMB -> RUL orifice / secondary carina (RUL vs bronchus intermedius spur)
    ("right_main_bronchus", "right_upper_lobe"),
    ("right_main_bronchus", "right_secondary_carina"),
    ("right_upper_lobe", "right_secondary_carina"),
    ("right_secondary_carina", "bronchus_intermedius"),
    ("bronchus_intermedius", "right_middle_lobe"),
    ("bronchus_intermedius", "right_lower_lobe"),
    ("right_middle_lobe", "right_lower_lobe"),  # RML / RLL spur seen from the distal intermedius
    # left side: long LMB -> secondary carina (LUL vs LLL spur) -> lobes
    ("left_main_bronchus", "left_secondary_carina"),
    ("left_secondary_carina", "left_upper_lobe"),
    ("left_secondary_carina", "left_lower_lobe"),
)


def hop_distances(locations, edges=AIRWAY_EDGES):
    """All-pairs shortest path length (number of hops) on the airway graph, shape [n, n]."""
    index = {name: i for i, name in enumerate(locations)}
    missing = {name for edge in edges for name in edge} - set(index)
    if missing:
        raise ValueError(f"Edges name unknown locations: {sorted(missing)}")
    n = len(locations)
    neighbours = [[] for _ in range(n)]
    for a, b in edges:
        neighbours[index[a]].append(index[b])
        neighbours[index[b]].append(index[a])
    dist = np.full((n, n), np.inf)
    for start in range(n):
        dist[start, start] = 0
        queue = deque([start])
        while queue:
            node = queue.popleft()
            for nxt in neighbours[node]:
                if dist[start, nxt] == np.inf:
                    dist[start, nxt] = dist[start, node] + 1
                    queue.append(nxt)
    if np.isinf(dist).any():
        raise ValueError("The airway graph is not connected.")
    return dist.astype(int)


@dataclass
class TransitionConfig:
    step_seconds: float = 0.5   # time between two samples
    dwell_seconds: float = 3.0  # expected time the scope stays at one location
    two_hop_share: float = 0.1  # share of the moving probability that skips one location
    max_hops: int = 2           # farther jumps are forbidden (probability 0)


def transition_matrix(locations, config=TransitionConfig(), edges=AIRWAY_EDGES):
    """Row-stochastic [n, n] matrix: P(location at t+1 = j | location at t = i)."""
    dist = hop_distances(locations, edges)
    stay = float(np.exp(-config.step_seconds / config.dwell_seconds))
    move = 1.0 - stay
    shares = {1: 1.0 - config.two_hop_share, 2: config.two_hop_share}
    shares = {h: s for h, s in shares.items() if h <= config.max_hops}
    matrix = np.zeros(dist.shape)
    for i in range(len(locations)):
        matrix[i, i] = stay
        present = {h: dist[i] == h for h in shares if (dist[i] == h).any()}
        total = sum(shares[h] for h in present)
        for h, mask in present.items():
            matrix[i, mask] = move * shares[h] / total / mask.sum()
    return matrix


def emission_log_likelihood(probs, valid, temperature=1.5, eps=1e-6):
    """Frame softmax probabilities [T, n] -> log emission scores [T, n].

    temperature > 1 flattens over-confident single-frame predictions so the anatomy prior can
    override an isolated wrong frame. Invalid frames (failed quality check) get 0 for every state,
    i.e. they carry no evidence and the path is carried through them by the transitions alone.
    """
    log_p = np.log(np.clip(np.asarray(probs, float), eps, 1.0)) / temperature
    log_p = log_p - log_p.max(axis=1, keepdims=True)
    log_p[~np.asarray(valid, bool)] = 0.0
    return log_p


def _log(matrix):
    with np.errstate(divide="ignore"):
        return np.log(matrix)


def viterbi(log_emission, transition, initial=None):
    """Most likely state path [T] under the transition matrix (forbidden moves are never used)."""
    T, n = log_emission.shape
    log_a = _log(transition)
    log_init = _log(np.full(n, 1.0 / n) if initial is None else np.asarray(initial, float))
    score = log_init + log_emission[0]
    back = np.zeros((T, n), int)
    for t in range(1, T):
        candidate = score[:, None] + log_a  # [from, to]
        back[t] = candidate.argmax(0)
        score = candidate.max(0) + log_emission[t]
    path = np.zeros(T, int)
    path[-1] = int(score.argmax())
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def forward_backward(log_emission, transition, initial=None):
    """Posterior state probabilities [T, n] (scaled forward-backward)."""
    T, n = log_emission.shape
    emission = np.exp(log_emission - log_emission.max(axis=1, keepdims=True))
    init = np.full(n, 1.0 / n) if initial is None else np.asarray(initial, float)
    alpha = np.zeros((T, n))
    a = init * emission[0]
    alpha[0] = a / a.sum()
    for t in range(1, T):
        a = (alpha[t - 1] @ transition) * emission[t]
        alpha[t] = a / a.sum()
    beta = np.ones((T, n))
    for t in range(T - 2, -1, -1):
        b = transition @ (emission[t + 1] * beta[t + 1])
        beta[t] = b / b.sum()
    post = alpha * beta
    return post / post.sum(axis=1, keepdims=True)


def initial_distribution(locations, start="any"):
    """'any': the clip may start anywhere; 'top': it starts at the larynx or trachea (full exam)."""
    n = len(locations)
    if start == "any":
        return np.full(n, 1.0 / n)
    if start == "top":
        init = np.full(n, 0.02 / n)
        for name in ("larynx", "trachea"):
            init[locations.index(name)] += 0.49
        return init / init.sum()
    raise ValueError(start)


def decode_locations(probs, valid, locations, config=TransitionConfig(), temperature=1.5, start="any"):
    """Anatomy-constrained location decoding.

    Returns dict(path [T] state ids, posterior [T, n], confidence [T] = posterior of the path state).
    """
    probs = np.asarray(probs, float)
    valid = np.asarray(valid, bool)
    if not valid.any():
        raise ValueError("No valid frame to decode.")
    transition = transition_matrix(locations, config)
    initial = initial_distribution(locations, start)
    log_e = emission_log_likelihood(probs, valid, temperature)
    path = viterbi(log_e, transition, initial)
    posterior = forward_backward(log_e, transition, initial)
    return dict(path=path, posterior=posterior, confidence=posterior[np.arange(len(path)), path])


def count_impossible_jumps(states, valid, locations, max_hops=2, steps=None):
    """Consecutive valid samples whose locations are more than max_hops (x the number of steps
    between them) apart on the graph. Used to show how often the raw argmax breaks anatomy."""
    dist = hop_distances(locations)
    idx = np.flatnonzero(np.asarray(valid, bool))
    count = 0
    for a, b in zip(idx[:-1], idx[1:]):
        gap = (b - a) if steps is None else steps
        if dist[states[a], states[b]] > max_hops * gap:
            count += 1
    return count
