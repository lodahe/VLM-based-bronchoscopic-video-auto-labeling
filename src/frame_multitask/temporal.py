"""Temporal post-processing of per-frame predictions into per-second labels and merged segments.

Order of priority (as in the project plan): location first, then lesion, then lesion types.

  * location: anatomy-constrained HMM decoding (see anatomy.py);
  * lesion:   sliding-window vote over three levels, 2 = LESION (high-precision threshold),
              1 = review (best-F1 threshold), 0 = none. A lone high-precision frame that the vote
              suppresses is kept as "review", so a short abnormal view is never silently dropped;
  * types:    sliding-window vote per type at its high-precision threshold.

Adjacent seconds with the same (location, lesion flag, types) are merged into one segment.
Numpy only; no ground truth is needed.
"""
import math
from collections import Counter

import numpy as np

from .anatomy import TransitionConfig, count_impossible_jumps, decode_locations

LESION_FLAGS = ("-", "review", "LESION")


def window_size(window_seconds, step_seconds):
    """Odd number of samples covering about window_seconds."""
    n = max(1, int(round(window_seconds / step_seconds)))
    return n if n % 2 else n + 1


def vote_binary(prob, valid, threshold, window, fraction=0.5):
    """Centered sliding-window majority vote. A sample is positive when at least `fraction` of the
    valid samples in its window are at or above the threshold (and the window has a valid sample)."""
    prob, valid = np.asarray(prob, float), np.asarray(valid, bool)
    hit = (prob >= threshold) & valid
    half = window // 2
    out = np.zeros(len(prob), bool)
    for t in range(len(prob)):
        lo, hi = max(0, t - half), min(len(prob), t + half + 1)
        n_valid = valid[lo:hi].sum()
        out[t] = n_valid > 0 and hit[lo:hi].sum() >= math.ceil(fraction * n_valid - 1e-9)
    return out


def vote_lesion(prob, valid, cut_f1, cut_precision, window, fraction=0.5):
    """Per-sample lesion level 0/1/2 after the vote (see module docstring)."""
    prob, valid = np.asarray(prob, float), np.asarray(valid, bool)
    level = np.zeros(len(prob), int)
    level[vote_binary(prob, valid, cut_f1, window, fraction)] = 1
    level[vote_binary(prob, valid, cut_precision, window, fraction)] = 2
    lone_peak = (prob >= cut_precision) & valid & (level == 0)
    level[lone_peak] = 1
    return level


def label_samples(pred, valid, step_seconds, locations, lesion_types, cutoffs,
                  transition=None, temperature=1.5, start="any", vote_seconds=3.0, vote_fraction=0.5):
    """pred: dict(lesion [T], location [T, n], types [T, k]) probabilities at evenly spaced samples.

    Returns per-sample arrays: raw and decoded location, location confidence, lesion level, types.
    """
    transition = transition or TransitionConfig(step_seconds=step_seconds)
    valid = np.asarray(valid, bool)
    decoded = decode_locations(pred["location"], valid, locations, transition, temperature, start)
    window = window_size(vote_seconds, step_seconds)
    lesion_level = vote_lesion(pred["lesion"], valid, cutoffs["lesion"]["f1"],
                               cutoffs["lesion"]["precision"], window, vote_fraction)
    types = np.stack([vote_binary(pred["types"][:, i], valid, cutoffs["types"][name]["precision"],
                                  window, vote_fraction)
                      for i, name in enumerate(lesion_types)], axis=1)
    return dict(raw_location=np.asarray(pred["location"]).argmax(1), location=decoded["path"],
                location_conf=decoded["confidence"], posterior=decoded["posterior"],
                lesion_level=lesion_level, types=types, window=window)


def per_second(times, valid, pred, labels, locations, lesion_types):
    """Collapse samples into one row per whole second."""
    times = np.asarray(times, float)
    valid = np.asarray(valid, bool)
    seconds = np.floor(times + 1e-6).astype(int)
    rows = []
    for second in np.unique(seconds):
        idx = np.flatnonzero(seconds == second)
        ok = idx[valid[idx]]
        # location: the decoded state held by most samples in this second, ties by posterior mass
        votes = Counter(labels["location"][idx].tolist())
        best = max(votes, key=lambda s: (votes[s], labels["posterior"][idx, s].sum()))
        raw = Counter(labels["raw_location"][ok].tolist()).most_common(1)[0][0] if len(ok) else None
        type_hits = labels["types"][idx].any(0)
        rows.append(dict(
            second=int(second), n_samples=len(idx), n_valid=len(ok),
            location=locations[best], location_conf=float(labels["posterior"][idx, best].mean()),
            raw_location=locations[raw] if raw is not None else "",
            n_fixed=int((labels["raw_location"][ok] != labels["location"][ok]).sum()),
            lesion_prob=float(pred["lesion"][ok].mean()) if len(ok) else float("nan"),
            lesion_flag=LESION_FLAGS[int(labels["lesion_level"][idx].max())],
            types=[name for i, name in enumerate(lesion_types) if type_hits[i]],
        ))
    return rows


def merge_segments(rows):
    """Merge adjacent seconds with identical (location, lesion flag, types)."""
    segments = []
    for row in rows:
        key = (row["location"], row["lesion_flag"], tuple(row["types"]))
        last = segments[-1] if segments else None
        if last is not None and last["key"] == key and last["end"] + 1 == row["second"]:
            last["end"] = row["second"]
            last["rows"].append(row)
        else:
            segments.append(dict(key=key, start=row["second"], end=row["second"], rows=[row]))
    out = []
    for seg in segments:
        rs = seg["rows"]
        lesion = [r["lesion_prob"] for r in rs if not math.isnan(r["lesion_prob"])]
        out.append(dict(
            start=seg["start"], end=seg["end"], seconds=len(rs),
            location=seg["key"][0], location_conf=float(np.mean([r["location_conf"] for r in rs])),
            lesion_prob=float(np.mean(lesion)) if lesion else float("nan"),
            lesion_flag=seg["key"][1], types=list(seg["key"][2]),
            n_valid=sum(r["n_valid"] for r in rs), n_fixed=sum(r["n_fixed"] for r in rs),
        ))
    return out


def format_segment(seg, uncertain=0.5):
    """Same columns as video_preview, with a time range instead of one second."""
    span = f"{seg['start']:3d}s" if seg["start"] == seg["end"] else f"{seg['start']:3d}-{seg['end']}s"
    loc = seg["location"] + ("?" if seg["location_conf"] < uncertain else "")
    lesion = "  n/a" if math.isnan(seg["lesion_prob"]) else f"{seg['lesion_prob']:.2f}"
    notes = []
    if seg["n_fixed"]:
        notes.append(f"anatomy-fixed {seg['n_fixed']}/{seg['n_valid']}")
    if seg["n_valid"] == 0:
        notes.append("no usable frame")
    return (f"{span:>9s} | lesion {lesion} {seg['lesion_flag']:6s} | {loc:25s} {seg['location_conf']:.2f} | "
            f"{', '.join(seg['types']) or '-'}" + (f"   [{'; '.join(notes)}]" if notes else ""))


def route(segments, min_seconds=1):
    """Visited locations in order, consecutive repeats collapsed (a quick plausibility read)."""
    names = []
    for seg in segments:
        if seg["seconds"] >= min_seconds and (not names or names[-1] != seg["location"]):
            names.append(seg["location"])
    return " > ".join(names)


def _changes(seq):
    seq = [s for s in seq if s is not None]
    return sum(a != b for a, b in zip(seq[:-1], seq[1:]))


def consistency_stats(valid, pred, labels, rows, segments, locations, cutoffs_f1=None):
    """Label-free consistency numbers for one video (raw argmax vs constrained output)."""
    valid = np.asarray(valid, bool)
    raw = labels["raw_location"]
    duration_min = max(len(rows), 1) / 60
    return dict(
        seconds=len(rows), samples=int(len(valid)), valid_samples=int(valid.sum()),
        segments=len(segments),
        median_segment_seconds=float(np.median([s["seconds"] for s in segments])) if segments else 0.0,
        raw_location_changes_per_min=round(_changes(raw[valid].tolist()) / duration_min, 1),
        decoded_location_changes_per_min=round(_changes([r["location"] for r in rows]) / duration_min, 1),
        raw_impossible_jumps=count_impossible_jumps(raw, valid, locations),
        anatomy_fixed_fraction=round(float((raw[valid] != labels["location"][valid]).mean()), 3)
        if valid.any() else 0.0,
        uncertain_seconds=sum(r["location_conf"] < 0.5 for r in rows),
        mean_location_conf=round(float(np.mean([r["location_conf"] for r in rows])), 3) if rows else 0.0,
        raw_lesion_flips=_changes((pred["lesion"][valid] >= cutoffs_f1).tolist()) if cutoffs_f1 is not None else None,
        voted_lesion_flips=_changes([r["lesion_flag"] for r in rows]),
        lesion_seconds=sum(r["lesion_flag"] == "LESION" for r in rows),
        review_seconds=sum(r["lesion_flag"] == "review" for r in rows),
        time_per_location={name: sum(r["location"] == name for r in rows) for name in locations
                           if any(r["location"] == name for r in rows)},
        route=route(segments, min_seconds=2),
    )
