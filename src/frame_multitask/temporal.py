"""Temporal post-processing of per-frame predictions into per-second labels and merged segments.

Order of priority: location first, then lesion, then lesion types.

  * location: anatomy-constrained HMM decoding (see anatomy.py);
  * lesion:   the lesion probability is smoothed over a centered sliding window ("mean": mean of
              the usable frames, the default; "vote": share of frames above each threshold).
              lesion = yes when the smoothed value passes the high-precision threshold;
  * types:    the same smoothing per type, reported at its high-precision threshold;
  * review:   suggested when a human should look: lesion = yes, a possible lesion (smoothed value
              between the best-F1 and the high-precision threshold), a lone high-precision frame
              that smoothing removed, a lesion type, an uncertain location or no usable frame.

Adjacent seconds with the same (location, lesion, review, types) are merged into one segment.
Numpy only; no ground truth is needed.
"""
import math
from collections import Counter

import numpy as np

from .anatomy import TransitionConfig, count_impossible_jumps, decode_locations

REVIEW_REASONS = ("lesion", "possible lesion", "lesion peak", "lesion type", "uncertain location",
                  "no usable frame")


def window_size(window_seconds, step_seconds):
    """Odd number of samples covering about window_seconds."""
    n = max(1, int(round(window_seconds / step_seconds)))
    return n if n % 2 else n + 1


def _windows(n, window):
    half = window // 2
    for t in range(n):
        yield t, max(0, t - half), min(n, t + half + 1)


def smooth_mean(prob, valid, window):
    """Mean probability of the usable samples in a centered window (nan when there are none)."""
    prob, valid = np.asarray(prob, float), np.asarray(valid, bool)
    out = np.full(len(prob), np.nan)
    for t, lo, hi in _windows(len(prob), window):
        v = valid[lo:hi]
        if v.any():
            out[t] = prob[lo:hi][v].mean()
    return out


def vote_binary(prob, valid, threshold, window, fraction=0.5):
    """Centered sliding-window majority vote. A sample is positive when at least `fraction` of the
    usable samples in its window are at or above the threshold (and the window has one)."""
    prob, valid = np.asarray(prob, float), np.asarray(valid, bool)
    hit = (prob >= threshold) & valid
    out = np.zeros(len(prob), bool)
    for t, lo, hi in _windows(len(prob), window):
        n_valid = valid[lo:hi].sum()
        out[t] = n_valid > 0 and hit[lo:hi].sum() >= math.ceil(fraction * n_valid - 1e-9)
    return out


def lesion_levels(prob, valid, cut_f1, cut_precision, window, mode="mean", fraction=0.5):
    """Per-sample level: 2 = lesion (high precision), 1 = possible lesion (best F1), 0 = none.
    Also returns a mask of lone high-precision frames that the smoothing removed."""
    prob, valid = np.asarray(prob, float), np.asarray(valid, bool)
    level = np.zeros(len(prob), int)
    if mode == "mean":
        smoothed = smooth_mean(prob, valid, window)
        ok = ~np.isnan(smoothed)
        level[ok & (np.nan_to_num(smoothed) >= cut_f1)] = 1
        level[ok & (np.nan_to_num(smoothed) >= cut_precision)] = 2
    elif mode == "vote":
        level[vote_binary(prob, valid, cut_f1, window, fraction)] = 1
        level[vote_binary(prob, valid, cut_precision, window, fraction)] = 2
    else:
        raise ValueError(mode)
    peak = (prob >= cut_precision) & valid & (level < 2)
    return level, peak


def label_samples(pred, valid, step_seconds, locations, lesion_types, cutoffs,
                  transition=None, temperature=1.5, start="any", window_seconds=2.0,
                  mode="mean", vote_fraction=0.5):
    """pred: dict(lesion [T], location [T, n], types [T, k]) probabilities at evenly spaced samples."""
    transition = transition or TransitionConfig(step_seconds=step_seconds)
    valid = np.asarray(valid, bool)
    decoded = decode_locations(pred["location"], valid, locations, transition, temperature, start)
    window = window_size(window_seconds, step_seconds)
    level, peak = lesion_levels(pred["lesion"], valid, cutoffs["lesion"]["f1"],
                                cutoffs["lesion"]["precision"], window, mode, vote_fraction)
    types = []
    for i, name in enumerate(lesion_types):
        cut = cutoffs["types"][name]["precision"]
        if mode == "mean":
            s = smooth_mean(pred["types"][:, i], valid, window)
            types.append(~np.isnan(s) & (np.nan_to_num(s) >= cut))
        else:
            types.append(vote_binary(pred["types"][:, i], valid, cut, window, vote_fraction))
    return dict(raw_location=np.asarray(pred["location"]).argmax(1), location=decoded["path"],
                location_conf=decoded["confidence"], posterior=decoded["posterior"],
                lesion_level=level, lesion_peak=peak, types=np.stack(types, axis=1), window=window)


def review_reasons(lesion_level, peak, types, location_conf, n_valid, uncertain=0.5):
    reasons = []
    if lesion_level == 2:
        reasons.append("lesion")
    elif lesion_level == 1:
        reasons.append("possible lesion")
    if peak and lesion_level < 2:
        reasons.append("lesion peak")
    if types:
        reasons.append("lesion type")
    if location_conf < uncertain:
        reasons.append("uncertain location")
    if n_valid == 0:
        reasons.append("no usable frame")
    return reasons


def per_second(times, valid, pred, labels, locations, lesion_types, uncertain=0.5):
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
        level = int(labels["lesion_level"][idx].max())
        types = [name for i, name in enumerate(lesion_types) if labels["types"][idx, i].any()]
        # confidence of the decoded path itself (a second that spans a transition is not "uncertain")
        conf = float(labels["location_conf"][idx].mean())
        reasons = review_reasons(level, bool(labels["lesion_peak"][idx].any()), types, conf, len(ok), uncertain)
        rows.append(dict(
            second=int(second), n_samples=len(idx), n_valid=len(ok),
            location=locations[best], location_conf=conf,
            raw_location=locations[raw] if raw is not None else "",
            n_fixed=int((labels["raw_location"][ok] != labels["location"][ok]).sum()),
            lesion_prob=float(pred["lesion"][ok].mean()) if len(ok) else float("nan"),
            lesion_max=float(pred["lesion"][ok].max()) if len(ok) else float("nan"),
            lesion="yes" if level == 2 else "no",
            review="yes" if reasons else "no", review_reason=reasons, types=types,
        ))
    return rows


def segment_key(row):
    return (row["location"], row["lesion"], row["review"], tuple(row["types"]))


def merge_segments(rows):
    """Merge adjacent seconds with identical (location, lesion, review, types)."""
    groups = []
    for row in rows:
        last = groups[-1] if groups else None
        if last is not None and segment_key(last[-1]) == segment_key(row) and last[-1]["second"] + 1 == row["second"]:
            last.append(row)
        else:
            groups.append([row])
    return [summarize(group) for group in groups]


def summarize(rs):
    lesion = [r["lesion_prob"] for r in rs if not math.isnan(r["lesion_prob"])]
    peaks = [r["lesion_max"] for r in rs if not math.isnan(r.get("lesion_max", float("nan")))]
    reasons = [x for x in REVIEW_REASONS if any(x in r["review_reason"] for r in rs)]
    return dict(
        start=rs[0]["second"], end=rs[-1]["second"], seconds=len(rs),
        location=rs[0]["location"], location_conf=float(np.mean([r["location_conf"] for r in rs])),
        lesion=rs[0]["lesion"], lesion_prob=float(np.mean(lesion)) if lesion else float("nan"),
        lesion_max=float(max(peaks)) if peaks else float("nan"),
        review=rs[0]["review"], review_reason=reasons, types=list(rs[0]["types"]),
        n_valid=sum(r["n_valid"] for r in rs), n_fixed=sum(r["n_fixed"] for r in rs),
    )


def format_segment(seg, uncertain=0.5):
    span = f"{seg['start']}s" if seg["start"] == seg["end"] else f"{seg['start']}-{seg['end']}s"
    loc = seg["location"] + ("?" if seg["location_conf"] < uncertain else "")
    lesion = "n/a " if math.isnan(seg["lesion_prob"]) else f"{seg['lesion_prob']:.2f}"
    review = ("review: " + ", ".join(seg["review_reason"])) if seg["review"] == "yes" else "-"
    notes = f"   [anatomy-fixed {seg['n_fixed']}/{seg['n_valid']}]" if seg["n_fixed"] else ""
    return (f"{span:>9s} | {loc:25s} {seg['location_conf']:.2f} | lesion {seg['lesion']:3s} {lesion} | "
            f"{', '.join(seg['types']) or '-':28s} | {review}{notes}")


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


def consistency_stats(valid, pred, labels, rows, segments, locations, cut_precision=None):
    """Label-free consistency numbers for one video (raw argmax vs constrained output)."""
    valid = np.asarray(valid, bool)
    raw = labels["raw_location"]
    duration_min = max(len(rows), 1) / 60
    stats = dict(
        seconds=len(rows), samples=int(len(valid)), valid_samples=int(valid.sum()),
        segments=len(segments),
        median_segment_seconds=float(np.median([s["seconds"] for s in segments])) if segments else 0.0,
        raw_location_changes_per_min=round(_changes(raw[valid].tolist()) / duration_min, 1),
        decoded_location_changes_per_min=round(_changes([r["location"] for r in rows]) / duration_min, 1),
        raw_impossible_jumps=count_impossible_jumps(raw, valid, locations),
        anatomy_fixed_fraction=round(float((raw[valid] != labels["location"][valid]).mean()), 3)
        if valid.any() else 0.0,
        uncertain_location_seconds=sum("uncertain location" in r["review_reason"] for r in rows),
        mean_location_conf=round(float(np.mean([r["location_conf"] for r in rows])), 3) if rows else 0.0,
        lesion_seconds=sum(r["lesion"] == "yes" for r in rows),
        review_seconds=sum(r["review"] == "yes" for r in rows),
        lesion_segments=sum(s["lesion"] == "yes" for s in segments),
        time_per_location={name: sum(r["location"] == name for r in rows) for name in locations
                           if any(r["location"] == name for r in rows)},
        route=route(segments, min_seconds=2),
    )
    if cut_precision is not None:
        stats["raw_lesion_flips"] = _changes((pred["lesion"][valid] >= cut_precision).tolist())
        stats["smoothed_lesion_flips"] = _changes([r["lesion"] for r in rows])
    return stats
