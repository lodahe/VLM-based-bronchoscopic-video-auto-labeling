"""Metrics and validation-calibrated thresholds (numpy only).

Two operating points per binary output, both chosen on the validation split:
  * "f1"        - threshold with the best F1
  * "precision" - lowest threshold whose precision reaches the target (default 0.90)
The location head gets one confidence cutoff for the "confident" subset.
"""
import numpy as np

GRID = np.round(np.arange(0.05, 0.96, 0.025), 3)


def binary_stats(truth, pred):
    tp = int((truth & pred).sum()); fp = int((~truth & pred).sum()); fn = int((truth & ~pred).sum())
    precision = tp / max(tp + fp, 1); recall = tp / max(tp + fn, 1)
    return dict(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall,
                f1=2 * tp / max(2 * tp + fp + fn, 1))


def auroc(truth, score):
    """Mann-Whitney AUROC with average ranks for ties. NaN when one class is absent."""
    truth = np.asarray(truth, bool)
    score = np.asarray(score)
    n_pos, n_neg = truth.sum(), (~truth).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    sorted_scores = score[order]
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2
        i = j + 1
    return float((ranks[truth].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def calibrate_binary(truth, score, target_precision):
    truth = np.asarray(truth, bool)
    if truth.sum() == 0:
        return dict(f1=0.5, precision=0.95)
    stats = [(t, binary_stats(truth, score >= t)) for t in GRID]
    best_f1 = max(stats, key=lambda x: (x[1]["f1"], x[0]))[0]
    reaching = [t for t, s in stats if s["precision"] >= target_precision and s["tp"] > 0]
    return dict(f1=float(best_f1), precision=float(min(reaching)) if reaching else float(GRID[-1]))


def calibrate_location(truth, prob, target_accuracy):
    truth = np.asarray(truth); known = truth >= 0
    conf = prob[known].max(1); correct = prob[known].argmax(1) == truth[known]
    for t in GRID:
        keep = conf >= t
        if keep.sum() and correct[keep].mean() >= target_accuracy:
            return float(t)
    return float(GRID[-1])


def calibrate_all(pred, rows_by_uid, taxonomy, target_precision):
    rows = [rows_by_uid[u] for u in pred["uid"]]
    lesion = np.array([r["lesion"] for r in rows]); known = lesion >= 0
    cut = dict(lesion=calibrate_binary(lesion[known] == 1, pred["lesion"][known], target_precision))
    loc = np.array([r["location"] for r in rows])
    cut["location"] = calibrate_location(loc, pred["location"], target_precision) if (loc >= 0).any() else 0.5
    types = np.array([r["types"] for r in rows]); cut["types"] = {}
    for i, name in enumerate(taxonomy["lesion_types"]):
        known = types[:, i] >= 0
        cut["types"][name] = calibrate_binary(types[known, i] == 1, pred["types"][known, i], target_precision)
    return cut


def _confusion(truth, pred, n):
    m = np.zeros((n, n), int)
    for a, b in zip(truth, pred):
        m[a, b] += 1
    return m.tolist()


def evaluate(pred, rows_by_uid, taxonomy, cutoffs):
    """pred: dict(uid, lesion [N], location [N,13], types [N,5]) of probabilities."""
    locations, types = taxonomy["locations"], taxonomy["lesion_types"]
    rows = [rows_by_uid[u] for u in pred["uid"]]
    out = {}
    lesion_truth = np.array([r["lesion"] for r in rows]); known = lesion_truth >= 0
    t, s = lesion_truth[known] == 1, pred["lesion"][known]
    out["lesion"] = dict(n=int(known.sum()), auroc=auroc(t, s),
                         at_f1=binary_stats(t, s >= cutoffs["lesion"]["f1"]),
                         at_high_precision=binary_stats(t, s >= cutoffs["lesion"]["precision"]))
    loc_truth = np.array([r["location"] for r in rows]); known = loc_truth >= 0
    if known.any():
        prob = pred["location"][known]; truth = loc_truth[known]; top = prob.argmax(1)
        top2 = (np.argsort(-prob, 1)[:, :2] == truth[:, None]).any(1)
        per_class = {}
        for i, name in enumerate(locations):
            st = binary_stats(truth == i, top == i)
            if st["tp"] + st["fn"]:
                per_class[name] = dict(f1=st["f1"], support=st["tp"] + st["fn"])
        keep = prob.max(1) >= cutoffs["location"]
        out["location"] = dict(
            n=int(known.sum()), top1=float((top == truth).mean()), top2=float(top2.mean()),
            macro_f1=float(np.mean([v["f1"] for v in per_class.values()])), per_class=per_class,
            confident=dict(coverage=float(keep.mean()),
                           accuracy=float((top[keep] == truth[keep]).mean()) if keep.any() else float("nan")),
            confusion=_confusion(truth, top, len(locations)))
    type_truth = np.array([r["types"] for r in rows])
    per_type = {}
    for i, name in enumerate(types):
        known = type_truth[:, i] >= 0
        t, s = type_truth[known, i] == 1, pred["types"][known, i]
        if t.sum() == 0:
            continue
        per_type[name] = dict(n=int(known.sum()), positives=int(t.sum()), auroc=auroc(t, s),
                              at_f1=binary_stats(t, s >= cutoffs["types"][name]["f1"]),
                              at_high_precision=binary_stats(t, s >= cutoffs["types"][name]["precision"]))
    out["types"] = dict(
        per_class=per_type,
        macro_f1=float(np.mean([v["at_f1"]["f1"] for v in per_type.values()])) if per_type else float("nan"),
        macro_auroc=float(np.nanmean([v["auroc"] for v in per_type.values()])) if per_type else float("nan"))
    # Model selection score: mean of lesion F1, location macro F1 and type macro F1.
    parts = [out["lesion"]["at_f1"]["f1"], out.get("location", {}).get("macro_f1", np.nan), out["types"]["macro_f1"]]
    out["score"] = float(np.nanmean(parts))
    return out


def subset(pred, keep):
    keep = np.asarray(keep)
    return dict(uid=[u for u, k in zip(pred["uid"], keep) if k], lesion=pred["lesion"][keep],
                location=pred["location"][keep], types=pred["types"][keep])


def print_report(title, metrics):
    les = metrics["lesion"]
    print(f"== {title} | composite {metrics['score']:.3f}")
    print(f"lesion (n={les['n']}): AUROC {les['auroc']:.3f} | F1 {les['at_f1']['f1']:.3f} "
          f"(P {les['at_f1']['precision']:.3f} R {les['at_f1']['recall']:.3f}) | high-precision point: "
          f"P {les['at_high_precision']['precision']:.3f} R {les['at_high_precision']['recall']:.3f}")
    if "location" in metrics:
        loc = metrics["location"]
        print(f"location (n={loc['n']}): top-1 {loc['top1']:.3f} | top-2 {loc['top2']:.3f} | "
              f"macro F1 {loc['macro_f1']:.3f} | confident subset: coverage {loc['confident']['coverage']:.3f}, "
              f"accuracy {loc['confident']['accuracy']:.3f}")
        print("   " + ", ".join(f"{k} {v['f1']:.2f} ({v['support']})" for k, v in loc["per_class"].items()))
    typ = metrics["types"]
    print(f"lesion types: macro F1 {typ['macro_f1']:.3f} | macro AUROC {typ['macro_auroc']:.3f}")
    for name, v in typ["per_class"].items():
        print(f"   {name}: AUROC {v['auroc']:.3f} | F1 {v['at_f1']['f1']:.3f} | high-precision "
              f"P {v['at_high_precision']['precision']:.3f} R {v['at_high_precision']['recall']:.3f} | "
              f"positives {v['positives']}/{v['n']}")
