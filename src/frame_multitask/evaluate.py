"""Test-set evaluation of the best epoch (notebook 20, test part).

    python -m frame_multitask.evaluate --backbone qwen2.5-vl-3b

Uses the epoch recorded in runs/<run_name>/metrics_validation.json and the thresholds that were
calibrated on validation for that epoch. Writes metrics_test.json (all sources and per source),
cutoffs.json and predictions_test.csv into the run folder.
"""
import argparse
import csv
import json

import torch

from .metrics import evaluate, print_report, subset
from .train import Context, add_config_args, config_from_args, predict


def run_test(ctx):
    run_dir = ctx.run_dir
    best = run_dir / f"epoch_{json.loads((run_dir / 'metrics_validation.json').read_text())['epoch']:02d}"
    cutoffs = torch.load(best / "state.pt", map_location="cpu", weights_only=False)["cutoffs"]
    model = ctx.build_model(best, trainable=False)
    prediction = predict(model, ctx.loader("test"), ctx.device)
    report = {"all": evaluate(prediction, ctx.rows_by_uid, ctx.taxonomy, cutoffs)}
    print_report("TEST all sources", report["all"])
    for source in ("berd", "bm", "bi2k"):
        keep = [ctx.rows_by_uid[u]["source"] == source for u in prediction["uid"]]
        if any(keep):
            report[source] = evaluate(subset(prediction, keep), ctx.rows_by_uid, ctx.taxonomy, cutoffs)
            print_report(f"TEST {source}", report[source])
    (run_dir / "metrics_test.json").write_text(json.dumps(dict(checkpoint=best.name, report=report), indent=1))
    (run_dir / "cutoffs.json").write_text(json.dumps(cutoffs, indent=1))
    locations, types = ctx.locations, ctx.lesion_types
    with open(run_dir / "predictions_test.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["uid", "source", "lesion_truth", "lesion_prob", "location_truth", "location_pred",
                         "location_conf"] + [f"{n}_truth" for n in types] + [f"{n}_prob" for n in types])
        for i, uid in enumerate(prediction["uid"]):
            r = ctx.rows_by_uid[uid]
            writer.writerow([uid, r["source"], r["lesion"], f"{prediction['lesion'][i]:.4f}",
                             locations[r["location"]] if r["location"] >= 0 else "",
                             locations[int(prediction["location"][i].argmax())],
                             f"{prediction['location'][i].max():.4f}"] +
                            r["types"] + [f"{p:.4f}" for p in prediction["types"][i]])
    print("Saved test metrics and predictions to", run_dir)
    return model, cutoffs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    run_test(Context(config_from_args(parser.parse_args(argv))))


if __name__ == "__main__":
    main()
