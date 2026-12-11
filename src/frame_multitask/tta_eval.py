"""Does test-time augmentation (TTA) or a 3B + 8B ensemble help? Frame-level check on the test split.

    python -m frame_multitask.tta_eval --runs qwen3-vl-8b qwen2.5-vl-3b

For every run, the validation and test frames are scored once per TTA view (orig, zoom, hflip; the
same views as video_label --tta light) and cached. Variants are then built from the cached views:
each run alone, with TTA, and the average of all runs, with and without TTA. For each variant the
thresholds are calibrated on validation (best F1 and precision 0.90, as in training) and the
metrics are computed on test. The thresholds are saved as cutoffs_<variant>.json, to pass to
video_label --cutoffs, so the video labels use thresholds that match the chosen setting.
"""
import argparse
import json

import numpy as np
from PIL import Image, ImageOps

from . import paths
from .metrics import calibrate_all, evaluate
from .train import Config, Context
from .video_label import FrameModel, combine_views, tta_views


def view_predictions(ctx, model, rows, batch):
    images = []
    for r in rows:
        with Image.open(ctx.image_root / r["image"]) as im:
            images.append(ImageOps.exif_transpose(im).convert("RGB"))
    runner = FrameModel.__new__(FrameModel)
    runner.model, runner.collate, runner.device, runner.lesion_types = model, ctx.collate, ctx.device, ctx.lesion_types
    return {name: runner.predict_plain([f(im) for im in images], batch) for name, f, _ in tta_views("light")}


def summary_row(m):
    les, loc, typ = m["lesion"], m.get("location", {}), m["types"]
    tumor = typ["per_class"].get("tumor_suspicious", {})
    return dict(lesion_auroc=les["auroc"], lesion_f1=les["at_f1"]["f1"],
                lesion_hp_precision=les["at_high_precision"]["precision"],
                lesion_hp_recall=les["at_high_precision"]["recall"],
                location_top1=loc.get("top1"), location_macro_f1=loc.get("macro_f1"),
                types_macro_auroc=typ["macro_auroc"], types_macro_f1=typ["macro_f1"],
                tumor_hp_recall=tumor.get("at_high_precision", {}).get("recall"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", default=["qwen3-vl-8b", "qwen2.5-vl-3b"], help="backbones")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--dataset-version", default="frame_multitask_v1")
    parser.add_argument("--project-root")
    parser.add_argument("--local-root", default="/content")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--target-precision", type=float, default=0.90)
    args = parser.parse_args(argv)

    root = paths.project_root(args.project_root)
    out = root / "runs/video_labels/tta_eval"
    out.mkdir(parents=True, exist_ok=True)
    views = tta_views("light")
    cached, ctx = {}, None
    for backbone in args.runs:
        config = Config(backbone=backbone, lora_r=args.lora_r, dataset_version=args.dataset_version,
                        project_root=args.project_root, local_root=args.local_root)
        ctx = Context(config)
        cache = out / f"views_{config.run_name}.npz"
        if cache.is_file():
            data = np.load(cache, allow_pickle=True)
            cached[backbone] = data["views"].item()
            continue
        best = json.loads((ctx.run_dir / "metrics_validation.json").read_text())["epoch"]
        model = ctx.build_model(ctx.run_dir / f"epoch_{best:02d}", trainable=False).eval()
        per_split = {}
        for split in ("validation", "test"):
            rows = ctx.splits[split]
            per_split[split] = dict(uid=[r["uid"] for r in rows], views=view_predictions(ctx, model, rows, args.batch))
            print(f"{backbone} {split}: {len(rows)} frames x {len(views)} views done", flush=True)
        np.savez_compressed(cache, views=np.array(per_split, dtype=object))
        cached[backbone] = per_split
        del model
        import gc
        import torch
        gc.collect(); torch.cuda.empty_cache()

    def variant(backbones, tta):
        preds = {}
        for split in ("validation", "test"):
            parts = []
            for b in backbones:
                v = cached[b][split]["views"]
                parts.append(combine_views([v[name] for name, _, _ in views], views) if tta else v["orig"])
            pred = {k: np.mean([p[k] for p in parts], axis=0) for k in ("lesion", "location", "types")}
            preds[split] = dict(pred, uid=cached[backbones[0]][split]["uid"])
        return preds

    names = [([b], False) for b in args.runs] + [([b], True) for b in args.runs]
    if len(args.runs) > 1:
        names += [(list(args.runs), False), (list(args.runs), True)]
    results = {}
    for backbones, tta in names:
        name = "+".join(backbones) + ("_tta" if tta else "")
        preds = variant(backbones, tta)
        cut = calibrate_all(preds["validation"], ctx.rows_by_uid, ctx.taxonomy, args.target_precision)
        metrics = evaluate(preds["test"], ctx.rows_by_uid, ctx.taxonomy, cut)
        results[name] = summary_row(metrics)
        (out / f"cutoffs_{name}.json").write_text(json.dumps(cut, indent=1))
    (out / "tta_eval.json").write_text(json.dumps(results, indent=1))
    keys = list(next(iter(results.values())))
    print(f"{'variant':38s}" + "".join(f"{k[:16]:>17s}" for k in keys))
    for name, r in results.items():
        print(f"{name:38s}" + "".join(f"{(v if v is not None else float('nan')):17.3f}" for v in r.values()))
    print("Saved", out)
    return results


if __name__ == "__main__":
    main()
