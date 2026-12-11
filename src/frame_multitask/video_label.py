"""Label whole WLB videos: frame model + airway-anatomy constraints + sliding-window voting.

    # 1) frame predictions (GPU) + 2) temporal decoding (CPU), for every video
    python -m frame_multitask.video_label --backbone qwen3-vl-8b --videos /path/to/videos/*.mp4

    # re-run only the decoding with other parameters (CPU, reuses the cached frame predictions)
    python -m frame_multitask.video_label --videos ... --decode-only --dwell 4 --temperature 2

Pipeline per video:
  1. sample `--fps` frames per second; each sample passes a quality check (too dark, over-exposed,
     blurred relative to the video) and a failed sample is replaced by the best nearby frame
     (+-4 frames); if none passes the sample is marked invalid and carries no evidence;
  2. the frame model gives lesion / location / type probabilities (cached in frames.npz);
  3. location: HMM over the airway adjacency graph, decoded with Viterbi (anatomy.py);
     lesion and types: centered sliding-window vote (temporal.py);
  4. one row per second, then adjacent seconds with identical labels merged into segments.

Outputs in <out>/<video name>/: segments.txt (human readable), segments.csv, seconds.csv,
samples.csv, stats.json (label-free consistency numbers), contact_sheet.jpg (one frame per
segment, for spot checks), frames.npz (cached model outputs). There is no ground truth: the
results are for qualitative review and consistency statistics only.
"""
import argparse
import csv
import glob
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import paths
from .anatomy import TransitionConfig
from .temporal import consistency_stats, format_segment, label_samples, merge_segments, per_second

THUMB_WIDTH = 192


# ---------------------------------------------------------------- frame quality and sampling

def frame_quality(rgb):
    """rgb uint8 [H, W, 3] -> dict(brightness, saturated, sharpness). Numpy only."""
    gray = rgb.astype(np.float32).mean(axis=2)
    step = max(1, gray.shape[1] // 256)
    g = gray[::step, ::step]
    lap = (g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4 * g[1:-1, 1:-1])
    return dict(brightness=float(g.mean()), saturated=float((g >= 250).mean()), sharpness=float(lap.var()))


def is_usable(q, median_sharpness, dark=20.0, bright=235.0, max_saturated=0.25, blur_ratio=0.35):
    return (dark <= q["brightness"] <= bright and q["saturated"] <= max_saturated
            and q["sharpness"] >= blur_ratio * median_sharpness)


def sample_video(video, fps=2.0, max_seconds=None, long_side=512, offsets=(0, -4, 4)):
    """Read the video once and keep, for every sample time, the frame at that time and its
    neighbours at `offsets` (in frames). Returns times, chosen images, quality, valid mask."""
    import cv2
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise FileNotFoundError(video)
    video_fps = capture.get(cv2.CAP_PROP_FPS)
    n_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = n_frames / video_fps
    if max_seconds:
        duration = min(duration, max_seconds)
    times = np.arange(0, duration - 1e-6, 1.0 / fps)
    centers = np.round(times * video_fps).astype(int)
    wanted = {}
    for k, c in enumerate(centers):
        for o in offsets:
            if 0 <= c + o < n_frames:
                wanted.setdefault(c + o, []).append((k, o))
    candidates = [dict() for _ in times]  # per sample: offset -> (image, quality)
    last = max(wanted) if wanted else -1
    index = 0
    while index <= last:
        if index in wanted:
            ok, frame = capture.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            quality = frame_quality(rgb)
            image = Image.fromarray(rgb)
            image.thumbnail((long_side, long_side))
            for k, o in wanted[index]:
                candidates[k][o] = (image, quality)
        elif not capture.grab():
            break
        index += 1
    capture.release()
    keep = [k for k, c in enumerate(candidates) if 0 in c]
    times, candidates = times[keep], [candidates[k] for k in keep]
    median = float(np.median([c[0][1]["sharpness"] for c in candidates])) if candidates else 0.0
    images, quality, valid, resampled = [], [], [], []
    for c in candidates:
        order = [0] + sorted((o for o in c if o != 0), key=abs)
        usable = [o for o in order if is_usable(c[o][1], median)]
        chosen = usable[0] if usable else 0
        images.append(c[chosen][0]); quality.append(c[chosen][1])
        valid.append(bool(usable)); resampled.append(chosen != 0)
    print(f"{Path(video).name}: {duration:.0f} s at {video_fps:.2f} fps -> {len(times)} samples, "
          f"{sum(resampled)} resampled, {len(valid) - sum(valid)} unusable")
    return dict(times=times, images=images, quality=quality, valid=np.array(valid, bool),
                resampled=np.array(resampled, bool), video_fps=video_fps)


# ---------------------------------------------------------------- model

class FrameModel:
    """The best epoch of a frame_multitask run, for inference only (no dataset staging)."""

    def __init__(self, backbone, project_root=None, dataset_version="frame_multitask_v1", lora_r=16,
                 train_vision_lora=True, run_name=None):
        import torch
        from .data import Collator, load_taxonomy
        from .model import BACKBONES, build_model, download_backbone, load_processor
        spec = BACKBONES[backbone]
        paths.mount_drive()
        root = paths.project_root(project_root)
        self.run_dir = paths.run_dir(root, run_name or f"{dataset_version}_{backbone}_r{lora_r}")
        taxonomy = load_taxonomy(paths.dataset_dir(root, dataset_version))
        self.locations, self.lesion_types = taxonomy["locations"], taxonomy["lesion_types"]
        best = json.loads((self.run_dir / "metrics_validation.json").read_text())["epoch"]
        self.checkpoint = self.run_dir / f"epoch_{best:02d}"
        self.cutoffs = torch.load(self.checkpoint / "state.pt", map_location="cpu", weights_only=False)["cutoffs"]
        model_dir = root / spec.dir
        download_backbone(spec, model_dir)
        self.device = torch.device("cuda:0")
        self.collate = Collator(load_processor(model_dir, spec.max_pixels))
        self.model = build_model(model_dir, len(self.locations), len(self.lesion_types), self.device,
                                 adapter=self.checkpoint, trainable=False, lora_r=lora_r,
                                 train_vision_lora=train_vision_lora).eval()
        print(f"Loaded {self.checkpoint}")

    def predict(self, images, batch=8):
        import torch
        blank = dict(uid="x", lesion=-1, location=-100, types=[-1] * len(self.lesion_types))
        lesion, location, types = [], [], []
        for start in range(0, len(images), batch):
            inputs = self.collate([(image, blank) for image in images[start:start + batch]])[0]
            with torch.inference_mode():
                out = self.model({k: v.to(self.device) for k, v in inputs.items()})
            lesion.append(out["lesion"].sigmoid().float().cpu().numpy())
            location.append(out["location"].softmax(-1).float().cpu().numpy())
            types.append(out["types"].sigmoid().float().cpu().numpy())
        return dict(lesion=np.concatenate(lesion), location=np.concatenate(location),
                    types=np.concatenate(types))


def thumbnails(images, width=THUMB_WIDTH):
    out = []
    for image in images:
        h = max(1, round(image.height * width / image.width))
        out.append(np.asarray(image.convert("RGB").resize((width, h))))
    return np.stack(out)


def save_frames(path, sampled, pred, model):
    np.savez_compressed(
        path, times=sampled["times"], valid=sampled["valid"], resampled=sampled["resampled"],
        brightness=[q["brightness"] for q in sampled["quality"]],
        saturated=[q["saturated"] for q in sampled["quality"]],
        sharpness=[q["sharpness"] for q in sampled["quality"]],
        lesion=pred["lesion"], location=pred["location"], types=pred["types"],
        thumbs=thumbnails(sampled["images"]),
        meta=json.dumps(dict(locations=model.locations, lesion_types=model.lesion_types,
                             cutoffs=model.cutoffs, checkpoint=str(model.checkpoint))))


def load_frames(path):
    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data["meta"]))
    return {k: data[k] for k in data.files if k != "meta"} | meta


# ---------------------------------------------------------------- decoding and outputs

def decode(frames, fps, transition, temperature, start, vote_seconds, vote_fraction):
    locations, lesion_types, cutoffs = frames["locations"], frames["lesion_types"], frames["cutoffs"]
    pred = dict(lesion=frames["lesion"], location=frames["location"], types=frames["types"])
    valid = frames["valid"]
    labels = label_samples(pred, valid, 1.0 / fps, locations, lesion_types, cutoffs, transition,
                           temperature, start, vote_seconds, vote_fraction)
    rows = per_second(frames["times"], valid, pred, labels, locations, lesion_types)
    segments = merge_segments(rows)
    stats = consistency_stats(valid, pred, labels, rows, segments, locations, cutoffs["lesion"]["f1"])
    return labels, rows, segments, stats


def _write_csv(path, rows, columns):
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for r in rows:
            writer.writerow([";".join(r[c]) if isinstance(r[c], list) else
                             (f"{r[c]:.4f}" if isinstance(r[c], float) else r[c]) for c in columns])


def contact_sheet(path, frames, segments, columns=6):
    """One frame per segment (the middle sample) with its label, for spot checks."""
    thumbs, times = frames["thumbs"], frames["times"]
    th, tw = thumbs.shape[1], thumbs.shape[2]
    caption = 44
    rows = math.ceil(len(segments) / columns)
    sheet = Image.new("RGB", (columns * tw, max(1, rows) * (th + caption)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, seg in enumerate(segments):
        middle = (seg["start"] + seg["end"] + 1) / 2
        k = int(np.argmin(np.abs(times - middle)))
        x, y = (i % columns) * tw, (i // columns) * (th + caption)
        sheet.paste(Image.fromarray(thumbs[k]), (x, y))
        color = {"LESION": "red", "review": "darkorange"}.get(seg["lesion_flag"], "black")
        span = f"{seg['start']}-{seg['end']}s" if seg["end"] > seg["start"] else f"{seg['start']}s"
        draw.text((x + 3, y + th + 2), f"{span} {seg['location']}", fill="black")
        draw.text((x + 3, y + th + 15), f"{seg['location_conf']:.2f} {seg['lesion_flag']}", fill=color)
        if seg["types"]:
            draw.text((x + 3, y + th + 28), ",".join(seg["types"])[:32], fill=color)
    sheet.save(path, quality=90)


def write_outputs(out_dir, name, frames, labels, rows, segments, stats, settings):
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"# {name} | {len(rows)} s | {len(segments)} segments", f"# route: {stats['route']}",
             "#     time | lesion          | location                       | lesion types"]
    lines += [format_segment(s) for s in segments]
    (out_dir / "segments.txt").write_text("\n".join(lines) + "\n")
    _write_csv(out_dir / "segments.csv", segments,
               ["start", "end", "seconds", "location", "location_conf", "lesion_prob", "lesion_flag",
                "types", "n_valid", "n_fixed"])
    _write_csv(out_dir / "seconds.csv", rows,
               ["second", "location", "location_conf", "raw_location", "n_fixed", "lesion_prob",
                "lesion_flag", "types", "n_samples", "n_valid"])
    locations, lesion_types = frames["locations"], frames["lesion_types"]
    samples = [dict(time=float(t), valid=int(v), resampled=int(r), sharpness=float(s),
                    raw_location=locations[a], raw_conf=float(frames["location"][k, a]),
                    location=locations[labels["location"][k]], location_conf=float(labels["location_conf"][k]),
                    lesion_prob=float(frames["lesion"][k]), lesion_level=int(labels["lesion_level"][k]),
                    types=[n for i, n in enumerate(lesion_types) if labels["types"][k, i]])
               for k, (t, v, r, s, a) in enumerate(zip(frames["times"], frames["valid"], frames["resampled"],
                                                       frames["sharpness"], labels["raw_location"]))]
    _write_csv(out_dir / "samples.csv", samples, list(samples[0]))
    (out_dir / "stats.json").write_text(json.dumps(dict(stats=stats, settings=settings), indent=1))
    contact_sheet(out_dir / "contact_sheet.jpg", frames, segments)


def expand_videos(patterns):
    videos = []
    for p in patterns:
        found = sorted(glob.glob(p))
        videos += found if found else [p]
    return [Path(v) for v in videos]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos", nargs="+", required=True, help="video files or glob patterns")
    parser.add_argument("--backbone", default="qwen3-vl-8b")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--dataset-version", default="frame_multitask_v1")
    parser.add_argument("--run-name", help="default: <dataset_version>_<backbone>_r<lora_r>")
    parser.add_argument("--project-root")
    parser.add_argument("--out", help="default: <project root>/runs/video_labels/<run name>")
    parser.add_argument("--fps", type=float, default=2.0, help="samples per second")
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--decode-only", action="store_true", help="reuse frames.npz, no GPU")
    parser.add_argument("--dwell", type=float, default=3.0, help="expected seconds at one location")
    parser.add_argument("--two-hop-share", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=1.5)
    parser.add_argument("--start", choices=("any", "top"), default="any")
    parser.add_argument("--vote-seconds", type=float, default=3.0)
    parser.add_argument("--vote-fraction", type=float, default=0.5)
    args = parser.parse_args(argv)

    run_name = args.run_name or f"{args.dataset_version}_{args.backbone}_r{args.lora_r}"
    out_root = Path(args.out) if args.out else paths.project_root(args.project_root) / "runs/video_labels" / run_name
    transition = TransitionConfig(step_seconds=1.0 / args.fps, dwell_seconds=args.dwell,
                                  two_hop_share=args.two_hop_share)
    settings = dict(fps=args.fps, transition=asdict(transition), temperature=args.temperature,
                    start=args.start, vote_seconds=args.vote_seconds, vote_fraction=args.vote_fraction)
    model = None
    summary = {}
    for video in expand_videos(args.videos):
        out_dir = out_root / video.stem
        cache = out_dir / "frames.npz"
        if not args.decode_only and not cache.is_file():
            if model is None:
                model = FrameModel(args.backbone, args.project_root, args.dataset_version, args.lora_r,
                                   run_name=args.run_name)
            sampled = sample_video(video, args.fps, args.max_seconds)
            pred = model.predict(sampled["images"], args.batch)
            out_dir.mkdir(parents=True, exist_ok=True)
            save_frames(cache, sampled, pred, model)
        if not cache.is_file():
            print(f"{video.name}: no cached predictions, skipped (run without --decode-only)")
            continue
        frames = load_frames(cache)
        labels, rows, segments, stats = decode(frames, args.fps, transition, args.temperature, args.start,
                                               args.vote_seconds, args.vote_fraction)
        write_outputs(out_dir, video.stem, frames, labels, rows, segments, stats, settings)
        print((out_dir / "segments.txt").read_text())
        summary[video.stem] = {k: v for k, v in stats.items() if k != "time_per_location"}
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "summary.json").write_text(json.dumps(dict(settings=settings, videos=summary), indent=1))
    print("Saved to", out_root)


if __name__ == "__main__":
    main()
