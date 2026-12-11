"""Label whole WLB videos: frame model + airway-anatomy constraints + temporal smoothing.

    # frame predictions (GPU) + temporal decoding (CPU), for every video
    python -m frame_multitask.video_label --videos "/path/to/videos/*.mp4" --fps 4 --crop auto --tta light

    # re-run only the decoding with other parameters (CPU, reuses the cached frame predictions)
    python -m frame_multitask.video_label --videos ... --decode-only --dwell 4 --window 3

Pipeline per video:
  1. field-of-view crop (`--crop auto`): the endoscope image is cut out of the black frame and
     on-screen text around it, so frames look like the cropped training images;
  2. sample `--fps` frames per second; each sample passes a quality check (too dark, over-exposed,
     blurred relative to the video) and a failed sample is replaced by the best nearby frame
     (+-4 frames); if none passes it is marked unusable and carries no evidence;
  3. the frame model (or several runs, averaged) gives lesion / location / type probabilities,
     optionally averaged over test-time augmentation views (`--tta light`); cached in frames.npz;
  4. location: HMM over the airway adjacency graph, decoded with Viterbi (anatomy.py);
     lesion, types and the review suggestion: sliding-window smoothing (temporal.py);
  5. one row per second, then adjacent seconds with identical labels merged into segments.

Outputs in <out>/<video name>/: segments.txt (human readable), segments.csv / segments.json
(the review app reads the json), seconds.csv, samples.csv, stats.json (label-free consistency
numbers), contact_sheet.jpg (one frame per segment), frames.npz (cached model outputs).
There is no ground truth: results are for review, consistency statistics and spot checks only.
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
FORMAT_VERSION = 2


# ---------------------------------------------------------------- frame quality, crop, sampling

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


def field_of_view(frames_rgb, threshold=18, min_fraction=0.25, pad=0.01):
    """Bounding box (x0, y0, x1, y1) of the endoscope image in a video.

    Uses the per-pixel median over a few frames: the endoscope field is bright, the surrounding
    frame is black, and on-screen text covers only a small share of a row or column, so rows and
    columns are kept when at least `min_fraction` of them is bright."""
    stack = np.stack([f.max(axis=2) for f in frames_rgb]).astype(np.float32)
    bright = np.median(stack, axis=0) > threshold
    h, w = bright.shape
    cols = np.flatnonzero(bright.mean(axis=0) >= min_fraction)
    rows = np.flatnonzero(bright.mean(axis=1) >= min_fraction)
    if len(cols) < w * 0.2 or len(rows) < h * 0.2:
        return (0, 0, w, h)
    px, py = int(pad * w), int(pad * h)
    return (int(max(0, cols[0] - px)), int(max(0, rows[0] - py)),
            int(min(w, cols[-1] + 1 + px)), int(min(h, rows[-1] + 1 + py)))


def detect_crop(video, n=24):
    import cv2
    capture = cv2.VideoCapture(str(video))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in np.linspace(0, max(total - 1, 0), n).astype(int):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = capture.read()
        if ok:
            small = cv2.resize(frame, (max(1, frame.shape[1] // 4), max(1, frame.shape[0] // 4)),
                               interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    capture.release()
    if not frames:
        return None
    x0, y0, x1, y1 = field_of_view(frames)
    h, w = frames[0].shape[:2]
    if (x0, y0, x1, y1) == (0, 0, w, h):
        return None
    return (x0 * 4, y0 * 4, x1 * 4, y1 * 4)


def sample_video(video, fps=2.0, max_seconds=None, long_side=512, offsets=(0, -4, 4), crop=None):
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
    candidates = [dict() for _ in times]  # per sample: offset -> (image, quality, frame index)
    last = max(wanted) if wanted else -1
    index = 0
    while index <= last:
        if index in wanted:
            ok, frame = capture.read()
            if not ok:
                break
            if crop is not None:
                x0, y0, x1, y1 = crop
                frame = frame[y0:y1, x0:x1]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            quality = frame_quality(rgb)
            image = Image.fromarray(rgb)
            image.thumbnail((long_side, long_side))
            for k, o in wanted[index]:
                candidates[k][o] = (image, quality, index)
        elif not capture.grab():
            break
        index += 1
    capture.release()
    keep = [k for k, c in enumerate(candidates) if 0 in c]
    times, candidates = times[keep], [candidates[k] for k in keep]
    median = float(np.median([c[0][1]["sharpness"] for c in candidates])) if candidates else 0.0
    images, quality, valid, resampled, frame_index = [], [], [], [], []
    for c in candidates:
        order = [0] + sorted((o for o in c if o != 0), key=abs)
        usable = [o for o in order if is_usable(c[o][1], median)]
        chosen = usable[0] if usable else 0
        images.append(c[chosen][0]); quality.append(c[chosen][1]); frame_index.append(c[chosen][2])
        valid.append(bool(usable)); resampled.append(chosen != 0)
    print(f"{Path(video).name}: {duration:.0f} s at {video_fps:.2f} fps -> {len(times)} samples, "
          f"{sum(resampled)} resampled, {len(valid) - sum(valid)} unusable, crop {crop}")
    return dict(times=times, images=images, quality=quality, valid=np.array(valid, bool),
                resampled=np.array(resampled, bool), frame_index=np.array(frame_index, int),
                video_fps=video_fps, crop=crop)


# ---------------------------------------------------------------- test-time augmentation

def _zoom(image, f=0.88):
    w, h = image.size
    dx, dy = int(w * (1 - f) / 2), int(h * (1 - f) / 2)
    return image.crop((dx, dy, w - dx, h - dy)).resize((w, h), Image.BICUBIC)


def tta_views(mode):
    """(name, function, use_for_location). No flip for location: it swaps left and right."""
    from PIL import ImageOps
    if mode not in ("none", "light", "full"):
        raise ValueError(mode)
    views = [("orig", lambda im: im, True)]
    if mode in ("light", "full"):
        views += [("zoom", _zoom, True), ("hflip", ImageOps.mirror, False)]
    if mode == "full":
        views += [("rot+", lambda im: im.rotate(8, resample=Image.BICUBIC), True),
                  ("rot-", lambda im: im.rotate(-8, resample=Image.BICUBIC), True)]
    return views


def combine_views(per_view, views):
    """Average probabilities over views; location only over views that keep left/right."""
    loc_views = [p for p, (_, _, keep) in zip(per_view, views) if keep]
    return dict(lesion=np.mean([p["lesion"] for p in per_view], axis=0),
                types=np.mean([p["types"] for p in per_view], axis=0),
                location=np.mean([p["location"] for p in loc_views], axis=0))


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

    def predict(self, images, batch=8, tta="none"):
        views = tta_views(tta)
        return combine_views([self.predict_plain([f(im) for im in images], batch) for _, f, _ in views], views)

    def predict_plain(self, images, batch=8):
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
    h = min(t.shape[0] for t in out)
    return np.stack([t[:h] for t in out])


def save_frames(path, sampled, pred, meta):
    np.savez_compressed(
        path, times=sampled["times"], valid=sampled["valid"], resampled=sampled["resampled"],
        frame_index=sampled["frame_index"],
        brightness=[q["brightness"] for q in sampled["quality"]],
        saturated=[q["saturated"] for q in sampled["quality"]],
        sharpness=[q["sharpness"] for q in sampled["quality"]],
        lesion=pred["lesion"], location=pred["location"], types=pred["types"],
        thumbs=thumbnails(sampled["images"]), meta=json.dumps(meta))


def load_frames(path):
    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data["meta"]))
    frames = {k: data[k] for k in data.files if k != "meta"} | meta
    if "frame_index" not in frames:  # caches written before format 2
        frames["frame_index"] = np.round(frames["times"] * frames.get("video_fps", 30)).astype(int)
    return frames


# ---------------------------------------------------------------- decoding and outputs

def decode(frames, transition, temperature=1.5, start="any", window=2.0, mode="mean", vote_fraction=0.5,
           cutoffs=None):
    locations, lesion_types = frames["locations"], frames["lesion_types"]
    cutoffs = cutoffs or frames["cutoffs"]
    pred = dict(lesion=frames["lesion"], location=frames["location"], types=frames["types"])
    valid = frames["valid"]
    labels = label_samples(pred, valid, transition.step_seconds, locations, lesion_types, cutoffs, transition,
                           temperature, start, window, mode, vote_fraction)
    rows = per_second(frames["times"], valid, pred, labels, locations, lesion_types)
    segments = merge_segments(rows)
    stats = consistency_stats(valid, pred, labels, rows, segments, locations, cutoffs["lesion"]["precision"])
    return labels, rows, segments, stats


def _cell(value):
    if isinstance(value, list):
        return ";".join(value)
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.4f}"
    return value


def _write_csv(path, rows, columns):
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for r in rows:
            writer.writerow([_cell(r[c]) for c in columns])


SEGMENT_COLUMNS = ["start", "end", "seconds", "location", "location_conf", "lesion", "lesion_prob",
                   "lesion_max", "review", "review_reason", "types", "n_valid", "n_fixed"]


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
        color = "red" if seg["lesion"] == "yes" else "darkorange" if seg["review"] == "yes" else "black"
        span = f"{seg['start']}-{seg['end']}s" if seg["end"] > seg["start"] else f"{seg['start']}s"
        draw.text((x + 3, y + th + 2), f"{span} {seg['location']}", fill="black")
        draw.text((x + 3, y + th + 15), f"{seg['location_conf']:.2f} lesion {seg['lesion']}"
                  + (" review" if seg["review"] == "yes" else ""), fill=color)
        if seg["types"]:
            draw.text((x + 3, y + th + 28), ",".join(seg["types"])[:32], fill=color)
    sheet.save(path, quality=90)


def write_outputs(out_dir, name, frames, labels, rows, segments, stats, settings):
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"# {name} | {len(rows)} s | {len(segments)} segments", f"# route: {stats['route']}",
             "#     time | location                       | lesion          | lesion types                 | review"]
    lines += [format_segment(s) for s in segments]
    (out_dir / "segments.txt").write_text("\n".join(lines) + "\n")
    _write_csv(out_dir / "segments.csv", segments, SEGMENT_COLUMNS)
    (out_dir / "segments.json").write_text(json.dumps(dict(
        format=FORMAT_VERSION, video=name, settings=settings, locations=list(frames["locations"]),
        lesion_types=list(frames["lesion_types"]), segments=segments), indent=1))
    _write_csv(out_dir / "seconds.csv", rows,
               ["second", "location", "location_conf", "raw_location", "n_fixed", "lesion", "lesion_prob",
                "lesion_max", "review", "review_reason", "types", "n_samples", "n_valid"])
    locations, lesion_types = frames["locations"], frames["lesion_types"]
    samples = [dict(time=float(t), frame=int(fi), valid=int(v), resampled=int(r), sharpness=float(s),
                    raw_location=locations[a], raw_conf=float(frames["location"][k, a]),
                    location=locations[labels["location"][k]], location_conf=float(labels["location_conf"][k]),
                    lesion_prob=float(frames["lesion"][k]), lesion_level=int(labels["lesion_level"][k]),
                    types=[n for i, n in enumerate(lesion_types) if labels["types"][k, i]])
               for k, (t, fi, v, r, s, a) in enumerate(zip(frames["times"], frames["frame_index"], frames["valid"],
                                                           frames["resampled"], frames["sharpness"],
                                                           labels["raw_location"]))]
    _write_csv(out_dir / "samples.csv", samples, list(samples[0]))
    (out_dir / "stats.json").write_text(json.dumps(dict(stats=stats, settings=settings), indent=1))
    contact_sheet(out_dir / "contact_sheet.jpg", frames, segments)


def expand_videos(patterns):
    videos = []
    for p in patterns:
        found = sorted(glob.glob(p))
        videos += found if found else [p]
    return [Path(v) for v in videos]


def infer_video(video, models, fps, max_seconds=None, batch=8, tta="none", crop="auto"):
    box = detect_crop(video) if crop == "auto" else None
    sampled = sample_video(video, fps, max_seconds, crop=box)
    preds = [m.predict(sampled["images"], batch, tta) for m in models]
    pred = {k: np.mean([p[k] for p in preds], axis=0) for k in preds[0]}
    return sampled, pred


def _free_gpu():
    import gc
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass


def run_inference(videos, specs, out_root, inference, args):
    """Predict every video whose cache is missing or stale.

    Models are loaded one at a time (8B + 3B do not fit together on a 24 GB GPU): each
    extra model writes out_dir/partial_<i>.npz, and the last one averages them into frames.npz.
    Partials are reused on a rerun, so an interrupted ensemble run resumes where it stopped.
    """
    def stale(path, partial=False):
        if not path.is_file():
            return True
        meta = load_frames_partial(path)[1] if partial else load_frames(path)
        return meta.get("inference") != inference

    pending = [v for v in videos if stale(out_root / v.stem / "frames.npz")]
    if not pending:
        return
    last = len(specs) - 1
    for i, (backbone, run) in enumerate(specs):
        todo = [v for v in pending if i == last or stale(out_root / v.stem / f"partial_{i}.npz", partial=True)]
        model = None
        for video in todo:
            out_dir = out_root / video.stem
            out_dir.mkdir(parents=True, exist_ok=True)
            if model is None:
                model = FrameModel(backbone, args.project_root, args.dataset_version, args.lora_r, run_name=run)
            sampled, pred = infer_video(video, [model], args.fps, args.max_seconds, args.batch, args.tta, args.crop)
            info = dict(locations=model.locations, lesion_types=model.lesion_types, cutoffs=model.cutoffs,
                        checkpoint=str(model.checkpoint), inference=inference)
            if i < last:
                np.savez_compressed(out_dir / f"partial_{i}.npz", lesion=pred["lesion"], location=pred["location"],
                                    types=pred["types"], meta=json.dumps(info))
                print(f"{video.name}: model {i + 1}/{len(specs)} done")
                continue
            parts = [load_frames_partial(out_dir / f"partial_{j}.npz") for j in range(last)]
            infos = [p[1] for p in parts] + [info]
            preds = [p[0] for p in parts] + [pred]
            pred = {k: np.mean([p[k] for p in preds], axis=0) for k in pred}
            meta = dict(locations=infos[0]["locations"], lesion_types=infos[0]["lesion_types"],
                        cutoffs=infos[0]["cutoffs"], checkpoints=[x["checkpoint"] for x in infos],
                        inference=inference, crop=sampled["crop"], video=str(video),
                        video_fps=sampled["video_fps"])
            save_frames(out_dir / "frames.npz", sampled, pred, meta)
            for j in range(last):
                (out_dir / f"partial_{j}.npz").unlink(missing_ok=True)
            print(f"{video.name}: predictions saved")
        del model
        _free_gpu()


def load_frames_partial(path):
    data = np.load(path, allow_pickle=False)
    return {k: data[k] for k in ("lesion", "location", "types")}, json.loads(str(data["meta"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos", nargs="+", required=True, help="video files or glob patterns")
    parser.add_argument("--backbone", default="qwen3-vl-8b")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--dataset-version", default="frame_multitask_v1")
    parser.add_argument("--run-name", help="default: <dataset_version>_<backbone>_r<lora_r>")
    parser.add_argument("--ensemble", nargs="*", default=[],
                        help="extra runs as backbone:run_name, averaged with the main run")
    parser.add_argument("--cutoffs", help="json with lesion / types thresholds calibrated for this setting")
    parser.add_argument("--project-root")
    parser.add_argument("--out", help="default: <project root>/runs/video_labels/<run name>")
    parser.add_argument("--fps", type=float, default=4.0, help="samples per second")
    parser.add_argument("--crop", choices=("auto", "none"), default="auto")
    parser.add_argument("--tta", choices=("none", "light", "full"), default="light")
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--decode-only", action="store_true", help="reuse frames.npz, no GPU")
    parser.add_argument("--dwell", type=float, default=3.0, help="expected seconds at one location")
    parser.add_argument("--two-hop-share", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=1.5)
    parser.add_argument("--start", choices=("any", "top"), default="any")
    parser.add_argument("--window", type=float, default=2.0, help="lesion smoothing window, seconds")
    parser.add_argument("--mode", choices=("mean", "vote"), default="mean")
    parser.add_argument("--vote-fraction", type=float, default=0.5)
    args = parser.parse_args(argv)

    run_name = args.run_name or f"{args.dataset_version}_{args.backbone}_r{args.lora_r}"
    out_root = Path(args.out) if args.out else paths.project_root(args.project_root) / "runs/video_labels" / run_name
    inference = dict(fps=args.fps, crop=args.crop, tta=args.tta, runs=[run_name] + list(args.ensemble))
    cutoffs = json.loads(Path(args.cutoffs).read_text()) if args.cutoffs else None
    videos = expand_videos(args.videos)
    if not args.decode_only:
        specs = [(args.backbone, run_name)] + [tuple(e.split(":", 1)) for e in args.ensemble]
        run_inference(videos, specs, out_root, inference, args)
    summary, settings = {}, {}
    for video in videos:
        out_dir = out_root / video.stem
        cache = out_dir / "frames.npz"
        if not cache.is_file():
            print(f"{video.name}: no cached predictions, skipped (run without --decode-only)")
            continue
        frames = load_frames(cache)
        step = 1.0 / frames.get("inference", {}).get("fps", args.fps)
        transition = TransitionConfig(step_seconds=step, dwell_seconds=args.dwell, two_hop_share=args.two_hop_share)
        settings = dict(inference=frames.get("inference"), transition=asdict(transition),
                        temperature=args.temperature, start=args.start, window=args.window, mode=args.mode,
                        vote_fraction=args.vote_fraction, cutoffs=args.cutoffs)
        labels, rows, segments, stats = decode(frames, transition, args.temperature, args.start, args.window,
                                               args.mode, args.vote_fraction, cutoffs)
        write_outputs(out_dir, video.stem, frames, labels, rows, segments, stats,
                      settings | dict(crop=frames.get("crop"), video=frames.get("video", str(video)),
                                      video_fps=frames.get("video_fps")))
        print((out_dir / "segments.txt").read_text())
        summary[video.stem] = {k: v for k, v in stats.items() if k != "time_per_location"}
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "summary.json").write_text(json.dumps(dict(settings=settings, videos=summary), indent=1))
    print("Saved to", out_root)


if __name__ == "__main__":
    main()
