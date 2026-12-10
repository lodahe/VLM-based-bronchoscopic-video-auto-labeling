"""Run the trained frame model on a video at 1 frame per second (no ground truth; sanity check only).

    python -m frame_multitask.video_preview --backbone qwen2.5-vl-3b --video /path/to/case.mp4 --seconds 30

Per sampled second it prints the lesion probability with a flag (LESION at the high-precision
threshold, "review" at the best-F1 threshold), the top location and the lesion types that pass
their high-precision thresholds. This is the frame-level building block of the video labeling app;
segmenting the video into labeled runs is done at the application level.
"""
import argparse
import json

import torch
from PIL import Image

from .train import Context, add_config_args, config_from_args


def sample_frames(video, seconds, long_side=512):
    import cv2
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frames = []
    for second in range(seconds):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(second * fps))
        ok, frame = capture.read()
        if not ok:
            break
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        image.thumbnail((long_side, long_side))
        frames.append((second, image))
    capture.release()
    return frames


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--video", required=True)
    parser.add_argument("--seconds", type=int, default=30)
    args = parser.parse_args(argv)
    ctx = Context(config_from_args(args))
    best = ctx.run_dir / f"epoch_{json.loads((ctx.run_dir / 'metrics_validation.json').read_text())['epoch']:02d}"
    cutoffs = torch.load(best / "state.pt", map_location="cpu", weights_only=False)["cutoffs"]
    model = ctx.build_model(best, trainable=False).eval()
    types, locations = ctx.lesion_types, ctx.locations

    frames = sample_frames(args.video, args.seconds)
    blank = dict(uid="x", lesion=-1, location=-100, types=[-1] * len(types))
    inputs = ctx.collate([(image, blank) for _, image in frames])[0]
    with torch.inference_mode():
        out = model({k: v.to(ctx.device) for k, v in inputs.items()})
    lesion, location, type_prob = out["lesion"].sigmoid().cpu(), out["location"].softmax(-1).cpu(), out["types"].sigmoid().cpu()
    for (second, _), l, loc, t in zip(frames, lesion, location, type_prob):
        found = [n for i, n in enumerate(types) if t[i] >= cutoffs["types"][n]["precision"]]
        flag = "LESION" if l >= cutoffs["lesion"]["precision"] else ("review" if l >= cutoffs["lesion"]["f1"] else "-")
        print(f"{second:3d}s | lesion {l:.2f} {flag:6s} | {locations[int(loc.argmax())]:24s} {loc.max():.2f} | "
              f"{', '.join(found) or '-'}")


if __name__ == "__main__":
    main()
