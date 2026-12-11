import json
from types import SimpleNamespace

import numpy as np
import pytest

from frame_multitask.anatomy import TransitionConfig
from frame_multitask.taxonomy import LESION_TYPES, LOCATIONS
from frame_multitask.video_label import decode, frame_quality, load_frames, save_frames, write_outputs


def _video(path, seconds=6, fps=10):
    cv2 = pytest.importorskip("cv2")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    rng = np.random.default_rng(0)
    for i in range(seconds * fps):
        frame = rng.integers(40, 200, (48, 64, 3), dtype=np.uint8)
        if i == 25:
            frame[:] = 0  # one dark frame at 2.5 s: must be resampled from a neighbour
        writer.write(frame)
    writer.release()


def test_frame_quality_flags_dark_and_flat():
    dark = frame_quality(np.zeros((32, 32, 3), np.uint8))
    assert dark["brightness"] == 0 and dark["sharpness"] == 0


def test_end_to_end_without_model(tmp_path):
    from frame_multitask.video_label import sample_video
    video = tmp_path / "clip.mp4"
    _video(video)
    sampled = sample_video(video, fps=2)
    n = len(sampled["times"])
    assert n == 12 and sampled["valid"].all() and sampled["resampled"][5]
    names = ["trachea"] * 6 + ["main_carina"] * 5 + ["left_upper_lobe"]  # last frame is impossible
    loc = np.full((n, len(LOCATIONS)), 0.01)
    for t, name in enumerate(names):
        loc[t, LOCATIONS.index(name)] = 0.9
    pred = dict(lesion=np.linspace(0, 1, n), location=loc / loc.sum(1, keepdims=True),
                types=np.zeros((n, len(LESION_TYPES))))
    cut = dict(lesion=dict(f1=0.5, precision=0.8), location=0.5,
               types={t: dict(f1=0.5, precision=0.8) for t in LESION_TYPES})
    model = SimpleNamespace(locations=list(LOCATIONS), lesion_types=list(LESION_TYPES), cutoffs=cut,
                            checkpoint="epoch_05")
    save_frames(tmp_path / "frames.npz", sampled, pred, model)
    frames = load_frames(tmp_path / "frames.npz")
    labels, rows, segments, stats = decode(frames, 2, TransitionConfig(step_seconds=0.5), 1.5, "any", 1.0, 0.5)
    assert len(rows) == 6
    assert "left_upper_lobe" not in [r["location"] for r in rows]  # one frame cannot jump 3 hops
    assert stats["raw_impossible_jumps"] == 1
    write_outputs(tmp_path / "out", "clip", frames, labels, rows, segments, stats, {})
    text = (tmp_path / "out/segments.txt").read_text()
    assert "trachea" in text and (tmp_path / "out/contact_sheet.jpg").is_file()
    assert json.loads((tmp_path / "out/stats.json").read_text())["stats"]["seconds"] == 6
