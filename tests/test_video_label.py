import json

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


def test_field_of_view_finds_the_bright_box():
    from frame_multitask.video_label import field_of_view
    frame = np.zeros((100, 200, 3), np.uint8)
    frame[10:90, 60:150] = 120
    frame[2:6, 2:40] = 255  # on-screen text
    x0, y0, x1, y1 = field_of_view([frame] * 3, pad=0)
    assert (x0, y0, x1, y1) == (60, 10, 150, 90)


def test_tta_location_ignores_flip():
    from frame_multitask.video_label import combine_views, tta_views
    views = tta_views("light")
    per_view = [dict(lesion=np.array([v]), types=np.array([[v]]), location=np.array([[v, 1 - v]]))
                for v in (0.2, 0.4, 0.9)]
    out = combine_views(per_view, views)
    assert np.isclose(out["lesion"][0], 0.5) and np.isclose(out["location"][0, 0], 0.3)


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
    meta = dict(locations=list(LOCATIONS), lesion_types=list(LESION_TYPES), cutoffs=cut,
                inference=dict(fps=2, crop="none", tta="none", runs=["x"]))
    save_frames(tmp_path / "frames.npz", sampled, pred, meta)
    frames = load_frames(tmp_path / "frames.npz")
    labels, rows, segments, stats = decode(frames, TransitionConfig(step_seconds=0.5), window=1.0)
    assert len(rows) == 6
    assert "left_upper_lobe" not in [r["location"] for r in rows]  # one frame cannot jump 3 hops
    assert stats["raw_impossible_jumps"] == 1
    write_outputs(tmp_path / "out", "clip", frames, labels, rows, segments, stats, {})
    text = (tmp_path / "out/segments.txt").read_text()
    assert "trachea" in text and (tmp_path / "out/contact_sheet.jpg").is_file()
    assert json.loads((tmp_path / "out/stats.json").read_text())["stats"]["seconds"] == 6


def test_ensemble_loads_one_model_at_a_time(tmp_path, monkeypatch):
    import frame_multitask.video_label as vl
    video = tmp_path / "clip.mp4"
    _video(video, seconds=3)
    alive, loaded = [], []
    cut = dict(lesion=dict(f1=0.5, precision=0.8), location=0.5,
               types={t: dict(f1=0.5, precision=0.8) for t in LESION_TYPES})

    class FakeModel:
        def __init__(self, backbone, *args, run_name=None, **kwargs):
            assert not alive, "two models on the GPU at once"
            alive.append(self)
            loaded.append(backbone)
            self.value = 0.2 if backbone == "a" else 0.6
            self.locations, self.lesion_types, self.cutoffs = list(LOCATIONS), list(LESION_TYPES), cut
            self.checkpoint = tmp_path / backbone

        def predict(self, images, batch=8, tta="none"):
            n = len(images)
            loc = np.full((n, len(LOCATIONS)), 1.0 / len(LOCATIONS))
            return dict(lesion=np.full(n, self.value), location=loc, types=np.zeros((n, len(LESION_TYPES))))

        def __del__(self):
            pass

    real_free = vl._free_gpu
    monkeypatch.setattr(vl, "FrameModel", FakeModel)
    monkeypatch.setattr(vl, "_free_gpu", lambda: (alive.clear(), real_free()))
    out = tmp_path / "labels"
    vl.main(["--videos", str(video), "--backbone", "a", "--run-name", "ra", "--ensemble", "b:rb",
             "--out", str(out), "--fps", "2", "--crop", "none", "--tta", "none"])
    frames = load_frames(out / "clip/frames.npz")
    assert loaded == ["a", "b"] and np.allclose(frames["lesion"], 0.4)
    assert not list((out / "clip").glob("partial_*.npz"))
    assert (out / "clip/segments.json").is_file() and (out / "summary.json").is_file()
    # rerun: cache is fresh, no model is loaded
    loaded.clear()
    vl.main(["--videos", str(video), "--backbone", "a", "--run-name", "ra", "--ensemble", "b:rb",
             "--out", str(out), "--fps", "2", "--crop", "none", "--tta", "none"])
    assert loaded == []
