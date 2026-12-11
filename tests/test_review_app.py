import json

import numpy as np
import pytest

from frame_multitask.review_app import (export_range, load_segments, merge_identical, merge_rows, normalize_row,
                                        save_segments, split_row, timeline_image, validate)
from frame_multitask.taxonomy import LOCATIONS


def _rows():
    segs = [dict(start=0, end=3, location="trachea", lesion="no", review="no", types=[], review_reason=[],
                 location_conf=0.9, lesion_prob=0.1),
            dict(start=4, end=5, location="trachea", lesion="no", review="no", types=[], review_reason=[],
                 location_conf=0.7, lesion_prob=0.2),
            dict(start=6, end=6, location="main_carina", lesion="yes", review="yes", types=["tumor_suspicious"],
                 review_reason=["lesion"], location_conf=0.8, lesion_prob=0.9)]
    return [normalize_row(s) for s in segs]


def test_merge_split_and_validate():
    rows = _rows()
    assert validate(rows, LOCATIONS) == []
    merged = merge_identical(rows)
    assert [(r["start"], r["end"]) for r in merged] == [(0, 5), (6, 6)]
    assert merged[0]["location_conf"] == pytest.approx((0.9 * 4 + 0.7 * 2) / 6, abs=1e-3)
    both = merge_rows(rows, 1, 2)
    assert both[1]["lesion"] == "yes" and both[1]["location"] == "trachea" and both[1]["types"] == "tumor_suspicious"
    split = split_row(rows, 0, 2)
    assert [(r["start"], r["end"]) for r in split[:2]] == [(0, 1), (2, 3)]
    with pytest.raises(ValueError):
        split_row(rows, 0, 0)
    bad = [dict(rows[0], location="nowhere"), dict(rows[1], start=7, end=8)]
    assert len(validate(bad, LOCATIONS)) == 2


def test_save_and_reload(tmp_path):
    (tmp_path / "segments.json").write_text(json.dumps(dict(format=2, segments=_rows(), settings={})))
    rows, meta, reviewed = load_segments(tmp_path)
    assert not reviewed
    rows[0]["note"] = "checked by hand"
    save_segments(tmp_path, rows, {k: v for k, v in meta.items() if k != "segments"})
    rows2, _, reviewed = load_segments(tmp_path)
    assert reviewed and rows2[0]["note"] == "checked by hand"
    assert timeline_image(rows2).size[0] > 100


def test_export_range(tmp_path):
    cv2 = pytest.importorskip("cv2")
    video = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    rng = np.random.default_rng(0)
    for _ in range(60):
        writer.write(rng.integers(40, 200, (48, 64, 3), dtype=np.uint8))
    writer.release()
    meta = dict(settings=dict(crop=[8, 4, 56, 44]))
    folder, info = export_range(video, _rows(), meta, 1, 3, tmp_path / "exports", fps_out=5)
    images = sorted((folder / "images").glob("*.jpg"))
    assert info["frames_read"] == 15 and len(images) == info["frames_kept"] > 0
    from PIL import Image
    assert Image.open(images[0]).size == (48, 40)
    assert json.loads((folder / "meta.json").read_text())["labels"][0]["location"] == "trachea"


def test_app_builds(tmp_path):
    pytest.importorskip("gradio")
    from frame_multitask.review_app import build_app
    (tmp_path / "clip").mkdir()
    (tmp_path / "clip" / "segments.json").write_text(json.dumps(dict(format=2, segments=_rows(), settings={})))
    assert build_app(tmp_path) is not None
