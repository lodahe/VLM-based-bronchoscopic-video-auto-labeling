"""Interactive review of video labels, and export of video ranges for 3D Gaussian Splatting.

    pip install -e ".[video,app]"
    python -m frame_multitask.review_app --labels /path/to/runs/video_labels/<run> --videos /path/to/videos

    # on Colab (prints a public share link)
    python -m frame_multitask.review_app --labels ... --videos ... --share

What it does:
  * pick a video: the labels from video_label (segments.json) are shown as a timeline, a table and
    the video itself;
  * click a row to see its frames; edit cells directly (location, lesion yes/no, review yes/no,
    types, note); merge a range of rows, merge all adjacent rows with identical labels, or split a
    row at a second; mark rows as checked;
  * save writes segments_reviewed.json / .csv next to the original (the original is kept);
  * export writes the frames of a time range (optionally cropped to the endoscope field and with
    blurred frames skipped) to <export root>/<video>_<start>-<end>s/images/, plus meta.json with the
    labels in that range: the input folder for COLMAP / 3DGS.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

COLUMNS = ["start", "end", "location", "lesion", "review", "types", "review_reason", "location_conf",
           "lesion_prob", "checked", "note"]
YES_NO = ("yes", "no")

# one colour per location, ordered along the airway tree (left side in blues/greens, right in warm)
LOCATION_COLORS = {
    "larynx": "#9e9e9e", "trachea": "#616161", "main_carina": "#212121",
    "right_main_bronchus": "#ff8a65", "right_upper_lobe": "#f4511e", "right_secondary_carina": "#bf360c",
    "bronchus_intermedius": "#ffb300", "right_middle_lobe": "#c0ca33", "right_lower_lobe": "#8d6e63",
    "left_main_bronchus": "#4fc3f7", "left_secondary_carina": "#0277bd", "left_upper_lobe": "#26a69a",
    "left_lower_lobe": "#5c6bc0",
}


# ---------------------------------------------------------------- label editing (pure functions)

def load_segments(video_dir):
    """Reviewed segments if they exist, else the model's. Returns (rows, meta, reviewed?)."""
    video_dir = Path(video_dir)
    reviewed = video_dir / "segments_reviewed.json"
    source = reviewed if reviewed.is_file() else video_dir / "segments.json"
    data = json.loads(source.read_text())
    rows = [normalize_row(s) for s in data["segments"]]
    return rows, data, reviewed.is_file()


def normalize_row(seg):
    def text(v):
        return ";".join(v) if isinstance(v, list) else ("" if v is None else str(v))

    def num(v):
        try:
            v = float(v)
            return None if math.isnan(v) else round(v, 3)
        except (TypeError, ValueError):
            return None

    return dict(start=int(seg["start"]), end=int(seg["end"]), location=str(seg["location"]),
                lesion=str(seg.get("lesion", "no")), review=str(seg.get("review", "no")),
                types=text(seg.get("types", "")), review_reason=text(seg.get("review_reason", "")),
                location_conf=num(seg.get("location_conf")), lesion_prob=num(seg.get("lesion_prob")),
                checked=str(seg.get("checked", "no")), note=str(seg.get("note", "") or ""))


def validate(rows, locations):
    """Problems as text (empty list when the table is consistent)."""
    problems = []
    for i, r in enumerate(rows):
        if r["location"] not in locations:
            problems.append(f"row {i}: unknown location '{r['location']}'")
        for key in ("lesion", "review", "checked"):
            if r[key] not in YES_NO:
                problems.append(f"row {i}: {key} must be yes or no")
        if r["end"] < r["start"]:
            problems.append(f"row {i}: end before start")
        if i and r["start"] != rows[i - 1]["end"] + 1:
            problems.append(f"rows {i - 1}-{i}: gap or overlap ({rows[i - 1]['end']} -> {r['start']})")
    return problems


def _weighted(rows, key):
    vals = [(r[key], r["end"] - r["start"] + 1) for r in rows if r[key] is not None]
    return round(sum(v * w for v, w in vals) / sum(w for _, w in vals), 3) if vals else None


def merge_rows(rows, first, last):
    """Merge rows first..last (inclusive) into one. Location = the longest one, lesion / review =
    yes if any row says yes, types and reasons = union, notes joined."""
    if not (0 <= first < last < len(rows)):
        raise ValueError("choose two different rows inside the table")
    part = rows[first:last + 1]
    by_location = {}
    for r in part:
        by_location[r["location"]] = by_location.get(r["location"], 0) + r["end"] - r["start"] + 1

    def union(key):
        seen = []
        for r in part:
            seen += [x for x in r[key].split(";") if x and x not in seen]
        return ";".join(seen)

    merged = dict(start=part[0]["start"], end=part[-1]["end"], location=max(by_location, key=by_location.get),
                  lesion="yes" if any(r["lesion"] == "yes" for r in part) else "no",
                  review="yes" if any(r["review"] == "yes" for r in part) else "no",
                  types=union("types"), review_reason=union("review_reason"),
                  location_conf=_weighted(part, "location_conf"), lesion_prob=_weighted(part, "lesion_prob"),
                  checked="yes" if all(r["checked"] == "yes" for r in part) else "no",
                  note=" | ".join(r["note"] for r in part if r["note"]))
    return rows[:first] + [merged] + rows[last + 1:]


def merge_identical(rows):
    """Merge every run of adjacent rows with the same location, lesion, review and types."""
    out = list(rows)
    i = 0
    while i < len(out) - 1:
        a, b = out[i], out[i + 1]
        if all(a[k] == b[k] for k in ("location", "lesion", "review", "types")) and b["start"] == a["end"] + 1:
            out = merge_rows(out, i, i + 1)
        else:
            i += 1
    return out


def split_row(rows, index, second):
    """Split row `index` so that `second` starts a new row (same labels in both halves)."""
    r = rows[index]
    if not (r["start"] < second <= r["end"]):
        raise ValueError(f"the split second must be in {r['start'] + 1}..{r['end']}")
    left, right = dict(r, end=second - 1), dict(r, start=second)
    return rows[:index] + [left, right] + rows[index + 1:]


def save_segments(video_dir, rows, meta):
    video_dir = Path(video_dir)
    segments = [dict(r, seconds=r["end"] - r["start"] + 1,
                     types=[t for t in r["types"].split(";") if t],
                     review_reason=[t for t in r["review_reason"].split(";") if t]) for r in rows]
    (video_dir / "segments_reviewed.json").write_text(json.dumps(dict(meta, segments=segments, reviewed=True), indent=1))
    with open(video_dir / "segments_reviewed.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for r in rows:
            writer.writerow([r[c] if r[c] is not None else "" for c in COLUMNS])
    return video_dir / "segments_reviewed.json"


def timeline_image(rows, width=1400, height=86, selected=None):
    """Location bar (colour per location), lesion bar (red) and review bar (orange)."""
    total = max((r["end"] + 1 for r in rows), default=1)
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    scale = (width - 2) / total
    for i, r in enumerate(rows):
        x0, x1 = 1 + r["start"] * scale, 1 + (r["end"] + 1) * scale
        draw.rectangle([x0, 2, x1, 34], fill=LOCATION_COLORS.get(r["location"], "#cccccc"))
        if r["lesion"] == "yes":
            draw.rectangle([x0, 38, x1, 50], fill="#d32f2f")
        if r["review"] == "yes":
            draw.rectangle([x0, 54, x1, 64], fill="#ffa000")
        if selected is not None and i == selected:
            draw.rectangle([x0, 0, x1, 66], outline="#00e5ff", width=3)
    for s in range(0, total + 1, max(10, int(round(total / 14, -1)) or 10)):
        x = 1 + s * scale
        draw.line([x, 66, x, 72], fill="black")
        draw.text((x + 2, 72), f"{s}s", fill="black")
    return image


# ---------------------------------------------------------------- video access and 3DGS export

def find_video(meta, video_dirs, stem):
    candidates = [Path(meta.get("settings", {}).get("video", ""))] if meta.get("settings", {}).get("video") else []
    for d in video_dirs:
        candidates += sorted(Path(d).glob(f"{stem}.*"))
    for c in candidates:
        if c.is_file():
            return c
    return None


def read_frames(video, start_s, end_s, fps_out=2.0, crop=None, long_side=None):
    """Frames between two seconds (inclusive of the end second) at about fps_out."""
    import cv2
    capture = cv2.VideoCapture(str(video))
    video_fps = capture.get(cv2.CAP_PROP_FPS)
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    first = int(round(start_s * video_fps))
    last = min(total - 1, int(round((end_s + 1) * video_fps)) - 1)
    step = max(1, int(round(video_fps / fps_out))) if fps_out else 1
    wanted = set(range(first, last + 1, step))
    capture.set(cv2.CAP_PROP_POS_FRAMES, first)
    out = []
    for index in range(first, last + 1):
        if index in wanted:
            ok, frame = capture.read()
            if not ok:
                break
            if crop:
                x0, y0, x1, y1 = crop
                frame = frame[y0:y1, x0:x1]
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if long_side:
                image.thumbnail((long_side, long_side))
            out.append((index, index / video_fps, image))
        elif not capture.grab():
            break
    capture.release()
    return out, video_fps


def export_range(video, rows, meta, start_s, end_s, export_root, fps_out=10.0, crop=True,
                 skip_blurry=True, blur_ratio=0.35, name=None):
    """Write frames start_s..end_s for 3DGS: images/<frame>.jpg + meta.json (+ the labels in range)."""
    from .video_label import frame_quality
    if end_s < start_s:
        raise ValueError("end must not be before start")
    box = meta.get("settings", {}).get("crop") if crop else None
    frames, video_fps = read_frames(video, start_s, end_s, fps_out, box)
    if not frames:
        raise ValueError("no frame could be read in this range")
    sharp = [frame_quality(np.asarray(im))["sharpness"] for _, _, im in frames]
    median = float(np.median(sharp))
    keep = [f for f, s in zip(frames, sharp) if not skip_blurry or s >= blur_ratio * median]
    stem = name or Path(video).stem
    folder = Path(export_root) / f"{stem}_{int(start_s)}-{int(end_s)}s"
    images = folder / "images"
    images.mkdir(parents=True, exist_ok=True)
    for old in images.glob("*.jpg"):
        old.unlink()
    for index, _, image in keep:
        image.save(images / f"frame_{index:06d}.jpg", quality=95)
    labels = [r for r in rows if r["end"] >= start_s and r["start"] <= end_s]
    info = dict(video=str(video), start_s=start_s, end_s=end_s, video_fps=video_fps, export_fps=fps_out,
                crop=box, frames_read=len(frames), frames_kept=len(keep), skipped_blurry=len(frames) - len(keep),
                frame_indices=[i for i, _, _ in keep], labels=labels)
    (folder / "meta.json").write_text(json.dumps(info, indent=1))
    return folder, info


# ---------------------------------------------------------------- user interface

def list_videos(labels_root):
    return sorted(p.parent.name for p in Path(labels_root).glob("*/segments.json"))


def build_app(labels_root, video_dirs=(), export_root=None):
    import gradio as gr

    labels_root = Path(labels_root)
    export_root = Path(export_root) if export_root else labels_root / "exports_3dgs"

    def rows_from_table(table):
        records = table.to_dict("records") if hasattr(table, "to_dict") else [dict(zip(COLUMNS, r)) for r in table]
        rows = []
        for r in records:
            r = {k: r.get(k) for k in COLUMNS}
            rows.append(normalize_row(dict(r, start=int(float(r["start"])), end=int(float(r["end"])))))
        return rows

    def table_of(rows):
        return [[r[c] if r[c] is not None else "" for c in COLUMNS] for r in rows]

    def status_of(rows, meta):
        problems = validate(rows, meta.get("locations", list(LOCATION_COLORS)))
        n_lesion = sum(r["lesion"] == "yes" for r in rows)
        n_review = sum(r["review"] == "yes" for r in rows)
        n_checked = sum(r["checked"] == "yes" for r in rows)
        text = (f"{len(rows)} segments | lesion {n_lesion} | review {n_review} | checked {n_checked}/{len(rows)}")
        return text + ("\n⚠ " + "\n⚠ ".join(problems) if problems else "")

    def load(stem):
        if not stem:
            return [], None, None, "", {}, None, 0, 0
        rows, meta, reviewed = load_segments(labels_root / stem)
        video = find_video(meta, video_dirs, stem)
        meta = dict(meta, _video=str(video) if video else None, _stem=stem)
        note = (" (reviewed version)" if reviewed else " (model output)") + ("" if video else "\n⚠ video file not found: pass --videos")
        return (table_of(rows), timeline_image(rows), str(video) if video else None,
                status_of(rows, meta) + note, meta, None, rows[0]["start"] if rows else 0, rows[0]["end"] if rows else 0)

    def refresh(table, meta, selected=None):
        rows = rows_from_table(table)
        return table_of(rows), timeline_image(rows, selected=selected), status_of(rows, meta)

    def on_select(table, meta, evt: gr.SelectData):
        row = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
        rows = rows_from_table(table)
        r = rows[row]
        gallery = []
        if meta.get("_video"):
            frames, _ = read_frames(meta["_video"], r["start"], r["end"], fps_out=2.0,
                                    crop=meta.get("settings", {}).get("crop"), long_side=360)
            gallery = [(im, f"{t:.1f}s") for _, t, im in frames[:40]]
        return row, r["start"], r["end"], gallery, timeline_image(rows, selected=row), row, min(row + 1, len(rows) - 1)

    def do_merge(table, meta, first, last):
        rows = rows_from_table(table)
        try:
            rows = merge_rows(rows, int(first), int(last))
        except ValueError as e:
            raise gr.Error(str(e))
        return table_of(rows), timeline_image(rows), status_of(rows, meta)

    def do_merge_identical(table, meta):
        rows = merge_identical(rows_from_table(table))
        return table_of(rows), timeline_image(rows), status_of(rows, meta)

    def do_split(table, meta, index, second):
        rows = rows_from_table(table)
        try:
            rows = split_row(rows, int(index), int(second))
        except (ValueError, IndexError) as e:
            raise gr.Error(str(e))
        return table_of(rows), timeline_image(rows), status_of(rows, meta)

    def do_check(table, meta, first, last):
        rows = rows_from_table(table)
        for i in range(int(first), int(last) + 1):
            if 0 <= i < len(rows):
                rows[i]["checked"] = "yes"
        return table_of(rows), timeline_image(rows), status_of(rows, meta)

    def do_save(table, meta):
        rows = rows_from_table(table)
        problems = validate(rows, meta.get("locations", list(LOCATION_COLORS)))
        if problems:
            raise gr.Error("Fix before saving: " + "; ".join(problems[:5]))
        clean = {k: v for k, v in meta.items() if not k.startswith("_") and k != "segments"}
        path = save_segments(labels_root / meta["_stem"], rows, clean)
        return f"Saved {path}"

    def do_export(table, meta, start, end, fps, crop, skip_blurry):
        if not meta.get("_video"):
            raise gr.Error("Video file not found; start the app with --videos")
        rows = rows_from_table(table)
        folder, info = export_range(meta["_video"], rows, meta, int(start), int(end), export_root, float(fps),
                                    crop, skip_blurry, name=meta["_stem"])
        preview = [(str(p), p.name) for p in sorted((folder / "images").glob("*.jpg"))[:24]]
        return (f"Exported {info['frames_kept']} frames ({info['skipped_blurry']} blurred skipped) to {folder}",
                preview)

    with gr.Blocks(title="Bronchoscopy video label review") as app:
        meta = gr.State({})
        selected = gr.State(None)
        gr.Markdown("## Bronchoscopy video label review\nPick a video, click a row to see its frames, "
                    "edit cells, merge / split rows, save. Export a time range for 3DGS at the bottom.")
        with gr.Row():
            video_pick = gr.Dropdown(list_videos(labels_root), label="Video", scale=3)
            status = gr.Textbox(label="Status", lines=2, scale=5, interactive=False)
        timeline = gr.Image(label="Timeline: location (colour) / lesion (red) / review (orange)",
                            interactive=False, height=110)
        with gr.Row():
            player = gr.Video(label="Video", height=360, scale=4)
            gallery = gr.Gallery(label="Frames of the selected row (2 per second)", columns=6, height=360, scale=6)
        table = gr.Dataframe(headers=COLUMNS, interactive=True, wrap=True, label="Segments (editable)",
                             column_count=(len(COLUMNS), "fixed"))
        with gr.Row():
            first = gr.Number(label="Row from", precision=0, value=0)
            last = gr.Number(label="Row to", precision=0, value=1)
            merge_btn = gr.Button("Merge rows from..to")
            check_btn = gr.Button("Mark rows from..to checked")
            same_btn = gr.Button("Merge all identical neighbours")
        with gr.Row():
            split_second = gr.Number(label="Split row 'from' at second", precision=0)
            split_btn = gr.Button("Split")
            apply_btn = gr.Button("Apply table edits (redraw)")
            save_btn = gr.Button("Save reviewed labels", variant="primary")
        gr.Markdown("### Export a time range for 3DGS")
        with gr.Row():
            ex_start = gr.Number(label="Start second", precision=0, value=0)
            ex_end = gr.Number(label="End second", precision=0, value=0)
            ex_fps = gr.Slider(1, 30, value=10, step=1, label="Frames per second")
            ex_crop = gr.Checkbox(value=True, label="Crop to endoscope field")
            ex_blur = gr.Checkbox(value=True, label="Skip blurred frames")
            ex_btn = gr.Button("Export", variant="primary")
        ex_status = gr.Textbox(label="Export result", interactive=False)
        ex_gallery = gr.Gallery(label="Exported frames (first 24)", columns=8, height=220)

        video_pick.change(load, video_pick, [table, timeline, player, status, meta, selected, ex_start, ex_end])
        table.select(on_select, [table, meta], [selected, ex_start, ex_end, gallery, timeline, first, last])
        merge_btn.click(do_merge, [table, meta, first, last], [table, timeline, status])
        same_btn.click(do_merge_identical, [table, meta], [table, timeline, status])
        split_btn.click(do_split, [table, meta, first, split_second], [table, timeline, status])
        check_btn.click(do_check, [table, meta, first, last], [table, timeline, status])
        apply_btn.click(refresh, [table, meta], [table, timeline, status])
        save_btn.click(do_save, [table, meta], status)
        ex_btn.click(do_export, [table, meta, ex_start, ex_end, ex_fps, ex_crop, ex_blur], [ex_status, ex_gallery])
    return app


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", required=True, help="video_label output folder (one subfolder per video)")
    parser.add_argument("--videos", nargs="*", default=[], help="folders that hold the video files")
    parser.add_argument("--export", help="default: <labels>/exports_3dgs")
    parser.add_argument("--share", action="store_true", help="public Gradio link (Colab)")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args(argv)
    app = build_app(args.labels, args.videos, args.export)
    allowed = [args.labels] + list(args.videos) + ([args.export] if args.export else [])
    app.launch(share=args.share, server_port=args.port, allowed_paths=allowed)


if __name__ == "__main__":
    main()
