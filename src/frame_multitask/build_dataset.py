"""Build the frozen frame-multitask manifest from BERD, BM-BronchoLC and BI2K (notebook 19).

    python -m frame_multitask.build_dataset [--project-root DIR] [--work DIR] [--version frame_multitask_v1]

CPU only. Writes data/bronchoscopy/processed/<version>/ with manifest.csv, taxonomy.json,
summary.json and images.tar (frames resized to a 512 px longest side). Rerunning with the
same inputs reproduces the same manifest; a different manifest is refused, so bump --version.
"""
import argparse
import csv
import hashlib
import io
import json
import shutil
import subprocess
import tarfile
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from random import Random

from . import paths
from .taxonomy import (BM_LANDMARK_MAP, BM_LESION_MAP, LESION_POSITIVE_TYPES, LESION_TYPES,
                       berd_types, bm_primary_location, normalize_berd_location, taxonomy_dict)

BERD_VAL_SEED = 2026     # same seed and rule as the earlier BERD findings experiment
BM_SPLIT_SEED = 2027
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15     # BM-BronchoLC only; BERD keeps its official test set


# ---------------------------------------------------------------- staging

def _run(command, timeout=1800):
    start = time.time()
    subprocess.run(command, shell=True, check=True, timeout=timeout)
    return time.time() - start


def _find_dir(base, marker, sibling):
    hits = [p for p in base.rglob(marker) if "__MACOSX" not in p.parts and (p.parent / sibling).exists()]
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected one {marker} next to {sibling} under {base}, found {hits}")
    return hits[0].parent


def stage_sources(root, stage_root):
    """Copy/extract the three sources to local disk. Returns (berd_dir, {cohort: bm_dir}, bi2k_dir).

    Each source writes a .done marker, so an interrupted run resumes where it stopped.
    """
    data = paths.bronchoscopy_data(root)
    stage_root.mkdir(parents=True, exist_ok=True)

    # BERD: colab_migration/berd_data.tar, or its .partNN pieces, or the extracted folder
    berd_stage = stage_root / "berd"
    if not (berd_stage / ".done").is_file():
        berd_stage.mkdir(parents=True, exist_ok=True)
        archive = root / "colab_migration/berd_data.tar"
        parts = sorted((root / "colab_migration").glob("berd_data.tar.part*"))
        if archive.is_file():
            seconds = _run(f"tar -xf '{archive}' -C '{berd_stage}'")
        elif parts:
            seconds = _run("cat " + " ".join(f"'{p}'" for p in parts) + f" | tar -xf - -C '{berd_stage}'")
        else:
            seconds = _run(f"cp -r '{data / 'BERD/dataset'}' '{berd_stage}/'")
        (berd_stage / ".done").touch()
        print(f"BERD staged in {seconds:.0f} s")
    berd = _find_dir(berd_stage, "dataset_train.json", "../images").parent

    # BM-BronchoLC: one zip per cohort
    bm_folders = {}
    for cohort in ("Lung_cancer", "Non_lung_cancer"):
        dest = stage_root / "bm" / cohort
        if not (dest / ".done").is_file():
            dest.mkdir(parents=True, exist_ok=True)
            seconds = _run(f"unzip -q -o '{data / 'BM-BronchoLC' / (cohort + '.zip')}' -d '{dest}'")
            (dest / ".done").touch()
            print(f"{cohort} staged in {seconds:.0f} s")
        bm_folders[cohort] = _find_dir(dest, "annotation.json", "imgs")

    # BI2K: BI2K/BI2K_3.zip if present (fast), otherwise a resumable folder copy
    bi2k_stage = stage_root / "bi2k"
    if not (bi2k_stage / ".done").is_file():
        bi2k_stage.mkdir(parents=True, exist_ok=True)
        bi2k_zip = data / "BI2K/BI2K_3.zip"
        if bi2k_zip.is_file():
            seconds = _run(f"unzip -q -o '{bi2k_zip}' -d '{bi2k_stage}'")
        else:
            copier = "rsync -a" if shutil.which("rsync") else "cp -rn"
            seconds = _run(f"{copier} '{data / 'BI2K/BI2K_3'}' '{bi2k_stage}/'", timeout=3600)
        (bi2k_stage / ".done").touch()
        print(f"BI2K staged in {seconds:.0f} s")
    bi2k_root = min((p for p in [bi2k_stage, *bi2k_stage.rglob("*")]
                     if p.is_dir() and "__MACOSX" not in p.parts and all((p / c).is_dir() for c in "012")
                     and any((p / "0").glob("*/*.jpg"))), key=lambda p: len(p.parts))
    return berd, bm_folders, bi2k_root


# ---------------------------------------------------------------- records

class Records(list):
    """One dict per frame. Unknown targets: lesion -1, location "", type -1."""

    def add(self, source, split, patient, src_path, lesion, location, types_known,
            original_label, original_location):
        uid = f"{source}_{len(self):06d}"
        self.append(dict(uid=uid, source=source, split=split, patient=f"{source}:{patient}", src=src_path,
                         lesion=lesion, location=location or "",
                         types={name: types_known.get(name, -1) for name in LESION_TYPES},
                         original_label=original_label, original_location=original_location))


def add_berd(records, berd):
    def rows(split_file):
        out = []
        for item in json.loads((berd / "annotations" / split_file).read_text(encoding="utf-8-sig")):
            tags, types = berd_types(item["label"])
            if "normal" in tags and tags != {"normal"}:
                continue  # contradictory label
            if tags != {"normal"} and not types:
                continue
            image = berd / "images" / Path(item["image_path"]).name
            if not image.is_file():
                raise FileNotFoundError(image)
            out.append((item, types, image))
        return out

    train, test = rows("dataset_train.json"), rows("dataset_test.json")
    eligible = sorted({str(item["patient_id"]).strip() for item, *_ in train})
    val_patients = set(Random(BERD_VAL_SEED).sample(eligible, round(VAL_FRACTION * len(eligible))))
    for split_rows, official in ((train, "train"), (test, "test")):
        for item, types, image in split_rows:
            patient = str(item["patient_id"]).strip()
            split = "test" if official == "test" else ("validation" if patient in val_patients else "train")
            lesion = int(bool(types & set(LESION_POSITIVE_TYPES)))
            records.add("berd", split, patient, image, lesion, normalize_berd_location(item["location"]),
                        {name: int(name in types) for name in LESION_TYPES}, item["label"], item["location"])


def _polygon_area(points):
    if len(points) < 3:
        return 0.0
    xs = [p["x"] for p in points]
    ys = [p["y"] for p in points]
    return abs(sum(xs[i] * ys[i - 1] - xs[i - 1] * ys[i] for i in range(len(xs)))) / 2


def add_bm(records, bm_folders):
    frames = []
    for cohort in ("Lung_cancer", "Non_lung_cancer"):
        folder = bm_folders[cohort]
        names = {item["id"]: item["name"].strip().casefold()
                 for item in json.loads((folder / "labels.json").read_text(encoding="utf-8-sig"))}
        unmapped = set(names.values()) - set(BM_LANDMARK_MAP) - set(BM_LESION_MAP)
        if unmapped:
            raise ValueError(f"Unmapped BM-BronchoLC labels in {cohort}: {unmapped}")
        patient_of = {}
        objects_path = folder / "objects.json"
        if objects_path.is_file():
            for obj in json.loads(objects_path.read_text(encoding="utf-8-sig")):
                for video in obj.get("videos", []):
                    for image in video.get("images", []):
                        patient_of[image["image_id"]] = obj["id"]
        images = {}
        for path in sorted((folder / "imgs").glob("*/*/*.png")):
            if path.stem in images:
                raise ValueError(f"Duplicate image id {path.stem}")
            images[path.stem] = path
        areas = defaultdict(lambda: defaultdict(float))
        for item in json.loads((folder / "annotation.json").read_text(encoding="utf-8-sig")):
            area = _polygon_area(item.get("data") or [])
            for label_id in item.get("label_ids", []):
                areas[item["object_id"]][names[label_id]] += area
        for image_id, label_areas in sorted(areas.items()):
            if image_id not in images:
                continue
            lesion_names = [n for n in label_areas if n in BM_LESION_MAP]
            merged = {BM_LESION_MAP[n] for n in lesion_names if BM_LESION_MAP[n]}
            # BM-BronchoLC does not annotate secretion or bleeding: those stay unknown.
            types_known = {name: int(name in merged) for name in LESION_POSITIVE_TYPES}
            path = images[image_id]
            patient = patient_of.get(image_id, path.parts[-3])
            frames.append((cohort, patient, path, int(bool(lesion_names)), bm_primary_location(label_areas),
                           types_known, "; ".join(sorted(label_areas))))
        print(f"BM-BronchoLC {cohort}: {len(images)} images, {len(areas)} annotated")

    # 70/15/15 by patient, within each cohort
    by_cohort = defaultdict(set)
    for cohort, patient, *_ in frames:
        by_cohort[cohort].add(patient)
    split_of = {}
    for cohort, patients in sorted(by_cohort.items()):
        order = sorted(patients)
        Random(BM_SPLIT_SEED).shuffle(order)
        n_val, n_test = round(VAL_FRACTION * len(order)), round(TEST_FRACTION * len(order))
        for i, patient in enumerate(order):
            split_of[(cohort, patient)] = "validation" if i < n_val else "test" if i < n_val + n_test else "train"
    for cohort, patient, path, lesion, location, types_known, original in frames:
        records.add("bm", split_of[(cohort, patient)], f"{cohort}/{patient}", path, lesion, location,
                    types_known, original, "")


def add_bi2k(records, split_csv, bi2k_root):
    """BI2K uses the frozen grouped split (columns: image_path, source_label, split, group)."""
    with open(split_csv, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            path = bi2k_root / row["image_path"]
            if not path.is_file():
                raise FileNotFoundError(path)
            label = row["source_label"]
            if label == "normal":
                lesion, types_known = 0, {name: 0 for name in LESION_POSITIVE_TYPES}
            elif label == "malignant":
                lesion, types_known = 1, {"tumor_suspicious": 1}
            else:  # benign: lesion present, type not given
                lesion, types_known = 1, {}
            records.add("bi2k", row["split"], row["group"], path, lesion, "", types_known, label, "")


def check_patient_leakage(records):
    splits_of = defaultdict(set)
    for r in records:
        splits_of[r["patient"]].add(r["split"])
    leaks = [p for p, s in splits_of.items() if len(s) > 1]
    if leaks:
        raise ValueError(f"Patients in more than one split: {leaks[:5]}")


def summarize(records):
    summary = {}
    for source in ("berd", "bm", "bi2k"):
        for split in ("train", "validation", "test"):
            rows = [r for r in records if r["source"] == source and r["split"] == split]
            if rows:
                summary[f"{source}/{split}"] = dict(
                    frames=len(rows), patients=len({r["patient"] for r in rows}),
                    lesion=dict(Counter(r["lesion"] for r in rows)),
                    location=dict(Counter(r["location"] or "unknown" for r in rows)),
                    types={name: dict(Counter(r["types"][name] for r in rows)) for name in LESION_TYPES})
    for split in ("train", "validation", "test"):
        rows = [r for r in records if r["split"] == split]
        print(f"\n== {split}: {len(rows)} frames")
        print("lesion yes/no:", sum(r["lesion"] == 1 for r in rows), sum(r["lesion"] == 0 for r in rows))
        print("types (positive/known):", {n: f"{sum(r['types'][n] == 1 for r in rows)}/"
                                          f"{sum(r['types'][n] >= 0 for r in rows)}" for n in LESION_TYPES})
    return summary


# ---------------------------------------------------------------- output

def resize_all(records, image_dir, long_side, workers=8):
    """Resize every frame to JPEG under image_dir/<source>/<uid>.jpg. Returns records that converted."""
    from PIL import Image, ImageOps

    def target_of(record):
        return image_dir / record["source"] / f"{record['uid']}.jpg"

    def convert(record):
        target = target_of(record)
        target.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(record["src"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((long_side, long_side), Image.Resampling.BICUBIC)
        temporary = target.with_suffix(".tmp")
        image.save(temporary, format="JPEG", quality=95)
        temporary.replace(target)

    pending = [r for r in records if not target_of(r).is_file()]
    print(f"{len(records) - len(pending)} already resized, {len(pending)} to go", flush=True)
    failed, done, t0 = [], 0, time.time()
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(convert, r): r for r in pending}
        remaining = set(futures)
        while remaining:
            finished, remaining = wait(remaining, timeout=30, return_when=FIRST_COMPLETED)
            for f in finished:
                done += 1
                if f.exception() is not None:
                    failed.append((str(futures[f]["src"]), repr(f.exception())))
            if done % 250 < len(finished) or not finished or not remaining:
                print(f"resized {done}/{len(pending)} | {time.time() - t0:.0f} s", flush=True)
    if failed:
        print(f"{len(failed)} images could not be read; they are dropped from the manifest:")
        for path, error in failed[:20]:
            print("  ", path, error)
        bad = {p for p, _ in failed}
        records = [r for r in records if str(r["src"]) not in bad]
    return records


def manifest_bytes(records, stage_root):
    def display(path):
        path = Path(path)
        return path.relative_to(stage_root).as_posix() if path.is_relative_to(stage_root) else str(path)

    fields = ["uid", "source", "split", "patient", "image", "lesion", "location"] + \
             [f"type_{n}" for n in LESION_TYPES] + ["original_label", "original_location", "source_path"]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for r in records:
        writer.writerow(dict(uid=r["uid"], source=r["source"], split=r["split"], patient=r["patient"],
                             image=f"images/{r['source']}/{r['uid']}.jpg", lesion=r["lesion"],
                             location=r["location"], **{f"type_{n}": r["types"][n] for n in LESION_TYPES},
                             original_label=r["original_label"], original_location=r["original_location"],
                             source_path=display(r["src"])))
    return buffer.getvalue().encode("utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", help="defaults to the Drive folder on Colab, else $VLM_ROOT")
    parser.add_argument("--work", help="local scratch for staging (default /content/frame_cache on Colab)")
    parser.add_argument("--version", default="frame_multitask_v1")
    parser.add_argument("--image-long-side", type=int, default=512)
    args = parser.parse_args(argv)

    paths.mount_drive()
    root = paths.project_root(args.project_root)
    work = paths.work_dir(root, args.work)
    data = paths.bronchoscopy_data(root)
    output_dir = paths.dataset_dir(root, args.version)
    bi2k_split = data / "processed/bi2k_grouped_v2.csv"
    required = [bi2k_split, data / "BM-BronchoLC/Lung_cancer.zip", data / "BM-BronchoLC/Non_lung_cancer.zip"]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing:\n" + "\n".join(missing))
    print("Project:", root, "| output:", output_dir)

    stage_root = work / "source"
    berd, bm_folders, bi2k_root = stage_sources(root, stage_root)

    records = Records()
    add_berd(records, berd)
    add_bm(records, bm_folders)
    add_bi2k(records, bi2k_split, bi2k_root)
    check_patient_leakage(records)
    summary = summarize(records)

    image_dir = work / args.version / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    records = resize_all(records, image_dir, args.image_long_side)

    content = manifest_bytes(records, stage_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.csv"
    if manifest_path.is_file() and manifest_path.read_bytes() != content:
        raise ValueError(f"A different frozen manifest already exists at {manifest_path}. "
                         "Use a new --version to make a new one.")
    manifest_path.write_bytes(content)
    (output_dir / "taxonomy.json").write_text(
        json.dumps(taxonomy_dict(args.version, args.image_long_side), indent=2), encoding="utf-8")
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    local_tar = work / args.version / "images.tar"
    with tarfile.open(local_tar, "w") as tar:
        tar.add(image_dir, arcname="images")
    shutil.copyfile(local_tar, output_dir / "images.tar")
    print("manifest sha256", hashlib.sha256(content).hexdigest()[:16], "|", len(records), "frames")
    print("Saved:", output_dir)


if __name__ == "__main__":
    main()
