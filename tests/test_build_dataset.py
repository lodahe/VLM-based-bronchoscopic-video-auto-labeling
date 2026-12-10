"""Synthetic end-to-end check of the record building, patient split and manifest writing."""
import csv
import io
import json

from PIL import Image

from frame_multitask.build_dataset import (Records, add_berd, add_bi2k, add_bm, check_patient_leakage,
                                           manifest_bytes, resize_all)


def _img(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), (120, 60, 60)).save(path)


def _berd(root):
    (root / "annotations").mkdir(parents=True)
    train, test = [], []
    for i in range(20):
        name = f"t{i}.jpg"; _img(root / "images" / name)
        label = ["normal", "neoplasm, sputum", "congested", "blood"][i % 4]
        train.append(dict(image_path=f"x/{name}", label=label, location="left main bronchus",
                          patient_id=f"p{i // 2}"))
    for i in range(4):
        name = f"s{i}.jpg"; _img(root / "images" / name)
        test.append(dict(image_path=name, label="narrow", location="trachea", patient_id=f"q{i}"))
    (root / "annotations/dataset_train.json").write_text(json.dumps(train))
    (root / "annotations/dataset_test.json").write_text(json.dumps(test))


def _bm(root):
    labels = [dict(id=1, name="Main carina"), dict(id=2, name="Tumor"), dict(id=3, name="Trachea")]
    (root).mkdir(parents=True)
    (root / "labels.json").write_text(json.dumps(labels))
    ann = []
    for p in range(10):
        image_id = f"img{p}"
        _img(root / "imgs" / f"patient{p}" / "video" / f"{image_id}.png")
        square = [dict(x=0, y=0), dict(x=1, y=0), dict(x=1, y=1), dict(x=0, y=1)]
        ann.append(dict(object_id=image_id, label_ids=[1 if p % 2 else 3], data=square))
        if p % 3 == 0:
            ann.append(dict(object_id=image_id, label_ids=[2], data=square))
    (root / "annotation.json").write_text(json.dumps(ann))


def test_build_records(tmp_path):
    berd = tmp_path / "berd"; _berd(berd)
    bm = {c: tmp_path / "bm" / c for c in ("Lung_cancer", "Non_lung_cancer")}
    for folder in bm.values():
        _bm(folder)
    bi2k = tmp_path / "bi2k"
    split_csv = tmp_path / "bi2k.csv"
    with open(split_csv, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_path", "source_label", "split", "group"])
        for i, (label, cls) in enumerate([("normal", 0), ("benign", 1), ("malignant", 2)]):
            _img(bi2k / str(cls) / "g" / f"{i}.jpg")
            writer.writerow([f"{cls}/g/{i}.jpg", label, "train", f"g{i}"])

    records = Records()
    add_berd(records, berd)
    add_bm(records, bm)
    add_bi2k(records, split_csv, bi2k)
    check_patient_leakage(records)

    berd_rows = [r for r in records if r["source"] == "berd"]
    assert {r["split"] for r in berd_rows} == {"train", "validation", "test"}
    neoplasm = next(r for r in berd_rows if r["original_label"] == "neoplasm, sputum")
    assert neoplasm["lesion"] == 1 and neoplasm["types"]["secretion"] == 1
    blood = next(r for r in berd_rows if r["original_label"] == "blood")
    assert blood["lesion"] == 0 and blood["types"]["bleeding"] == 1  # bleeding alone is not a lesion
    bm_rows = [r for r in records if r["source"] == "bm"]
    assert all(r["types"]["secretion"] == -1 for r in bm_rows)       # not annotated -> unknown
    bi2k_rows = {r["original_label"]: r for r in records if r["source"] == "bi2k"}
    assert bi2k_rows["benign"]["types"]["tumor_suspicious"] == -1
    assert bi2k_rows["malignant"]["types"]["tumor_suspicious"] == 1

    kept = resize_all(records, tmp_path / "out/images", 32, workers=2)
    rows = list(csv.DictReader(io.StringIO(manifest_bytes(kept, tmp_path).decode())))
    assert len(rows) == len(records)
    assert (tmp_path / "out" / rows[0]["image"]).is_file()
