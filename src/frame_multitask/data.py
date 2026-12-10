"""Manifest reading, image dataset and the processor collator (notebook 20)."""
import csv
import json
import shutil
import tarfile
import time
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

PROMPT = ("Assess this white-light bronchoscopy frame: is there a visible airway lesion, "
          "which airway location is shown, and which lesion types are present?")

SPLITS = ("train", "validation", "test")


def load_taxonomy(dataset_dir):
    return json.loads((Path(dataset_dir) / "taxonomy.json").read_text())


def stage_images(dataset_dir, local_dir):
    """Copy images.tar from Drive to local disk once and extract it. Returns the local image root."""
    local_dir = Path(local_dir)
    if not (local_dir / "images").is_dir():
        start = time.time()
        local_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(dataset_dir) / "images.tar", local_dir / "images.tar")
        with tarfile.open(local_dir / "images.tar") as tar:
            tar.extractall(local_dir, filter="data")
        print(f"Extracted images in {time.time() - start:.0f} s")
    return local_dir


def read_manifest(path, taxonomy):
    """Rows with tensor-ready targets. Unknown targets: lesion -1, location -100, type -1."""
    locations = taxonomy["locations"]
    types = taxonomy["lesion_types"]
    rows = []
    with open(path, newline="", encoding="utf-8") as handle:
        for item in csv.DictReader(handle):
            location = item["location"]
            rows.append(dict(
                uid=item["uid"], source=item["source"], split=item["split"],
                patient=item["patient"], image=item["image"],
                lesion=int(item["lesion"]),
                location=locations.index(location) if location else -100,
                types=[int(item[f"type_{name}"]) for name in types],
            ))
    return rows


def split_rows(rows):
    return {name: [r for r in rows if r["split"] == name] for name in SPLITS}


class FrameDataset(Dataset):
    def __init__(self, rows, image_root, train):
        self.rows = rows
        self.image_root = Path(image_root)
        # No horizontal or vertical flips: they swap left and right airway anatomy.
        self.augment = T.Compose([
            T.RandomAffine(degrees=15, translate=(0.04, 0.04), scale=(0.9, 1.1)),
            T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02),
            T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.2),
        ]) if train else None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.image_root / row["image"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        if self.augment is not None:
            image = self.augment(image)
        return image, row


class Collator:
    """Same prompt for every frame; the targets travel alongside the processor inputs."""

    def __init__(self, processor):
        self.processor = processor
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        self.text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def __call__(self, batch):
        images = [image for image, _ in batch]
        rows = [row for _, row in batch]
        inputs = self.processor(text=[self.text] * len(images), images=images,
                                padding=True, return_tensors="pt")
        targets = dict(
            lesion=torch.tensor([row["lesion"] for row in rows], dtype=torch.float32),
            location=torch.tensor([row["location"] for row in rows], dtype=torch.long),
            types=torch.tensor([row["types"] for row in rows], dtype=torch.float32),
        )
        return dict(inputs), targets, [row["uid"] for row in rows]


def configure_processor(processor, max_pixels):
    processor.tokenizer.padding_side = "left"  # the last position is then the final prompt token
    processor.image_processor.size = {"shortest_edge": 56 * 56, "longest_edge": max_pixels}
    return processor
