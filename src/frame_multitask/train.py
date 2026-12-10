"""LoRA fine-tuning of a VLM with a multitask head (notebook 20, training part).

    python -m frame_multitask.train --backbone qwen2.5-vl-3b --epochs 5

Needs a GPU with native BF16 (A100 / L4 / H100; T4 is refused). Qwen3-VL-8B wants an A100;
L4 is enough for Qwen2.5-VL-3B. Writes runs/<run_name>/ under the project root:
epoch_XX/ (LoRA adapter + head.pt + state.pt; the newest and the best epoch are kept),
partial_a|b/ (mid-epoch checkpoints), metrics_validation.json.
Rerunning the same command resumes from the latest epoch or mid-epoch checkpoint.
"""
import argparse
import gc
import json
import math
import random
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from . import paths
from .data import Collator, FrameDataset, load_taxonomy, read_manifest, split_rows, stage_images
from .losses import MultiTaskLoss
from .metrics import calibrate_all, evaluate, print_report
from .model import BACKBONES, BackboneSpec, build_model, download_backbone, load_processor


@dataclass
class Config:
    backbone: str = "qwen3-vl-8b"
    epochs: int = 5
    target_precision: float = 0.90       # validation precision for the high-precision thresholds
    train_vision_lora: bool = True
    lora_r: int = 16
    task_weights: tuple = (1.0, 1.0, 1.0)  # lesion, location, types
    dataset_version: str = "frame_multitask_v1"
    checkpoint_minutes: int = 15         # mid-epoch checkpoint interval
    num_workers: int = 4
    seed: int = 2026
    project_root: str = None
    local_root: str = "/content"         # where images.tar is extracted
    spec: BackboneSpec = field(default=None)

    @property
    def run_name(self):
        return f"{self.dataset_version}_{self.backbone}_r{self.lora_r}"


class Context:
    """Everything train / evaluate share: paths, rows, processor, loaders."""

    def __init__(self, config, need_gpu=True):
        self.config = config
        if config.spec is None:
            config.spec = BackboneSpec(**vars(BACKBONES[config.backbone]))
        spec = config.spec
        if need_gpu:
            check_gpu(config)
        paths.mount_drive()
        root = paths.project_root(config.project_root)
        self.root = root
        self.model_dir = root / spec.dir
        self.dataset_dir = paths.dataset_dir(root, config.dataset_version)
        self.run_dir = paths.run_dir(root, config.run_name)
        for p in ("manifest.csv", "taxonomy.json", "images.tar"):
            if not (self.dataset_dir / p).is_file():
                raise FileNotFoundError(f"{self.dataset_dir / p} is missing. Build the dataset first.")
        download_backbone(spec, self.model_dir)
        self.image_root = stage_images(self.dataset_dir, Path(config.local_root) / config.dataset_version)
        self.taxonomy = load_taxonomy(self.dataset_dir)
        self.locations, self.lesion_types = self.taxonomy["locations"], self.taxonomy["lesion_types"]
        rows = read_manifest(self.dataset_dir / "manifest.csv", self.taxonomy)
        self.rows_by_uid = {r["uid"]: r for r in rows}
        self.splits = split_rows(rows)
        for name, part in self.splits.items():
            print(name, len(part), dict(Counter(r["source"] for r in part)))
        self.device = torch.device("cuda:0")
        self.collate = Collator(load_processor(self.model_dir, spec.max_pixels))

    def loader(self, split, train=False):
        return DataLoader(FrameDataset(self.splits[split], self.image_root, train),
                          batch_size=self.config.spec.batch * (1 if train else 2), shuffle=train,
                          drop_last=train, num_workers=self.config.num_workers, collate_fn=self.collate,
                          persistent_workers=False, pin_memory=True)

    def build_model(self, adapter=None, trainable=True):
        c = self.config
        return build_model(self.model_dir, len(self.locations), len(self.lesion_types), self.device,
                           adapter=adapter, trainable=trainable, lora_r=c.lora_r,
                           train_vision_lora=c.train_vision_lora)


def check_gpu(config):
    if not torch.cuda.is_available():
        raise RuntimeError("A GPU is required (Colab: Runtime > Change runtime type).")
    gpu = torch.cuda.get_device_name(0)
    memory_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"GPU: {gpu} | {memory_gb:.0f} GB | PyTorch {torch.__version__}")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError(f"{gpu} has no native BF16. Use A100, L4 or H100.")
    if config.backbone == "qwen3-vl-8b" and memory_gb < 30:
        config.spec.batch, config.spec.accumulation = 4, 4  # same effective batch on a 24 GB L4
        print("Less than 30 GB GPU memory: micro-batch 4 x accumulation 4.")
    torch.backends.cuda.matmul.allow_tf32 = True


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    uids, lesion, location, types = [], [], [], []
    for inputs, _, batch_uids in loader:
        inputs = {k: v.to(device) for k, v in inputs.items()}
        out = model(inputs)
        uids += batch_uids
        lesion.append(out["lesion"].sigmoid().cpu())
        location.append(out["location"].softmax(-1).cpu())
        types.append(out["types"].sigmoid().cpu())
    return dict(uid=uids, lesion=torch.cat(lesion).numpy(),
                location=torch.cat(location).numpy(), types=torch.cat(types).numpy())


# ---------------------------------------------------------------- checkpoints

class Checkpoints:
    """epoch_XX/ after each epoch; two alternating mid-epoch slots so a disconnect during a save
    never destroys the previous mid-epoch checkpoint."""

    SLOTS = ("partial_a", "partial_b")

    def __init__(self, run_dir, config):
        self.run_dir = Path(run_dir)
        self.config = config

    def latest_epoch(self):
        done = sorted(p.parent for p in self.run_dir.glob("epoch_*/state.pt"))
        return done[-1] if done else None

    def latest_partial(self):
        found = []
        for slot in self.SLOTS:
            path = self.run_dir / slot / "state.pt"
            if path.exists():
                state = torch.load(path, map_location="cpu", weights_only=False)
                found.append(((state["epoch"], state["batches_done"]), self.run_dir / slot, state))
        return max(found, key=lambda item: item[0])[1:] if found else (None, None)

    def _save(self, destination, model, state):
        model.backbone.save_pretrained(destination)
        torch.save(model.head.state_dict(), destination / "head.pt")
        temporary = destination / "state.tmp"
        torch.save(dict(state, backbone=self.config.backbone, lora_r=self.config.lora_r), temporary)
        temporary.replace(destination / "state.pt")

    def save_partial(self, model, optimizer, scheduler, epoch, batches_done, best, totals, count):
        current, _ = self.latest_partial()
        destination = self.run_dir / ("partial_b" if current is not None and current.name == "partial_a"
                                      else "partial_a")
        shutil.rmtree(destination, ignore_errors=True)
        self._save(destination, model, dict(epoch=epoch, batches_done=batches_done, best=best,
                                            totals=dict(totals), count=count,
                                            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict()))
        print(f"  saved mid-epoch checkpoint: epoch {epoch}, batch {batches_done}", flush=True)

    def clear_partials(self):
        for slot in self.SLOTS:
            shutil.rmtree(self.run_dir / slot, ignore_errors=True)

    def save_epoch(self, model, optimizer, scheduler, epoch, best, cutoffs, device):
        destination = self.run_dir / f"epoch_{epoch:02d}"
        self._save(destination, model, dict(epoch=epoch, best=best, cutoffs=cutoffs,
                                            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                                            cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(device)))
        # Keep the newest and the best epoch only (Drive space).
        for old in self.run_dir.glob("epoch_*"):
            if old not in (destination, self.run_dir / f"epoch_{best['epoch']:02d}"):
                shutil.rmtree(old, ignore_errors=True)


# ---------------------------------------------------------------- training

def epoch_loader(ctx, epoch, skip_batches):
    """Fixed per-epoch order, so a resumed epoch continues with exactly the batches it had not seen."""
    batch = ctx.config.spec.batch
    dataset = FrameDataset(ctx.splits["train"], ctx.image_root, True)
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(ctx.config.seed + epoch)).tolist()
    total_batches = len(order) // batch
    order = order[skip_batches * batch: total_batches * batch]
    return DataLoader(dataset, batch_size=batch, sampler=order, drop_last=True, num_workers=ctx.config.num_workers,
                      collate_fn=ctx.collate, persistent_workers=False, pin_memory=True), total_batches


def train(ctx):
    c, spec, device = ctx.config, ctx.config.spec, ctx.device
    ctx.run_dir.mkdir(parents=True, exist_ok=True)
    ckpt = Checkpoints(ctx.run_dir, c)
    resume = ckpt.latest_epoch()
    partial, partial_state = ckpt.latest_partial()
    completed = int(resume.name.split("_")[1]) if resume is not None else 0
    if partial is not None and partial_state["epoch"] > completed:
        resume, state = partial, partial_state
    elif resume is not None:
        state = torch.load(resume / "state.pt", map_location="cpu", weights_only=False)
        ckpt.clear_partials()
    else:
        state = None
        ckpt.clear_partials()

    torch.manual_seed(c.seed)
    model = ctx.build_model(resume, trainable=True)
    lora_params = [p for p in model.backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        dict(params=lora_params, lr=spec.lr, weight_decay=0.0),
        dict(params=list(model.head.parameters()), lr=1e-3, weight_decay=0.01),
    ])
    batches_per_epoch = len(ctx.splits["train"]) // spec.batch
    steps = c.epochs * math.ceil(batches_per_epoch / spec.accumulation)
    warmup = max(1, round(0.03 * steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    loss_fn = MultiTaskLoss(ctx.splits["train"], len(ctx.locations), len(ctx.lesion_types), c.task_weights).to(device)

    start_epoch, best, skip, resumed_totals = 1, dict(epoch=0, score=-1.0), 0, None
    if state is not None:
        if (state["backbone"], state["lora_r"]) != (c.backbone, c.lora_r):
            raise ValueError("Checkpoint belongs to a different configuration.")
        optimizer.load_state_dict(state["optimizer"]); scheduler.load_state_dict(state["scheduler"])
        best = state["best"]
        if "batches_done" in state:
            start_epoch, skip = state["epoch"], state["batches_done"]
            resumed_totals = (Counter(state["totals"]), state["count"])
            print(f"Resumed from {resume.name}: epoch {start_epoch}, batch {skip}/{batches_per_epoch}")
        else:
            start_epoch = state["epoch"] + 1
            print(f"Resumed from {resume.name}")
        print(f"Best so far: epoch {best['epoch']} ({best['score']:.3f})")

    trainable = sum(p.numel() for p in lora_params) + sum(p.numel() for p in model.head.parameters())
    print(f"{c.backbone} | trainable params {trainable / 1e6:.1f} M | {len(ctx.splits['train'])} frames/epoch | "
          f"batch {spec.batch} x accum {spec.accumulation} | {steps} optimizer steps")
    val_loader = ctx.loader("validation")
    for epoch in range(start_epoch, c.epochs + 1):
        model.train()
        random.seed(c.seed + epoch); torch.manual_seed(c.seed + epoch)
        train_loader, n_batches = epoch_loader(ctx, epoch, skip)
        totals, count = resumed_totals if resumed_totals else (Counter(), 0)
        start, last_save, first = perf_counter(), perf_counter(), skip
        optimizer.zero_grad(set_to_none=True)
        for step, (inputs, targets, _) in enumerate(train_loader, skip + 1):
            inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
            loss, parts = loss_fn(model(inputs), targets)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch} step {step}")
            (loss / spec.accumulation).backward()
            totals.update(parts); count += 1
            if step % spec.accumulation == 0 or step == n_batches:
                torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g["params"]], 1.0)
                optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
                if step < n_batches and perf_counter() - last_save > c.checkpoint_minutes * 60:
                    ckpt.save_partial(model, optimizer, scheduler, epoch, step, best, totals, count)
                    last_save = perf_counter()
            if step % 100 == 0 or step == n_batches:
                rate = (step - first) * spec.batch / (perf_counter() - start)
                print(f"epoch {epoch} | step {step}/{n_batches} | " +
                      " ".join(f"{k} {v / count:.3f}" for k, v in totals.items()) + f" | {rate:.1f} frames/s",
                      flush=True)
        prediction = predict(model, val_loader, device)
        cutoffs = calibrate_all(prediction, ctx.rows_by_uid, ctx.taxonomy, c.target_precision)
        metrics = evaluate(prediction, ctx.rows_by_uid, ctx.taxonomy, cutoffs)
        print_report(f"epoch {epoch} validation", metrics)
        if metrics["score"] > best["score"]:
            best = dict(epoch=epoch, score=metrics["score"])
            (ctx.run_dir / "metrics_validation.json").write_text(
                json.dumps(dict(epoch=epoch, metrics=metrics, cutoffs=cutoffs), indent=1))
        ckpt.save_epoch(model, optimizer, scheduler, epoch, best, cutoffs, device)
        ckpt.clear_partials(); skip, resumed_totals = 0, None
        print(f"epoch {epoch} done in {(perf_counter() - start) / 60:.1f} min | "
              f"best epoch {best['epoch']} ({best['score']:.3f})", flush=True)
    del model, optimizer; gc.collect(); torch.cuda.empty_cache()
    return ctx.run_dir / f"epoch_{best['epoch']:02d}"


def add_config_args(parser):
    parser.add_argument("--backbone", choices=sorted(BACKBONES), default="qwen3-vl-8b")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--no-vision-lora", action="store_true", help="LoRA on the language layers only")
    parser.add_argument("--target-precision", type=float, default=0.90)
    parser.add_argument("--dataset-version", default="frame_multitask_v1")
    parser.add_argument("--project-root")
    parser.add_argument("--local-root", default="/content")
    parser.add_argument("--num-workers", type=int, default=4)


def config_from_args(args):
    return Config(backbone=args.backbone, epochs=args.epochs, lora_r=args.lora_r,
                  train_vision_lora=not args.no_vision_lora, target_precision=args.target_precision,
                  dataset_version=args.dataset_version, project_root=args.project_root,
                  local_root=args.local_root, num_workers=args.num_workers)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--checkpoint-minutes", type=int, default=15)
    args = parser.parse_args(argv)
    config = config_from_args(args)
    config.checkpoint_minutes = args.checkpoint_minutes
    ctx = Context(config)
    print("Best checkpoint:", train(ctx))


if __name__ == "__main__":
    main()
