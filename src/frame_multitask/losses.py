"""Masked multitask loss: each target only contributes where its label is known."""
from collections import Counter

import torch
from torch import nn


class MultiTaskLoss(nn.Module):
    """lesion: BCE with pos_weight; location: weighted CE with label smoothing; types: masked BCE.

    Class weights are computed from the training split and clipped (sqrt of the imbalance ratio).
    """

    def __init__(self, train_rows, n_locations, n_types, weights=(1.0, 1.0, 1.0), smoothing=0.05):
        super().__init__()
        lesion = torch.tensor([r["lesion"] for r in train_rows if r["lesion"] >= 0], dtype=torch.float32)
        pos = lesion.sum()
        self.register_buffer("lesion_pos_weight",
                             ((len(lesion) - pos) / pos.clamp_min(1)).sqrt().clamp(0.5, 4).reshape(1))
        counts = Counter(r["location"] for r in train_rows if r["location"] >= 0)
        total = sum(counts.values())
        loc_w = torch.tensor([(total / (n_locations * max(counts.get(i, 0), 1))) ** 0.5 for i in range(n_locations)])
        self.register_buffer("location_weight", loc_w.clamp(0.5, 4))
        types = torch.tensor([r["types"] for r in train_rows], dtype=torch.float32)
        known = types >= 0
        positives = ((types == 1) & known).sum(0).float()
        negatives = ((types == 0) & known).sum(0).float()
        self.register_buffer("type_pos_weight", (negatives / positives.clamp_min(1)).sqrt().clamp(1, 6))
        self.weights = weights
        self.smoothing = smoothing

    def forward(self, outputs, targets):
        device = outputs["lesion"].device
        parts = {}
        lesion = targets["lesion"].to(device)
        known = lesion >= 0
        if known.any():
            parts["lesion"] = nn.functional.binary_cross_entropy_with_logits(
                outputs["lesion"][known], lesion[known], pos_weight=self.lesion_pos_weight)
        location = targets["location"].to(device)
        if (location >= 0).any():
            parts["location"] = nn.functional.cross_entropy(
                outputs["location"], location, weight=self.location_weight,
                ignore_index=-100, label_smoothing=self.smoothing)
        types = targets["types"].to(device)
        mask = (types >= 0).float()
        if mask.sum() > 0:
            raw = nn.functional.binary_cross_entropy_with_logits(
                outputs["types"], types.clamp_min(0), pos_weight=self.type_pos_weight, reduction="none")
            parts["types"] = (raw * mask).sum() / mask.sum()
        names = ("lesion", "location", "types")
        total = sum(self.weights[names.index(k)] * v for k, v in parts.items())
        return total, {k: v.item() for k, v in parts.items()}
