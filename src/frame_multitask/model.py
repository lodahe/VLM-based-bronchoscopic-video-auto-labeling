"""VLM backbone + LoRA + a small multitask classification head (notebook 20)."""
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn


@dataclass
class BackboneSpec:
    dir: str            # relative to the project root
    repo: str           # Hugging Face repo id
    max_pixels: int
    batch: int = 8
    accumulation: int = 2
    lr: float = 1e-4


BACKBONES = {
    "qwen3-vl-8b": BackboneSpec("models/Qwen3-VL-8B-Instruct", "Qwen/Qwen3-VL-8B-Instruct", 512 * 512),
    "qwen2.5-vl-3b": BackboneSpec("models/Qwen2.5-VL-3B-Instruct", "Qwen/Qwen2.5-VL-3B-Instruct", 448 * 448),
}


def lora_target_regex(train_vision):
    language = (r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
                r"mlp\.(gate_proj|up_proj|down_proj))")
    if not train_vision:
        return language
    # Vision blocks only (not patch_embed, which is a Conv3d). Covers Qwen2.5-VL and Qwen3-VL names.
    vision = r".*visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(gate_proj|up_proj|down_proj|linear_fc1|linear_fc2))"
    return f"({language})|({vision})"


class FrameClassifier(nn.Module):
    """Pooled VLM features -> lesion (1 logit), location (13-way softmax), lesion types (5 sigmoids).

    Features = [hidden state of the last prompt token ; mean hidden state over image tokens].
    """

    def __init__(self, backbone, hidden_size, image_token_id, n_locations, n_types, width=1024):
        super().__init__()
        self.backbone = backbone
        self.image_token_id = image_token_id
        self.head = nn.ModuleDict(dict(
            trunk=nn.Sequential(nn.LayerNorm(2 * hidden_size), nn.Dropout(0.1),
                                nn.Linear(2 * hidden_size, width), nn.GELU(), nn.Dropout(0.1)),
            lesion=nn.Linear(width, 1),
            location=nn.Linear(width, n_locations),
            types=nn.Linear(width, n_types),
        ))

    def features(self, inputs):
        inner = self.backbone.get_base_model().model
        hidden = inner(**inputs, use_cache=False).last_hidden_state
        last = hidden[:, -1]
        mask = (inputs["input_ids"] == self.image_token_id).unsqueeze(-1).to(hidden.dtype)
        image = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
        return torch.cat([last, image], dim=-1).float()

    def forward(self, inputs):
        z = self.head["trunk"](self.features(inputs))
        return dict(lesion=self.head["lesion"](z).squeeze(-1),
                    location=self.head["location"](z),
                    types=self.head["types"](z))


def load_processor(model_dir, max_pixels):
    from transformers import AutoProcessor
    from .data import configure_processor
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    return configure_processor(processor, max_pixels)


def build_model(model_dir, n_locations, n_types, device, adapter=None, trainable=True,
                lora_r=16, train_vision_lora=True):
    """Load the base VLM in BF16, attach a new LoRA (or load a saved adapter + head.pt)."""
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText

    base = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.bfloat16,
                                                       local_files_only=True).to(device)
    config = base.config
    if trainable:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
    if adapter is None:
        lora = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05,
                          target_modules=lora_target_regex(train_vision_lora))
        backbone = get_peft_model(base, lora)
    else:
        backbone = PeftModel.from_pretrained(base, adapter, is_trainable=trainable)
    model = FrameClassifier(backbone, config.text_config.hidden_size, config.image_token_id,
                            n_locations, n_types)
    model.head.to(device)
    if adapter is not None:
        model.head.load_state_dict(torch.load(Path(adapter) / "head.pt", map_location=device))
    return model


def download_backbone(spec, model_dir):
    """Download the backbone weights to the project folder once (Qwen3-VL-8B is about 17 GB)."""
    from huggingface_hub import snapshot_download
    model_dir = Path(model_dir)
    if not (model_dir / "config.json").is_file():
        print(f"Downloading {spec.repo} to {model_dir} ...")
        snapshot_download(spec.repo, local_dir=str(model_dir),
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"])
    weights = sorted(model_dir.glob("*.safetensors"))
    print(f"{len(weights)} weight files, {sum(p.stat().st_size for p in weights) / 2**30:.1f} GB")
