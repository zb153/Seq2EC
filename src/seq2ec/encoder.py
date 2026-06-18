from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from .config import Seq2ECConfig


class Seq2ECEsmeEncoder(nn.Module):
    def __init__(self, config: Seq2ECConfig):
        super().__init__()
        self.config = config
        self.model: nn.Module | None = None
        self.tokenizer = None

    def load(self, device: str | torch.device = "cuda") -> "Seq2ECEsmeEncoder":
        from esm.models.esmc import ESMC
        from esm.tokenization import get_esmc_model_tokenizers
        from safetensors.torch import load_file

        device = torch.device(device)
        local_dir = Path(self.config.esmc_300m_dir)
        weights = local_dir / "model.safetensors"
        if not weights.exists():
            raise FileNotFoundError(f"Missing ESMC weights: {weights}")

        tokenizer = get_esmc_model_tokenizers()
        model = ESMC(d_model=960, n_heads=15, n_layers=30, tokenizer=tokenizer, use_flash_attn=False).eval()
        state_dict = load_file(str(weights), device="cpu")
        state_dict = self._remap_checkpoint_keys(state_dict)
        model.load_state_dict(state_dict, strict=False)
        self.model = model.to(device)
        self.tokenizer = tokenizer
        return self

    @staticmethod
    def _remap_checkpoint_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        remapped: dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            if key.startswith("esmc."):
                key = key[len("esmc.") :]
            key = key.replace("layernorm_qkv.layer_norm_weight", "layernorm_qkv.0.weight")
            key = key.replace("layernorm_qkv.layer_norm_bias", "layernorm_qkv.0.bias")
            key = key.replace("layernorm_qkv.weight", "layernorm_qkv.1.weight")
            key = key.replace("ffn.layer_norm_weight", "ffn.0.weight")
            key = key.replace("ffn.layer_norm_bias", "ffn.0.bias")
            key = key.replace("ffn.fc1_weight", "ffn.1.weight")
            key = key.replace("ffn.fc2_weight", "ffn.3.weight")
            remapped[key] = value
        return remapped

    def freeze(self) -> None:
        if self.model is None:
            return
        for p in self.model.parameters():
            p.requires_grad = False

    def unfreeze_last_layers(self, n: int = 2) -> None:
        if self.model is None:
            return
        for p in self.model.parameters():
            p.requires_grad = False
        for name, p in self.model.named_parameters():
            if any(f"blocks.{i}." in name for i in range(max(0, 30 - n), 30)):
                p.requires_grad = True

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.model is None:
            raise RuntimeError("Call load() first")
        outputs = self.model(sequence_tokens=input_ids, sequence_id=attention_mask.bool(), output_attentions=False)
        hidden = getattr(outputs, "embeddings", None)
        if hidden is None:
            hidden = getattr(outputs, "last_hidden_state", None)
        if hidden is None:
            raise RuntimeError("ESMC output missing embeddings")
        return hidden
