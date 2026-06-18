from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

try:
    from peft import LoraConfig, get_peft_model
except Exception:  # pragma: no cover
    LoraConfig = None  # type: ignore
    get_peft_model = None  # type: ignore


@dataclass(frozen=True)
class FlyLoRASpec:
    rank: int = 8
    top_k: int = 2
    target_modules: tuple[str, ...] = (
        "layernorm_qkv.1",
    )
    unfreeze_last_n_layers: int = 2


class FlyLoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, rank: int = 8, top_k: int = 2, scale: float = 1.0):
        super().__init__()
        self.base_layer = base_layer
        self.rank = rank
        self.top_k = top_k
        self.scale = scale
        self.A = nn.Linear(base_layer.in_features, rank, bias=False)
        self.B = nn.Linear(rank, base_layer.out_features, bias=False)
        self.register_buffer("bias", torch.zeros(rank), persistent=False)
        self.A.weight.requires_grad = False
        nn.init.normal_(self.A.weight, std=1.0 / max(rank, 1))
        nn.init.zeros_(self.B.weight)
        for p in self.base_layer.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.A(x)
        h = h + self.bias
        k = min(self.top_k, h.shape[-1])
        _, idx = torch.topk(h.abs(), k=k, dim=-1)
        mask = torch.zeros_like(h)
        mask.scatter_(-1, idx, 1.0)
        out = self.B(h * mask) * self.scale
        return self.base_layer(x) + out


class ResidualAdapterLinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, adapter: nn.Module):
        super().__init__()
        self.base_layer = base_layer
        self.adapter = adapter
        for p in self.base_layer.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_layer(x) + self.adapter(x)


class Seq2ECPeftFactory:
    def __init__(self, spec: FlyLoRASpec):
        self.spec = spec

    @staticmethod
    def _set_submodule(model: nn.Module, module_name: str, new_module: nn.Module) -> None:
        parts = module_name.split(".")
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part) if not part.isdigit() else parent[int(part)]
        last = parts[-1]
        if last.isdigit() and isinstance(parent, (nn.ModuleList, nn.Sequential)):
            parent[int(last)] = new_module
        else:
            setattr(parent, last, new_module)

    def _inject_flylora(self, model: nn.Module) -> nn.Module:
        for name, module in list(model.named_modules()):
            if any(token in name for token in self.spec.target_modules) and isinstance(module, nn.Linear):
                self._set_submodule(model, name, ResidualAdapterLinear(module, FlyLoRALinear(module, rank=self.spec.rank, top_k=self.spec.top_k)))
        return model

    def apply(self, encoder: nn.Module, mode: str = "flylora") -> nn.Module:
        if mode == "frozen":
            for p in encoder.parameters():
                p.requires_grad = False
            return encoder
        if mode == "full_ft":
            for p in encoder.parameters():
                p.requires_grad = True
            return encoder
        if mode == "lora":
            if get_peft_model is None or LoraConfig is None:
                raise ImportError("peft is required for LoRA mode")
            cfg = LoraConfig(r=self.spec.rank, lora_alpha=self.spec.rank * 2, lora_dropout=0.01, target_modules=list(self.spec.target_modules))
            return get_peft_model(encoder, cfg)
        if mode == "flylora":
            return self._inject_flylora(encoder)
        raise ValueError(f"Unsupported mode: {mode}")
