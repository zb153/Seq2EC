from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch


@dataclass(slots=True)
class AttentionDumpMeta:
    sample_id: str
    sequence: str
    pred_ec: str
    pred_token_ids: list[int]
    layer: int | None = None


def save_attention_dump(path: str | Path, attn_weights: list[torch.Tensor], meta: AttentionDumpMeta) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": asdict(meta),
        "attn_weights": [w.detach().cpu() for w in attn_weights],
    }
    torch.save(payload, path)


def load_attention_dump(path: str | Path):
    return torch.load(Path(path), map_location="cpu")
