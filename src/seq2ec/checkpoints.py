from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .config import Seq2ECConfig
from .model import Seq2EC


@dataclass(slots=True)
class CheckpointMeta:
    epoch: int
    train_loss: float
    val_loss: float
    config: dict
    history_path: str | None = None
    best_model_path: str | None = None


def save_checkpoint(
    model: Seq2EC,
    path: str | Path,
    epoch: int,
    train_loss: float,
    val_loss: float,
    config: Seq2ECConfig,
    history_path: str | None = None,
    best_model_path: str | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "meta": asdict(
            CheckpointMeta(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                config=asdict(config),
                history_path=history_path,
                best_model_path=best_model_path,
            )
        ),
    }
    torch.save(payload, path)


def load_checkpoint(model: Seq2EC, path: str | Path, map_location: str | torch.device = "cpu") -> CheckpointMeta:
    payload = torch.load(Path(path), map_location=map_location)
    model.load_state_dict(payload["model_state_dict"])
    meta = payload["meta"]
    return CheckpointMeta(**meta)
