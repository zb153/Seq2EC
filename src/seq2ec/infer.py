from __future__ import annotations

from pathlib import Path

import torch

from .checkpoints import load_checkpoint
from .config import Seq2ECConfig
from .data import load_ecbench_data
from .factory import build_seq2ec_model
from .model import Seq2EC


@torch.no_grad()
def infer_one(model: Seq2EC, input_ids: torch.Tensor, attention_mask: torch.Tensor, max_length: int = 6) -> torch.Tensor:
    model.eval()
    return model.generate(input_ids=input_ids, attention_mask=attention_mask, max_length=max_length)


def load_model_from_checkpoint(checkpoint_path: str | Path) -> Seq2EC:
    config = Seq2ECConfig()
    data = load_ecbench_data(config.ecbench_data_dir, train_csv=config.train_csv, test_csv=config.test_csv)
    bundle = build_seq2ec_model(config, data.vocab)
    model = Seq2EC(bundle.encoder, bundle.decoder)
    load_checkpoint(model, checkpoint_path)
    model.eval()
    return model
