from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, random_split

from .config import Seq2ECConfig
from .data import load_ecbench_data
from .factory import build_seq2ec_model
from .model import Seq2EC


class Seq2ECDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, sequence_col: str, ec_col: str, vocab, include_eos: bool = False):
        self.frame = frame.reset_index(drop=True)
        self.sequence_col = sequence_col
        self.ec_col = ec_col
        self.vocab = vocab
        self.include_eos = include_eos

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int):
        row = self.frame.iloc[idx]
        target_ids = self.vocab.encode_target_ids(row[self.ec_col], include_eos=self.include_eos)
        return {
            "sequence": str(row[self.sequence_col]),
            "ec_number": row[self.ec_col],
            "decoder_target_ids": torch.tensor(target_ids, dtype=torch.long),
        }


def collate_fn(batch, tokenizer, vocab, include_eos: bool = False):
    sequences = [item["sequence"] for item in batch]
    tokens = tokenizer(sequences, return_tensors="pt", padding=True, truncation=True)
    targets = [item["decoder_target_ids"] for item in batch]
    max_len = max(t.size(0) for t in targets)
    padded = torch.full((len(targets), max_len), vocab.pad_id, dtype=torch.long)
    for i, t in enumerate(targets):
        padded[i, : t.size(0)] = t
    return {"input_ids": tokens["input_ids"], "attention_mask": tokens["attention_mask"], "decoder_target_ids": padded}


@dataclass
class TrainArtifacts:
    model: Seq2EC
    vocab: object


def build_dataloaders(config: Seq2ECConfig, batch_size: int = 2, val_ratio: float = 0.1, seed: int = 42, include_eos: bool = False):
    data = load_ecbench_data(config.ecbench_data_dir, train_csv=config.train_csv, test_csv=config.test_csv)
    encoder = build_seq2ec_model(config, data.vocab).encoder
    tokenizer = encoder.tokenizer
    frame = data.train_df.reset_index(drop=True)
    full_ds = Seq2ECDataset(frame, "seq", "ec_number", data.vocab, include_eos=include_eos)
    val_size = max(1, int(round(len(full_ds) * val_ratio))) if len(full_ds) > 1 else 0
    train_size = max(1, len(full_ds) - val_size) if len(full_ds) > 1 else len(full_ds)
    if val_size > 0 and train_size > 0:
        train_ds, val_ds = random_split(full_ds, [train_size, val_size], generator=torch.Generator().manual_seed(seed))
    else:
        train_ds, val_ds = full_ds, full_ds
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=lambda b: collate_fn(b, tokenizer, data.vocab, include_eos=include_eos))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=lambda b: collate_fn(b, tokenizer, data.vocab, include_eos=include_eos))
    return data, train_loader, val_loader
