from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

import torch

from src.seq2ec.config import Seq2ECConfig
from src.seq2ec.data import load_ecbench_data
from src.seq2ec.factory import build_seq2ec_model
from src.seq2ec.model import Seq2EC
from src.seq2ec.train import build_dataloaders


@dataclass(slots=True)
class EnvironmentCheckResult:
    ok: bool
    messages: list[str]


def verify_environment(config: Seq2ECConfig | None = None) -> EnvironmentCheckResult:
    config = config or Seq2ECConfig()
    messages: list[str] = []
    ok = True

    esmc_ckpt = Path(config.esmc_300m_dir) / "model.safetensors"
    if not Path(config.esmc_300m_dir).exists():
        ok = False
        messages.append(f"Missing ESMC directory: {config.esmc_300m_dir}")
    elif not esmc_ckpt.exists():
        ok = False
        messages.append(f"Missing ESMC checkpoint: {esmc_ckpt}")
    else:
        messages.append(f"Found ESMC checkpoint: {esmc_ckpt}")

    train_csv = Path(config.ecbench_data_dir) / config.train_csv
    test_csv = Path(config.ecbench_data_dir) / config.test_csv
    if not train_csv.exists():
        ok = False
        messages.append(f"Missing train CSV: {train_csv}")
    if not test_csv.exists():
        ok = False
        messages.append(f"Missing test CSV: {test_csv}")
    if train_csv.exists() and test_csv.exists():
        messages.append(f"Found EC-Bench CSVs: {train_csv.name}, {test_csv.name}")

    try:
        data = load_ecbench_data(config.ecbench_data_dir, train_csv=config.train_csv, test_csv=config.test_csv)
        messages.append(
            "Loaded EC-Bench data | "
            f"train={len(data.train_df)} test={len(data.test_df)} | "
            f"vocab_sizes=({len(data.vocab.level_1)}, {len(data.vocab.level_2)}, {len(data.vocab.level_3)}, {len(data.vocab.level_4)})"
        )
    except Exception as exc:
        ok = False
        messages.append(f"Failed to load EC-Bench data: {exc}")
        return EnvironmentCheckResult(ok=ok, messages=messages)

    try:
        bundle = build_seq2ec_model(config, data.vocab)
        model = Seq2EC(bundle.encoder, bundle.decoder)
        messages.append("Built Seq2EC model successfully")

        sample = data.train_df.iloc[0]
        tokenizer = bundle.encoder.tokenizer
        if tokenizer is None:
            raise RuntimeError("ESMC tokenizer is None")
        seq_col = "seq" if "seq" in data.train_df.columns else "sequence"
        toks = tokenizer([str(sample[seq_col])], return_tensors="pt", padding=True, truncation=True)
        input_ids = toks["input_ids"]
        attention_mask = toks["attention_mask"]
        target_ids = torch.tensor([data.vocab.encode_target_ids(sample["ec_number"])], dtype=torch.long)
        decoder_input_ids = target_ids[:, :-1]
        labels = target_ids[:, 1:]
        with torch.no_grad():
            logits, loss, cross = model(input_ids=input_ids, attention_mask=attention_mask, decoder_input_ids=decoder_input_ids, labels=labels, return_cross_attn=True)
        messages.append(f"Sanity forward pass ok | logits_shape={tuple(len(x) for x in logits)} | loss={float(loss.item()) if loss is not None else 'None'} | cross_attn_layers={0 if cross is None else len(cross)}")

        _, train_loader, val_loader = build_dataloaders(config, batch_size=1, val_ratio=0.2)
        messages.append(f"Dataloader sanity ok | train_batches={len(train_loader)} val_batches={len(val_loader)}")
    except Exception as exc:
        ok = False
        messages.append(f"Model/tokenizer sanity check failed: {exc}")

    return EnvironmentCheckResult(ok=ok, messages=messages)


def print_environment_report(config: Seq2ECConfig | None = None) -> bool:
    result = verify_environment(config)
    status = "OK" if result.ok else "FAILED"
    print(f"[env] verification {status}")
    for msg in result.messages:
        print(f"[env] {msg}")
    return result.ok


if __name__ == "__main__":
    print_environment_report()
