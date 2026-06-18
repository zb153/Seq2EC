from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from .model import Seq2EC


@dataclass(slots=True)
class TrainStats:
    loss: float
    steps: int


@dataclass(slots=True)
class CurriculumConfig:
    decoder_warmup_epochs: int = 2
    flylora_epochs: int = 2
    joint_epochs: int = 2
    lr_decoder: float = 3e-4
    lr_encoder: float = 1e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    device: str = "cuda"
    step_weights: tuple[float, float, float, float] = (1.8, 1.5, 1.2, 1.0)


def _shift_decoder_inputs(target_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    decoder_input_ids = target_ids[:, :-1].contiguous()
    labels = target_ids[:, 1:].contiguous()
    return decoder_input_ids, labels


def _sanitize_labels(labels: torch.Tensor, pad_id: int) -> torch.Tensor:
    if labels.size(1) != 4:
        raise ValueError(f"Expected labels shape [B, 4], got {tuple(labels.shape)}")
    return labels.clone().masked_fill(labels == -100, pad_id)


def train_one_epoch(model: Seq2EC, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device, max_grad_norm: float = 1.0, stage_name: str = "train", step_weights: tuple[float, float, float, float] = (1.8, 1.5, 1.2, 1.0)) -> TrainStats:
    model.train()
    total_loss = 0.0
    steps = 0
    total_batches = len(loader)
    print(f"[{stage_name}] start | batches={total_batches} | device={device}")
    for batch_idx, batch in enumerate(loader, start=1):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        target_ids = batch["decoder_target_ids"].to(device)
        decoder_input_ids, labels = _shift_decoder_inputs(target_ids)
        labels = _sanitize_labels(labels, model.decoder.vocab.pad_id)

        logits, loss, _ = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            decoder_input_ids=decoder_input_ids,
            labels=labels,
            return_cross_attn=False,
            step_weights=list(step_weights),
        )
        if loss is None:
            loss = model.decoder.compute_loss(logits, labels, step_weights=list(step_weights))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        total_loss += float(loss.item())
        steps += 1
        if batch_idx == 1 or batch_idx == total_batches or batch_idx % max(1, total_batches // 5) == 0:
            avg_loss = total_loss / max(steps, 1)
            print(f"[{stage_name}] batch {batch_idx}/{total_batches} | loss={loss.item():.4f} | avg_loss={avg_loss:.4f}")
    final_loss = total_loss / max(steps, 1)
    print(f"[{stage_name}] done | steps={steps} | avg_loss={final_loss:.4f}")
    return TrainStats(loss=final_loss, steps=steps)


@torch.no_grad()
def evaluate_loss(model: Seq2EC, loader: DataLoader, device: torch.device, stage_name: str = "val") -> TrainStats:
    model.eval()
    total_loss = 0.0
    steps = 0
    print(f"[{stage_name}] start | batches={len(loader)}")
    for batch_idx, batch in enumerate(loader, start=1):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        target_ids = batch["decoder_target_ids"].to(device)
        decoder_input_ids, labels = _shift_decoder_inputs(target_ids)
        labels = _sanitize_labels(labels, model.decoder.vocab.pad_id)
        _, loss, _ = model(input_ids=input_ids, attention_mask=attention_mask, decoder_input_ids=decoder_input_ids, labels=labels)
        if loss is None:
            continue
        total_loss += float(loss.item())
        steps += 1
        if batch_idx == 1 or batch_idx == len(loader):
            avg_loss = total_loss / max(steps, 1)
            print(f"[{stage_name}] batch {batch_idx}/{len(loader)} | loss={loss.item():.4f} | avg_loss={avg_loss:.4f}")
    final_loss = total_loss / max(steps, 1)
    print(f"[{stage_name}] done | steps={steps} | avg_loss={final_loss:.4f}")
    return TrainStats(loss=final_loss, steps=steps)


def build_optimizer(model: Seq2EC, lr_decoder: float, lr_encoder: float, weight_decay: float) -> torch.optim.Optimizer:
    decoder_params = []
    encoder_params = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("decoder."):
            decoder_params.append(p)
        else:
            encoder_params.append(p)
    param_groups = []
    if decoder_params:
        param_groups.append({"params": decoder_params, "lr": lr_decoder, "weight_decay": weight_decay})
    if encoder_params:
        param_groups.append({"params": encoder_params, "lr": lr_encoder, "weight_decay": weight_decay})
    print(f"[optim] decoder_params={len(decoder_params)} encoder_params={len(encoder_params)} lr_decoder={lr_decoder} lr_encoder={lr_encoder}")
    return torch.optim.AdamW(param_groups)


def run_curriculum(model: Seq2EC, train_loader: DataLoader, val_loader: DataLoader, cfg: CurriculumConfig):
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model.to(device)

    history = {"train": [], "val": []}
    print("[curriculum] stage=decoder_warmup")
    for p in model.encoder.parameters():
        p.requires_grad = False
    for p in model.decoder.parameters():
        p.requires_grad = True
    optimizer = build_optimizer(model, lr_decoder=cfg.lr_decoder, lr_encoder=0.0, weight_decay=cfg.weight_decay)
    for epoch in range(cfg.decoder_warmup_epochs):
        print(f"[curriculum] decoder_warmup epoch={epoch + 1}/{cfg.decoder_warmup_epochs}")
        train_stats = train_one_epoch(model, train_loader, optimizer, device, max_grad_norm=cfg.max_grad_norm, stage_name="decoder_warmup/train", step_weights=cfg.step_weights)
        val_stats = evaluate_loss(model, val_loader, device, stage_name="decoder_warmup/val")
        history["train"].append(("decoder_warmup", train_stats.loss))
        history["val"].append(("decoder_warmup", val_stats.loss))

    print("[curriculum] stage=flylora")
    for p in model.encoder.parameters():
        p.requires_grad = True
    optimizer = build_optimizer(model, lr_decoder=cfg.lr_decoder, lr_encoder=cfg.lr_encoder, weight_decay=cfg.weight_decay)
    for epoch in range(cfg.flylora_epochs):
        print(f"[curriculum] flylora epoch={epoch + 1}/{cfg.flylora_epochs}")
        train_stats = train_one_epoch(model, train_loader, optimizer, device, max_grad_norm=cfg.max_grad_norm, stage_name="flylora/train", step_weights=cfg.step_weights)
        val_stats = evaluate_loss(model, val_loader, device, stage_name="flylora/val")
        history["train"].append(("flylora", train_stats.loss))
        history["val"].append(("flylora", val_stats.loss))

    print("[curriculum] stage=joint")
    optimizer = build_optimizer(model, lr_decoder=cfg.lr_decoder * 0.5, lr_encoder=cfg.lr_encoder * 0.5, weight_decay=cfg.weight_decay)
    for epoch in range(cfg.joint_epochs):
        print(f"[curriculum] joint epoch={epoch + 1}/{cfg.joint_epochs}")
        train_stats = train_one_epoch(model, train_loader, optimizer, device, max_grad_norm=cfg.max_grad_norm, stage_name="joint/train", step_weights=cfg.step_weights)
        val_stats = evaluate_loss(model, val_loader, device, stage_name="joint/val")
        history["train"].append(("joint", train_stats.loss))
        history["val"].append(("joint", val_stats.loss))

    return history
