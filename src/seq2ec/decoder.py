from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .ec_vocab import Seq2ECTokenSpec


@dataclass(slots=True)
class DecoderOutput:
    logits: list[torch.Tensor]
    loss: torch.Tensor | None = None
    cross_attn_weights: list[torch.Tensor] | None = None


class DecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, ffn_size: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.norm3 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, ffn_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_size, hidden_size),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, memory: torch.Tensor, self_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        sa, _ = self.self_attn(x, x, x, attn_mask=self_mask, need_weights=False)
        x = self.norm1(x + self.dropout(sa))
        ca, weights = self.cross_attn(x, memory, memory, need_weights=True, average_attn_weights=False)
        x = self.norm2(x + self.dropout(ca))
        f = self.ffn(x)
        x = self.norm3(x + self.dropout(f))
        return x, weights


class Seq2ECDecoder(nn.Module):
    def __init__(self, vocab: Seq2ECTokenSpec, hidden_size: int = 512, num_layers: int = 4, num_heads: int = 8, ffn_size: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.vocab = vocab
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(1024, hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(hidden_size, num_heads, ffn_size, dropout) for _ in range(num_layers)])
        self.heads = nn.ModuleList([nn.Linear(hidden_size, len(vocab.step_vocab(i + 1))) for i in range(num_layers)])
        self.context_proj = nn.Linear(960, hidden_size)
        self.max_steps = num_layers

    def _apply_positional_embedding(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def _step_logits(self, x_last: torch.Tensor, step: int) -> torch.Tensor:
        return self.heads[step - 1](x_last)

    def forward(
        self,
        hidden_states: torch.Tensor,
        decoder_input_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        return_cross_attn: bool = False,
        step_weights: list[float] | None = None,
    ) -> DecoderOutput:
        if decoder_input_ids is None:
            raise ValueError("decoder_input_ids is required for teacher forcing")
        x = self.embedding(decoder_input_ids)
        x = self._apply_positional_embedding(x)
        memory = self.context_proj(hidden_states)
        seq_len = x.size(1)
        causal = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()
        attn_weights: list[torch.Tensor] = []
        step_logits: list[torch.Tensor] = []
        for i, layer in enumerate(self.layers, start=1):
            x, weights = layer(x, memory, self_mask=causal)
            if return_cross_attn:
                attn_weights.append(weights)
            idx = min(i - 1, x.size(1) - 1)
            step_logits.append(self._step_logits(x[:, idx], i))

        loss = None
        if labels is not None:
            loss = self.compute_loss(step_logits, labels, step_weights=step_weights)
        return DecoderOutput(logits=step_logits, loss=loss, cross_attn_weights=attn_weights if return_cross_attn else None)

    def compute_loss(self, step_logits: list[torch.Tensor], labels: torch.Tensor, step_weights: list[float] | None = None) -> torch.Tensor:
        if len(step_logits) != self.max_steps:
            raise ValueError(f"Expected {self.max_steps} step logits, got {len(step_logits)}")
        if labels.dim() != 2:
            raise ValueError(f"labels must have shape [B, {self.max_steps}], got {tuple(labels.shape)}")
        if labels.size(1) != self.max_steps:
            raise ValueError(f"labels second dim must be {self.max_steps}, got {labels.size(1)}")
        if step_weights is None:
            step_weights = [1.0 for _ in range(self.max_steps)]
        if len(step_weights) != self.max_steps:
            raise ValueError(f"step_weights must have length {self.max_steps}, got {len(step_weights)}")

        losses = []
        for i in range(self.max_steps):
            target = labels[:, i]
            ce = nn.functional.cross_entropy(step_logits[i], target, ignore_index=self.vocab.pad_id)
            losses.append(ce * float(step_weights[i]))
        denom = float(sum(step_weights)) if sum(step_weights) > 0 else 1.0
        return torch.stack(losses).sum() / denom

    @torch.no_grad()
    def generate(self, hidden_states: torch.Tensor, max_length: int = 5) -> torch.Tensor:
        batch = hidden_states.size(0)
        device = hidden_states.device
        generated = torch.full((batch, 1), self.vocab.bos_id, dtype=torch.long, device=device)
        memory = self.context_proj(hidden_states)
        outputs = []
        for step in range(1, self.max_steps + 1):
            x = self.embedding(generated)
            x = self._apply_positional_embedding(x)
            seq_len = x.size(1)
            causal = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
            for layer in self.layers:
                x, _ = layer(x, memory, self_mask=causal)
            logits = self._step_logits(x[:, -1], step)
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
            outputs.append(next_token)
            generated = torch.cat([generated, next_token], dim=1)
        return torch.cat([torch.full((batch, 1), self.vocab.bos_id, dtype=torch.long, device=device), *outputs], dim=1)
