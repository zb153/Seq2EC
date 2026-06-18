from __future__ import annotations

import torch
import torch.nn as nn

from .decoder import Seq2ECDecoder
from .encoder import Seq2ECEsmeEncoder


class Seq2EC(nn.Module):
    """Full encoder-decoder model for sequence-to-EC generation."""

    def __init__(self, encoder: Seq2ECEsmeEncoder, decoder: Seq2ECDecoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        labels: torch.Tensor,
        return_cross_attn: bool = False,
        step_weights: list[float] | None = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor | None, list[torch.Tensor] | None]:
        hidden = self.encoder(input_ids, attention_mask)
        out = self.decoder(
            hidden_states=hidden,
            decoder_input_ids=decoder_input_ids,
            labels=labels,
            return_cross_attn=return_cross_attn,
            step_weights=step_weights,
        )
        return out.logits, out.loss, out.cross_attn_weights

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, max_length: int = 5) -> torch.Tensor:
        hidden = self.encoder(input_ids, attention_mask)
        return self.decoder.generate(hidden_states=hidden, max_length=max_length)
