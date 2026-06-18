from __future__ import annotations

from dataclasses import dataclass

import torch

from .config import Seq2ECConfig
from .decoder import Seq2ECDecoder
from .encoder import Seq2ECEsmeEncoder
from .peft import FlyLoRASpec, Seq2ECPeftFactory


@dataclass(slots=True)
class Seq2ECBundle:
    encoder: Seq2ECEsmeEncoder
    decoder: Seq2ECDecoder


def build_seq2ec_model(config: Seq2ECConfig, vocab, device: str | None = None) -> Seq2ECBundle:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = Seq2ECEsmeEncoder(config).load(device=device)
    if config.freeze_encoder_initially:
        encoder.freeze()
    peft = Seq2ECPeftFactory(FlyLoRASpec())
    encoder.model = peft.apply(encoder.model, mode="frozen" if config.freeze_encoder_initially else "flylora")
    decoder = Seq2ECDecoder(vocab=vocab, hidden_size=config.decoder_hidden_size)
    return Seq2ECBundle(encoder=encoder, decoder=decoder)
