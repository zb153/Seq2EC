from __future__ import annotations

import torch


def decode_tokens(token_ids: torch.Tensor, id_to_token: dict[int, str]) -> list[str]:
    return [id_to_token.get(int(i), "<unk>") for i in token_ids.tolist()]
