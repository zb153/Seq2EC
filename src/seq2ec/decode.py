from __future__ import annotations

from typing import Iterable

from .ec_vocab import Seq2ECTokenSpec


def decode_batch_to_ec_strings(batch_token_ids: Iterable[Iterable[int]], vocab: Seq2ECTokenSpec) -> list[str]:
    results: list[str] = []
    for seq in batch_token_ids:
        ec_levels: list[str] = []
        for step_idx, token_id in enumerate(seq):
            step = min(max(step_idx, 1), 4)
            tok = vocab.decode_step_token(step=step, token_id=int(token_id))
            if tok in {"<pad>", "<bos>"}:
                continue
            if tok == "<eos>":
                break
            if tok == "<blank>":
                ec_levels.append("-")
                continue
            ec_levels.append(tok)
            if len(ec_levels) >= 4:
                break
        while len(ec_levels) < 4:
            ec_levels.append("-")
        results.append(".".join(ec_levels[:4]))
    return results
