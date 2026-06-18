from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<blank>")


def _normalize_level_token(level: int, token: str) -> str:
    token = str(token).strip()
    return f"L{level}|{token}"


@dataclass(slots=True)
class Seq2ECTokenSpec:
    level_1: dict[str, int]
    level_2: dict[str, int]
    level_3: dict[str, int]
    level_4: dict[str, int]

    def step_vocab(self, step: int) -> dict[str, int]:
        return {1: self.level_1, 2: self.level_2, 3: self.level_3, 4: self.level_4}[step]

    def step_inverse_vocab(self, step: int) -> dict[int, str]:
        return {idx: tok.split("|", 1)[1] for tok, idx in self.step_vocab(step).items()}

    @property
    def special_ids(self) -> dict[str, int]:
        return {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}

    @property
    def bos_id(self) -> int:
        return self.special_ids["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.special_ids["<eos>"]

    @property
    def pad_id(self) -> int:
        return self.special_ids["<pad>"]

    @property
    def blank_id(self) -> int:
        return self.special_ids["<blank>"]

    @classmethod
    def build_from_csv(cls, csv_path: str | Path, ec_column: str = "ec_number") -> "Seq2ECTokenSpec":
        df = pd.read_csv(csv_path)
        if ec_column not in df.columns:
            raise ValueError(f"Missing EC column {ec_column!r} in {csv_path}")

        levels = {"level_1": set(), "level_2": set(), "level_3": set(), "level_4": set()}
        for value in df[ec_column].tolist():
            for ec in _split_ec_field(value):
                parts = _ec_parts(ec)
                for i, part in enumerate(parts[:4]):
                    levels[f"level_{i + 1}"].add(_normalize_level_token(i + 1, part))

        def make_vocab(items: Iterable[str]) -> dict[str, int]:
            vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
            for token in sorted(items):
                if token not in vocab:
                    vocab[token] = len(vocab)
            return vocab

        return cls(
            level_1=make_vocab(levels["level_1"]),
            level_2=make_vocab(levels["level_2"]),
            level_3=make_vocab(levels["level_3"]),
            level_4=make_vocab(levels["level_4"]),
        )

    def encode_ec(self, ec: str) -> list[str]:
        parts = _ec_parts(ec)
        return [_normalize_level_token(i + 1, parts[i]) if i < len(parts) else "<blank>" for i in range(4)]

    def make_decoder_target(self, ec_value: str | float | None, include_eos: bool = False) -> list[str]:
        ecs = _split_ec_field(ec_value)
        if not ecs:
            base = ["<bos>", "<blank>", "<blank>", "<blank>", "<blank>"]
            return base + (["<eos>"] if include_eos else [])
        levels = self.encode_ec(ecs[0])
        base = ["<bos>", *levels]
        return base + (["<eos>"] if include_eos else [])

    def allowed_ids_for_step(self, step: int) -> set[int]:
        vocab = self.step_vocab(step)
        ids = {self.special_ids["<pad>"], self.special_ids["<blank>"]}
        ids.update(vocab.values())
        return ids

    def encode_target_ids(self, ec_value: str | float | None, include_eos: bool = False) -> list[int]:
        tokens = self.make_decoder_target(ec_value, include_eos=include_eos)
        ids: list[int] = []
        for step, tok in enumerate(tokens):
            if tok in self.special_ids:
                ids.append(self.special_ids[tok])
            elif tok == "<blank>":
                ids.append(self.blank_id)
            else:
                if step == 0:
                    ids.append(self.bos_id)
                else:
                    ids.append(self.step_vocab(step)[tok])
        return ids

    def decode_step_token(self, step: int, token_id: int) -> str:
        if token_id in self.special_ids.values():
            inv = {v: k for k, v in self.special_ids.items()}
            return inv[token_id]
        return self.step_inverse_vocab(step).get(token_id, "<unk>")


def _split_ec_field(value: str | float | None) -> list[str]:
    if value is None:
        return []
    text = str(value).strip().strip('"').strip("'")
    if not text or text == "-":
        return []
    return [p.strip() for p in text.replace("|", ";").replace(",", ";").split(";") if p.strip()]


def _ec_parts(ec: str) -> list[str]:
    return [p.strip() for p in ec.split(".") if p.strip() and p.strip() != "-"]
