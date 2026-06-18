from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class Seq2ECConfig:
    project_root: Path = Path(r"D:\桌面\aidd\seq2EC")
    ecbench_data_dir: Path = Path(r"D:\桌面\aidd\esmc\EC-Bench-main\data")
    esmc_300m_dir: Path = Path(r"D:\桌面\aidd\esmc\ESMC-300M")

    train_csv: str = "train_30.csv"
    test_csv: str = "test_ec.csv"
    output_dir: str = "outputs"

    max_ec_length: int = 4
    decoder_max_length: int = 7  # <bos> + 4 levels + <eos>
    decoder_vocab_shared_special_tokens: tuple[str, ...] = ("<pad>", "<bos>", "<eos>", "<blank>")

    encoder_name: str = "ESMC-300M"
    use_flylora: bool = True
    freeze_encoder_initially: bool = True

    decoder_layers: int = 4
    decoder_heads: int = 8
    decoder_hidden_size: int = 512
    decoder_ffn_size: int = 2048
    decoder_dropout: float = 0.1
