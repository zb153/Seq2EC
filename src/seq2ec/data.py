from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .ec_vocab import Seq2ECTokenSpec


@dataclass(slots=True)
class Seq2ECData:
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    vocab: Seq2ECTokenSpec
    sequence_col: str = "seq"
    ec_col: str = "ec_number"


def load_ecbench_data(data_dir: str | Path, train_csv: str = "train_30.csv", test_csv: str = "test_ec.csv") -> Seq2ECData:
    data_dir = Path(data_dir)
    train_path = data_dir / train_csv
    test_path = data_dir / test_csv
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    vocab = Seq2ECTokenSpec.build_from_csv(train_path, ec_column="ec_number")
    return Seq2ECData(train_df=train_df, test_df=test_df, vocab=vocab)
