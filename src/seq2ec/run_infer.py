from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

import pandas as pd
import torch

from src.seq2ec.config import Seq2ECConfig
from src.seq2ec.data import load_ecbench_data
from src.seq2ec.decode import decode_batch_to_ec_strings
from src.seq2ec.infer import load_model_from_checkpoint
from src.seq2ec.verify_environment import print_environment_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Seq2EC inference")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--input-csv", type=str, default=None)
    parser.add_argument("--output-csv", type=str, default=None)
    parser.add_argument("--max-length", type=int, default=6)
    parser.add_argument("--skip-env-check", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = Seq2ECConfig()
    if not args.skip_env_check:
        ok = print_environment_report(config)
        if not ok:
            raise SystemExit(1)

    model = load_model_from_checkpoint(args.checkpoint)
    data = load_ecbench_data(config.ecbench_data_dir, train_csv=config.train_csv, test_csv=config.test_csv)
    frame = pd.read_csv(args.input_csv) if args.input_csv else data.test_df
    seq_col = "seq" if "seq" in frame.columns else "sequence"
    outputs = []

    tokenizer = model.encoder.tokenizer
    device = next(model.parameters()).device
    for _, row in frame.iterrows():
        toks = tokenizer([str(row[seq_col])], return_tensors="pt", padding=True, truncation=True)
        toks = {k: v.to(device) for k, v in toks.items()}
        pred_ids = model.generate(toks["input_ids"], toks["attention_mask"], max_length=args.max_length)[0].tolist()
        ec_string = decode_batch_to_ec_strings([pred_ids], data.vocab)[0]
        outputs.append({"id": row.get("id", ""), "sequence": row[seq_col], "pred_token_ids": pred_ids, "pred_ec": ec_string})

    out_path = Path(args.output_csv or Path(args.checkpoint).with_suffix(".predictions.csv"))
    pd.DataFrame(outputs).to_csv(out_path, index=False)


if __name__ == "__main__":
    main()
