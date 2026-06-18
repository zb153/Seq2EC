from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

import torch

from src.seq2ec.checkpoints import load_checkpoint, save_checkpoint
from src.seq2ec.config import Seq2ECConfig
from src.seq2ec.data import load_ecbench_data
from src.seq2ec.factory import build_seq2ec_model
from src.seq2ec.model import Seq2EC
from src.seq2ec.train import build_dataloaders
from src.seq2ec.train_loop import CurriculumConfig, evaluate_loss, run_curriculum
from src.seq2ec.verify_environment import print_environment_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Seq2EC model")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--skip-env-check", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = Seq2ECConfig()
    if args.output_dir is not None:
        config.output_dir = args.output_dir

    if not args.skip_env_check:
        ok = print_environment_report(config)
        if not ok:
            raise SystemExit(1)

    data = load_ecbench_data(config.ecbench_data_dir, train_csv=config.train_csv, test_csv=config.test_csv)
    bundle = build_seq2ec_model(config, data.vocab)
    model = Seq2EC(bundle.encoder, bundle.decoder)
    _, train_loader, val_loader = build_dataloaders(config, batch_size=args.batch_size)

    out = Path(config.project_root) / config.output_dir
    out.mkdir(parents=True, exist_ok=True)

    if args.resume is not None:
        print(f"[train] resuming from {args.resume}")
        load_checkpoint(model, args.resume, map_location=args.device)

    print(f"[train] train_batches={len(train_loader)} val_batches={len(val_loader)}")
    history = run_curriculum(model=model, train_loader=train_loader, val_loader=val_loader, cfg=CurriculumConfig(device=args.device))

    history_path = out / "history.txt"
    history_path.write_text(str(history), encoding="utf-8")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    val_stats = evaluate_loss(model, val_loader, device, stage_name="final/val")
    checkpoint_path = out / "seq2ec_last.pt"
    print(f"[train] saving checkpoint to {checkpoint_path}")
    save_checkpoint(
        model,
        checkpoint_path,
        epoch=len(history["train"]),
        train_loss=history["train"][-1][1],
        val_loss=val_stats.loss,
        config=config,
        history_path=str(history_path),
        best_model_path=str(checkpoint_path),
    )
    print("[train] done")


if __name__ == "__main__":
    main()
