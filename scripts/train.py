"""Train the configured MSL NavCam U-Net baseline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mars_terrain_segmentation.training.engine import (  # noqa: E402
    load_experiment_config,
    train_experiment,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/msl_navcam_unet_baseline.json",
        help="Experiment JSON configuration.",
    )
    parser.add_argument("--device", help="Override configured device, e.g. cpu, cuda, or auto.")
    parser.add_argument("--manifest", type=Path, help="Override the grouped split CSV path (for example, a Kaggle input path).")
    parser.add_argument("--dataset-root", type=Path, help="Root of the extracted dataset; manifest paths below data.dataset_path_prefix are resolved under this directory.")
    parser.add_argument("--resume", type=Path, help="Resume a run from its last.pt checkpoint.")
    parser.add_argument(
        "--max-epochs",
        type=int,
        help="Run at most this many epochs; useful for a short manual smoke run.",
    )
    parser.add_argument("--limit-train-batches", type=int, help="Limit training batches per epoch.")
    parser.add_argument("--limit-val-batches", type=int, help="Limit validation batches per epoch.")
    args = parser.parse_args()

    for name in ("max_epochs", "limit_train_batches", "limit_val_batches"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")

    try:
        config = load_experiment_config(args.config.resolve())
        run_dir = train_experiment(
            config,
            device_override=args.device,
            manifest_override=args.manifest,
            dataset_root_override=args.dataset_root,
            resume_from=args.resume,
            max_epochs=args.max_epochs,
            limit_train_batches=args.limit_train_batches,
            limit_val_batches=args.limit_val_batches,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        parser.error(str(error))

    print(f"Training run complete. Artifacts: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
