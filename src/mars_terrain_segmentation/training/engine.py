"""Reproducible train/validation loop for the MSL NavCam U-Net baseline."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from mars_terrain_segmentation.data.dataset import AI4MarsSegmentationDataset
from mars_terrain_segmentation.evaluation.metrics import SegmentationMetrics
from mars_terrain_segmentation.models.unet import UNet
from mars_terrain_segmentation.training.losses import masked_cross_entropy


def load_experiment_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    required_sections = {"data", "model", "training", "output"}
    missing = required_sections - config.keys()
    if missing:
        raise ValueError(f"Experiment config is missing sections: {sorted(missing)}")
    return config


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but this PyTorch environment has no CUDA device")
    return device


def _make_loader(
    manifest_path: Path,
    split: str,
    *,
    input_size: tuple[int, int],
    batch_size: int,
    num_workers: int,
    ignore_index: int,
    class_ids: set[int],
    seed: int,
    shuffle: bool,
    pin_memory: bool,
    dataset_root: Path | None,
    dataset_path_prefix: Path | None,
) -> DataLoader[dict[str, Any]]:
    dataset = AI4MarsSegmentationDataset(
        manifest_path,
        split=split,
        class_ids=class_ids,
        ignore_value=ignore_index,
        input_size=input_size,
        apply_masks=True,
        missing_mask_policy="error",
        validate_label_values=True,
        dataset_root=dataset_root,
        dataset_path_prefix=dataset_path_prefix,
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
        drop_last=False,
    )


def _run_epoch(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    *,
    device: torch.device,
    ignore_index: int,
    class_names: list[str],
    optimizer: torch.optim.Optimizer | None,
    limit_batches: int | None = None,
) -> dict[str, Any]:
    training = optimizer is not None
    phase = "train" if training else "validation"
    model.train(training)
    metrics = SegmentationMetrics(len(class_names), ignore_index=ignore_index, device=device)
    loss_sum = 0.0
    labeled_pixels = 0
    skipped_all_ignore_batches = 0
    processed_batches = 0
    start = time.perf_counter()
    total_batches = len(loader)
    target_batches = min(total_batches, limit_batches) if limit_batches is not None else total_batches
    progress_interval = max(1, target_batches // 10)

    for batch_index, batch in enumerate(loader):
        if limit_batches is not None and batch_index >= limit_batches:
            break
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["mask"].to(device, non_blocking=True)
        processed_batches += 1

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = masked_cross_entropy(logits, targets, ignore_index=ignore_index)
            if training and loss is not None:
                loss.backward()
                optimizer.step()

        if loss is None:
            skipped_all_ignore_batches += 1
        else:
            valid_count = int(targets.ne(ignore_index).sum().item())
            loss_sum += float(loss.detach().item()) * valid_count
            labeled_pixels += valid_count
            metrics.update(logits.detach(), targets)

        if (
            processed_batches == 1
            or processed_batches % progress_interval == 0
            or processed_batches == target_batches
        ):
            average_loss = f"{loss_sum / labeled_pixels:.5f}" if labeled_pixels else "n/a"
            print(
                f"{phase} batch={processed_batches}/{target_batches} loss={average_loss} "
                f"labeled_pixels={labeled_pixels:,} skipped_all_ignore={skipped_all_ignore_batches} "
                f"elapsed={time.perf_counter() - start:.1f}s",
                flush=True,
            )

    if processed_batches == 0:
        raise RuntimeError("The data loader produced no batches")
    if labeled_pixels == 0:
        raise RuntimeError("The processed batches contained no labeled pixels")

    results = metrics.compute(class_names)
    results["loss"] = loss_sum / labeled_pixels
    results["batches"] = processed_batches
    results["skipped_all_ignore_batches"] = skipped_all_ignore_batches
    results["seconds"] = time.perf_counter() - start
    return results


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    temporary_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def _reconcile_history(
    history_path: Path,
    completed_epoch: int,
    checkpoint_record: dict[str, Any] | None,
) -> None:
    """Keep history aligned with the last durable checkpoint after interruption."""
    records: list[dict[str, Any]] = []
    with history_path.open(encoding="utf-8") as history_file:
        for line in history_file:
            if line.strip():
                record = json.loads(line)
                if int(record["epoch"]) <= completed_epoch:
                    records.append(record)
    completed_recorded = any(int(record["epoch"]) == completed_epoch for record in records)
    if checkpoint_record is not None and not completed_recorded:
        records.append(checkpoint_record)
    temporary_path = history_path.with_name(f".{history_path.name}.{os.getpid()}.tmp")
    with temporary_path.open("w", encoding="utf-8") as history_file:
        for record in sorted(records, key=lambda item: int(item["epoch"])):
            history_file.write(json.dumps(record, allow_nan=False) + "\n")
    temporary_path.replace(history_path)


def train_experiment(
    config: dict[str, Any],
    *,
    device_override: str | None = None,
    manifest_override: Path | None = None,
    dataset_root_override: Path | None = None,
    resume_from: Path | None = None,
    max_epochs: int | None = None,
    limit_train_batches: int | None = None,
    limit_val_batches: int | None = None,
) -> Path:
    data_config = config["data"]
    model_config = config["model"]
    training_config = config["training"]
    output_config = config["output"]
    seed = int(training_config["seed"])
    _seed_everything(seed)

    device = _resolve_device(device_override or training_config.get("device", "auto"))
    class_names = list(data_config["class_names"])
    class_ids = set(range(len(class_names)))
    ignore_index = int(data_config["ignore_index"])
    input_size = tuple(int(dimension) for dimension in data_config["input_size"])
    if len(input_size) != 2 or min(input_size) < 32:
        raise ValueError("data.input_size must contain height and width of at least 32")

    manifest_path = manifest_override or Path(data_config["manifest"])
    if not manifest_path.is_absolute():
        manifest_path = Path.cwd() / manifest_path
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Grouped split manifest not found: {manifest_path}")
    dataset_root = dataset_root_override.resolve() if dataset_root_override else None
    dataset_path_prefix = (
        Path(data_config["dataset_path_prefix"])
        if data_config.get("dataset_path_prefix")
        else None
    )

    batch_size = int(training_config["batch_size"])
    workers = int(training_config["num_workers"])
    pin_memory = device.type == "cuda"
    train_loader = _make_loader(
        manifest_path,
        "train",
        input_size=input_size,
        batch_size=batch_size,
        num_workers=workers,
        ignore_index=ignore_index,
        class_ids=class_ids,
        seed=seed,
        shuffle=True,
        pin_memory=pin_memory,
        dataset_root=dataset_root,
        dataset_path_prefix=dataset_path_prefix,
    )
    validation_loader = _make_loader(
        manifest_path,
        "validation",
        input_size=input_size,
        batch_size=batch_size,
        num_workers=workers,
        ignore_index=ignore_index,
        class_ids=class_ids,
        seed=seed + 1,
        shuffle=False,
        pin_memory=pin_memory,
        dataset_root=dataset_root,
        dataset_path_prefix=dataset_path_prefix,
    )

    model = UNet(
        in_channels=int(model_config["in_channels"]),
        num_classes=len(class_names),
        base_channels=int(model_config["base_channels"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_config["learning_rate"]),
        weight_decay=float(training_config["weight_decay"]),
    )
    configured_epochs = int(training_config["epochs"])
    if configured_epochs < 1:
        raise ValueError("training.epochs must be at least 1")
    final_epoch = min(configured_epochs, max_epochs) if max_epochs is not None else configured_epochs
    if final_epoch < 1:
        raise ValueError("The experiment must run for at least one epoch")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=configured_epochs)

    if resume_from is not None:
        resume_from = resume_from.resolve()
        if resume_from.name != "last.pt":
            raise ValueError("Resume from the run's last.pt checkpoint, not best.pt")
        if not resume_from.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_from}")
        run_dir = resume_from.parent
        config_path = run_dir / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"Run config is missing beside checkpoint: {config_path}")
        saved_config = json.loads(config_path.read_text(encoding="utf-8"))
        if saved_config != config:
            raise ValueError("Resume config differs from the config saved with the checkpoint")
    else:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        experiment_name = str(output_config["experiment_name"])
        run_dir = Path(output_config["root"]) / f"{experiment_name}_{timestamp}"
        if not run_dir.is_absolute():
            run_dir = Path.cwd() / run_dir
        run_dir.mkdir(parents=True, exist_ok=False)
        _write_json(run_dir / "config.json", config)

    history_path = run_dir / "history.jsonl"
    best_miou = float("-inf")
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    manifest_sha256 = _sha256(manifest_path)
    metadata_path = run_dir / "run_metadata.json"
    if resume_from is None:
        _write_json(
            metadata_path,
            {
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "python_version": sys.version,
                "platform": platform.platform(),
                "pytorch_version": torch.__version__,
                "numpy_version": np.__version__,
                "device": str(device),
                "manifest": str(manifest_path),
                "manifest_sha256": manifest_sha256,
                "dataset_root": str(dataset_root) if dataset_root else None,
                "train_rows": len(train_loader.dataset),
                "validation_rows": len(validation_loader.dataset),
                "model": model_config,
                "parameter_count": parameter_count,
                "seed": seed,
            },
        )
    else:
        if not history_path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError("Resume run is missing its history or metadata file")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("manifest_sha256") != manifest_sha256:
            raise ValueError("Resume manifest checksum differs from the original run")
        with (run_dir / "resume_events.jsonl").open("a", encoding="utf-8") as events_file:
            events_file.write(
                json.dumps(
                    {
                        "resumed_at_utc": datetime.now(timezone.utc).isoformat(),
                        "device": str(device),
                        "manifest": str(manifest_path),
                        "dataset_root": str(dataset_root) if dataset_root else None,
                    }
                )
                + "\n"
            )

    start_epoch = 1
    if resume_from is not None:
        checkpoint = torch.load(resume_from, map_location=device, weights_only=True)
        checkpoint_epoch = int(checkpoint["epoch"])
        checkpoint_manifest_sha256 = checkpoint.get("manifest_sha256")
        if checkpoint_manifest_sha256 and checkpoint_manifest_sha256 != manifest_sha256:
            raise ValueError("Resume checkpoint manifest checksum differs from the current manifest")
        if checkpoint.get("total_epochs", configured_epochs) != configured_epochs:
            raise ValueError("Checkpoint epoch schedule differs from training.epochs")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler_state = checkpoint.get("scheduler_state_dict")
        if scheduler_state is not None:
            scheduler.load_state_dict(scheduler_state)
        else:
            # Version-1 checkpoints did not persist scheduler state. Recover it only
            # when their saved LR matches the configured full-run cosine schedule.
            saved_lr = float(optimizer.param_groups[0]["lr"])
            initial_lr = float(
                optimizer.param_groups[0].get("initial_lr", training_config["learning_rate"])
            )
            expected_lr = initial_lr * (1 + math.cos(math.pi * checkpoint_epoch / configured_epochs)) / 2
            if not math.isclose(saved_lr, expected_lr, rel_tol=1e-4, abs_tol=1e-9):
                raise ValueError(
                    "This older checkpoint's scheduler horizon cannot be recovered safely. "
                    "Only checkpoints from a full configured-epoch run can be resumed."
                )
            legacy_state = scheduler.state_dict()
            legacy_state["last_epoch"] = checkpoint_epoch
            legacy_state["_step_count"] = checkpoint_epoch + 1
            legacy_state["_last_lr"] = [group["lr"] for group in optimizer.param_groups]
            scheduler.load_state_dict(legacy_state)
        start_epoch = checkpoint_epoch + 1
        best_miou_value = checkpoint.get("best_miou")
        if best_miou_value is None and (run_dir / "best.pt").is_file():
            best_checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
            best_miou_value = best_checkpoint.get("validation_metrics", {}).get("miou")
        if best_miou_value is None:
            best_miou_value = checkpoint.get("validation_metrics", {}).get("miou")
        best_miou = float(best_miou_value) if best_miou_value is not None else float("-inf")
        _reconcile_history(history_path, checkpoint_epoch, checkpoint.get("history_record"))
        if start_epoch > configured_epochs:
            raise ValueError("Checkpoint already completed all configured epochs")
        if start_epoch > final_epoch:
            raise ValueError("--max-epochs is earlier than the resume checkpoint")

    print(
        f"device={device} parameters={parameter_count:,} "
        f"train_rows={len(train_loader.dataset):,} validation_rows={len(validation_loader.dataset):,}"
    )

    for epoch in range(start_epoch, final_epoch + 1):
        learning_rate_used = optimizer.param_groups[0]["lr"]
        train_metrics = _run_epoch(
            model,
            train_loader,
            device=device,
            ignore_index=ignore_index,
            class_names=class_names,
            optimizer=optimizer,
            limit_batches=limit_train_batches,
        )
        validation_metrics = _run_epoch(
            model,
            validation_loader,
            device=device,
            ignore_index=ignore_index,
            class_names=class_names,
            optimizer=None,
            limit_batches=limit_val_batches,
        )
        scheduler.step()

        record = {
            "epoch": epoch,
            "learning_rate": learning_rate_used,
            "train": train_metrics,
            "validation": validation_metrics,
        }
        score = validation_metrics["miou"]
        improved = score is not None and score > best_miou
        if improved:
            best_miou = float(score)
        checkpoint = {
            "format_version": 2,
            "epoch": epoch,
            "total_epochs": configured_epochs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "config": config,
            "class_names": class_names,
            "ignore_index": ignore_index,
            "validation_metrics": validation_metrics,
            "best_miou": best_miou,
            "manifest_sha256": manifest_sha256,
            "seed": seed,
        }
        checkpoint["history_record"] = record
        _atomic_torch_save(checkpoint, run_dir / "last.pt")
        if improved:
            _atomic_torch_save(checkpoint, run_dir / "best.pt")
        with history_path.open("a", encoding="utf-8") as history_file:
            history_file.write(json.dumps(record, allow_nan=False) + "\n")

        print(
            f"epoch={epoch}/{final_epoch} "
            f"train_loss={train_metrics['loss']:.5f} train_miou={train_metrics['miou']} "
            f"val_loss={validation_metrics['loss']:.5f} val_miou={validation_metrics['miou']} "
            f"skipped_all_ignore={train_metrics['skipped_all_ignore_batches']}"
        )

    return run_dir
