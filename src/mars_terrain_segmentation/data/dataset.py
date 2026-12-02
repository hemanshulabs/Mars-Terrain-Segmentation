"""PyTorch dataset for manifest-backed AI4Mars image segmentation samples."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from mars_terrain_segmentation.data.manifest import PROJECT_ROOT


class AI4MarsSegmentationDataset(Dataset[dict[str, Any]]):
    """Read image/label pairs from an audited CSV manifest.

    Images are returned as float tensors in [0, 1], masks as integer class IDs.
    If required masks are missing, fail by default; ``missing_mask_policy='skip'``
    explicitly excludes those rows and exposes their IDs through ``skipped_ids``.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        split: str,
        class_ids: set[int] | None = None,
        ignore_value: int = 255,
        input_size: tuple[int, int] | None = None,
        apply_masks: bool = True,
        required_masks: tuple[str, ...] = ("rover_mask", "range_mask"),
        missing_mask_policy: str = "error",
        validate_label_values: bool = False,
        mean: tuple[float, float, float] | None = None,
        std: tuple[float, float, float] | None = None,
        transform: Callable[..., dict[str, Any]] | None = None,
        dataset_root: str | Path | None = None,
        dataset_path_prefix: str | Path | None = None,
    ) -> None:
        if missing_mask_policy not in {"error", "skip"}:
            raise ValueError("missing_mask_policy must be 'error' or 'skip'")
        if (mean is None) != (std is None):
            raise ValueError("mean and std must either both be supplied or both be omitted")
        if std is not None and any(value <= 0 for value in std):
            raise ValueError("all normalization standard deviations must be positive")

        self.manifest_path = Path(manifest_path)
        self.dataset_root = Path(dataset_root) if dataset_root is not None else None
        self.dataset_path_prefix = (
            Path(dataset_path_prefix) if dataset_path_prefix is not None else None
        )
        if self.dataset_root is not None and self.dataset_path_prefix is None:
            raise ValueError("dataset_path_prefix is required when overriding dataset_root")
        self.split = split
        self.class_ids = class_ids or {0, 1, 2, 3}
        self.ignore_value = ignore_value
        self.input_size = input_size
        self.apply_masks = apply_masks
        self.validate_label_values = validate_label_values
        self.required_masks = required_masks if apply_masks else ()
        self.mean = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3) if mean else None
        self.std = np.asarray(std, dtype=np.float32).reshape(1, 1, 3) if std else None
        self.transform = transform
        self.skipped_ids: list[str] = []
        self.records: list[dict[str, str]] = []

        missing_required: list[str] = []
        with self.manifest_path.open(newline="", encoding="utf-8") as manifest_file:
            for row in csv.DictReader(manifest_file):
                if row["split"] != split:
                    continue
                missing = [field for field in self.required_masks if not row.get(field)]
                if missing:
                    self.skipped_ids.append(row["sample_id"])
                    if missing_mask_policy == "error":
                        missing_required.append(f"{row['sample_id']}: {', '.join(missing)}")
                        continue
                    continue
                for field in ("image", "label", *self.required_masks):
                    path = self._resolve_row_path(row[field])
                    if not path.is_file():
                        raise FileNotFoundError(f"Manifest path is missing for {row['sample_id']}: {path}")
                self.records.append(row)

        if missing_required:
            details = "; ".join(missing_required[:10])
            raise ValueError(
                f"{len(missing_required)} {split} rows lack required masks. "
                f"Resolve them or set missing_mask_policy='skip': {details}"
            )
        if not self.records:
            raise ValueError(f"No usable rows found for split {split!r} in {self.manifest_path}")

    def _resolve_row_path(self, value: str) -> Path:
        manifest_path = Path(value)
        if self.dataset_root is None:
            return PROJECT_ROOT / manifest_path
        if manifest_path.is_absolute():
            raise ValueError("Dataset-root override expects repository-relative manifest paths")
        try:
            dataset_relative_path = manifest_path.relative_to(self.dataset_path_prefix)
        except ValueError as error:
            raise ValueError(
                f"Manifest path {value!r} does not start with dataset path prefix "
                f"{str(self.dataset_path_prefix)!r}"
            ) from error
        return self.dataset_root / dataset_relative_path

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.records[index]
        image_path = self._resolve_row_path(row["image"])
        label_path = self._resolve_row_path(row["label"])

        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB")
        with Image.open(label_path) as source_label:
            if source_label.mode != "L":
                raise ValueError(f"Expected grayscale label for {row['sample_id']}, got {source_label.mode}")
            label = source_label.copy()

        if image.size != label.size:
            raise ValueError(
                f"Image/label size mismatch for {row['sample_id']}: "
                f"image={image.size}, label={label.size}"
            )

        label_array = np.asarray(label, dtype=np.uint8).copy()
        if self.apply_masks:
            for field in ("rover_mask", "range_mask"):
                mask_name = row.get(field, "")
                if not mask_name:
                    continue
                mask_path = self._resolve_row_path(mask_name)
                with Image.open(mask_path) as source_mask:
                    if source_mask.mode != "L":
                        raise ValueError(f"Expected grayscale {field} for {row['sample_id']}")
                    if source_mask.size != image.size:
                        raise ValueError(
                            f"{field} size mismatch for {row['sample_id']}: "
                            f"mask={source_mask.size}, image={image.size}"
                        )
                    mask_array = np.asarray(source_mask, dtype=np.uint8)
                if not np.isin(mask_array, (0, 1)).all():
                    raise ValueError(f"Expected binary {field} values 0/1 for {row['sample_id']}")
                label_array[mask_array == 1] = self.ignore_value

        if self.input_size is not None:
            height, width = self.input_size
            image = image.resize((width, height), resample=Image.Resampling.BILINEAR)
            label = Image.fromarray(label_array, mode="L").resize(
                (width, height), resample=Image.Resampling.NEAREST
            )
            label_array = np.asarray(label, dtype=np.uint8).copy()

        image_array = np.asarray(image, dtype=np.float32) / 255.0
        if self.transform is not None:
            augmented = self.transform(image=image_array, mask=label_array)
            image_array = augmented["image"]
            label_array = augmented["mask"]
        if isinstance(image_array, torch.Tensor):
            image_tensor = image_array
        else:
            image_array = np.asarray(image_array, dtype=np.float32)
            if image_array.ndim != 3 or image_array.shape[2] != 3:
                raise ValueError(f"Transform must return an HxWx3 image for {row['sample_id']}")
            if self.mean is not None and self.std is not None:
                image_array = (image_array - self.mean) / self.std
            image_tensor = torch.from_numpy(np.ascontiguousarray(image_array.transpose(2, 0, 1)))

        if isinstance(label_array, torch.Tensor):
            label_tensor = label_array.to(dtype=torch.long)
        else:
            label_array = np.asarray(label_array)
            if label_array.ndim != 2:
                raise ValueError(f"Transform must return an HxW label for {row['sample_id']}")
            label_tensor = torch.from_numpy(np.ascontiguousarray(label_array, dtype=np.int64))

        if self.validate_label_values:
            present_values = set(torch.unique(label_tensor).tolist())
            unexpected = present_values - self.class_ids - {self.ignore_value}
            if unexpected:
                raise ValueError(f"Unexpected label values for {row['sample_id']}: {sorted(unexpected)}")

        return {"image": image_tensor, "mask": label_tensor, "sample_id": row["sample_id"]}
