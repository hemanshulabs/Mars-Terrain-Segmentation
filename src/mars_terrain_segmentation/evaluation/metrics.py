"""Streaming confusion-matrix metrics for multiclass segmentation."""

from __future__ import annotations

from typing import Any

import torch


class SegmentationMetrics:
    """Accumulate per-class intersection/union and pixel accuracy, ignoring void labels."""

    def __init__(
        self,
        num_classes: int,
        *,
        ignore_index: int = 255,
        device: torch.device | str = "cpu",
    ) -> None:
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.confusion = torch.zeros(
            (num_classes, num_classes), dtype=torch.int64, device=device
        )

    @torch.no_grad()
    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        if logits.ndim != 4 or targets.ndim != 3:
            raise ValueError("Expected logits in BCHW format and targets in BHW format")
        if logits.shape[0] != targets.shape[0] or logits.shape[-2:] != targets.shape[-2:]:
            raise ValueError("Logit and target batch/spatial dimensions must match")

        predictions = logits.argmax(dim=1)
        valid = targets.ne(self.ignore_index)
        valid_targets = targets[valid].to(dtype=torch.int64)
        valid_predictions = predictions[valid].to(dtype=torch.int64)
        if valid_targets.numel() == 0:
            return
        if (valid_targets < 0).any() or (valid_targets >= self.num_classes).any():
            raise ValueError("Targets contain class IDs outside the configured range")

        encoded = valid_targets * self.num_classes + valid_predictions
        batch_confusion = torch.bincount(
            encoded, minlength=self.num_classes * self.num_classes
        ).reshape(self.num_classes, self.num_classes)
        self.confusion += batch_confusion.to(self.confusion.device)

    def compute(self, class_names: list[str] | None = None) -> dict[str, Any]:
        names = class_names or [str(index) for index in range(self.num_classes)]
        if len(names) != self.num_classes:
            raise ValueError("class_names length must equal num_classes")

        matrix = self.confusion.to(dtype=torch.float64)
        true_positive = matrix.diag()
        support = matrix.sum(dim=1)
        predicted = matrix.sum(dim=0)
        union = support + predicted - true_positive
        per_class_iou: dict[str, float | None] = {}
        for index, name in enumerate(names):
            per_class_iou[name] = (
                float((true_positive[index] / union[index]).item())
                if union[index] > 0
                else None
            )

        present = union > 0
        labeled_pixels = int(support.sum().item())
        mean_iou = (
            float((true_positive[present] / union[present]).mean().item())
            if present.any()
            else None
        )
        pixel_accuracy = (
            float((true_positive.sum() / support.sum()).item()) if labeled_pixels else None
        )
        return {
            "pixel_accuracy": pixel_accuracy,
            "miou": mean_iou,
            "per_class_iou": per_class_iou,
            "per_class_support": {name: int(support[i].item()) for i, name in enumerate(names)},
            "labeled_pixels": labeled_pixels,
            "confusion_matrix": self.confusion.cpu().tolist(),
        }
