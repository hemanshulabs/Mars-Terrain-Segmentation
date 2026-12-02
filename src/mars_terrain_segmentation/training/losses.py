"""Loss functions that handle unlabeled/ignored terrain pixels safely."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def masked_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = 255,
) -> torch.Tensor | None:
    """Return mean cross entropy over labeled pixels, or None for all-ignore batches."""
    if logits.ndim != 4:
        raise ValueError(f"Expected BCHW logits, got shape {tuple(logits.shape)}")
    if targets.ndim != 3:
        raise ValueError(f"Expected BHW targets, got shape {tuple(targets.shape)}")
    if logits.shape[0] != targets.shape[0] or logits.shape[-2:] != targets.shape[-2:]:
        raise ValueError(
            f"Logit/target shape mismatch: logits={tuple(logits.shape)}, "
            f"targets={tuple(targets.shape)}"
        )

    valid = targets.ne(ignore_index)
    valid_pixels = valid.sum()
    if valid_pixels.item() == 0:
        return None

    summed_loss = F.cross_entropy(logits, targets, ignore_index=ignore_index, reduction="sum")
    return summed_loss / valid_pixels
