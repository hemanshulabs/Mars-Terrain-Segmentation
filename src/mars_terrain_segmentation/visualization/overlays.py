"""Render paired AI4Mars images, labels, and masks for visual quality review."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mars_terrain_segmentation.data.manifest import PROJECT_ROOT


CLASS_NAMES = ("soil", "bedrock", "sand", "big rock")
CLASS_COLORS = (
    (234, 151, 71),
    (63, 171, 112),
    (246, 211, 72),
    (224, 75, 104),
)
IGNORE_COLOR = (42, 46, 54)
MASK_COLOR = (0, 222, 238)


def _read_masked_label(row: dict[str, str], ignore_index: int) -> tuple[np.ndarray, np.ndarray]:
    label_path = PROJECT_ROOT / row["label"]
    with Image.open(label_path) as image:
        if image.mode != "L":
            raise ValueError(f"Expected grayscale label for {row['sample_id']}, got {image.mode}")
        label = np.asarray(image, dtype=np.uint8).copy()

    masked = np.zeros(label.shape, dtype=bool)
    for field in ("rover_mask", "range_mask"):
        mask_path_value = row.get(field, "")
        if not mask_path_value:
            raise ValueError(f"Missing {field} for {row['sample_id']}")
        with Image.open(PROJECT_ROOT / mask_path_value) as image:
            if image.mode != "L" or image.size != (label.shape[1], label.shape[0]):
                raise ValueError(f"Invalid {field} mode or dimensions for {row['sample_id']}")
            mask = np.asarray(image, dtype=np.uint8)
        values = set(np.unique(mask).tolist())
        if not values <= {0, 1}:
            raise ValueError(f"Unexpected {field} values for {row['sample_id']}: {sorted(values)}")
        masked |= mask == 1

    label[masked] = ignore_index
    allowed_values = set(range(len(CLASS_NAMES))) | {ignore_index}
    observed = set(np.unique(label).tolist())
    if not observed <= allowed_values:
        raise ValueError(f"Unexpected label IDs for {row['sample_id']}: {sorted(observed)}")
    return label, masked


def _coverage_score(counts: np.ndarray) -> tuple[int, int, int, int, int]:
    present = counts > 0
    return (
        int(present.sum()),
        int(counts[3]),
        int(counts[2]),
        int(counts[1]),
        int(counts[0]),
    )


def _select_representative(
    rows: list[dict[str, str]],
    *,
    split: str,
    candidates_per_split: int,
    seed: int,
    ignore_index: int,
) -> tuple[dict[str, str], np.ndarray, np.ndarray]:
    split_rows = [row for row in rows if row["split"] == split]
    if not split_rows:
        raise ValueError(f"No rows found for split {split!r}")
    rng = random.Random(seed)
    candidates = rng.sample(split_rows, min(candidates_per_split, len(split_rows)))

    best: tuple[dict[str, str], np.ndarray, np.ndarray] | None = None
    best_score: tuple[int, int, int, int, int] | None = None
    for row in candidates:
        label, masked = _read_masked_label(row, ignore_index)
        counts = np.bincount(label[label != ignore_index], minlength=len(CLASS_NAMES))
        score = _coverage_score(counts)
        if best_score is None or score > best_score:
            best, best_score = (row, label, masked), score

    if best is None:
        raise RuntimeError(f"Could not select a representative sample for {split}")
    return best


def _label_rgb(label: np.ndarray, ignore_index: int) -> np.ndarray:
    colored = np.empty((*label.shape, 3), dtype=np.uint8)
    colored[:] = IGNORE_COLOR
    for class_id, color in enumerate(CLASS_COLORS):
        colored[label == class_id] = color
    colored[label == ignore_index] = IGNORE_COLOR
    return colored


def _overlay(image: np.ndarray, color_layer: np.ndarray, active: np.ndarray) -> np.ndarray:
    output = image.astype(np.float32)
    output[active] = output[active] * 0.48 + color_layer[active] * 0.52
    return np.clip(output, 0, 255).astype(np.uint8)


def _resize_rgb(array: np.ndarray, size: int, *, nearest: bool = False) -> Image.Image:
    image = Image.fromarray(array, mode="RGB")
    resampling = Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS
    return image.resize((size, size), resample=resampling)


def render_qa_grid(
    manifest_path: Path,
    output_path: Path,
    report_path: Path,
    *,
    candidates_per_split: int = 32,
    seed: int = 42,
    tile_size: int = 384,
    ignore_index: int = 255,
) -> dict[str, Any]:
    """Choose high-coverage samples and save a 3-split overlay grid and report."""
    if candidates_per_split < 1 or tile_size < 64:
        raise ValueError("candidates_per_split must be positive and tile_size at least 64")
    with manifest_path.open(newline="", encoding="utf-8") as manifest_file:
        rows = list(csv.DictReader(manifest_file))

    selected = [
        _select_representative(
            rows,
            split=split,
            candidates_per_split=candidates_per_split,
            seed=seed + offset,
            ignore_index=ignore_index,
        )
        for offset, split in enumerate(("train", "validation", "gold_test"))
    ]

    columns = ("Original image", "NAV class labels", "Labels over image", "Masked regions")
    margin, gap, title_height, row_heading_height, legend_height = 20, 12, 54, 34, 64
    width = margin * 2 + gap * (len(columns) - 1) + tile_size * len(columns)
    height = (
        margin * 2
        + title_height
        + len(selected) * (row_heading_height + tile_size + gap)
        + legend_height
    )
    canvas = Image.new("RGB", (width, height), (20, 23, 28))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((margin, margin), "AI4Mars MSL NavCam: paired image / label / mask QA", fill="white", font=font)

    report: dict[str, Any] = {
        "manifest": manifest_path.relative_to(PROJECT_ROOT).as_posix(),
        "seed": seed,
        "candidate_records_per_split": candidates_per_split,
        "ignore_index": ignore_index,
        "mask_semantics": "mask value 1 is excluded (rendered cyan)",
        "class_names_by_id": {str(index): name for index, name in enumerate(CLASS_NAMES)},
        "selected_samples": [],
    }

    y = margin + title_height
    for column_index, column in enumerate(columns):
        x = margin + column_index * (tile_size + gap)
        draw.text((x, y - 20), column, fill=(210, 216, 226), font=font)

    y += row_heading_height
    for row, label, masked in selected:
        with Image.open(PROJECT_ROOT / row["image"]) as source:
            image = source.convert("RGB")
        if image.size != (label.shape[1], label.shape[0]):
            raise ValueError(f"Image/label dimension mismatch for {row['sample_id']}")

        image_array = np.asarray(image, dtype=np.uint8)
        label_colors = _label_rgb(label, ignore_index)
        label_active = label != ignore_index
        mask_colors = np.empty_like(image_array)
        mask_colors[:] = MASK_COLOR
        panes = (
            _resize_rgb(image_array, tile_size),
            _resize_rgb(label_colors, tile_size, nearest=True),
            _resize_rgb(_overlay(image_array, label_colors, label_active), tile_size),
            _resize_rgb(_overlay(image_array, mask_colors, masked), tile_size),
        )
        row_title = f"{row['split']}  |  {row['sample_id']}"
        draw.text((margin, y - 18), row_title, fill=(245, 196, 102), font=font)
        for column_index, pane in enumerate(panes):
            x = margin + column_index * (tile_size + gap)
            canvas.paste(pane, (x, y))
        labeled_counts = np.bincount(label[label != ignore_index], minlength=len(CLASS_NAMES))
        report["selected_samples"].append(
            {
                "split": row["split"],
                "sample_id": row["sample_id"],
                "labeled_pixels_by_class": {
                    CLASS_NAMES[index]: int(labeled_counts[index])
                    for index in range(len(CLASS_NAMES))
                },
                "masked_pixels": int(masked.sum()),
            }
        )
        y += tile_size + gap + row_heading_height

    legend_y = height - margin - legend_height + 12
    x = margin
    for index, name in enumerate(CLASS_NAMES):
        draw.rectangle((x, legend_y, x + 14, legend_y + 14), fill=CLASS_COLORS[index])
        draw.text((x + 20, legend_y + 2), f"{index}: {name}", fill="white", font=font)
        x += 158
    draw.rectangle((x, legend_y, x + 14, legend_y + 14), fill=IGNORE_COLOR)
    draw.text((x + 20, legend_y + 2), "255: unlabeled", fill="white", font=font)
    x += 150
    draw.rectangle((x, legend_y, x + 14, legend_y + 14), fill=MASK_COLOR)
    draw.text((x + 20, legend_y + 2), "masked", fill="white", font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
