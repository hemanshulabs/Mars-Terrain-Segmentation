"""Build and audit an explicit image/label manifest for the MSL NavCam NAV data."""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_FIELDS = (
    "sample_id",
    "split",
    "mission",
    "camera",
    "taxonomy",
    "image",
    "label",
    "rover_mask",
    "range_mask",
)


@dataclass(frozen=True)
class SampleRecord:
    sample_id: str
    split: str
    mission: str
    camera: str
    taxonomy: str
    image: str
    label: str
    rover_mask: str
    range_mask: str


@dataclass(frozen=True)
class PairingReport:
    split: str
    label_files: int
    paired_samples: int
    unmatched_labels: tuple[str, ...]
    rover_masks_found: int
    range_masks_found: int


def _load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open(encoding="utf-8") as config_file:
        return json.load(config_file)


def _repo_relative(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def _mask_path(
    image_path: Path,
    mask_dir: Path,
    image_marker: str,
    mask_marker: str,
) -> Path | None:
    if image_marker not in image_path.stem:
        return None
    mask_name = image_path.stem.replace(image_marker, mask_marker, 1) + ".png"
    candidate = mask_dir / mask_name
    return candidate if candidate.is_file() else None


def _pair_split(
    *,
    split: str,
    image_dir: Path,
    label_dir: Path,
    label_suffix: str,
    config: dict[str, Any],
) -> tuple[list[SampleRecord], PairingReport]:
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {image_dir}")
    if not label_dir.is_dir():
        raise FileNotFoundError(f"Label directory does not exist: {label_dir}")

    images = {path.stem: path for path in image_dir.iterdir() if path.is_file()}
    labels = sorted(label_dir.glob("*.png"))
    records: list[SampleRecord] = []
    unmatched: list[str] = []
    rover_masks_found = 0
    range_masks_found = 0

    rover_dir = PROJECT_ROOT / config["dataset_root"] / config["rover_masks"]
    range_dir = PROJECT_ROOT / config["dataset_root"] / config["range_masks"]

    for label_path in labels:
        image_stem = label_path.stem
        if label_suffix and image_stem.endswith(label_suffix):
            image_stem = image_stem[: -len(label_suffix)]
        image_path = images.get(image_stem)
        if image_path is None:
            unmatched.append(label_path.name)
            continue

        rover_mask = _mask_path(
            image_path,
            rover_dir,
            config["image_marker"],
            config["rover_mask_marker"],
        )
        range_mask = _mask_path(
            image_path,
            range_dir,
            config["image_marker"],
            config["range_mask_marker"],
        )
        rover_masks_found += rover_mask is not None
        range_masks_found += range_mask is not None

        records.append(
            SampleRecord(
                sample_id=image_stem,
                split=split,
                mission=config["mission"],
                camera=config["camera"],
                taxonomy=config["taxonomy"],
                image=_repo_relative(image_path),
                label=_repo_relative(label_path),
                rover_mask=_repo_relative(rover_mask) if rover_mask else "",
                range_mask=_repo_relative(range_mask) if range_mask else "",
            )
        )

    report = PairingReport(
        split=split,
        label_files=len(labels),
        paired_samples=len(records),
        unmatched_labels=tuple(unmatched),
        rover_masks_found=rover_masks_found,
        range_masks_found=range_masks_found,
    )
    return records, report


def build_manifest(config_path: Path, output_path: Path | None = None) -> tuple[PairingReport, ...]:
    """Pair train and fixed gold-test labels with images, then write a CSV manifest."""
    config = _load_config(config_path)
    dataset_root = PROJECT_ROOT / config["dataset_root"]

    train_records, train_report = _pair_split(
        split="train_pool",
        image_dir=dataset_root / config["train_images"],
        label_dir=dataset_root / config["train_labels"],
        label_suffix="",
        config=config,
    )
    test_records, test_report = _pair_split(
        split="gold_test_min3",
        image_dir=dataset_root / config["test_images"],
        label_dir=dataset_root / config["test_labels"],
        label_suffix=config["test_label_suffix"],
        config=config,
    )

    train_ids = {record.sample_id for record in train_records}
    test_ids = {record.sample_id for record in test_records}
    overlap = train_ids & test_ids
    if overlap:
        raise ValueError(f"Train/gold-test image overlap detected: {sorted(overlap)[:10]}")

    destination = output_path or PROJECT_ROOT / config["manifest_output"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for record in sorted(train_records + test_records, key=lambda item: (item.split, item.sample_id)):
            writer.writerow(asdict(record))

    return train_report, test_report


def audit_manifest_pixels(
    manifest_path: Path,
    class_ids: set[int],
    ignore_value: int,
    sample_per_split: int | None = None,
) -> tuple[dict[str, Counter[int]], dict[str, int], list[str]]:
    """Decode manifest files to audit dimensions, label values, and empty masks."""
    try:
        from PIL import Image
    except ImportError as error:
        raise RuntimeError("Pixel auditing requires Pillow; install the project dependencies first.") from error

    pixel_counts: dict[str, Counter[int]] = {}
    empty_labels: Counter[str] = Counter()
    problems: list[str] = []
    allowed_values = class_ids | {ignore_value}

    with manifest_path.open(newline="", encoding="utf-8") as manifest_file:
        rows = list(csv.DictReader(manifest_file))
    if sample_per_split is not None:
        if sample_per_split < 1:
            raise ValueError("sample_per_split must be positive")
        selected: list[dict[str, str]] = []
        per_split: Counter[str] = Counter()
        for row in rows:
            if per_split[row["split"]] < sample_per_split:
                selected.append(row)
                per_split[row["split"]] += 1
        rows = selected

    for index, row in enumerate(rows, start=1):
        split = row["split"]
        counts = pixel_counts.setdefault(split, Counter())
        image_path = PROJECT_ROOT / row["image"]
        label_path = PROJECT_ROOT / row["label"]
        try:
            with Image.open(image_path) as image, Image.open(label_path) as label:
                if image.size != label.size:
                    problems.append(
                        f"Image/label dimensions differ: {row['sample_id']} "
                        f"image={image.size} label={label.size}"
                    )
                if label.mode != "L":
                    problems.append(f"Expected 8-bit grayscale label: {row['sample_id']} mode={label.mode}")
                # histogram() decodes the label, while image/mask checks below
                # remain header-only to keep full-corpus audits practical.
                histogram = label.histogram()
                present = {value for value, count in enumerate(histogram) if count}
                unexpected = present - allowed_values
                if unexpected:
                    problems.append(f"Unexpected label values for {row['sample_id']}: {sorted(unexpected)}")
                counts.update({value: amount for value, amount in enumerate(histogram) if amount})
                if not any(histogram[value] for value in class_ids):
                    empty_labels[split] += 1

                for field in ("rover_mask", "range_mask"):
                    if not row[field]:
                        continue
                    mask_path = PROJECT_ROOT / row[field]
                    with Image.open(mask_path) as mask:
                        if mask.size != label.size:
                            problems.append(
                                f"{field} dimensions differ: {row['sample_id']} "
                                f"mask={mask.size} label={label.size}"
                            )
                        if mask.mode != "L":
                            problems.append(f"Expected grayscale {field}: {row['sample_id']} mode={mask.mode}")
                        if sample_per_split is not None:
                            mask_values = {
                                value for value, amount in enumerate(mask.histogram()) if amount
                            }
                            if not mask_values <= {0, 1}:
                                problems.append(
                                    f"Unexpected {field} values for {row['sample_id']}: "
                                    f"{sorted(mask_values)}"
                                )
        except OSError as error:
            problems.append(f"Could not decode {row['sample_id']}: {error}")

        if sample_per_split is None and index % 2000 == 0:
            print(f"Decoded {index}/{len(rows)} manifest samples...", flush=True)

    return pixel_counts, dict(empty_labels), problems
