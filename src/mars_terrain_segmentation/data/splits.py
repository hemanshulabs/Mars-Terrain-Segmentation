"""Create reproducible MSL train/validation splits without gold-scene leakage."""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from mars_terrain_segmentation.data.manifest import PROJECT_ROOT


def site_drive_group(sample_id: str) -> str:
    """Read the fixed-width MSL EDR site and drive fields from a sample ID."""
    try:
        suffix = sample_id.split("EDR_", maxsplit=1)[1]
    except IndexError as error:
        raise ValueError(f"Not an MSL EDR sample ID: {sample_id}") from error
    if len(suffix) != 19:
        raise ValueError(f"Unexpected MSL EDR filename field length for {sample_id}: {len(suffix)}")

    sample_type, site, drive = suffix[0], suffix[1:4], suffix[4:8]
    if not sample_type.isalnum() or not site.isalnum() or not drive.isalnum():
        raise ValueError(f"Malformed MSL EDR site/drive fields for {sample_id}")
    return f"{site}-{drive}"


def _choose_validation_groups(
    groups: dict[str, list[dict[str, str]]],
    target_count: int,
    seed: int,
) -> set[str]:
    """Solve a small subset-sum problem to approach a target without splitting groups."""
    if target_count <= 0 or not groups:
        return set()

    group_items = list(groups.items())
    random.Random(seed).shuffle(group_items)
    total_records = sum(len(rows) for rows in groups.values())
    max_group_size = max(len(rows) for rows in groups.values())
    limit = min(total_records, target_count + max_group_size)

    reachable = bytearray(limit + 1)
    previous_sum = [-1] * (limit + 1)
    previous_group = [-1] * (limit + 1)
    reachable[0] = 1

    for group_index, (_, records) in enumerate(group_items):
        group_size = len(records)
        for subtotal in range(limit - group_size, -1, -1):
            new_total = subtotal + group_size
            if reachable[subtotal] and not reachable[new_total]:
                reachable[new_total] = 1
                previous_sum[new_total] = subtotal
                previous_group[new_total] = group_index

    best_total = min(
        (count for count, can_reach in enumerate(reachable) if can_reach),
        key=lambda count: (abs(count - target_count), count > target_count, count),
    )

    selected: set[str] = set()
    cursor = best_total
    while cursor:
        group_index = previous_group[cursor]
        if group_index < 0:
            raise RuntimeError(f"Could not reconstruct validation selection for count {best_total}")
        selected.add(group_items[group_index][0])
        cursor = previous_sum[cursor]
    return selected


def create_grouped_splits(
    source_manifest: Path,
    output_manifest: Path,
    summary_path: Path,
    *,
    validation_fraction: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Write train/validation/gold-test rows and quarantine incomplete/leaky train rows."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")

    with source_manifest.open(newline="", encoding="utf-8") as source_file:
        rows = list(csv.DictReader(source_file))
    if not rows:
        raise ValueError(f"Source manifest is empty: {source_manifest}")

    test_rows = [row for row in rows if row["split"] == "gold_test_min3"]
    source_train_rows = [row for row in rows if row["split"] == "train_pool"]
    if not test_rows or not source_train_rows:
        raise ValueError("Expected train_pool and gold_test_min3 rows in the source manifest")

    groups_by_row = {row["sample_id"]: site_drive_group(row["sample_id"]) for row in rows}
    gold_groups = {groups_by_row[row["sample_id"]] for row in test_rows}
    candidates: list[dict[str, str]] = []
    excluded_missing_masks: list[dict[str, str]] = []
    excluded_gold_scene_overlap: list[dict[str, str]] = []

    for row in source_train_rows:
        if not row.get("rover_mask") or not row.get("range_mask"):
            row["split"] = "excluded_missing_masks"
            excluded_missing_masks.append(row)
        elif groups_by_row[row["sample_id"]] in gold_groups:
            row["split"] = "excluded_gold_scene_overlap"
            excluded_gold_scene_overlap.append(row)
        else:
            candidates.append(row)

    grouped_candidates: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in candidates:
        grouped_candidates[groups_by_row[row["sample_id"]]].append(row)

    target_validation_count = round(len(candidates) * validation_fraction)
    validation_groups = _choose_validation_groups(
        grouped_candidates,
        target_validation_count,
        seed,
    )

    for row in candidates:
        row["split"] = (
            "validation" if groups_by_row[row["sample_id"]] in validation_groups else "train"
        )
    for row in test_rows:
        row["split"] = "gold_test"

    output_rows = source_train_rows + test_rows
    fields = list(rows[0].keys())
    if "scene_group" not in fields:
        fields.append("scene_group")
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with output_manifest.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        for row in sorted(output_rows, key=lambda item: (item["split"], item["sample_id"])):
            writer.writerow({**row, "scene_group": groups_by_row[row["sample_id"]]})

    split_groups: dict[str, set[str]] = defaultdict(set)
    split_counts: Counter[str] = Counter()
    for row in output_rows:
        split_counts[row["split"]] += 1
        split_groups[row["split"]].add(groups_by_row[row["sample_id"]])

    for left, right in (("train", "validation"), ("train", "gold_test"), ("validation", "gold_test")):
        overlap = split_groups[left] & split_groups[right]
        if overlap:
            raise ValueError(f"Scene-group leakage between {left} and {right}: {sorted(overlap)[:10]}")

    summary: dict[str, Any] = {
        "source_manifest": source_manifest.relative_to(PROJECT_ROOT).as_posix(),
        "output_manifest": output_manifest.relative_to(PROJECT_ROOT).as_posix(),
        "grouping_key": "MSL EDR site-drive fields",
        "grouping_rationale": "Keep images from the same rover site and drive position in one split.",
        "validation_fraction_target": validation_fraction,
        "seed": seed,
        "counts": dict(split_counts),
        "scene_groups": {name: len(values) for name, values in split_groups.items()},
        "excluded_missing_masks": len(excluded_missing_masks),
        "excluded_gold_scene_overlap": len(excluded_gold_scene_overlap),
        "validation_fraction_actual": split_counts["validation"] / len(candidates),
        "scene_group_overlap_checks": "passed",
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
