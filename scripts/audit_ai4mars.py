"""Create the MSL NavCam dataset manifest and report file-pair coverage."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mars_terrain_segmentation.data.manifest import (  # noqa: E402
    audit_manifest_pixels,
    build_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "ai4mars_msl_navcam.json",
        help="Path to the JSON dataset contract.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional manifest output path (defaults to the path in the config).",
    )
    parser.add_argument(
        "--check-pixels",
        action="store_true",
        help="Decode images, labels, and available masks to validate sizes and pixel values (requires Pillow).",
    )
    parser.add_argument(
        "--sample-pixels-per-split",
        type=int,
        help="Decode only the first N records of each split instead of the full manifest.",
    )
    parser.add_argument(
        "--use-existing-manifest",
        action="store_true",
        help="Skip rebuilding the manifest and audit the existing generated CSV.",
    )
    args = parser.parse_args()

    try:
        manifest_path = (
            args.output.resolve()
            if args.output
            else PROJECT_ROOT / "data/interim/manifests/msl_navcam_v06.csv"
        )
        if not args.use_existing_manifest:
            reports = build_manifest(args.config.resolve(), manifest_path)
            all_pairs_valid = True
            for report in reports:
                all_pairs_valid &= not report.unmatched_labels
                print(
                    f"{report.split}: {report.paired_samples}/{report.label_files} labels paired; "
                    f"rover masks {report.rover_masks_found}/{report.paired_samples}; "
                    f"range masks {report.range_masks_found}/{report.paired_samples}"
                )
                if report.unmatched_labels:
                    print("  unmatched labels:")
                    for name in report.unmatched_labels[:10]:
                        print(f"    {name}")
            if not all_pairs_valid:
                print("Manifest written with matched rows only; resolve unmatched labels before training.")
                return 1
            print("Manifest written. Filename pairing and train/gold-test ID separation passed.")
        elif not manifest_path.is_file():
            parser.error(f"Existing manifest not found: {manifest_path}")
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    if not args.check_pixels:
        print("Pixel decoding, dimensions, class values, and mask alignment were not checked.")
        return 0

    try:
        pixel_counts, empty_labels, problems = audit_manifest_pixels(
            manifest_path,
            {int(class_id) for class_id in ("0", "1", "2", "3")},
            ignore_value=255,
            sample_per_split=args.sample_pixels_per_split,
        )
    except RuntimeError as error:
        parser.error(str(error))

    for split, counts in pixel_counts.items():
        print(
            f"{split}: class pixels "
            + ", ".join(f"{value}={counts[value]}" for value in (0, 1, 2, 3))
            + f", ignore={counts[255]}, all-ignore samples={empty_labels.get(split, 0)}"
        )
    if problems:
        print(f"Pixel audit found {len(problems)} issue(s):")
        for problem in problems[:20]:
            print(f"  {problem}")
        return 1

    scope = (
        f"the first {args.sample_pixels_per_split} per split"
        if args.sample_pixels_per_split
        else "all manifest records"
    )
    print(f"Pixel values and image/label/mask dimensions passed for {scope}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
