"""Create fixed, leakage-aware MSL NavCam train/validation/gold-test manifests."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mars_terrain_segmentation.data.splits import create_grouped_splits  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=PROJECT_ROOT / "data/interim/manifests/msl_navcam_v06.csv",
    )
    parser.add_argument(
        "--output-manifest",
        type=Path,
        default=PROJECT_ROOT / "data/interim/manifests/msl_navcam_v06_grouped_splits.csv",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=PROJECT_ROOT / "data/interim/manifests/msl_navcam_v06_split_summary.json",
    )
    args = parser.parse_args()

    try:
        summary = create_grouped_splits(
            args.source_manifest.resolve(),
            args.output_manifest.resolve(),
            args.summary.resolve(),
            validation_fraction=args.validation_fraction,
            seed=args.seed,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        parser.error(str(error))

    print(f"Wrote {summary['output_manifest']}")
    print(f"Rows by split: {summary['counts']}")
    print(f"Scene groups by split: {summary['scene_groups']}")
    print(f"Excluded for missing masks: {summary['excluded_missing_masks']}")
    print(f"Excluded for gold-test scene overlap: {summary['excluded_gold_scene_overlap']}")
    print(f"Validation fraction: {summary['validation_fraction_actual']:.3%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
