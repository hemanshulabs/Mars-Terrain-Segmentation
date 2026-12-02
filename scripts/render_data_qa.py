"""Create a representative visual QA grid from the grouped MSL NavCam manifest."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mars_terrain_segmentation.visualization.overlays import render_qa_grid  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "data/interim/manifests/msl_navcam_v06_grouped_splits.csv",
    )
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs/qa/msl_navcam_overlay_grid.png")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "outputs/qa/msl_navcam_overlay_report.json")
    parser.add_argument("--candidates-per-split", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tile-size", type=int, default=384)
    args = parser.parse_args()

    try:
        report = render_qa_grid(
            args.manifest.resolve(),
            args.output.resolve(),
            args.report.resolve(),
            candidates_per_split=args.candidates_per_split,
            seed=args.seed,
            tile_size=args.tile_size,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        parser.error(str(error))

    print(f"Overlay grid: {args.output.resolve()}")
    print(f"Sample report: {args.report.resolve()}")
    for sample in report["selected_samples"]:
        print(f"{sample['split']}: {sample['sample_id']} {sample['labeled_pixels_by_class']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
