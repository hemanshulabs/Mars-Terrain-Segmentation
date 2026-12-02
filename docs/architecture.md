# Architecture and engineering boundaries

## Design goals

- Keep data interpretation explicit and testable. Dataset-specific IDs and mask rules belong in a verified dataset configuration, not scattered through model code.
- Separate reusable library code from orchestration: `src/` owns behavior; `scripts/` parses arguments and calls it; notebooks explore outputs.
- Make experiments reproducible by saving resolved configuration, seed, software environment, dataset identity, and checkpoint metadata with each run.
- Keep the demo as a thin client of the same inference API used elsewhere. It must not duplicate training preprocessing or class-color mappings.
- Treat benchmark results as artifacts with hardware, input dimensions, batch size, warm-up policy, and timing method recorded.

## Data flow

```text
official source -> data/raw -> verified adapter -> data/interim or dataloader
                -> transforms -> model -> logits/predictions
                -> metrics + qualitative reports / Gradio visualization
```

Raw data is immutable and local. Derived caches and all large outputs are reproducible and ignored by Git. Split logic must prevent related images or sequences from leaking across train and evaluation partitions when the source metadata allows that check.

## Package responsibilities

- `data/`: source-specific manifest parsing, image/mask decoding, ignore-region handling, transforms, and dataloaders.
- `models/`: architecture factories and checkpoint metadata; no dataset-path assumptions.
- `training/`: losses, optimizer/scheduler setup, train/validation loop, checkpointing, and run logging.
- `evaluation/`: confusion matrix, mIoU/per-class metrics, speed/parameter measurements, and report serialization.
- `inference/`: loading a trained checkpoint and the shared preprocessing/prediction contract.
- `visualization/`: class palette, overlays, and report figures shared by notebooks and demo.
- `app/`: upload handling, UI, and calls into `inference/`; no model-training code.

## Status and next verification gate before a full training run

The local v0.6 MSL NavCam NAV image/label pairs, pixel IDs, dimensions, and high-agreement min3 test membership have been audited. A grouped train/validation/gold-test manifest exists; the grouped training split excludes rows with gold-test site/drive overlap and the row missing its range mask. The dataset adapter passed a small per-split DataLoader smoke check. A small U-Net, ignore-aware loss, streaming segmentation metrics, and a CLI that reads only train/validation rows are implemented. The exact archive provenance and license are not recorded, and the min3 labels include all-ignore samples. See `docs/data_card.md` for counts and limits.

The bounded one-batch training smoke run completed and produced checkpoints, but its metrics cover too few labeled pixels/classes to assess performance. A three-sample overlay spot check found no obvious gross image/label/mask displacement; it is not exhaustive. Before a full run, choose the intended compute environment; the current local PyTorch build is CPU-only. Keep the fixed min3 gold test out of training and validation. Never infer a class mapping from a filename or palette alone.
