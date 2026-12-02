# Mars Terrain Segmentation

Research pipeline for pixel-level terrain classification in Mars rover imagery using NASA JPL's AI4Mars dataset. The project will compare segmentation models, evaluate per-class behavior on appropriately documented labels, and provide an interactive visualization demo.

> The demo is an ML visualization, not a rover navigation or safety system. Dataset layout, label mapping, masks, split definitions, and license must be verified against the selected official AI4Mars release before results are reported.

## Project status

The AI4Mars merged v0.6 copy is present locally under `data/raw/`. MSL NavCam file pairs and label pixels have been audited, a grouped train/validation/gold-test manifest has been created, and the PyTorch dataset adapter passed a two-sample DataLoader smoke check on each split at 256x256. A small U-Net baseline, ignore-aware cross-entropy, confusion-matrix metrics, and a reproducible train/validation CLI are implemented. One bounded CPU smoke run completed with one train and one validation batch; its metrics are not representative model results. The virtual environment currently has Pillow, NumPy, and CPU PyTorch; the full training/demo requirements are not installed. Dataset license and exact download provenance still need confirmation. See [the project brief](mars-terrain-segmentation.md), [data card](docs/data_card.md), and [architecture notes](docs/architecture.md).

## Repository map

```text
configs/                 Shared defaults and experiment configuration
data/                    Local-only dataset storage; see data/README.md
docs/                    Architecture, data provenance, and experiment notes
notebooks/               Exploratory analysis and visual error analysis
scripts/                 Thin command-line entry points
src/mars_terrain_segmentation/
  data/                  Dataset adapters, decoding, and dataloaders
  models/                Model construction and checkpoint interfaces
  training/              Losses, loops, callbacks, and reproducibility
  evaluation/            Metrics, reports, and benchmark utilities
  inference/             Preprocessing and prediction interfaces
  visualization/         Overlays, legends, and qualitative reports
app/                     Gradio demo, kept separate from ML core
tests/                   Focused unit and integration tests
```

## Setup

Use Python 3.11. Create the virtual environment once from the project folder:

```shell
python -m venv .venv
```

Activate it in **Windows Command Prompt (`cmd.exe`)**:

```bat
.venv\Scripts\activate.bat
```

Or in **Windows PowerShell**:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```shell
source .venv/bin/activate
```

When you're ready to install the full project dependencies, run:

```shell
python -m pip install -r requirements.txt
```

The requirements file installs the training, demo, and development extras declared in `pyproject.toml`. GPU-enabled PyTorch installation varies by platform; use the official PyTorch install selector rather than assuming a CUDA wheel.

## Docker development environment

Docker provides a consistent development/training environment; it does not bundle the dataset or checkpoints. By default, PyTorch resolves from the standard package index. Build and start the workspace with Docker Compose:

```bash
docker compose build ml
docker compose up -d ml
docker compose exec ml python --version
docker compose down
```

The `ml` service mounts the repository, so code and generated `data/`, `artifacts/`, and `outputs/` files remain on the host. Use the GPU profile only on a host configured for NVIDIA Container Toolkit / GPU passthrough:

```bash
docker compose --profile gpu run --rm ml-gpu python -c "import torch; print(torch.cuda.is_available())"
```

GPU passthrough exposes the device but does not select a CUDA-compatible PyTorch wheel. Before building for GPU use, choose the matching wheel index in the official PyTorch install selector and pass it as `TORCH_INDEX_URL` (for example through a local, untracked `.env` file). Keep the host driver, container runtime, and PyTorch wheel compatible. The image is a development workspace; a runnable Gradio service will be added once the app entry point and inference checkpoint contract exist.

## Workflow

1. Confirm the exact local archive provenance and image reuse/license terms. A small image/label/mask overlay spot check is available at `outputs/qa/msl_navcam_overlay_grid.png`; broaden visual review before reporting final results.
2. The loader and bounded training smoke checks are complete. Before full training, select the compute environment and consider a class-aware sampling/weighting experiment because big rock is rare. Keep original files under `data/raw/` and never commit dataset files.
3. Put experiment settings in `configs/`; keep training and evaluation runnable as scripts so results can be reproduced without notebook state.
4. Save checkpoints, logs, predictions, and reports under ignored `artifacts/` or `outputs/` paths. Record the config, seed, code revision, and dataset version with each run.
5. Report mIoU and per-class IoU, explain ignored pixels and label uncertainty, and retain qualitative failure examples.

## U-Net baseline training

The baseline uses the grouped manifest's `train` and `validation` partitions only; the gold-test split is not read by the training script. Loss and metrics ignore label value `255`, and batches with no labeled pixels are skipped safely. Class weighting is intentionally disabled for this first baseline so later imbalance-handling experiments can be compared against a simple reference.

To repeat the bounded one-batch-per-split end-to-end smoke run, execute:

```powershell
python scripts\train.py --max-epochs 1 --limit-train-batches 1 --limit-val-batches 1
```

This writes a short run under ignored `artifacts/runs/`. The first smoke run completed with train loss `1.24864` and validation loss `1.13463`; the validation batch contained labeled soil pixels only, so its mIoU is not meaningful as an overall score. A full run uses the configured 20 epochs and can take a long time, especially with the current CPU-only PyTorch install; launch that manually only when you are ready and have selected the intended compute environment:

```powershell
python scripts\train.py
```

Each run saves its resolved config, manifest SHA-256 and runtime metadata, per-epoch metrics, and `last.pt`/`best.pt` checkpoints.

### Kaggle GPU runs and resume

The prepared private [Mars Terrain Segmentation Kaggle notebook](https://www.kaggle.com/code/hemanshupatil28/mars-terrain-segmentation) attaches Kaggle's existing AI4Mars merged v0.6 dataset as a read-only input and the project's private code-and-manifest dataset. This avoids uploading a second copy of the large raw dataset. The notebook copies the code bundle into `/kaggle/working/mars-terrain-segmentation`; its training command uses:

```bash
python scripts/train.py \
  --device cuda \
  --manifest /kaggle/working/mars-terrain-segmentation/data/interim/manifests/msl_navcam_v06_grouped_splits.csv \
  --dataset-root /kaggle/input/datasets/jacobmiller2428/ai4mars-merged-0-6/ai4mars-dataset-merged-0.6
```

`--dataset-root` points to the mounted dataset directory containing `msl/`; the configured prefix is stripped from each manifest path before joining it to this root. Keep the manifest unchanged so the split and its checksum remain reproducible. This trainer uses one CUDA device; selecting a T4x2 notebook does not make this single-process script use both GPUs. When run from the project directory, results are written under `/kaggle/working/mars-terrain-segmentation/artifacts/runs/`. Before the notebook session ends, download or otherwise persist the entire run directory, especially `last.pt`, `best.pt`, `config.json`, `run_metadata.json`, and `history.jsonl`.

To continue a saved run, restore that run directory and repository, attach the identical manifest and data, and run:

```bash
python scripts/train.py \
  --device cuda \
  --manifest /kaggle/working/mars-terrain-segmentation/data/interim/manifests/msl_navcam_v06_grouped_splits.csv \
  --dataset-root /kaggle/input/datasets/jacobmiller2428/ai4mars-merged-0-6/ai4mars-dataset-merged-0.6 \
  --resume /kaggle/working/mars-terrain-segmentation/artifacts/runs/<run-name>/last.pt
```

Resume continues the configured epoch schedule and checks the saved config and manifest checksum. `--max-epochs` can cap a run for a manually managed session; it does not change the configured schedule. Check that CUDA is available in the active notebook before committing a long run, and save checkpoints out of the ephemeral session storage before it stops.

## Notebooks

Use notebooks for EDA, mask inspection, class-distribution plots, experiment-result exploration, and curated error analysis. Keep reusable data/model/training logic in `src/` and make final runs callable from scripts. See [notebooks/README.md](notebooks/README.md).
