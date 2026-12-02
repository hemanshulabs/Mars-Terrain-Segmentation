# Notebook policy

Recommended notebooks:

- `01_dataset_eda.ipynb`: inspect verified manifests, image/mask pairs, label counts, and representative examples.
- `02_results_and_error_analysis.ipynb`: load saved predictions/reports, compare experiments, and curate failure cases.

Notebooks are for exploration and communication. Reusable transformations, metrics, model code, and training/evaluation logic belong in `src/`; long-running experiments should have script entry points and saved configs. Restart and run all cells before sharing a notebook, avoid machine-specific absolute paths, and do not store dataset contents or large predictions in notebook outputs.
