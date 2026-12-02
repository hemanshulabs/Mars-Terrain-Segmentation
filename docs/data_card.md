# AI4Mars data card

## Provenance and rights

- Dataset family: AI4Mars, merged dataset v0.6 as identified by the extracted folder and its local `changelog.md`.
- NASA catalog record: [AI4Mars: A Dataset for Terrain-Aware Autonomous Driving on Mars](https://catalog.data.gov/dataset/ai4mars-a-dataset-for-terrain-aware-autonomous-driving-on-mars). The record identifies NASA JPL as publisher and public access; the catalog does not specify a dataset license.
- Exact archive download URL, download date, checksum, and provenance of this v0.6 copy: not recorded locally. Do not claim a checksum or license that has not been verified.
- The extracted data directory contains no license file. Confirm image reuse/redistribution terms before publishing dataset samples or hosting them in a public demo. This project does not commit the dataset.

## Selected first experiment slice

- Rover/camera/taxonomy: Curiosity (MSL), NavCam EDR, NAV classes only.
- Dataset root: `data/raw/ai4mars-dataset-merged-0.6/ai4mars-dataset-merged-0.6/`.
- Image format/path: `.JPG` files under `msl/ncam/images/edr/`.
- Training labels: `.png` files under `msl/ncam/labels/train/`; labels pair to images by matching stem.
- Fixed high-agreement test labels: `msl/ncam/labels/test/masked-gold-min3-100agree/`; remove the `_merged` suffix from the label stem to pair to the EDR image.
- NAV pixel mapping from the local `info.md` and `label_keys.json`: `0=soil`, `1=bedrock`, `2=sand`, `3=big rock`, `255=unlabeled`.
- Loss/evaluation ignore value: `255`.
- Rover and range masks: `msl/ncam/images/mxy/` and `msl/ncam/images/rng-30m/`; local dataset notes say mask pixels with value `1` are masked. The first manifest audit found rover masks for all 16,064 train and 322 test records, and range masks for 16,063 train and all 322 test records. The missing training range mask belongs to sample `NLB_432655207EDR_F0160148NCAM00394M1` and must be handled explicitly.
- Local pairing audit: all 16,064 train labels and all 322 min3 test labels paired by filename; no train/test image-ID overlap was found.
- Leakage-aware split audit: grouped by the MSL EDR site-drive fields documented in the [JPL MSL Camera SIS](https://planetarydata.jpl.nasa.gov/img/data/msl/MSLMOS_1XXX/DOCUMENT/MSL_CAMERA_SIS.PDF). The derived split has 13,257 train, 2,340 validation, and 322 gold-test records. Validation is 15.003% of eligible training rows; whole site-drive groups are kept together, and train/validation/gold-test groups are disjoint.
- Quarantined training rows: 466 share a site-drive group with gold-test data; one lacks a range mask. These exclusions are represented explicitly in the derived manifest.
- Full label-pixel audit: every label decoded as 8-bit grayscale; all values were within `{0,1,2,3,255}`; image/label dimensions matched for every row, and all present rover/range masks had matching dimensions. A follow-up check found only `{0,1}` in both mask types across 32 deterministic random records in each derived split (train, validation, gold test); mask pixels were not exhaustively scanned.
- Fully unlabeled masks: 163 of 16,064 training labels and 35 of 322 gold-test labels contain only `255`. They provide no supervised pixels; the eventual training loop must skip an all-ignore batch safely, and evaluation should report that only 287 gold-test masks contain labeled pixels.
- Training-pool pixel counts before applying masks: soil (`0`) 3,485,135,841; bedrock (`1`) 4,660,855,168; sand (`2`) 1,126,246,813; big rock (`3`) 86,225,600; ignore (`255`) 7,485,861,442. Big rock is about 0.92% of labeled training pixels, so class imbalance handling is required.
- Gold-test pixel counts before applying masks: soil (`0`) 60,069,019; bedrock (`1`) 26,192,939; sand (`2`) 30,639,905; big rock (`3`) 77,698; ignore (`255`) 220,661,911.
- Split artifacts: `data/interim/manifests/msl_navcam_v06_grouped_splits.csv` and `data/interim/manifests/msl_navcam_v06_split_summary.json` (generated locally and ignored by Git). Recreate with `python scripts/create_msl_splits.py`; default seed is 42 and target validation fraction is 15%.
- Label agreement: the local dataset `info.md` describes train labels as merged crowd labels and `min3` test labels as requiring agreement from all three experts for included pixels.
- Duplicate/near-duplicate frames and full checksums: not audited yet.

## Scope exclusions and limitations

- MER training labels are in `merged-unmasked/`; MER is excluded from the first experiment until its mask handling and naming rules are implemented.
- M2020 NAV labels may be considered separately, but the local v0.6 notes say there is no expert test set for M2020. `M2020_GEO` uses a different label taxonomy and is not part of this four-class experiment.
- Crowd labels are noisy and class distribution is expected to be imbalanced. Report per-class IoU and failure cases, not only pixel accuracy or one aggregate score.

## Preprocessing and generated artifacts

- Raw files are left unchanged under `data/raw/`.
- The pairing audit writes `data/interim/manifests/msl_navcam_v06.csv`; the split script writes the grouped manifest and summary above. These derived artifacts are local and ignored by Git.
- The PyTorch dataset adapter passed a local DataLoader smoke check using the grouped manifest: two records from each of `train`, `validation`, and `gold_test` loaded at `256x256`; image batches were float32 `[B,3,H,W]`, masks were int64 `[B,H,W]`, mask application ran, and enabled class-value validation passed. A small U-Net, ignore-aware cross-entropy (returns no loss for all-ignore batches), and streaming confusion-matrix metrics were added; component smoke checks confirmed output shape, finite valid-pixel loss, all-ignore handling, and metric accumulation. A bounded end-to-end run then trained on one train batch and evaluated one validation batch on CPU: train loss `1.24864`, validation loss `1.13463`, train mIoU `0.16257`, and validation mIoU `0.17930`. The validation batch had labeled support only for soil, so these scores are smoke diagnostics and must not be reported as model performance. Run artifacts are under `artifacts/runs/msl_navcam_unet_baseline_20261124T184120Z/`. The local `.venv` has Pillow, NumPy, and CPU PyTorch installed for data/model checks; the full training/demo dependencies remain uninstalled.
- Visual QA spot check: `python scripts/render_data_qa.py --candidates-per-split 24` selected one high-class-coverage sample from each split after checking 24 deterministic candidates per split. The image/label overlays appeared spatially plausible and no gross alignment issue was apparent; this is not exhaustive review. The grid and per-sample class-count report are at `outputs/qa/msl_navcam_overlay_grid.png` and `outputs/qa/msl_navcam_overlay_report.json` (local, ignored artifacts). The script validates sample dimensions, label IDs, and binary mask IDs while rendering. Augmentation remains outstanding.
