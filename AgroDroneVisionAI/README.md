# AgroDroneVisionAI
Runnable research prototype for UAV crop disease monitoring. Python 3.10+; CPU or CUDA. Install `pip install -r requirements.txt` from repository root.

## Quick start
`python -m agrodronevision.run --demo --epochs 1 --passes 2`

This generates explicitly synthetic Vineyard and soybean tiles, trains separate models, evaluates them, and writes checkpoints, CSV predictions, segmentation arrays and metrics. No reported manuscript result is hardcoded. `python -m pytest -q` runs unit tests.

## Real data
Supply a directory containing manifest.csv with columns dataset (vineyard/soybean), tile_id, group, plot, flight, date, split (train/val/test), image, label (0/1), severity (0–3 or -1), mask (independent validation/test mask, optional), teacher_prob (optional), activation (optional canopy activation .npy). Paths relative to directory. Images are calibrated aligned CHW NumPy arrays or GeoTIFF, RGB or R,G,B,RE,NIR order; use consistent tile sizes within each dataset. Masks are HW arrays, 0/1 or -1 ignore. Group, plot and flight IDs must not cross splits. Use calibrated reflectance inputs; raw photogrammetry and polygon registration must be performed externally. 

`python -m agrodronevision.run --data data/real --out outputs/real --epochs 120 --width 32 --batch 12 --passes 30 --seed 0`

Optional teacher: provide leaves.csv (image, plot, date, split, label 0 healthy, 1 rust, 2 mosaic, 3 brown spot, 4 frog-eye). Manifest must include containment fraction. Run `python -m agrodronevision.teacher data/real`; review and replace manifest.csv with manifest_with_teacher.csv. Requires working torchvision and pretrained weight access unless --no-pretrained. Teacher only uses training soybean plots. This optional command was not exercised in the smoke test.

Temporal analysis: prepare CSV with plot,date,split,risk,vi (one row per plot/flight, including training observations). `python -m agrodronevision.temporal sequence.csv --out alerts.json`. Uses prefix-only exact penalized mean-shift dynamic programming, not the pruned PELT implementation; reports actual issuance dates. Moran's I helper accepts an externally constructed weight matrix.

## Scope and deviations
This is a tested core prototype, not a complete reproduction of the full manuscript plan. Compact pooled global Transformer rather than full Swin; adjacency graph CRF rather than dense CRF; spectral activation proxy unless external activation supplied; texture moments use horizontal local co-occurrences. Training uses normalized-band indices (for physical VI use original reflectance externally). No automatic dataset downloads, raw orthomosaic reconstruction, Grad-CAM training pipeline, baseline suite, Optuna, full statistical evaluation, geospatial export, temporal event scoring, or cross-dataset experiments are implemented. Severity and anomaly heads train but are not separately scored by the CLI. Synthetic teacher probabilities are demonstration-only. Independent masks, registered leaf metadata and scouting onset records must be supplied to reproduce manuscript claims. No real-data or GPU validation has been performed. Smoke outputs are not scientific results.
