[![DOI](https://zenodo.org/badge/github/1492435552.svg)](https://doi.org/10.5281/zenodo.25084507)

# AgroDroneVisionAI

## AI-Powered UAV and Computer Vision Framework for Early Crop Disease Detection

AgroDroneVisionAI is an intelligent agricultural monitoring framework that uses Unmanned Aerial Vehicles (UAVs), multispectral imagery, computer vision, and deep learning for early crop disease detection and monitoring.

The framework introduces **CropHealthNet**, a CNN–Transformer-based architecture that integrates spectral feature extraction, leaf-to-canopy learning, weakly supervised segmentation, uncertainty estimation, and temporal disease analysis to identify crop diseases and estimate their severity.

## Key Features

- UAV-based crop disease detection and monitoring.
- RGB and five-band multispectral image processing.
- CropHealthNet architecture combining CNN and Transformer attention.
- Spectral vegetation indices and local texture feature extraction.
- Leaf-to-canopy knowledge transfer.
- Weakly supervised lesion segmentation using SLIC superpixels and graph-based CRF.
- Multi-task learning for disease classification and severity estimation.
- Monte Carlo dropout for uncertainty estimation.
- Spatial disease-risk analysis using Moran's I.
- Temporal disease monitoring and early-warning analysis.
- Separate model training for vineyard and soybean datasets.
- CPU and CUDA-enabled GPU support.

## Technologies Used

- **Programming Language:** Python
- **Deep Learning:** PyTorch, Torchvision
- **Computer Vision:** OpenCV-compatible image processing, scikit-image
- **Machine Learning:** Scikit-learn
- **Data Processing:** NumPy, Pandas
- **Scientific Computing:** SciPy
- **Geospatial Processing:** Rasterio
- **Image Processing:** Pillow
- **Testing:** Pytest

## Project Architecture

The AgroDroneVisionAI framework consists of the following major components:

1. **Multispectral Feature Extraction:** Extracts spectral, vegetation, and texture features from agricultural images.
2. **CropHealthNet:** Combines convolutional feature extraction and Transformer attention for crop disease analysis.
3. **Leaf-to-Canopy Learning:** Transfers leaf-level disease information to UAV-based crop imagery.
4. **Weakly Supervised Segmentation:** Uses superpixels and graph-based CRF to support lesion localization.
5. **Disease Classification:** Predicts disease presence in agricultural images.
6. **Severity Estimation:** Estimates disease severity using multi-task learning.
7. **Uncertainty Estimation:** Uses Monte Carlo dropout to assess prediction uncertainty.
8. **Temporal Analysis:** Detects changes in disease risk across successive agricultural observations.
9. **Spatial Analysis:** Uses Moran's I to analyze spatial disease patterns.

## Supported Datasets

The framework supports the following agricultural datasets:

- **UAV Multispectral Vineyard Dataset:** Supports vineyard disease monitoring, including Botrytis cinerea, using RGB, Red Edge, and Near-Infrared bands.
- **MH-SoyaHealthVision:** Supports soybean disease analysis using UAV and leaf-level imagery.


## Repository Structure

```text
AgroDroneVisionAI/
│
├── agrodronevision/
│   ├── core.py
│   ├── run.py
│   ├── teacher.py
│   └── temporal.py
│
│
├── tests/
├── requirements.txt
├── smoke.log
├── tests.log
└── README.md
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/AgroDroneVisionAI.git
```

### 2. Navigate to the Project Directory

```bash
cd AgroDroneVisionAI
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Python 3.10 or later is recommended.

For GPU execution, install a PyTorch version compatible with your CUDA environment.

## Quick Start

Run the demonstration workflow:

```bash
python -m agrodronevision.run --demo --epochs 1 --passes 2
```

Run the automated tests:

```bash
python -m pytest -q
```

## Dataset Preparation

For training with real agricultural data, prepare a directory containing:

```text
data/
└── real/
    ├── manifest.csv
    └── images/
```

Create a `manifest.csv` file with the following columns:

```csv
dataset,tile_id,group,plot,flight,date,split,image,label,severity,mask,teacher_prob,activation
```

### Dataset Configuration

| Field | Description |
|---|---|
| dataset | vineyard or soybean |
| tile_id | Unique image tile identifier |
| group | Group identifier |
| plot | Agricultural plot identifier |
| flight | UAV flight identifier |
| date | Observation date |
| split | train, val, or test |
| image | Image file path |
| label | Disease label (0 or 1) |
| severity | Severity level (0–3 or -1) |
| mask | Optional segmentation mask |
| teacher_prob | Optional teacher probability file |
| activation | Optional canopy activation file |

### Image Requirements

- Vineyard imagery supports RGB, Red Edge, and Near-Infrared bands.
- Soybean imagery uses RGB inputs.
- Multispectral band order: R, G, B, RE, NIR.
- Images should be calibrated and aligned.
- NumPy arrays and GeoTIFF files are supported.
- Maintain consistent tile dimensions within each dataset.
- Keep group, plot, and flight identifiers separated across training, validation, and testing splits.

## Training on Real Data

Run the training pipeline using:

```bash
python -m agrodronevision.run --data data/real --out outputs/real --epochs 120 --width 32 --batch 12 --passes 30 --seed 0
```

The training pipeline includes:

- Dataset loading and preprocessing.
- Training-only percentile normalization.
- Separate vineyard and soybean models.
- Model training and validation.
- Validation-based classification threshold selection.
- Prediction and evaluation output generation.

To force CPU execution:

```bash
python -m agrodronevision.run --data data/real --out outputs/real --epochs 120 --width 32 --batch 12 --passes 30 --seed 0 --device cpu
```

## Optional Leaf Teacher

The optional leaf teacher component supports leaf-level disease classification and knowledge transfer.

Prepare a `leaves.csv` file containing:

```csv
image,plot,date,split,label
```

Supported soybean leaf labels:

| Label | Disease |
|---|---|
| 0 | Healthy |
| 1 | Rust |
| 2 | Mosaic |
| 3 | Brown Spot |
| 4 | Frog-Eye Leaf Spot |

Run the teacher module:

```bash
python -m agrodronevision.teacher data/real
```

Review `manifest_with_teacher.csv` before using it as the updated dataset manifest.

The optional teacher workflow requires a working Torchvision installation and access to pretrained weights unless the `--no-pretrained` option is selected.

## Temporal Disease Monitoring

The temporal analysis module monitors changes in disease risk across agricultural observations.

Prepare a `sequence.csv` file with the following columns:

```csv
plot,date,split,risk,vi
```

Where:

- `plot`: Agricultural plot identifier.
- `date`: Observation date.
- `split`: Dataset partition.
- `risk`: Disease risk score.
- `vi`: Vegetation index.

Recommended vegetation indices:

- **NDVI:** Vineyard monitoring.
- **VARI:** Soybean monitoring.

Run temporal analysis:

```bash
python -m agrodronevision.temporal sequence.csv --out alerts.json
```

The temporal module performs prefix-based change-point detection and records the dates on which alerts are issued.

## Model Outputs

The framework produces the following outputs:

- Dataset-specific trained model checkpoints (`.pt`).
- Training history CSV files.
- Test prediction CSV files.
- Disease risk and uncertainty estimates.
- Segmentation probability arrays (`.npy`).
- Evaluation metrics in `metrics.json`.
- Classification thresholds.
- Temporal disease alerts in JSON format.

## Model Evaluation

The framework supports evaluation using:

- Macro F1-score.
- Area Under the ROC Curve (AUROC).
- Dice score when independent segmentation masks are available.
- Classification threshold analysis.
- Prediction uncertainty estimation.


## License

This project is available under the license specified in this repository.
