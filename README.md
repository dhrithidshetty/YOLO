# Nighttime Road Sign Detection Using Enhanced YOLO Models

This repository contains code for research on detecting road signs in nighttime
images. The project investigates object detection models and architectural
modifications intended to improve detection under challenging lighting
conditions.

The experiments use the TRMSDN dataset and include YOLO-based models,
preprocessing experiments, and a proposed architecture built using
EfficientNet-B2 and multi-scale feature fusion.

## Research objective

Road signs can be difficult to detect at night because images may have low
brightness, uneven illumination, glare, or reduced contrast.

This project studies:

- How different experimental configurations affect detection performance.
- How architectural changes influence a YOLO-based detector.
- The relationship between detection accuracy and model complexity.

## Repository contents

| Path | Description |
|---|---|
| `TRMSDN_original/` | Original dataset files and annotations included in the repository. |
| `e1-v8l.py` | YOLOv8l experiment script. |
| `e2.py`–`e11.py` | Scripts for additional experimental configurations. |
| `e12-v8.py` | Script for the proposed EfficientNet-B2-based model. |
| `v5.py`, `v5l.py` | Scripts associated with YOLOv5 experiments. |
| `v6.py`, `v6l.py` | Scripts associated with YOLOv6 experiments. |
| `v11.py`, `v11l.py` | Scripts associated with YOLO11 experiments. |

Refer to each script for its exact configuration and implementation.

## Proposed model

The `e12-v8.py` script implements an experimental detector containing:

- An **EfficientNet-B2** feature extractor.
- **CBAM** attention modules.
- An **SPPF** module.
- A **BiFPN** for multi-scale feature fusion.
- Feature-processing modules for multiple detection scales.
- An Ultralytics detection head.

The script includes training, validation, and test evaluation logic. It records
detection metrics such as mAP@50 and mAP@50:95 when test data is available.

## Technologies

- Python
- PyTorch and torchvision
- Ultralytics
- NumPy
- PyYAML
- CUDA, when using a compatible GPU

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/dhrithidshetty/YOLO.git
cd YOLO
```

### 2. Set up a Python environment

Create and activate a virtual environment, then install the dependencies needed
by the experiment you want to run.

The scripts use PyTorch, torchvision, Ultralytics, NumPy, and PyYAML. Additional
dependencies may be needed depending on the script and your environment.

> Dependency versions have not yet been pinned in this repository. For
> reproducibility, record the versions used for your experiments.

### 3. Prepare the dataset

The training scripts expect a dataset arranged in a format compatible with
Ultralytics, including a `data.yaml` file describing the dataset.

The `TRMSDN_original/` folder contains original data and annotations. Check the
requirements of the specific script before preparing the training, validation,
and test splits.

### 4. Configure and run an experiment

The scripts contain environment-specific paths and settings. Before running
one, review and update the dataset path, results path, device, and other
configuration values for your system.

For example:

```bash
python e12-v8.py
```

Training a model may require a CUDA-compatible GPU and substantial computation
time.

## Evaluation

Depending on the experiment, evaluation considers detection metrics such as:

- **mAP@50**
- **mAP@50:95**
- Model parameters and computational cost

## Author

**Dhrithi D. Shetty**

B.Tech Computer Science and Engineering  
Manipal Institute of Technology, Manipal
