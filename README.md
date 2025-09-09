# RF Spectrum YOLO Database

Synthetic Radio Frequency Spectrum Database with 391 RF spectrum samples in YOLO format for machine learning. Contains labeled RF signals: AM, FM, CW, LSB, USB, OFDM, DVBT.

## Quick Start

### 1. Generate YOLO Database

Convert the original dataset to YOLO format:

```bash
python3 yolo_db.py
```

This creates `yolo_dataset/` with training/validation splits and YOLO annotations.

### 2. Data Augmentation

Generate more training samples using realistic RF transformations:

```bash
python3 data_augmentation.py
```

Then convert augmented data:

```bash
python3 yolo_db.py db_augmented
```

### 3. Visualize Samples

Browse the dataset with keyboard navigation:

```bash
python3 scroll_visualizer.py
```

**Controls:** `←→` Navigate | `Space` Random | `R` Toggle ROI | `S` Save | `Q` Quit

## Installation

```bash
pip install -r requirements.txt
```

## RF Signal Classes

| ID | Class | Description |
|----|-------|-------------|
| 0 | AM | Amplitude Modulation |
| 1 | FM | Frequency Modulation |
| 2 | CW | Continuous Wave |
| 3 | LSB | Lower Side Band |
| 4 | USB | Upper Side Band |
| 5 | OFDM | Orthogonal Frequency Division Multiplexing |
| 6 | DVBT | Digital Video Broadcasting |

## Dataset Structure

```
yolo_dataset/
├── images/train/          # Training images (80%)
├── images/val/            # Validation images (20%)
├── labels/train/          # YOLO format labels
├── labels/val/            # YOLO format labels
├── dataset.yaml           # YOLO configuration
└── classes.txt            # Class names
```

## Examples

<img src="db/spectrum_histograms/000003.png" width="400px"/>

Sample RF spectrum with multiple signal types detected and labeled.


## Citation

```bibtex
@misc{rfspec-db,
  author = {Adam Olesiński},
  title = {Synthetic Radio Frequency Spectrum Snapshots Database for RFML},
  year = {2022},
  url = {https://github.com/aolesinski/rfspec-db}
}
```
