# rfspec-db
Synthetic Radio Frequency Spectrum Snapshots Database for RFML in YOLO Format

This database contains 391 {**Y**, **W**} pairs of images, where Y is radio spectrogram containing signals and W is noise distribution. The dataset is now available in **YOLO format** for easy integration with modern object detection frameworks.

Database was created with randomly selected:

* FFT sizes from set `{1024, 2048, 4096, 8192}`
* Time resolutions from set `{256, 512, 1024, 2048}` per second
* Sampling rates from set `{2e6, 5e6, 10e6, 15e6, 20e6, 25e6, 30e6, 35e6, 40e6}` in Hz
* Durations from set `{0.25, 0.50, 0.75, 1.00}` in seconds
* Waveforms from set `{AM, FM, CW, LSB, USB, OFDM, DVBT}`
* PSNR from set `{-4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}` in dB

`Note that spectrum was generated as REAL (not COMPLEX) - frequency axis resolution is fft_size/2.`

## Generating More Samples

The original dataset contains **391 samples**, but you can generate more using several methods:

### Method 1: Data Augmentation (Quick & Easy)
Generate additional samples from existing ones using transformations:

```bash
python3 data_augmentation.py
```

This applies realistic RF transformations:
- Frequency shifting (Doppler effects)
- Time stretching (sampling rate variations) 
- Noise addition (different SNR conditions)
- Brightness/power scaling
- Preserves bounding box annotations

### Method 2: Full Synthetic Generation (Most Flexible)
Create completely new synthetic RF samples:

```bash
python3 rf_generator.py
```

This generates new samples with:
- Configurable waveforms (AM, FM, CW, LSB, USB, OFDM, DVBT)
- Random parameters (FFT size, sampling rate, duration, PSNR)
- Automatic signal detection and bounding box creation
- Any number of samples (1000s possible)

## YOLO Dataset Generation

To generate the YOLO format dataset from any VOC annotations:

```bash
# Use original 391 samples
python3 yolo_db.py

# Use augmented dataset
python3 yolo_db.py db_augmented

# Use synthetic dataset  
python3 yolo_db.py db_synthetic
```

This will create a `yolo_dataset/` directory with the following structure:
```
yolo_dataset/
├── images/
│   ├── train/          # Training images (80%)
│   └── val/            # Validation images (20%)
├── labels/
│   ├── train/          # YOLO format training labels
│   └── val/            # YOLO format validation labels
├── dataset.yaml        # Dataset configuration for YOLO training
├── classes.txt         # Class names list
└── dataset_statistics.md # Dataset statistics and class distribution
```

## RF Waveform Classes

The dataset includes the following radio frequency waveform classes:

| Class ID | Class Name | Description |
|----------|------------|-------------|
| 0 | AM | Amplitude Modulation |
| 1 | FM | Frequency Modulation (including WBFM) |
| 2 | CW | Continuous Wave |
| 3 | LSB | Lower Side Band |
| 4 | USB | Upper Side Band |
| 5 | OFDM | Orthogonal Frequency Division Multiplexing |
| 6 | DVBT | Digital Video Broadcasting Terrestrial |

## Dataset Statistics

- **Total Images**: 391 (312 training, 79 validation)
- **Total Objects**: 16,555 labeled RF signal instances
- **Train/Validation Split**: 80%/20%
- **Dominant Classes**: LSB (41.3%) and USB (40.2%)

## Examples
On the left side is the radio spectrogram containing signals (**Y**), on the right side only noise distribution (**W**).

<img src="db/spectrum_histograms/000003.png" width="250px"/> <img src="/db/noise_histograms/000003.png" width="250px"/>

<img src="db/spectrum_histograms/000072.png" width="250px"/> <img src="/db/noise_histograms/000072.png" width="250px"/>

<img src="db/spectrum_histograms/000081.png" width="250px"/> <img src="/db/noise_histograms/000081.png" width="250px"/>

<img src="db/spectrum_histograms/000111.png" width="250px"/> <img src="/db/noise_histograms/000111.png" width="250px"/>

<img src="db/spectrum_histograms/000141.png" width="250px"/> <img src="/db/noise_histograms/000141.png" width="250px"/>

## Training with YOLO

To train a YOLO model with this dataset:

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

Or install YOLOv8 individually:
```bash
pip install ultralytics
```

2. Train the model:
```bash
from ultralytics import YOLO

# Load a pre-trained model
model = YOLO('yolov8n.pt')

# Train the model on RF spectrum data
model.train(data='yolo_dataset/dataset.yaml', epochs=100, imgsz=640)
```

3. Use the trained model for inference:
```bash
# Load the trained model
model = YOLO('runs/detect/train/weights/best.pt')

# Run inference
results = model('path/to/rf_spectrum_image.png')
```

### Quick Start with Example Script

For a complete training pipeline, use the provided example script:

```bash
python3 train_yolo_example.py
```

This script will:
- Validate the YOLO dataset
- Check for required dependencies
- Train a YOLO model with optimal settings for RF spectrum data
- Validate the trained model
- Run inference examples

## Visualization Tools

Visualize RF spectrum samples with annotated ROI (Region of Interest) bounding boxes:

### 🎯 Scrollable Visualizer (Recommended)
Simple keyboard-driven browser for fast dataset exploration:

```bash
python3 scroll_visualizer.py
```

**Features:**
- 🎨 **Clean spectrogram display** with ROI overlays
- ⌨️ **Keyboard navigation**: Arrow keys, R=Random, T/V=Train/Val switch
- 🎯 **Color-coded signals**: Each RF type has distinct colors
- 💾 **Quick save**: Press 'S' to save current view
- 📊 **Live statistics**: Signal counts and types displayed
- 🔄 **Dataset switching**: Toggle between train/validation sets

**Controls:**
- `←→` or `P/N`: Previous/Next sample
- `R`: Random sample  
- `T`/`V`: Switch to Train/Validation set
- `S`: Save current visualization
- `H`: Show help
- `Q`: Quit

### Advanced Visualizers
For detailed analysis and batch processing:

```bash
# Interactive terminal-based browser
python3 interactive_visualizer.py

# Command line with full statistics
python3 visualize_yolo.py --sample 42
python3 visualize_yolo.py --overview --num_samples 9
```

## File Structure

```
rfspec-db/
├── yolo_db.py                    # Main YOLO conversion script
├── data_augmentation.py          # Data augmentation tool
├── rf_generator.py               # Synthetic RF data generator
├── train_yolo_example.py         # Complete training pipeline example
├── scroll_visualizer.py          # Scrollable dataset browser (recommended)
├── visualize_yolo.py             # YOLO dataset visualizer (command line)
├── interactive_visualizer.py     # Interactive dataset browser (terminal)
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── vocdb_deprecated.py           # Original VOC format script (deprecated)
├── db/                           # Original dataset (391 samples)
│   ├── annotations/              # VOC XML annotations
│   ├── spectrum_histograms/      # Spectrum images
│   └── noise_histograms/         # Noise images
├── db_augmented/                 # Augmented dataset (optional)
│   ├── annotations_aug/          # Augmented annotations
│   ├── spectrum_histograms_aug/  # Augmented spectrum images
│   └── noise_histograms_aug/     # Augmented noise images
├── db_synthetic/                 # Synthetic dataset (optional)
│   ├── annotations/              # Synthetic annotations
│   ├── spectrum_histograms/      # Synthetic spectrum images
│   └── noise_histograms/         # Synthetic noise images
└── yolo_dataset/                 # Generated YOLO dataset
    ├── images/train/             # Training images
    ├── images/val/               # Validation images
    ├── labels/train/             # Training labels (YOLO format)
    ├── labels/val/               # Validation labels (YOLO format)
    ├── dataset.yaml              # YOLO dataset configuration
    ├── classes.txt               # Class names
    └── dataset_statistics.md     # Dataset statistics
```

## Citation

```BibTex
@misc{rfspec-db,
  author = {Adam Olesiński},
  title = {Synthetic Radio Frequency Spectrum Snapshots Database for RFML},
  year = {2022},
  url = {https://github.com/aolesinski/rfspec-db}
}
```
