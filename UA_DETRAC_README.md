# UA-DETRAC Computer Vision Project

A comprehensive computer vision research pipeline implementing object detection and tracking for traffic scenes using the UA-DETRAC dataset.

## Project Overview

This project implements a complete computer vision pipeline for analyzing traffic scenes from the UA-DETRAC dataset. The implementation follows a modular approach with three distinct stages:

1. **Module 1**: Foundations of Vision and Image Analysis (Traffic Scene Preprocessing)
2. **Module 2**: Intermediate Level - Classical Feature-Based Vision (Vehicle Detection Features)
3. **Module 3**: Advanced Level - Deep Learning (YOLO Object Detection & Tracking)

## Dataset: UA-DETRAC

**UA-DETRAC** is a comprehensive dataset for vehicle detection and tracking in traffic scenes:
- **Domain**: Autonomous driving + CCTV surveillance
- **Contains**: Traffic videos from fixed cameras
- **Objects**: Cars, buses, vans, pedestrians
- **Challenges**: Weather changes, occlusion, motion blur, low-light scenes

## Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended for Module 3)
- At least 50GB free disk space for dataset

### Setup

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Setup Kaggle API** (for dataset download)
   ```bash
   pip install kaggle
   ```
   - Get API token from: https://www.kaggle.com/settings
   - Place `kaggle.json` in `~/.kaggle/` (or `C:/Users/<username>/.kaggle/` on Windows)

3. **Download dataset**
   ```bash
   python download_ua_detrac.py
   ```

## Usage

### Quick Start

Run all modules sequentially:
```bash
python run_all_ua_detrac.py
```

### Individual Modules

#### Module 1: Foundations of Vision and Image Analysis

Preprocessing, transformations, restoration, and edge detection for traffic scenes.

```bash
python run_module1_ua_detrac.py
```

**What it does:**
- Extracts frames from traffic videos
- Applies geometric transformations
- Applies intensity transformations (gamma, CLAHE)
- Adds noise and tests denoising methods
- Tests deblurring algorithms
- Extracts edges using multiple methods
- Evaluates restoration quality

#### Module 2: Intermediate Level - Classical Feature-Based Vision

Keypoint detection, feature descriptors, and Bag of Visual Words for vehicle detection.

```bash
python run_module2_ua_detrac.py
```

**What it does:**
- Detects keypoints using SIFT, ORB, FAST
- Extracts features: HOG, LBP, GLCM, Hu Moments
- Builds Bag of Visual Words vocabulary
- Trains classifiers (SVM, Random Forest) for vehicle detection
- Evaluates feature performance

#### Module 3: Advanced Level - Deep Learning

YOLO object detection and tracking for vehicles in traffic scenes.

```bash
python run_module3_ua_detrac.py
```

**What it does:**
- Initializes YOLOv8 model
- Performs object detection on traffic frames
- Evaluates detection performance
- Demonstrates object tracking across video frames
- Generates detection visualizations and confusion matrices

## Project Structure

```
MC-Blur-Dataset/
├── src/
│   ├── config_ua_detrac.py          # UA-DETRAC configuration
│   ├── data_loader_ua_detrac.py     # Video and annotation loading
│   ├── module1_preprocessing.py     # Preprocessing (reused)
│   ├── module2_features.py          # Feature extraction (reused)
│   └── module3_yolo_detection.py    # YOLO detection and tracking
├── run_module1_ua_detrac.py         # Execute Module 1
├── run_module2_ua_detrac.py         # Execute Module 2
├── run_module3_ua_detrac.py         # Execute Module 3
├── run_all_ua_detrac.py             # Execute all modules
├── download_ua_detrac.py            # Dataset download script
└── requirements.txt                 # Dependencies
```

## Dataset Structure

After downloading, the dataset structure will be:

```
Datasets/UA-DETRAC/
├── Insight-MVT_Annotation_Train/     # Training videos
├── DETRAC-Train-Annotations-XML/    # Training annotations
├── Insight-MVT_Annotation_Test/     # Test videos
└── DETRAC-Test-Annotations-XML/    # Test annotations
```

## Key Features

### Module 1 Features
- ✅ Video frame extraction
- ✅ Geometric transformations (rotation, affine)
- ✅ Intensity transformations (gamma, CLAHE)
- ✅ Noise modeling and denoising
- ✅ Motion blur simulation and deblurring
- ✅ Edge detection (Canny, Sobel, Laplacian)
- ✅ Quality metrics (PSNR, SSIM)

### Module 2 Features
- ✅ Keypoint detection (SIFT, ORB, FAST)
- ✅ Feature descriptors (HOG, LBP, GLCM, Hu Moments)
- ✅ Bag of Visual Words implementation
- ✅ Feature fusion strategies
- ✅ Vehicle detection classification

### Module 3 Features
- ✅ YOLOv8 object detection
- ✅ Multi-class detection (car, bus, van, others)
- ✅ Object tracking across video frames
- ✅ Detection visualization
- ✅ Performance evaluation (precision, recall, F1)
- ✅ Confusion matrix analysis

## Expected Outputs

After running all modules:

1. **Module 1 Outputs** (`reports/module1/`):
   - Preprocessing visualizations
   - Restoration metrics
   - Edge detection results

2. **Module 2 Outputs** (`reports/module2/`):
   - Feature extraction visualizations
   - Classification results
   - Feature evaluation metrics

3. **Module 3 Outputs** (`reports/module3/`):
   - Detection visualizations
   - Confusion matrices
   - Tracked video output
   - Performance metrics

## Configuration

Configuration parameters can be modified in `src/config_ua_detrac.py`:

- **PREPROCESSING**: Frame extraction and transformation parameters
- **FEATURES**: Feature extraction parameters
- **DEEP_LEARNING**: YOLO model and training hyperparameters

## Troubleshooting

### Issue: Kaggle API authentication failed
**Solution**: 
1. Ensure `kaggle.json` is in the correct location
2. Set permissions: `chmod 600 ~/.kaggle/kaggle.json` (Linux/Mac)

### Issue: CUDA out of memory
**Solution**: 
- Reduce batch size in `src/config_ua_detrac.py`
- Use smaller YOLO model (yolov8n instead of yolov8x)
- Reduce frames_per_video

### Issue: Dataset download fails
**Solution**:
1. Check internet connection
2. Verify Kaggle API credentials
3. Try downloading manually from: https://www.kaggle.com/datasets/dtrnngc/ua-detrac-dataset

## Performance Notes

- **Module 1**: Fast execution (~5-10 minutes for sample frames)
- **Module 2**: Moderate execution (~15-30 minutes for 100 frames)
- **Module 3**: Slower execution (~30-60 minutes for detection, depends on GPU)

## Citation

If you use this codebase, please cite the UA-DETRAC dataset:

```bibtex
@article{wen2015ua,
  title={UA-DETRAC: A new benchmark and protocol for multi-object detection and tracking},
  author={Wen, Longyin and Du, Dawei and Cai, Zhaowei and Lei, Zhen and Chang, Ming-Ching and Qi, Honggang and Lim, Jongwoo and Yang, Ming-Hsuan and Lyu, Siwei},
  journal={Computer Vision and Image Understanding},
  volume={201},
  pages={103117},
  year={2020}
}
```

## License

This project follows the UA-DETRAC dataset license. Please refer to the original dataset repository for license information.

