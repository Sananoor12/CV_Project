# UA-DETRAC Computer Vision Project

A comprehensive computer vision research pipeline implementing object detection and tracking for traffic scenes using the UA-DETRAC dataset.

## Quick Start

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Setup Kaggle API** (see `KAGGLE_SETUP_GUIDE.md` or run `python quick_setup_kaggle.py <token>`)

3. **Download dataset**
   ```bash
   python download_ua_detrac.py
   ```

4. **Run all modules**
   ```bash
   python run_all_ua_detrac.py
   ```

## Project Structure

```
├── src/                          # Source code
│   ├── config_ua_detrac.py      # Configuration
│   ├── data_loader_ua_detrac.py # Video/image loading
│   ├── data_loader_images.py    # Image dataset loader
│   ├── module1_preprocessing.py # Module 1: Preprocessing
│   ├── module2_features.py     # Module 2: Feature extraction
│   ├── module3_yolo_detection.py # Module 3: YOLO detection
│   └── utils.py                 # Utilities
├── run_module1_ua_detrac.py     # Run Module 1
├── run_module2_ua_detrac.py     # Run Module 2
├── run_module3_ua_detrac.py     # Run Module 3
├── run_all_ua_detrac.py         # Run all modules
├── download_ua_detrac.py        # Dataset download
└── requirements.txt             # Dependencies
```

## Modules

- **Module 1**: Image preprocessing, transformations, restoration, edge detection
- **Module 2**: Keypoint detection, feature descriptors, Bag of Visual Words
- **Module 3**: YOLO object detection and tracking

## Documentation

- `UA_DETRAC_README.md` - Complete project documentation
- `KAGGLE_SETUP_GUIDE.md` - Kaggle API setup instructions
- `PROJECT_STATUS.md` - Current project status

## Results

Results are saved to:
- `reports/module1/` - Preprocessing visualizations
- `reports/module2/` - Feature extraction results
- `reports/module3/` - Detection visualizations and metrics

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

