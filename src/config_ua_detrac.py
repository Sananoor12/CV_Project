"""
Configuration management for UA-DETRAC dataset
"""
import os
from pathlib import Path
import numpy as np

class Config:
    """Project configuration for UA-DETRAC dataset"""
    
    # Project paths
    PROJECT_ROOT = Path(__file__).parent.parent
    # Try different possible dataset locations
    if (PROJECT_ROOT / "UA-DETRAC" / "DETRAC_Upload").exists():
        DATA_DIR = PROJECT_ROOT / "UA-DETRAC" / "DETRAC_Upload"
    elif (PROJECT_ROOT / "Datasets" / "DETRAC_Upload").exists():
        DATA_DIR = PROJECT_ROOT / "Datasets" / "DETRAC_Upload"
    elif (PROJECT_ROOT / "Datasets" / "UA-DETRAC").exists():
        DATA_DIR = PROJECT_ROOT / "Datasets" / "UA-DETRAC"
    else:
        DATA_DIR = PROJECT_ROOT / "Datasets" / "UA-DETRAC"  # Default
    
    OUTPUT_DIR = PROJECT_ROOT / "outputs"
    REPORTS_DIR = PROJECT_ROOT / "reports"
    CHECKPOINTS_DIR = OUTPUT_DIR / "checkpoints"
    LOGS_DIR = OUTPUT_DIR / "logs"
    
    # UA-DETRAC dataset structure (flexible to handle different formats)
    DATASET_PATHS = {
        'videos': 'Insight-MVT_Annotation_Train',  # Training videos (if exists)
        'annotations': 'DETRAC-Train-Annotations-XML',  # XML annotations (if exists)
        'test_videos': 'Insight-MVT_Annotation_Test',
        'test_annotations': 'DETRAC-Test-Annotations-XML',
        'images': 'images',  # Image folder (if exists)
        'labels': 'labels',  # Labels folder (if exists)
    }
    
    # Object classes in UA-DETRAC
    CLASSES = {
        0: 'car',
        1: 'bus',
        2: 'van',
        3: 'others',
        4: 'pedestrian'  # If available
    }
    
    CLASS_NAMES = ['car', 'bus', 'van', 'others']
    
    # Module 1: Preprocessing parameters
    PREPROCESSING = {
        'resize_size': (640, 480),  # Common video resolution
        'gaussian_blur_kernel': (5, 5),
        'gaussian_blur_sigma': 1.2,
        'motion_blur_kernel_size': 15,
        'noise_std': 0.1,
        'gamma_range': (0.5, 2.0),
        'rotation_range': (-10, 10),  # Smaller for traffic scenes
        'canny_low': 50,
        'canny_high': 150,
        'frames_per_video': 10,  # Extract N frames per video for processing
    }
    
    # Module 2: Feature extraction parameters
    FEATURES = {
        'sift_nfeatures': 500,
        'sift_nOctaveLayers': 3,
        'sift_contrastThreshold': 0.04,
        'sift_edgeThreshold': 10,
        'sift_sigma': 1.6,
        'orb_nfeatures': 500,
        'hog_orientations': 9,
        'hog_pixels_per_cell': (8, 8),
        'hog_cells_per_block': (2, 2),
        'lbp_radius': 1,
        'lbp_n_points': 8,
        'glcm_distances': [1],
        'glcm_angles': [0, np.pi/4, np.pi/2, 3*np.pi/4],
        'bovw_n_clusters': 256,
        'pca_n_components': 50,
    }
    
    # Module 3: Deep learning parameters
    DEEP_LEARNING = {
        'batch_size': 16,
        'num_epochs': 50,
        'learning_rate': 1e-4,
        'weight_decay': 1e-4,
        'num_classes': len(CLASS_NAMES),  # 4 classes: car, bus, van, others
        'model_name': 'yolov8n',  # YOLOv8 nano for faster training
        'pretrained': True,
        'img_size': 640,
        'conf_threshold': 0.25,
        'iou_threshold': 0.45,
        'early_stopping_patience': 10,
        'save_best_only': True,
    }
    
    # Create directories
    @staticmethod
    def create_directories():
        """Create necessary directories"""
        dirs = [
            Config.DATA_DIR,
            Config.OUTPUT_DIR,
            Config.REPORTS_DIR,
            Config.CHECKPOINTS_DIR,
            Config.LOGS_DIR,
        ]
        for dir_path in dirs:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    @staticmethod
    def get_video_paths(split='train'):
        """Get video paths for train/test split"""
        # Check if images/labels structure exists (YOLO format)
        images_dir = Config.DATA_DIR / Config.DATASET_PATHS['images']
        labels_dir = Config.DATA_DIR / Config.DATASET_PATHS['labels']
        
        if images_dir.exists():
            # YOLO format - return image and label directories
            train_images = images_dir / 'train' if (images_dir / 'train').exists() else images_dir
            train_labels = labels_dir / 'train' if (labels_dir / 'train').exists() else labels_dir
            test_images = images_dir / 'test' if (images_dir / 'test').exists() else images_dir
            test_labels = labels_dir / 'test' if (labels_dir / 'test').exists() else labels_dir
            
            if split == 'train':
                return train_images, train_labels
            else:
                return test_images, test_labels
        
        # Original video format
        if split == 'train':
            video_dir = Config.DATA_DIR / Config.DATASET_PATHS['videos']
            annotation_dir = Config.DATA_DIR / Config.DATASET_PATHS['annotations']
        else:
            video_dir = Config.DATA_DIR / Config.DATASET_PATHS['test_videos']
            annotation_dir = Config.DATA_DIR / Config.DATASET_PATHS['test_annotations']
        
        return video_dir, annotation_dir

