"""
Main script to run Module 2: Intermediate Level - Classical Feature-Based Vision
Using UA-DETRAC dataset
"""
import sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.config_ua_detrac import Config
from src.data_loader_ua_detrac import UA_DETRAC_Dataset
from src.data_loader_images import ImageDataset
from src.module2_features import (
    FeatureExtractor,
    extract_features_batch,
    evaluate_features,
    visualize_features
)
from src.utils import save_results

def main():
    """Run Module 2 analysis on UA-DETRAC dataset"""
    print("=" * 60)
    print("MODULE 2: Intermediate Level - Classical Feature-Based Vision")
    print("Dataset: UA-DETRAC (Traffic Scenes)")
    print("=" * 60)
    
    # Initialize configuration
    Config.create_directories()
    config = Config.FEATURES
    
    # Get dataset paths
    video_dir, annotation_dir = Config.get_video_paths('train')
    
    print(f"\nLoading dataset from:")
    print(f"  Videos: {video_dir}")
    print(f"  Annotations: {annotation_dir}")
    
    # Check if dataset exists
    if not video_dir.exists():
        print("\nERROR: Dataset not found!")
        print("Please download the dataset first using:")
        print("  python download_ua_detrac.py")
        return
    
    # Load dataset (check if images or videos)
    print("\nLoading images...")
    
    # Check if it's images directory
    if video_dir.is_dir() and (any(video_dir.glob("*.jpg")) or any(video_dir.glob("*.png"))):
        print("Detected image format dataset")
        dataset = ImageDataset(video_dir, labels_dir=annotation_dir, max_samples=100)
        
        if len(dataset) == 0:
            print("ERROR: No images found!")
            return
        
        print(f"Loaded {len(dataset)} images")
        
        # Extract images and create labels
        images = []
        labels = []  # 0: has vehicle, 1: no vehicle
        
        for i in range(len(dataset)):
            sample = dataset[i]
            images.append(sample['image'])
            # Simple label: has labels = vehicle present
            labels.append(0 if len(sample['labels']) > 0 else 1)
    else:
        # Try videos
        print("Trying video format...")
        dataset = UA_DETRAC_Dataset(
            video_dir,
            annotation_dir,
            max_videos=5,
            frames_per_video=10
        )
        
        if len(dataset) == 0:
            print("ERROR: No frames extracted from videos!")
            return
        
        print(f"Extracted {len(dataset)} frames from videos")
        
        # Extract images and create labels
        images = []
        labels = []
        
        for i in range(min(len(dataset), 100)):
            sample = dataset[i]
            images.append(sample['image'])
            labels.append(0 if len(sample['annotations']) > 0 else 1)
    
    print(f"Total images: {len(images)} (With vehicles: {sum(1 for l in labels if l == 0)}, Without: {sum(1 for l in labels if l == 1)})")
    
    # Initialize feature extractor
    print("\nInitializing feature extractor...")
    extractor = FeatureExtractor(config)
    
    # Extract features
    print("\nExtracting features (this may take a while)...")
    print("  - HOG features...")
    print("  - LBP features...")
    print("  - GLCM features...")
    print("  - Hu Moments...")
    print("  - SIFT descriptors...")
    print("  - ORB descriptors...")
    print("  - Building BoVW vocabulary...")
    
    features, bovw_model = extract_features_batch(
        images,
        extractor,
        use_bovw=True,
        bovw_model=None
    )
    
    print(f"Extracted feature vectors of shape: {features.shape}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    print(f"\nTrain set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    # Evaluate with different classifiers
    print("\nEvaluating features with classifiers...")
    
    results = {}
    
    # SVM
    print("\n  Training SVM...")
    svm_results = evaluate_features(X_train, y_train, X_test, y_test, classifier_type='svm')
    results['svm'] = {
        'train_accuracy': svm_results['train_accuracy'],
        'test_accuracy': svm_results['test_accuracy']
    }
    print(f"    Train Accuracy: {svm_results['train_accuracy']:.4f}")
    print(f"    Test Accuracy: {svm_results['test_accuracy']:.4f}")
    
    # Random Forest
    print("\n  Training Random Forest...")
    rf_results = evaluate_features(X_train, y_train, X_test, y_test, classifier_type='rf')
    results['random_forest'] = {
        'train_accuracy': rf_results['train_accuracy'],
        'test_accuracy': rf_results['test_accuracy']
    }
    print(f"    Train Accuracy: {rf_results['train_accuracy']:.4f}")
    print(f"    Test Accuracy: {rf_results['test_accuracy']:.4f}")
    
    # Visualize features for a sample image
    print("\nVisualizing features for sample image...")
    if len(images) > 0:
        sample_features = extractor.extract_all_features(images[0])
        visualize_features(
            sample_features,
            Config.REPORTS_DIR / "module2",
            img=images[0]
        )
    
    # Save results
    output_dir = Config.REPORTS_DIR / "module2"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_results(results, output_dir / "feature_evaluation_results.json")
    
    print("\n" + "=" * 60)
    print("MODULE 2 SUMMARY - Traffic Scene Features")
    print("=" * 60)
    print(f"Feature vector dimension: {features.shape[1]}")
    print(f"\nSVM Results:")
    print(f"  Train Accuracy: {results['svm']['train_accuracy']:.4f}")
    print(f"  Test Accuracy: {results['svm']['test_accuracy']:.4f}")
    print(f"\nRandom Forest Results:")
    print(f"  Train Accuracy: {results['random_forest']['train_accuracy']:.4f}")
    print(f"  Test Accuracy: {results['random_forest']['test_accuracy']:.4f}")
    print(f"\nResults saved to: {output_dir}")
    print("=" * 60)

if __name__ == "__main__":
    main()

