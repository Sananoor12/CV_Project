"""
Main script to run Module 3: Advanced Level - Deep Learning for Object Detection
Using UA-DETRAC dataset with YOLO
"""
import sys
from pathlib import Path
import torch

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.config_ua_detrac import Config
from src.data_loader_ua_detrac import ObjectDetectionDataset, get_data_loader
from src.module3_yolo_detection import (
    YOLODetector,
    visualize_confusion_matrix,
    track_objects_in_video
)
from src.utils import get_device

def main():
    """Run Module 3 training and evaluation"""
    print("=" * 60)
    print("MODULE 3: Advanced Level - Deep Learning for Object Detection")
    print("Dataset: UA-DETRAC (Traffic Scenes)")
    print("Model: YOLOv8")
    print("=" * 60)
    
    # Initialize configuration
    Config.create_directories()
    config = Config.DEEP_LEARNING
    
    # Get device
    device = get_device()
    
    # Get dataset paths
    train_video_dir, train_annotation_dir = Config.get_video_paths('train')
    test_video_dir, test_annotation_dir = Config.get_video_paths('test')
    
    print(f"\nLoading dataset from:")
    print(f"  Train Videos: {train_video_dir}")
    print(f"  Train Annotations: {train_annotation_dir}")
    print(f"  Test Videos: {test_video_dir}")
    print(f"  Test Annotations: {test_annotation_dir}")
    
    # Check if dataset exists
    if not train_video_dir.exists():
        print("\nERROR: Dataset not found!")
        print("Please download the dataset first using:")
        print("  python download_ua_detrac.py")
        return
    
    # Create YOLO detector
    print(f"\nInitializing YOLO model: {config['model_name']}")
    detector = YOLODetector(
        model_name=f"{config['model_name']}.pt",
        num_classes=config['num_classes'],
        img_size=config['img_size'],
        conf_threshold=config['conf_threshold'],
        iou_threshold=config['iou_threshold']
    )
    
    # For YOLO training, we need to prepare data in YOLO format
    # This is a simplified version - full implementation would convert annotations
    print("\nNote: Full YOLO training requires converting annotations to YOLO format.")
    print("For now, we'll demonstrate detection on test images.")
    
    # Create test dataset
    print("\nCreating test dataset...")
    test_dataset = ObjectDetectionDataset(
        test_video_dir if test_video_dir.exists() else train_video_dir,
        test_annotation_dir if test_annotation_dir.exists() else train_annotation_dir,
        max_videos=3,
        frames_per_video=5
    )
    
    print(f"Test dataset: {len(test_dataset)} samples")
    
    # Evaluate on sample images
    print("\nRunning detection on sample images...")
    output_dir = Config.REPORTS_DIR / "module3"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Process first few samples
    for idx in range(min(5, len(test_dataset))):
        sample = test_dataset[idx]
        img = sample['image']
        
        # Predict
        predictions = detector.predict(img)
        
        # Visualize
        save_path = output_dir / f"detection_sample_{idx + 1}.png"
        detector.visualize_detections(
            img,
            predictions,
            save_path=save_path,
            show=False
        )
        print(f"  Saved detection visualization: {save_path}")
    
    # If test annotations exist, evaluate metrics
    if test_annotation_dir.exists():
        print("\nEvaluating model performance...")
        test_loader = get_data_loader(test_dataset, batch_size=4, shuffle=False)
        
        eval_results = detector.evaluate(test_loader, Config.CLASS_NAMES)
        
        print(f"\nEvaluation Results:")
        print(f"  Precision: {eval_results['precision']:.4f}")
        print(f"  Recall: {eval_results['recall']:.4f}")
        print(f"  F1-Score: {eval_results['f1_score']:.4f}")
        
        # Visualize confusion matrix
        cm_path = output_dir / "confusion_matrix.png"
        visualize_confusion_matrix(
            eval_results['confusion_matrix'],
            eval_results['class_names'],
            cm_path
        )
        print(f"  Confusion matrix saved: {cm_path}")
    
    # Demonstrate tracking on a video
    print("\nDemonstrating object tracking on video...")
    video_paths = list(train_video_dir.glob("*.avi")) + list(train_video_dir.glob("*.mp4"))
    if video_paths:
        sample_video = video_paths[0]
        output_video = output_dir / "tracked_output.mp4"
        print(f"Processing video: {sample_video.name}")
        track_objects_in_video(detector, sample_video, output_video)
        print(f"Tracked video saved: {output_video}")
    
    print("\n" + "=" * 60)
    print("MODULE 3 SUMMARY - Object Detection")
    print("=" * 60)
    print(f"Model: {config['model_name']}")
    print(f"Classes: {', '.join(Config.CLASS_NAMES)}")
    if test_annotation_dir.exists():
        print(f"Precision: {eval_results['precision']:.4f}")
        print(f"Recall: {eval_results['recall']:.4f}")
        print(f"F1-Score: {eval_results['f1_score']:.4f}")
    print(f"\nResults saved to: {output_dir}")
    print("=" * 60)

if __name__ == "__main__":
    main()

