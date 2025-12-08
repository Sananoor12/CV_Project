"""
Module 3: Advanced Level - Deep Learning for Object Detection
Implements YOLO object detection and tracking for UA-DETRAC dataset
"""
import torch
import numpy as np
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO
from typing import Dict, List, Tuple
from tqdm import tqdm
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
import seaborn as sns


class YOLODetector:
    """YOLO-based object detector for traffic scenes"""
    
    def __init__(
        self,
        model_name: str = 'yolov8n.pt',
        num_classes: int = 4,
        img_size: int = 640,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45
    ):
        """
        Args:
            model_name: YOLO model name (yolov8n, yolov8s, yolov8m, yolov8l, yolov8x)
            num_classes: Number of classes (4 for UA-DETRAC: car, bus, van, others)
            img_size: Input image size
            conf_threshold: Confidence threshold
            iou_threshold: IoU threshold for NMS
        """
        self.model_name = model_name
        self.num_classes = num_classes
        self.img_size = img_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        
        # Load YOLO model
        print(f"Loading YOLO model: {model_name}")
        self.model = YOLO(model_name)
        
        # Class names for UA-DETRAC
        self.class_names = ['car', 'bus', 'van', 'others']
    
    def train(
        self,
        train_data_path: str,
        epochs: int = 50,
        batch_size: int = 16,
        img_size: int = 640,
        save_dir: Path = None
    ):
        """Train YOLO model on UA-DETRAC dataset"""
        print(f"\nTraining YOLO model for {epochs} epochs...")
        
        results = self.model.train(
            data=train_data_path,
            epochs=epochs,
            batch=batch_size,
            imgsz=img_size,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            project=str(save_dir) if save_dir else 'outputs/yolo',
            name='ua_detrac',
            exist_ok=True
        )
        
        return results
    
    def predict(self, image: np.ndarray) -> Dict:
        """Predict objects in a single image"""
        results = self.model(image, conf=self.conf_threshold, iou=self.iou_threshold)
        
        predictions = {
            'boxes': [],
            'scores': [],
            'classes': []
        }
        
        if len(results) > 0:
            result = results[0]
            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)
            
            predictions['boxes'] = boxes
            predictions['scores'] = scores
            predictions['classes'] = classes
        
        return predictions
    
    def evaluate(self, test_loader, class_names: List[str] = None) -> Dict:
        """Evaluate model on test set"""
        if class_names is None:
            class_names = self.class_names
        
        all_preds = []
        all_labels = []
        
        print("Evaluating model...")
        for batch in tqdm(test_loader):
            images = batch['images']
            gt_boxes = batch['boxes']
            gt_labels = batch['labels']
            
            for img, boxes, labels in zip(images, gt_boxes, gt_labels):
                # Convert image to numpy
                if isinstance(img, torch.Tensor):
                    img_np = img.permute(1, 2, 0).cpu().numpy()
                    img_np = (img_np * 255).astype(np.uint8)
                else:
                    img_np = img
                
                # Predict
                predictions = self.predict(img_np)
                
                # Match predictions with ground truth (simplified)
                if len(predictions['classes']) > 0:
                    all_preds.extend(predictions['classes'].tolist())
                if len(labels) > 0:
                    all_labels.extend(labels.tolist())
        
        # Calculate metrics
        if len(all_preds) > 0 and len(all_labels) > 0:
            precision, recall, f1, _ = precision_recall_fscore_support(
                all_labels, all_preds, average='weighted', zero_division=0
            )
            cm = confusion_matrix(all_labels, all_preds)
        else:
            precision = recall = f1 = 0.0
            cm = np.zeros((len(class_names), len(class_names)))
        
        return {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm,
            'class_names': class_names
        }
    
    def visualize_detections(
        self,
        image: np.ndarray,
        predictions: Dict,
        save_path: Path = None,
        show: bool = True
    ):
        """Visualize detections on image"""
        img_with_boxes = image.copy()
        
        for box, score, cls in zip(
            predictions['boxes'],
            predictions['scores'],
            predictions['classes']
        ):
            x1, y1, x2, y2 = box.astype(int)
            class_name = self.class_names[cls] if cls < len(self.class_names) else 'unknown'
            
            # Draw bounding box
            cv2.rectangle(img_with_boxes, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f"{class_name}: {score:.2f}"
            cv2.putText(
                img_with_boxes,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )
        
        if save_path:
            plt.figure(figsize=(12, 8))
            plt.imshow(img_with_boxes)
            plt.axis('off')
            plt.title('Object Detection Results')
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        
        if show:
            plt.figure(figsize=(12, 8))
            plt.imshow(img_with_boxes)
            plt.axis('off')
            plt.title('Object Detection Results')
            plt.show()
        
        return img_with_boxes


def create_yolo_dataset_config(
    train_images_dir: Path,
    val_images_dir: Path,
    class_names: List[str],
    output_path: Path
):
    """Create YOLO dataset configuration file"""
    config = f"""
# UA-DETRAC Dataset Configuration
path: {output_path.parent}
train: {train_images_dir.relative_to(output_path.parent)}
val: {val_images_dir.relative_to(output_path.parent)}

# Classes
nc: {len(class_names)}
names: {class_names}
"""
    
    with open(output_path, 'w') as f:
        f.write(config)
    
    print(f"YOLO dataset config saved to: {output_path}")


def visualize_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    save_path: Path
):
    """Visualize confusion matrix"""
    plt.figure(figsize=(10, 8))
    # Convert to int for display
    cm_int = cm.astype(int)
    sns.heatmap(
        cm_int,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix - Object Detection')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def track_objects_in_video(
    model: YOLODetector,
    video_path: Path,
    output_path: Path = None
):
    """Track objects across video frames"""
    print(f"Tracking objects in video: {video_path}")
    
    cap = cv2.VideoCapture(str(video_path))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Predict
        predictions = model.predict(frame)
        
        # Draw detections
        frame_with_detections = model.visualize_detections(
            frame,
            predictions,
            show=False
        )
        
        if output_path:
            out.write(cv2.cvtColor(frame_with_detections, cv2.COLOR_RGB2BGR))
        
        frame_count += 1
        if frame_count % 30 == 0:
            print(f"Processed {frame_count} frames...")
    
    cap.release()
    if output_path:
        out.release()
    
    print(f"Tracking complete. Processed {frame_count} frames.")

