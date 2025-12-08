"""
Data loading utilities for image-based UA-DETRAC dataset (YOLO format)
"""
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional, Dict
from torch.utils.data import Dataset, DataLoader
import torch
from PIL import Image
import glob


class ImageDataset(Dataset):
    """Dataset loader for images (YOLO format)"""
    
    def __init__(
        self,
        images_dir: Path,
        labels_dir: Path = None,
        transform=None,
        max_samples: Optional[int] = None
    ):
        """
        Args:
            images_dir: Directory containing image files
            labels_dir: Directory containing label files (optional)
            transform: Optional transform to apply
            max_samples: Maximum number of samples to load
        """
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir) if labels_dir else None
        self.transform = transform
        
        # Get image files
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
        image_paths = []
        for ext in image_extensions:
            image_paths.extend(glob.glob(str(self.images_dir / ext)))
        
        image_paths = sorted(image_paths)
        
        if max_samples:
            image_paths = image_paths[:max_samples]
        
        self.image_paths = image_paths
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        # Load image
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Load labels if available
        labels = []
        if self.labels_dir:
            label_path = self.labels_dir / (Path(img_path).stem + '.txt')
            if label_path.exists():
                with open(label_path) as f:
                    labels = [line.strip().split() for line in f.readlines()]
        
        if self.transform:
            transformed = self.transform(image=img)
            img = transformed['image']
        
        return {
            'image': img,
            'labels': labels,
            'path': str(img_path)
        }


def load_sample_images(
    images_dir: Path,
    n_samples: int = 10
) -> List[np.ndarray]:
    """Load sample images"""
    dataset = ImageDataset(images_dir, max_samples=n_samples)
    images = []
    
    for i in range(min(len(dataset), n_samples)):
        sample = dataset[i]
        images.append(sample['image'])
    
    return images

