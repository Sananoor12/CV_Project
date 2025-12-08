"""
Module 3: Data Augmentation and Regularization
Comprehensive augmentation pipeline for deep learning training
"""
import torch
import torchvision.transforms as transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
from typing import Dict, List, Optional, Tuple


class AugmentationPipeline:
    """Comprehensive data augmentation pipeline"""
    
    def __init__(
        self,
        img_size: int = 224,
        mode: str = 'train',
        augmentation_strength: str = 'medium'
    ):
        """
        Args:
            img_size: Target image size
            mode: 'train' or 'val'
            augmentation_strength: 'light', 'medium', or 'strong'
        """
        self.img_size = img_size
        self.mode = mode
        self.augmentation_strength = augmentation_strength
        
        if mode == 'train':
            self.transform = self._get_train_transform()
        else:
            self.transform = self._get_val_transform()
    
    def _get_train_transform(self) -> A.Compose:
        """Get training augmentation pipeline"""
        if self.augmentation_strength == 'light':
            return A.Compose([
                A.Resize(self.img_size, self.img_size),
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(p=0.3, brightness_limit=0.1, contrast_limit=0.1),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
        elif self.augmentation_strength == 'medium':
            return A.Compose([
                A.Resize(self.img_size, self.img_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.2),
                A.RandomRotate90(p=0.3),
                A.ShiftScaleRotate(
                    shift_limit=0.1,
                    scale_limit=0.1,
                    rotate_limit=15,
                    p=0.5
                ),
                A.RandomBrightnessContrast(
                    brightness_limit=0.2,
                    contrast_limit=0.2,
                    p=0.5
                ),
                A.HueSaturationValue(
                    hue_shift_limit=10,
                    sat_shift_limit=20,
                    val_shift_limit=20,
                    p=0.5
                ),
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
                A.GaussianBlur(blur_limit=(3, 5), p=0.3),
                A.CoarseDropout(
                    max_holes=8,
                    max_height=32,
                    max_width=32,
                    p=0.3
                ),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
        else:  # strong
            return A.Compose([
                A.Resize(self.img_size, self.img_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.3),
                A.RandomRotate90(p=0.5),
                A.ShiftScaleRotate(
                    shift_limit=0.15,
                    scale_limit=0.2,
                    rotate_limit=30,
                    p=0.6
                ),
                A.RandomBrightnessContrast(
                    brightness_limit=0.3,
                    contrast_limit=0.3,
                    p=0.6
                ),
                A.HueSaturationValue(
                    hue_shift_limit=20,
                    sat_shift_limit=30,
                    val_shift_limit=30,
                    p=0.6
                ),
                A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.4),
                A.GaussNoise(var_limit=(10.0, 100.0), p=0.4),
                A.GaussianBlur(blur_limit=(3, 7), p=0.4),
                A.MotionBlur(blur_limit=7, p=0.3),
                A.CoarseDropout(
                    max_holes=16,
                    max_height=64,
                    max_width=64,
                    p=0.4
                ),
                A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.3),
                A.OpticalDistortion(distort_limit=0.2, shift_limit=0.1, p=0.3),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
    
    def _get_val_transform(self) -> A.Compose:
        """Get validation/test transform (no augmentation)"""
        return A.Compose([
            A.Resize(self.img_size, self.img_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
    
    def __call__(self, image: np.ndarray) -> Dict:
        """Apply augmentation"""
        if isinstance(image, torch.Tensor):
            image = image.numpy().transpose(1, 2, 0)
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
        
        augmented = self.transform(image=image)
        return {'image': augmented['image']}


class RegularizationTechniques:
    """Regularization techniques for deep learning"""
    
    @staticmethod
    def get_dropout_schedule(epoch: int, max_epochs: int) -> float:
        """Progressive dropout schedule"""
        # Start with higher dropout, decrease over time
        initial_dropout = 0.5
        final_dropout = 0.2
        return initial_dropout - (initial_dropout - final_dropout) * (epoch / max_epochs)
    
    @staticmethod
    def mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]:
        """Mixup data augmentation"""
        if alpha > 0:
            lam = np.random.beta(alpha, alpha)
        else:
            lam = 1
        
        batch_size = x.size(0)
        index = torch.randperm(batch_size).to(x.device)
        
        mixed_x = lam * x + (1 - lam) * x[index, :]
        y_a, y_b = y, y[index]
        return mixed_x, y_a, y_b, lam
    
    @staticmethod
    def mixup_criterion(criterion, pred, y_a, y_b, lam):
        """Mixup loss function"""
        return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)
    
    @staticmethod
    def cutout(image: np.ndarray, num_holes: int = 8, hole_size: int = 32) -> np.ndarray:
        """Cutout augmentation"""
        h, w = image.shape[:2]
        image = image.copy()
        
        for _ in range(num_holes):
            y = np.random.randint(h)
            x = np.random.randint(w)
            
            y1 = np.clip(y - hole_size // 2, 0, h)
            y2 = np.clip(y + hole_size // 2, 0, h)
            x1 = np.clip(x - hole_size // 2, 0, w)
            x2 = np.clip(x + hole_size // 2, 0, w)
            
            image[y1:y2, x1:x2] = 0
        
        return image
    
    @staticmethod
    def label_smoothing(y: torch.Tensor, num_classes: int, smoothing: float = 0.1) -> torch.Tensor:
        """Label smoothing"""
        confidence = 1.0 - smoothing
        smooth_labels = y * confidence + smoothing / num_classes
        return smooth_labels


class AdvancedAugmentation:
    """Advanced augmentation techniques"""
    
    @staticmethod
    def random_erasing(image: np.ndarray, p: float = 0.5, area_ratio_range: tuple = (0.02, 0.33)) -> np.ndarray:
        """Random erasing augmentation"""
        if np.random.rand() > p:
            return image
        
        h, w = image.shape[:2]
        area = h * w
        
        for _ in range(100):  # Try up to 100 times
            erase_area = np.random.uniform(*area_ratio_range) * area
            aspect_ratio = np.random.uniform(0.3, 3.33)
            
            h_erase = int(np.sqrt(erase_area * aspect_ratio))
            w_erase = int(np.sqrt(erase_area / aspect_ratio))
            
            if h_erase < h and w_erase < w:
                x1 = np.random.randint(0, w - w_erase)
                y1 = np.random.randint(0, h - h_erase)
                
                image[y1:y1+h_erase, x1:x1+w_erase] = np.random.randint(0, 256, (h_erase, w_erase, image.shape[2]))
                break
        
        return image
    
    @staticmethod
    def elastic_transform(image: np.ndarray, alpha: float = 100, sigma: float = 10) -> np.ndarray:
        """Elastic deformation"""
        from scipy.ndimage import gaussian_filter, map_coordinates
        
        random_state = np.random.RandomState(None)
        shape = image.shape[:2]
        
        dx = gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma, mode="constant", cval=0) * alpha
        dy = gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma, mode="constant", cval=0) * alpha
        
        x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
        indices = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1))
        
        if len(image.shape) == 3:
            transformed = np.zeros_like(image)
            for i in range(image.shape[2]):
                transformed[:, :, i] = map_coordinates(image[:, :, i], indices, order=1, mode='reflect').reshape(shape)
        else:
            transformed = map_coordinates(image, indices, order=1, mode='reflect').reshape(shape)
        
        return transformed
