"""
Module 3: Segmentation Models (U-Net, SegNet)
Semantic segmentation for object detection and scene understanding
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from typing import Dict, Tuple, Optional
import numpy as np
from pathlib import Path


class DoubleConv(nn.Module):
    """Double convolution block"""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """U-Net architecture for semantic segmentation"""
    
    def __init__(
        self,
        n_channels: int = 3,
        n_classes: int = 4,
        bilinear: bool = True,
        pretrained: bool = True
    ):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        
        # Encoder (downsampling)
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(64, 128)
        )
        self.down2 = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(128, 256)
        )
        self.down3 = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(256, 512)
        )
        factor = 2 if bilinear else 1
        self.down4 = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(512, 1024 // factor)
        )
        
        # Decoder (upsampling)
        self.up1 = self._up(1024, 512 // factor, bilinear)
        self.up2 = self._up(512, 256 // factor, bilinear)
        self.up3 = self._up(256, 128 // factor, bilinear)
        self.up4 = self._up(128, 64, bilinear)
        self.outc = nn.Conv2d(64, n_classes, 1)
    
    def _up(self, in_channels: int, out_channels: int, bilinear: bool):
        class Up(nn.Module):
            def __init__(self, in_ch, out_ch, bilinear):
                super().__init__()
                if bilinear:
                    self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
                    self.conv = DoubleConv(in_ch, out_ch)
                else:
                    self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
                    self.conv = DoubleConv(in_ch, out_ch)
            
            def forward(self, x1, x2=None):
                x1 = self.up(x1)
                if x2 is not None:
                    # Pad x1 to match x2 size if needed
                    diffY = x2.size()[2] - x1.size()[2]
                    diffX = x2.size()[3] - x1.size()[3]
                    x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                                    diffY // 2, diffY - diffY // 2])
                    x1 = torch.cat([x2, x1], dim=1)
                return self.conv(x1)
        
        return Up(in_channels, out_channels, bilinear)
    
    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits


class SegNet(nn.Module):
    """SegNet architecture for semantic segmentation"""
    
    def __init__(
        self,
        n_channels: int = 3,
        n_classes: int = 4,
        pretrained: bool = True
    ):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        
        # Encoder (VGG16-based)
        vgg = models.vgg16(pretrained=pretrained).features
        
        # Encoder blocks
        self.enc1 = vgg[0:4]
        self.enc2 = vgg[5:9]
        self.enc3 = vgg[10:16]
        self.enc4 = vgg[17:23]
        self.enc5 = vgg[24:30]
        
        # Decoder blocks
        self.dec5 = self._make_decoder(512, 512)
        self.dec4 = self._make_decoder(512, 256)
        self.dec3 = self._make_decoder(256, 128)
        self.dec2 = self._make_decoder(128, 64)
        self.dec1 = self._make_decoder(64, 64)
        
        # Final classification layer
        self.final = nn.Conv2d(64, n_classes, kernel_size=1)
    
    def _make_decoder(self, in_channels: int, out_channels: int):
        return nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )
    
    def forward(self, x):
        # Encoder
        x1 = self.enc1(x)
        x1_indices, x1_size = self._pool_indices(x1)
        x1 = F.max_pool2d(x1, 2, 2, return_indices=True)[0]
        
        x2 = self.enc2(x1)
        x2_indices, x2_size = self._pool_indices(x2)
        x2 = F.max_pool2d(x2, 2, 2, return_indices=True)[0]
        
        x3 = self.enc3(x2)
        x3_indices, x3_size = self._pool_indices(x3)
        x3 = F.max_pool2d(x3, 2, 2, return_indices=True)[0]
        
        x4 = self.enc4(x3)
        x4_indices, x4_size = self._pool_indices(x4)
        x4 = F.max_pool2d(x4, 2, 2, return_indices=True)[0]
        
        x5 = self.enc5(x4)
        
        # Decoder
        x = self.dec5(x5)
        x = self.dec4(x)
        x = self.dec3(x)
        x = self.dec2(x)
        x = self.dec1(x)
        
        logits = self.final(x)
        return logits
    
    def _pool_indices(self, x):
        _, indices = F.max_pool2d(x, 2, 2, return_indices=True)
        return indices, x.size()


class SegmentationTrainer:
    """Trainer for segmentation models"""
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4
    ):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
    
    def train_epoch(self, train_loader, epoch: int):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        
        for batch in train_loader:
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, masks)
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item()
        
        return running_loss / len(train_loader)
    
    def validate(self, val_loader):
        """Validate model"""
        self.model.eval()
        running_loss = 0.0
        iou_scores = []
        
        with torch.no_grad():
            for batch in val_loader:
                images = batch['image'].to(self.device)
                masks = batch['mask'].to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)
                running_loss += loss.item()
                
                # Calculate IoU
                pred_masks = torch.argmax(outputs, dim=1)
                iou = self._calculate_iou(pred_masks, masks)
                iou_scores.append(iou)
        
        avg_loss = running_loss / len(val_loader)
        avg_iou = np.mean(iou_scores)
        
        return {'loss': avg_loss, 'iou': avg_iou}
    
    def _calculate_iou(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        """Calculate Intersection over Union"""
        intersection = (pred & target).float().sum()
        union = (pred | target).float().sum()
        iou = intersection / union if union > 0 else 0.0
        return iou.item()


def create_segmentation_model(
    model_type: str = 'unet',
    n_channels: int = 3,
    n_classes: int = 4,
    pretrained: bool = True
) -> nn.Module:
    """Factory function to create segmentation models"""
    if model_type.lower() == 'unet':
        return UNet(n_channels, n_classes, pretrained=pretrained)
    elif model_type.lower() == 'segnet':
        return SegNet(n_channels, n_classes, pretrained=pretrained)
    else:
        raise ValueError(f"Unknown segmentation model type: {model_type}")
