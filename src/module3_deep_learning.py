"""
Module 3: Advanced Deep Learning Pipeline
Implements CNN-based, Transformer-based, and hybrid architectures
with transfer learning and fine-tuning capabilities
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models import ResNet50_Weights, ViT_B_16_Weights
import timm
from typing import Dict, List, Tuple, Optional
import numpy as np
from pathlib import Path
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
import json


class CNNFeatureExtractor(nn.Module):
    """CNN-based feature extractor using ResNet50"""
    
    def __init__(
        self,
        num_classes: int = 4,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        feature_dim: int = 512
    ):
        super().__init__()
        
        # Load pretrained ResNet50
        self.backbone = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        
        # Remove final classification layer
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
        
        # Freeze backbone if needed
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Custom classification head
        self.classifier = nn.Sequential(
            nn.Linear(2048, feature_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(feature_dim, num_classes)
        )
    
    def forward(self, x):
        features = self.backbone(x)
        features = features.view(features.size(0), -1)
        output = self.classifier(features)
        return output, features


class VisionTransformer(nn.Module):
    """Vision Transformer (ViT) for image classification"""
    
    def __init__(
        self,
        num_classes: int = 4,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        model_name: str = 'vit_base_patch16_224'
    ):
        super().__init__()
        
        # Load pretrained ViT
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0  # Remove classification head
        )
        
        # Freeze backbone if needed
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Get feature dimension
        feature_dim = self.backbone.num_features
        
        # Custom classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, 512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        features = self.backbone(x)
        output = self.classifier(features)
        return output, features


class HybridModel(nn.Module):
    """Hybrid CNN-Transformer architecture"""
    
    def __init__(
        self,
        num_classes: int = 4,
        pretrained: bool = True,
        freeze_backbone: bool = False
    ):
        super().__init__()
        
        # CNN branch (ResNet50)
        self.cnn_backbone = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.cnn_backbone = nn.Sequential(*list(self.cnn_backbone.children())[:-1])
        
        # Transformer branch (ViT)
        self.vit_backbone = timm.create_model(
            'vit_base_patch16_224',
            pretrained=pretrained,
            num_classes=0
        )
        
        if freeze_backbone:
            for param in self.cnn_backbone.parameters():
                param.requires_grad = False
            for param in self.vit_backbone.parameters():
                param.requires_grad = False
        
        # Feature fusion
        cnn_dim = 2048
        vit_dim = self.vit_backbone.num_features
        fusion_dim = 1024
        
        self.fusion = nn.Sequential(
            nn.Linear(cnn_dim + vit_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.4)
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        # CNN features
        cnn_features = self.cnn_backbone(x)
        cnn_features = cnn_features.view(cnn_features.size(0), -1)
        
        # Transformer features
        vit_features = self.vit_backbone(x)
        
        # Fuse features
        combined = torch.cat([cnn_features, vit_features], dim=1)
        fused = self.fusion(combined)
        
        # Classify
        output = self.classifier(fused)
        return output, fused


class DeepLearningTrainer:
    """Trainer for deep learning models"""
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        scheduler_step: int = 10,
        scheduler_gamma: float = 0.1
    ):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=scheduler_step,
            gamma=scheduler_gamma
        )
        
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
    
    def train_epoch(self, train_loader: DataLoader) -> Dict:
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch in tqdm(train_loader, desc="Training"):
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)
            
            self.optimizer.zero_grad()
            
            outputs, _ = self.model(images)
            loss = self.criterion(outputs, labels)
            
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100 * correct / total
        
        self.train_losses.append(epoch_loss)
        self.train_accuracies.append(epoch_acc)
        
        return {'loss': epoch_loss, 'accuracy': epoch_acc}
    
    def validate(self, val_loader: DataLoader) -> Dict:
        """Validate model"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                
                outputs, _ = self.model(images)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / len(val_loader)
        epoch_acc = 100 * correct / total
        
        self.val_losses.append(epoch_loss)
        self.val_accuracies.append(epoch_acc)
        
        return {'loss': epoch_loss, 'accuracy': epoch_acc}
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int,
        save_dir: Path = None,
        early_stopping_patience: int = 10
    ) -> Dict:
        """Train model"""
        best_val_acc = 0.0
        patience_counter = 0
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print("-" * 50)
            
            # Train
            train_metrics = self.train_epoch(train_loader)
            print(f"Train Loss: {train_metrics['loss']:.4f}, Train Acc: {train_metrics['accuracy']:.2f}%")
            
            # Validate
            val_metrics = self.validate(val_loader)
            print(f"Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['accuracy']:.2f}%")
            
            # Learning rate scheduling
            self.scheduler.step()
            
            # Save best model
            if val_metrics['accuracy'] > best_val_acc:
                best_val_acc = val_metrics['accuracy']
                patience_counter = 0
                if save_dir:
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'val_accuracy': val_metrics['accuracy'],
                    }, save_dir / 'best_model.pth')
                print(f"✓ Saved best model (Val Acc: {best_val_acc:.2f}%)")
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= early_stopping_patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accuracies': self.train_accuracies,
            'val_accuracies': self.val_accuracies,
            'best_val_accuracy': best_val_acc
        }
    
    def predict(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Make predictions"""
        self.model.eval()
        with torch.no_grad():
            images = images.to(self.device)
            outputs, features = self.model(images)
            probabilities = F.softmax(outputs, dim=1)
            predictions = torch.argmax(probabilities, dim=1)
        return predictions, probabilities


def create_model(
    model_type: str = 'cnn',
    num_classes: int = 4,
    pretrained: bool = True,
    freeze_backbone: bool = False
) -> nn.Module:
    """Factory function to create models"""
    if model_type.lower() == 'cnn':
        return CNNFeatureExtractor(num_classes, pretrained, freeze_backbone)
    elif model_type.lower() == 'transformer' or model_type.lower() == 'vit':
        return VisionTransformer(num_classes, pretrained, freeze_backbone)
    elif model_type.lower() == 'hybrid':
        return HybridModel(num_classes, pretrained, freeze_backbone)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
