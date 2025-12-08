"""
Module 3: Fine-tuning and Transfer Learning Strategies
Demonstrates progressive fine-tuning with gradual unfreezing
"""
import torch
import torch.nn as nn
from typing import List, Dict


class FineTuningStrategy:
    """Fine-tuning strategies for transfer learning"""
    
    @staticmethod
    def freeze_backbone(model: nn.Module, freeze: bool = True):
        """Freeze or unfreeze backbone parameters"""
        for name, param in model.named_parameters():
            if 'backbone' in name or 'cnn_backbone' in name or 'vit_backbone' in name:
                param.requires_grad = not freeze
    
    @staticmethod
    def get_backbone_params(model: nn.Module) -> List:
        """Get backbone parameters"""
        backbone_params = []
        for name, param in model.named_parameters():
            if 'backbone' in name or 'cnn_backbone' in name or 'vit_backbone' in name:
                backbone_params.append(param)
        return backbone_params
    
    @staticmethod
    def get_head_params(model: nn.Module) -> List:
        """Get classification head parameters"""
        head_params = []
        for name, param in model.named_parameters():
            if 'classifier' in name or 'fusion' in name:
                head_params.append(param)
        return head_params
    
    @staticmethod
    def create_finetuning_optimizer(
        model: nn.Module,
        backbone_lr: float = 1e-5,
        head_lr: float = 1e-3
    ) -> torch.optim.Optimizer:
        """Create optimizer with different learning rates for backbone and head"""
        backbone_params = FineTuningStrategy.get_backbone_params(model)
        head_params = FineTuningStrategy.get_head_params(model)
        
        optimizer = torch.optim.AdamW([
            {'params': backbone_params, 'lr': backbone_lr},
            {'params': head_params, 'lr': head_lr}
        ], weight_decay=1e-4)
        
        return optimizer
    
    @staticmethod
    def gradual_unfreeze(
        model: nn.Module,
        epoch: int,
        total_epochs: int,
        unfreeze_epoch: int = None
    ):
        """
        Gradually unfreeze layers during training
        Strategy: Freeze backbone initially, unfreeze progressively
        """
        if unfreeze_epoch is None:
            unfreeze_epoch = total_epochs // 3
        
        if epoch >= unfreeze_epoch:
            # Unfreeze all layers
            FineTuningStrategy.freeze_backbone(model, freeze=False)
            return True
        else:
            # Keep backbone frozen
            FineTuningStrategy.freeze_backbone(model, freeze=True)
            return False


class TransferLearningTrainer:
    """Trainer with transfer learning and fine-tuning support"""
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        use_finetuning: bool = True,
        backbone_lr: float = 1e-5,
        head_lr: float = 1e-3
    ):
        self.model = model.to(device)
        self.device = device
        self.use_finetuning = use_finetuning
        
        # Initially freeze backbone if using fine-tuning
        if use_finetuning:
            FineTuningStrategy.freeze_backbone(model, freeze=True)
            self.optimizer = FineTuningStrategy.create_finetuning_optimizer(
                model, backbone_lr, head_lr
            )
        else:
            self.optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=head_lr,
                weight_decay=1e-4
            )
        
        self.criterion = nn.CrossEntropyLoss()
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=5,
            gamma=0.5
        )
    
    def update_finetuning(self, epoch: int, total_epochs: int):
        """Update fine-tuning strategy (gradual unfreezing)"""
        if self.use_finetuning:
            unfrozen = FineTuningStrategy.gradual_unfreeze(
                self.model, epoch, total_epochs
            )
            if unfrozen:
                # Recreate optimizer with unfrozen parameters
                self.optimizer = FineTuningStrategy.create_finetuning_optimizer(
                    self.model,
                    backbone_lr=1e-5,
                    head_lr=1e-3
                )
                print(f"  → Backbone unfrozen at epoch {epoch+1}")
