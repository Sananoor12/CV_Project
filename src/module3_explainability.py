"""
Module 3: Explainability Analysis
Grad-CAM, Saliency Maps, and other interpretability techniques
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import torchvision.transforms as transforms


class GradCAM:
    """Grad-CAM implementation for CNN visualization"""
    
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_backward_hook(self._save_gradient)
    
    def _save_activation(self, module, input, output):
        self.activations = output.detach()
    
    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def generate_cam(
        self,
        input_image: torch.Tensor,
        target_class: Optional[int] = None,
        device: torch.device = None
    ) -> np.ndarray:
        """Generate Grad-CAM heatmap"""
        if device is None:
            device = next(self.model.parameters()).device
        
        input_image = input_image.to(device)
        input_image.requires_grad_()
        
        # Forward pass
        self.model.eval()
        output, _ = self.model(input_image)
        
        # Get target class
        if target_class is None:
            target_class = torch.argmax(output, dim=1)
        
        # Backward pass
        self.model.zero_grad()
        output[0, target_class].backward()
        
        # Get gradients and activations
        gradients = self.gradients[0]
        activations = self.activations[0]
        
        # Calculate weights
        weights = torch.mean(gradients, dim=(1, 2), keepdim=True)
        
        # Generate CAM
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32)
        for i, w in enumerate(weights[0]):
            cam += w * activations[i]
        
        # Apply ReLU
        cam = F.relu(cam)
        
        # Normalize
        cam = cam.cpu().numpy()
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        return cam
    
    def visualize(
        self,
        input_image: np.ndarray,
        cam: np.ndarray,
        alpha: float = 0.4,
        colormap: str = 'jet'
    ) -> np.ndarray:
        """Visualize Grad-CAM on image"""
        # Resize CAM to image size
        cam_resized = cv2.resize(cam, (input_image.shape[1], input_image.shape[0]))
        cam_resized = np.uint8(255 * cam_resized)
        
        # Apply colormap
        if colormap == 'jet':
            heatmap = cv2.applyColorMap(cam_resized, cv2.COLORMAP_JET)
        else:
            heatmap = cv2.applyColorMap(cam_resized, cv2.COLORMAP_VIRIDIS)
        
        # Convert to RGB
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Blend with original image
        if input_image.max() <= 1.0:
            input_image = (input_image * 255).astype(np.uint8)
        
        blended = cv2.addWeighted(input_image, 1 - alpha, heatmap, alpha, 0)
        
        return blended


class SaliencyMap:
    """Saliency map generation using gradients"""
    
    def __init__(self, model: nn.Module):
        self.model = model
    
    def generate_saliency(
        self,
        input_image: torch.Tensor,
        target_class: Optional[int] = None,
        device: torch.device = None
    ) -> np.ndarray:
        """Generate saliency map"""
        if device is None:
            device = next(self.model.parameters()).device
        
        input_image = input_image.to(device)
        input_image.requires_grad_()
        
        # Forward pass
        self.model.eval()
        output, _ = self.model(input_image)
        
        # Get target class
        if target_class is None:
            target_class = torch.argmax(output, dim=1)
        
        # Backward pass
        self.model.zero_grad()
        output[0, target_class].backward()
        
        # Get gradients
        saliency = input_image.grad.data.abs()
        saliency = saliency.squeeze(0)
        
        # Convert to numpy
        saliency = saliency.cpu().numpy()
        
        # Normalize each channel
        saliency = np.max(saliency, axis=0)
        saliency = saliency - saliency.min()
        saliency = saliency / (saliency.max() + 1e-8)
        
        return saliency
    
    def visualize(
        self,
        input_image: np.ndarray,
        saliency: np.ndarray,
        alpha: float = 0.6
    ) -> np.ndarray:
        """Visualize saliency map"""
        # Resize saliency to image size
        saliency_resized = cv2.resize(saliency, (input_image.shape[1], input_image.shape[0]))
        
        # Normalize to 0-255
        saliency_resized = np.uint8(255 * saliency_resized)
        
        # Apply colormap
        heatmap = cv2.applyColorMap(saliency_resized, cv2.COLORMAP_HOT)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Blend with original image
        if input_image.max() <= 1.0:
            input_image = (input_image * 255).astype(np.uint8)
        
        blended = cv2.addWeighted(input_image, 1 - alpha, heatmap, alpha, 0)
        
        return blended


class IntegratedGradients:
    """Integrated Gradients for attribution"""
    
    def __init__(self, model: nn.Module, steps: int = 50):
        self.model = model
        self.steps = steps
    
    def generate_attribution(
        self,
        input_image: torch.Tensor,
        baseline: torch.Tensor = None,
        target_class: Optional[int] = None,
        device: torch.device = None
    ) -> np.ndarray:
        """Generate integrated gradients attribution"""
        if device is None:
            device = next(self.model.parameters()).device
        
        input_image = input_image.to(device)
        
        # Create baseline (black image)
        if baseline is None:
            baseline = torch.zeros_like(input_image)
        else:
            baseline = baseline.to(device)
        
        # Create interpolated images
        alphas = torch.linspace(0, 1, self.steps).to(device)
        gradients_sum = torch.zeros_like(input_image)
        
        for alpha in alphas:
            # Interpolate - create as leaf tensor
            alpha_val = alpha.item()
            interpolated = baseline + alpha_val * (input_image - baseline)
            interpolated = interpolated.clone().detach().requires_grad_(True)
            
            # Forward pass
            self.model.eval()
            output, _ = self.model(interpolated)
            
            # Get target class
            if target_class is None:
                target_class = torch.argmax(output, dim=1).item()
            
            # Backward pass
            self.model.zero_grad()
            loss = output[0, target_class]
            loss.backward()
            
            # Accumulate gradients
            if interpolated.grad is not None:
                gradients_sum += interpolated.grad.data
            else:
                # Fallback: use zero gradients
                gradients_sum += torch.zeros_like(input_image)
        
        # Average and multiply by difference
        attribution = gradients_sum / self.steps * (input_image - baseline)
        
        # Convert to numpy
        attribution = attribution.squeeze(0).cpu().numpy()
        attribution = np.abs(attribution)
        attribution = np.max(attribution, axis=0)
        
        # Normalize
        attribution = attribution - attribution.min()
        attribution = attribution / (attribution.max() + 1e-8)
        
        return attribution


class ExplainabilityAnalyzer:
    """Comprehensive explainability analysis"""
    
    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model
        self.device = device
        
        # Find target layer for Grad-CAM (last conv layer)
        self.target_layer = self._find_target_layer()
        
        self.gradcam = GradCAM(model, self.target_layer)
        self.saliency = SaliencyMap(model)
        self.integrated_gradients = IntegratedGradients(model)
    
    def _find_target_layer(self) -> nn.Module:
        """Find the last convolutional layer"""
        for module in reversed(list(self.model.modules())):
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                return module
        # Fallback to first conv layer
        for module in self.model.modules():
            if isinstance(module, nn.Conv2d):
                return module
        raise ValueError("No convolutional layer found")
    
    def analyze(
        self,
        input_image: np.ndarray,
        target_class: Optional[int] = None,
        save_path: Optional[Path] = None
    ) -> Dict:
        """Comprehensive explainability analysis"""
        # Preprocess image
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        if isinstance(input_image, np.ndarray):
            if input_image.max() > 1.0:
                input_image = input_image.astype(np.float32) / 255.0
        
        img_tensor = transform(input_image).unsqueeze(0)
        
        # Get prediction
        self.model.eval()
        with torch.no_grad():
            output, _ = self.model(img_tensor.to(self.device))
            predicted_class = torch.argmax(output, dim=1).item()
            confidence = F.softmax(output, dim=1)[0, predicted_class].item()
        
        if target_class is None:
            target_class = predicted_class
        
        # Generate explanations
        cam = self.gradcam.generate_cam(img_tensor, target_class, self.device)
        saliency_map = self.saliency.generate_saliency(img_tensor, target_class, self.device)
        
        # Integrated Gradients (optional, may fail on some models)
        try:
            ig_attribution = self.integrated_gradients.generate_attribution(
                img_tensor, target_class=target_class, device=self.device
            )
        except Exception as e:
            print(f"Warning: Integrated Gradients failed: {e}. Using saliency map as fallback.")
            ig_attribution = saliency_map.copy()
        
        # Visualize
        cam_vis = self.gradcam.visualize(input_image, cam)
        saliency_vis = self.saliency.visualize(input_image, saliency_map)
        
        # Create visualization
        if save_path:
            self._create_visualization(
                input_image,
                cam_vis,
                saliency_vis,
                ig_attribution,
                predicted_class,
                confidence,
                save_path
            )
        
        return {
            'predicted_class': predicted_class,
            'confidence': confidence,
            'gradcam': cam,
            'saliency_map': saliency_map,
            'integrated_gradients': ig_attribution,
            'visualizations': {
                'gradcam': cam_vis,
                'saliency': saliency_vis
            }
        }
    
    def _create_visualization(
        self,
        original: np.ndarray,
        gradcam: np.ndarray,
        saliency: np.ndarray,
        ig: np.ndarray,
        predicted_class: int,
        confidence: float,
        save_path: Path
    ):
        """Create comprehensive visualization"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 16))
        
        # Original image
        axes[0, 0].imshow(original)
        axes[0, 0].set_title(f'Original Image\nPredicted: Class {predicted_class} ({confidence:.2%})')
        axes[0, 0].axis('off')
        
        # Grad-CAM
        axes[0, 1].imshow(gradcam)
        axes[0, 1].set_title('Grad-CAM Visualization')
        axes[0, 1].axis('off')
        
        # Saliency Map
        axes[1, 0].imshow(saliency)
        axes[1, 0].set_title('Saliency Map')
        axes[1, 0].axis('off')
        
        # Integrated Gradients
        ig_resized = cv2.resize(ig, (original.shape[1], original.shape[0]))
        axes[1, 1].imshow(ig_resized, cmap='hot')
        axes[1, 1].set_title('Integrated Gradients')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
