"""
Module 1: Comprehensive Implementation with All Visualizations
Includes filtering, color correction, white balance, and all distribution charts
"""
import sys
from pathlib import Path
import numpy as np
import cv2

sys.path.append(str(Path(__file__).parent))

from src.config_ua_detrac import Config
from src.data_loader_images import load_sample_images
from src.module1_preprocessing import ImagePreprocessor
from src.module1_visualizations import Module1Visualizer
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim


def white_balance_gray_world(img: np.ndarray) -> np.ndarray:
    """White balance using Gray World assumption"""
    if len(img.shape) == 2:
        return img
    
    # Calculate mean for each channel
    mean_r = img[:, :, 0].mean()
    mean_g = img[:, :, 1].mean()
    mean_b = img[:, :, 2].mean()
    mean_gray = (mean_r + mean_g + mean_b) / 3.0
    
    # Calculate gains
    gain_r = mean_gray / (mean_r + 1e-6)
    gain_g = mean_gray / (mean_g + 1e-6)
    gain_b = mean_gray / (mean_b + 1e-6)
    
    # Apply gains
    balanced = img.copy().astype(np.float32)
    balanced[:, :, 0] *= gain_r
    balanced[:, :, 1] *= gain_g
    balanced[:, :, 2] *= gain_b
    
    return np.clip(balanced, 0, 255).astype(np.uint8)


def main():
    """Comprehensive Module 1 implementation"""
    print("=" * 100)
    print("MODULE 1: FOUNDATIONS OF VISION AND IMAGE ANALYSIS")
    print("Comprehensive Implementation with All Visualizations")
    print("=" * 100)
    
    # Initialize
    Config.create_directories()
    config = Config.PREPROCESSING
    output_dir = Config.REPORTS_DIR / "module1_comprehensive"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get dataset paths
    video_dir, annotation_dir = Config.get_video_paths('train')
    
    print(f"\nLoading dataset from: {video_dir}")
    
    if not video_dir.exists():
        print("\nERROR: Dataset not found!")
        return
    
    # Load sample images
    print("\nLoading sample images...")
    frames = load_sample_images(video_dir, n_samples=10)
    
    if len(frames) == 0:
        print("ERROR: No images found!")
        return
    
    print(f"Loaded {len(frames)} sample images")
    
    # Initialize preprocessor and visualizer
    preprocessor = ImagePreprocessor(config)
    visualizer = Module1Visualizer(output_dir)
    
    # Process each image
    print("\n" + "=" * 100)
    print("PHASE 1: Filtering Methods (Gaussian, Median, Bilateral)")
    print("=" * 100)
    
    for idx, img in enumerate(frames[:5]):
        print(f"\nProcessing image {idx + 1}...")
        img_dir = output_dir / f"image_{idx + 1}"
        img_dir.mkdir(parents=True, exist_ok=True)
        
        # Resize if needed
        if img.shape[:2] != tuple(config['resize_size'][::-1]):
            img = cv2.resize(img, config['resize_size'])
        
        # Apply filtering methods
        gaussian = preprocessor.denoise(img, 'gaussian')
        median = preprocessor.denoise(img, 'median')
        bilateral = preprocessor.denoise(img, 'bilateral')
        
        # Save filtering results
        filtered_results = {
            'gaussian': gaussian,
            'median': median,
            'bilateral': bilateral
        }
        
        print("  ✓ Filtering methods applied")
        
        # Color correction
        print("\n" + "=" * 100)
        print("PHASE 2: Color Correction (White Balance, Histogram Equalization, CLAHE)")
        print("=" * 100)
        
        white_balanced = white_balance_gray_world(img)
        hist_eq = preprocessor.intensity_transform(img, 'histogram_equalization')
        clahe = preprocessor.intensity_transform(img, 'clahe')
        
        color_correction_results = {
            'white_balance': white_balanced,
            'histogram_equalization': hist_eq,
            'clahe': clahe
        }
        
        print("  ✓ Color correction methods applied")
        
        # Calculate metrics
        metrics = {
            'gaussian_psnr': psnr(img, gaussian),
            'median_psnr': psnr(img, median),
            'bilateral_psnr': psnr(img, bilateral),
            'wb_psnr': psnr(img, white_balanced),
            'hist_eq_psnr': psnr(img, hist_eq),
            'clahe_psnr': psnr(img, clahe)
        }
        
        # Generate comprehensive visualizations
        print("\nGenerating comprehensive visualizations...")
        visualizer.create_comprehensive_module1_report(
            img,
            filtered_results,
            color_correction_results,
            metrics
        )
        
        # Save individual image results
        visualizer.visualize_filtering_methods(
            img, gaussian, median, bilateral,
            img_dir / "filtering_analysis.png"
        )
        
        visualizer.visualize_color_correction(
            img, white_balanced, hist_eq, clahe,
            img_dir / "color_correction_analysis.png"
        )
        
        visualizer.visualize_white_balance(
            img, white_balanced,
            img_dir / "white_balance_detailed.png"
        )
        
        visualizer.visualize_histogram_equalization(
            img, hist_eq,
            img_dir / "histogram_equalization_detailed.png"
        )
        
        visualizer.visualize_clahe(
            img, clahe,
            img_dir / "clahe_detailed.png"
        )
        
        print(f"  ✓ Visualizations saved to: {img_dir}")
    
    print("\n" + "=" * 100)
    print("MODULE 1 COMPREHENSIVE - COMPLETE")
    print("=" * 100)
    print(f"\n✓ Processed {min(5, len(frames))} images")
    print(f"✓ Generated filtering visualizations (Gaussian, Median, Bilateral)")
    print(f"✓ Generated color correction visualizations (White Balance, Histogram Equalization, CLAHE)")
    print(f"✓ All distribution charts created")
    print(f"\n📄 All results saved to: {output_dir}")
    print("=" * 100)


if __name__ == "__main__":
    main()
