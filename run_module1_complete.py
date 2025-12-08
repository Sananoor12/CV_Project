"""
Complete Module 1 Implementation with Feature Stability Analysis and Research Report
"""
import sys
from pathlib import Path
import numpy as np
import cv2

sys.path.append(str(Path(__file__).parent))

from src.config_ua_detrac import Config
from src.data_loader_images import load_sample_images
from src.module1_preprocessing import ImagePreprocessor, analyze_preprocessing_pipeline
from src.module1_feature_stability import (
    FeatureStabilityAnalyzer,
    generate_stability_report,
    visualize_stability_results
)
from src.module1_report_generator import generate_research_report

def main():
    """Complete Module 1 implementation with all requirements"""
    print("=" * 80)
    print("MODULE 1: FOUNDATIONS OF VISION AND IMAGE ANALYSIS")
    print("Complete Implementation with Feature Stability Analysis")
    print("=" * 80)
    
    # Initialize
    Config.create_directories()
    config = Config.PREPROCESSING
    
    # Get dataset paths
    video_dir, annotation_dir = Config.get_video_paths('train')
    
    print(f"\nLoading dataset from: {video_dir}")
    
    if not video_dir.exists():
        print("\nERROR: Dataset not found!")
        print("Please download the dataset first using: python download_ua_detrac.py")
        return
    
    # Load sample images
    print("\nLoading sample images...")
    frames = load_sample_images(video_dir, n_samples=20)
    
    if len(frames) == 0:
        print("ERROR: No images found!")
        return
    
    print(f"Loaded {len(frames)} sample images")
    
    # Initialize components
    preprocessor = ImagePreprocessor(config)
    stability_analyzer = FeatureStabilityAnalyzer(Config.FEATURES)
    
    # Create output directory
    output_dir = Config.REPORTS_DIR / "module1_complete"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Process images and collect results
    print("\n" + "=" * 80)
    print("PHASE 1: Preprocessing Pipeline Analysis")
    print("=" * 80)
    
    all_results = []
    reference_frame = frames[0]
    
    # Resize reference
    if reference_frame.shape[:2] != tuple(config['resize_size'][::-1]):
        reference_frame = cv2.resize(reference_frame, config['resize_size'])
    
    for idx, frame in enumerate(frames[:10]):  # Process 10 images
        print(f"\nProcessing image {idx + 1}/10...")
        
        if frame.shape[:2] != tuple(config['resize_size'][::-1]):
            frame = cv2.resize(frame, config['resize_size'])
        
        # Analyze preprocessing
        results = analyze_preprocessing_pipeline(
            preprocessor,
            frame,
            reference_frame,
            save_dir=output_dir / f"image_{idx + 1}"
        )
        all_results.append(results)
    
    # Compute average metrics
    avg_wiener_psnr = np.mean([r['metrics']['wiener']['PSNR'] for r in all_results])
    avg_wiener_ssim = np.mean([r['metrics']['wiener']['SSIM'] for r in all_results])
    avg_rl_psnr = np.mean([r['metrics']['richardson_lucy']['PSNR'] for r in all_results])
    avg_rl_ssim = np.mean([r['metrics']['richardson_lucy']['SSIM'] for r in all_results])
    
    print("\n" + "=" * 80)
    print("PHASE 2: Feature Stability Analysis")
    print("=" * 80)
    
    # Prepare processed images for stability analysis
    sample_img = frames[0]
    if sample_img.shape[:2] != tuple(config['resize_size'][::-1]):
        sample_img = cv2.resize(sample_img, config['resize_size'])
    
    processed_imgs = {
        'Original': sample_img,
        'Rotated': preprocessor.geometric_transform(sample_img, 'rotation'),
        'Affine': preprocessor.geometric_transform(sample_img, 'affine'),
        'Gamma Corrected': preprocessor.intensity_transform(sample_img, 'gamma'),
        'CLAHE': preprocessor.intensity_transform(sample_img, 'clahe'),
        'Gaussian Blur': preprocessor.apply_blur(sample_img, 'gaussian'),
        'Motion Blur': preprocessor.apply_blur(sample_img, 'motion'),
        'Noisy (Gaussian)': preprocessor.add_noise(sample_img, 'gaussian')[0],
        'Denoised (Bilateral)': preprocessor.denoise(
            preprocessor.add_noise(sample_img, 'gaussian')[0], 'bilateral'
        ),
        'Wiener Deblurred': preprocessor.deblur(sample_img, 'wiener'),
    }
    
    print("Analyzing feature stability across preprocessing methods...")
    stability_results = stability_analyzer.analyze_stability(
        sample_img,
        processed_imgs
    )
    
    # Generate stability report
    print("\nGenerating stability reports...")
    generate_stability_report(
        stability_results,
        output_dir / "feature_stability_report.txt"
    )
    
    visualize_stability_results(
        stability_results,
        output_dir / "feature_stability_visualization.png"
    )
    
    print("\n" + "=" * 80)
    print("PHASE 3: Research Report Generation")
    print("=" * 80)
    
    # Prepare dataset info
    dataset_info = {
        'name': 'UA-DETRAC',
        'source': 'Kaggle',
        'num_samples': len(frames),
        'resolution': f"{config['resize_size'][0]}x{config['resize_size'][1]}"
    }
    
    # Prepare metrics summary
    metrics_summary = {
        'avg_wiener_psnr': avg_wiener_psnr,
        'avg_wiener_ssim': avg_wiener_ssim,
        'avg_rl_psnr': avg_rl_psnr,
        'avg_rl_ssim': avg_rl_ssim,
    }
    
    # Generate research report
    generate_research_report(
        dataset_info,
        all_results,
        stability_results,
        metrics_summary,
        output_dir / "MODULE1_RESEARCH_REPORT.txt"
    )
    
    # Final summary
    print("\n" + "=" * 80)
    print("MODULE 1 COMPLETE - SUMMARY")
    print("=" * 80)
    print(f"\n✓ Processed {len(all_results)} images")
    print(f"✓ Analyzed {len(processed_imgs)} preprocessing methods")
    print(f"✓ Evaluated feature stability across {len(stability_results)} methods")
    print(f"\nRestoration Metrics:")
    print(f"  Wiener Deconvolution - PSNR: {avg_wiener_psnr:.2f} dB, SSIM: {avg_wiener_ssim:.4f}")
    print(f"  Richardson-Lucy - PSNR: {avg_rl_psnr:.2f} dB, SSIM: {avg_rl_ssim:.4f}")
    
    # Best stability method
    if stability_results:
        best_method = max(stability_results.items(), 
                         key=lambda x: x[1]['overall_stability'])
        print(f"\nBest Feature Stability: {best_method[0]} ({best_method[1]['overall_stability']:.4f})")
    
    print(f"\n📄 All reports saved to: {output_dir}")
    print("  - MODULE1_RESEARCH_REPORT.txt (Complete research report)")
    print("  - feature_stability_report.txt (Feature stability analysis)")
    print("  - feature_stability_visualization.png (Stability visualizations)")
    print("  - Individual image processing results in image_*/ folders")
    print("=" * 80)

if __name__ == "__main__":
    main()

