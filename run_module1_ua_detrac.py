"""
Main script to run Module 1: Foundations of Vision and Image Analysis
Using UA-DETRAC dataset
"""
import sys
from pathlib import Path
import numpy as np
import cv2

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.config_ua_detrac import Config
from src.data_loader_ua_detrac import load_sample_frames
from src.data_loader_images import load_sample_images as load_images
from src.module1_preprocessing import ImagePreprocessor, analyze_preprocessing_pipeline

def main():
    """Run Module 1 analysis on UA-DETRAC dataset"""
    print("=" * 60)
    print("MODULE 1: Foundations of Vision and Image Analysis")
    print("Dataset: UA-DETRAC (Traffic Scenes)")
    print("=" * 60)
    
    # Initialize configuration
    Config.create_directories()
    config = Config.PREPROCESSING
    
    # Get dataset paths
    video_dir, annotation_dir = Config.get_video_paths('train')
    
    print(f"\nLoading dataset from:")
    print(f"  Videos: {video_dir}")
    print(f"  Annotations: {annotation_dir}")
    
    # Check if dataset exists
    if not video_dir.exists():
        print("\nERROR: Dataset not found!")
        print("Please download the dataset first using:")
        print("  python download_ua_detrac.py")
        print("\nOr ensure the dataset is in:", Config.DATA_DIR)
        return
    
    # Load sample images (check if images or videos)
    print("\nLoading sample images...")
    
    # Check if it's images directory
    if video_dir.is_dir() and any(video_dir.glob("*.jpg")) or any(video_dir.glob("*.png")):
        frames = load_images(video_dir, n_samples=15)
    else:
        # Try videos
        frames = load_sample_frames(video_dir, n_videos=3, frames_per_video=5)
    
    if len(frames) == 0:
        print("ERROR: No images/frames found!")
        print("Please check that image/video files exist in:", video_dir)
        return
    
    print(f"Extracted {len(frames)} sample frames")
    
    # Initialize preprocessor
    preprocessor = ImagePreprocessor(config)
    
    # Create output directory
    output_dir = Config.REPORTS_DIR / "module1"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Analyze preprocessing pipeline for sample frames
    print("\nAnalyzing preprocessing pipeline on traffic scenes...")
    all_results = []
    
    # Use first frame as reference (no ground truth sharp image for traffic)
    reference_frame = frames[0]
    
    for idx, frame in enumerate(frames[:5]):  # Process first 5 frames
        print(f"\nProcessing frame {idx + 1}/{min(5, len(frames))}...")
        
        # Resize if needed
        if frame.shape[:2] != tuple(config['resize_size'][::-1]):
            frame = cv2.resize(frame, config['resize_size'])
        
        # Analyze preprocessing (using frame as both blurry and reference)
        results = analyze_preprocessing_pipeline(
            preprocessor,
            frame,
            reference_frame,  # Use reference for comparison
            save_dir=output_dir / f"frame_{idx + 1}"
        )
        all_results.append(results)
        
        # Print metrics
        print(f"  Wiener Deconvolution - PSNR: {results['metrics']['wiener']['PSNR']:.2f}, "
              f"SSIM: {results['metrics']['wiener']['SSIM']:.4f}")
        print(f"  Richardson-Lucy - PSNR: {results['metrics']['richardson_lucy']['PSNR']:.2f}, "
              f"SSIM: {results['metrics']['richardson_lucy']['SSIM']:.4f}")
    
    # Compute average metrics
    if all_results:
        avg_wiener_psnr = np.mean([r['metrics']['wiener']['PSNR'] for r in all_results])
        avg_wiener_ssim = np.mean([r['metrics']['wiener']['SSIM'] for r in all_results])
        avg_rl_psnr = np.mean([r['metrics']['richardson_lucy']['PSNR'] for r in all_results])
        avg_rl_ssim = np.mean([r['metrics']['richardson_lucy']['SSIM'] for r in all_results])
        
        print("\n" + "=" * 60)
        print("MODULE 1 SUMMARY - Traffic Scene Analysis")
        print("=" * 60)
        print(f"Processed {len(all_results)} frames from traffic videos")
        print(f"\nAverage Wiener Deconvolution Metrics:")
        print(f"  PSNR: {avg_wiener_psnr:.2f} dB")
        print(f"  SSIM: {avg_wiener_ssim:.4f}")
        print(f"\nAverage Richardson-Lucy Metrics:")
        print(f"  PSNR: {avg_rl_psnr:.2f} dB")
        print(f"  SSIM: {avg_rl_ssim:.4f}")
        print(f"\nResults saved to: {output_dir}")
        print("=" * 60)

if __name__ == "__main__":
    main()

