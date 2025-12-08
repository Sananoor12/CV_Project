"""
Main script to run all modules sequentially for UA-DETRAC dataset
"""
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.config_ua_detrac import Config

def main():
    """Run all modules for UA-DETRAC dataset"""
    print("=" * 60)
    print("UA-DETRAC COMPUTER VISION PROJECT - FULL PIPELINE")
    print("=" * 60)
    
    # Initialize directories
    Config.create_directories()
    
    # Check if dataset exists
    video_dir, annotation_dir = Config.get_video_paths('train')
    
    if not video_dir.exists():
        print("\nERROR: Dataset not found!")
        print("Please download the dataset first using:")
        print("  python download_ua_detrac.py")
        print("\nOr ensure the dataset is in:", Config.DATA_DIR)
        return
    
    # Run Module 1
    print("\n" + "=" * 60)
    print("Running Module 1...")
    print("=" * 60)
    try:
        from run_module1_ua_detrac import main as run_module1
        run_module1()
    except Exception as e:
        print(f"Error in Module 1: {e}")
        import traceback
        traceback.print_exc()
    
    # Run Module 2
    print("\n" + "=" * 60)
    print("Running Module 2...")
    print("=" * 60)
    try:
        from run_module2_ua_detrac import main as run_module2
        run_module2()
    except Exception as e:
        print(f"Error in Module 2: {e}")
        import traceback
        traceback.print_exc()
    
    # Run Module 3
    print("\n" + "=" * 60)
    print("Running Module 3...")
    print("=" * 60)
    try:
        from run_module3_ua_detrac import main as run_module3
        run_module3()
    except Exception as e:
        print(f"Error in Module 3: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 60)
    print("ALL MODULES COMPLETED")
    print("=" * 60)
    print(f"Results saved to: {Config.REPORTS_DIR}")
    print(f"Checkpoints saved to: {Config.CHECKPOINTS_DIR}")

if __name__ == "__main__":
    main()

