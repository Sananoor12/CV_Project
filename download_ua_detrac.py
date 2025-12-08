"""
Download UA-DETRAC dataset from Kaggle
"""
import kagglehub
import os
from pathlib import Path

def download_ua_detrac():
    """Download UA-DETRAC dataset from Kaggle"""
    print("=" * 60)
    print("Downloading UA-DETRAC Dataset from Kaggle")
    print("=" * 60)
    
    # Create Datasets directory
    os.makedirs('Datasets', exist_ok=True)
    
    try:
        print("\nDownloading dataset...")
        print("This may take a while depending on your internet connection...")
        
        # Download latest version
        path = kagglehub.dataset_download("dtrnngc/ua-detrac-dataset")
        
        print(f"\n✓ Dataset downloaded successfully!")
        print(f"Path to dataset files: {path}")
        
        # Create symlink or copy to Datasets folder for easier access
        dataset_path = Path(path)
        target_path = Path('Datasets/UA-DETRAC')
        
        if not target_path.exists():
            # Try to create symlink (works on Unix) or copy structure
            try:
                target_path.symlink_to(dataset_path)
                print(f"Created symlink: {target_path} -> {dataset_path}")
            except:
                # On Windows or if symlink fails, just note the path
                print(f"\nDataset is located at: {dataset_path}")
                print(f"You can access it directly or create a shortcut to: {target_path}")
        
        return path
        
    except Exception as e:
        print(f"\n✗ Error downloading dataset: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure you have Kaggle API credentials set up:")
        print("   - Install: pip install kaggle")
        print("   - Get API token from: https://www.kaggle.com/settings")
        print("   - Place kaggle.json in ~/.kaggle/ (or C:/Users/<username>/.kaggle/ on Windows)")
        print("\n2. Or download manually from:")
        print("   https://www.kaggle.com/datasets/dtrnngc/ua-detrac-dataset")
        return None

if __name__ == '__main__':
    path = download_ua_detrac()
    if path:
        print("\n" + "=" * 60)
        print("Next steps:")
        print("1. Explore the dataset structure")
        print("2. Run: python run_module1.py")
        print("=" * 60)

