"""
Quick setup for Kaggle API token (non-interactive)
Usage: python quick_setup_kaggle.py <token> [username]
"""
import os
import json
import sys
from pathlib import Path

def quick_setup(token, username='kaggle_user'):
    """Quick setup Kaggle API"""
    kaggle_dir = Path.home() / '.kaggle'
    kaggle_dir.mkdir(exist_ok=True)
    
    kaggle_json = kaggle_dir / 'kaggle.json'
    
    config = {
        "username": username,
        "key": token
    }
    
    with open(kaggle_json, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"✓ Created {kaggle_json}")
    print(f"  Username: {username}")
    print(f"  Token: {token[:20]}...")
    
    # Set environment variable
    os.environ['KAGGLE_API_TOKEN'] = token
    print(f"✓ Set KAGGLE_API_TOKEN environment variable")
    
    return True

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python quick_setup_kaggle.py <token> [username]")
        print("\nExample:")
        print("  python quick_setup_kaggle.py KGAT_01743c468a74c4b4f74f559c6a1c1f44")
        sys.exit(1)
    
    token = sys.argv[1]
    username = sys.argv[2] if len(sys.argv) > 2 else 'kaggle_user'
    
    quick_setup(token, username)
    print("\n✓ Setup complete! Test with: python test_kaggle.py")

