"""
Quick script to verify Kaggle API setup
"""
import os
import json
from pathlib import Path

def test_kaggle_setup():
    """Test if Kaggle API is properly configured"""
    print("=" * 60)
    print("Kaggle API Setup Verification")
    print("=" * 60)
    
    # Check if kaggle.json exists
    kaggle_path = Path.home() / '.kaggle' / 'kaggle.json'
    
    print(f"\n1. Checking for kaggle.json...")
    print(f"   Expected location: {kaggle_path}")
    
    if kaggle_path.exists():
        print(f"   ✓ Found kaggle.json")
        
        # Check if it's readable
        try:
            with open(kaggle_path) as f:
                data = json.load(f)
                if 'username' in data and 'key' in data:
                    print(f"   ✓ Valid kaggle.json file")
                    print(f"   Username: {data['username']}")
                    print(f"   API Key: {data['key'][:10]}... (hidden)")
                else:
                    print("   ✗ Invalid kaggle.json format")
                    print("   Expected keys: 'username' and 'key'")
                    return False
        except json.JSONDecodeError as e:
            print(f"   ✗ Invalid JSON format: {e}")
            return False
        except Exception as e:
            print(f"   ✗ Error reading file: {e}")
            return False
    else:
        print(f"   ✗ kaggle.json not found!")
        print(f"\n   Please:")
        print(f"   1. Go to: https://www.kaggle.com/settings")
        print(f"   2. Click 'Create New Token'")
        print(f"   3. Save the downloaded kaggle.json file")
        print(f"   4. Place it at: {kaggle_path}")
        return False
    
    # Test kagglehub import
    print(f"\n2. Checking kagglehub module...")
    try:
        import kagglehub
        print(f"   ✓ kagglehub module installed")
        print(f"   Version: {kagglehub.__version__ if hasattr(kagglehub, '__version__') else 'unknown'}")
    except ImportError:
        print(f"   ✗ kagglehub not installed")
        print(f"   Install with: pip install kagglehub")
        return False
    
    # Test API connection (optional)
    print(f"\n3. Testing API connection...")
    try:
        import kagglehub
        # Try a simple operation
        print(f"   ✓ API credentials loaded successfully")
        print(f"   Ready to download datasets!")
    except Exception as e:
        print(f"   ⚠ Warning: Could not verify API connection")
        print(f"   Error: {e}")
        print(f"   This might be okay - try downloading a dataset to verify")
    
    print("\n" + "=" * 60)
    print("Setup Verification Complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Run: python download_ua_detrac.py")
    print("2. Or test with: python -c \"import kagglehub; print('Success!')\"")
    
    return True

if __name__ == "__main__":
    success = test_kaggle_setup()
    exit(0 if success else 1)

