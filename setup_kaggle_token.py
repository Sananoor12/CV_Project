"""
Setup Kaggle API token on Windows
"""
import os
import json
from pathlib import Path

def setup_kaggle_token(api_token=None, username=None):
    """Setup Kaggle API token"""
    print("=" * 60)
    print("Kaggle API Token Setup")
    print("=" * 60)
    
    # Get token from user if not provided
    if api_token is None:
        api_token = input("\nEnter your Kaggle API token (or press Enter to use environment variable): ").strip()
    
    if not api_token:
        # Try to get from environment
        api_token = os.environ.get('KAGGLE_API_TOKEN', '')
        if not api_token:
            print("\n✗ No API token provided!")
            print("Please provide your Kaggle API token.")
            return False
    
    # Get username if not provided
    if username is None:
        # Try to get from environment or use default
        username = os.environ.get('KAGGLE_USERNAME', 'kaggle_user')
    
    # For new token format, username might not be critical
    if not username or username == 'kaggle_user':
        print("\nNote: Username not provided. Using placeholder.")
        print("If downloads fail, you may need to provide your actual Kaggle username.")
    
    # Create .kaggle directory
    kaggle_dir = Path.home() / '.kaggle'
    kaggle_dir.mkdir(exist_ok=True)
    
    # Create kaggle.json
    kaggle_json_path = kaggle_dir / 'kaggle.json'
    
    # Check if token looks like new format (KGAT_...)
    if api_token.startswith('KGAT_'):
        # New token format - might need different handling
        print("\nDetected Kaggle API token format (KGAT_...)")
        print("Creating kaggle.json file...")
        
        # For kagglehub, we might need username + key format
        # If only token provided, we'll create a minimal config
        kaggle_config = {
            "username": username,
            "key": api_token
        }
    else:
        # Standard format
        kaggle_config = {
            "username": username,
            "key": api_token
        }
    
    # Write kaggle.json
    try:
        with open(kaggle_json_path, 'w') as f:
            json.dump(kaggle_config, f, indent=2)
        print(f"✓ Created kaggle.json at: {kaggle_json_path}")
    except Exception as e:
        print(f"✗ Error creating kaggle.json: {e}")
        return False
    
    # Set environment variable (Windows)
    print("\nSetting environment variable...")
    try:
        os.environ['KAGGLE_API_TOKEN'] = api_token
        print("✓ Set KAGGLE_API_TOKEN environment variable for this session")
        
        # Try to set permanently (requires admin or user modification)
        print("\nNote: To set permanently, run this in PowerShell as Administrator:")
        print(f'[System.Environment]::SetEnvironmentVariable("KAGGLE_API_TOKEN", "{api_token}", "User")')
    except Exception as e:
        print(f"⚠ Could not set environment variable: {e}")
    
    # Verify setup
    print("\n" + "=" * 60)
    print("Verifying setup...")
    print("=" * 60)
    
    # Check file
    if kaggle_json_path.exists():
        print(f"✓ kaggle.json exists: {kaggle_json_path}")
        try:
            with open(kaggle_json_path) as f:
                config = json.load(f)
                print(f"✓ Valid JSON format")
                print(f"  Username: {config.get('username', 'N/A')}")
                print(f"  Key: {config.get('key', 'N/A')[:20]}...")
        except Exception as e:
            print(f"✗ Error reading file: {e}")
            return False
    
    # Test kagglehub import
    print("\nTesting kagglehub...")
    try:
        import kagglehub
        print("✓ kagglehub module available")
        
        # Try a simple test (won't actually download)
        print("✓ Setup complete! Ready to download datasets.")
        return True
    except ImportError:
        print("✗ kagglehub not installed")
        print("  Install with: pip install kagglehub")
        return False
    except Exception as e:
        print(f"⚠ Warning: {e}")
        print("  Setup complete, but verification failed.")
        print("  Try downloading a dataset to test.")
        return True

if __name__ == "__main__":
    import sys
    
    # Get token from command line if provided
    token = None
    username = None
    
    if len(sys.argv) > 1:
        token = sys.argv[1]
    if len(sys.argv) > 2:
        username = sys.argv[2]
    
    success = setup_kaggle_token(token, username)
    
    if success:
        print("\n" + "=" * 60)
        print("Next steps:")
        print("1. Test: python test_kaggle.py")
        print("2. Download dataset: python download_ua_detrac.py")
        print("=" * 60)
    else:
        print("\nSetup incomplete. Please check the errors above.")

