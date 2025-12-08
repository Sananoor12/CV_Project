# Kaggle API Setup Guide (Windows)

## Step-by-Step Instructions

### Step 1: Get Your Kaggle API Token

1. **Go to Kaggle Settings**
   - Open your web browser
   - Go to: https://www.kaggle.com/settings
   - **Important**: You must be logged into your Kaggle account

2. **Scroll to API Section**
   - Scroll down to find the "API" section
   - You'll see a button that says **"Create New Token"** or **"Expire API Token"** if you already have one

3. **Create/Download Token**
   - Click **"Create New Token"** button
   - This will automatically download a file named `kaggle.json`
   - **Save this file** - you'll need it in the next step

### Step 2: Place kaggle.json in the Correct Location

#### Option A: Using File Explorer (Easiest)

1. **Open File Explorer**
   - Press `Windows Key + E` or click the folder icon

2. **Navigate to Your User Folder**
   - In the address bar, type: `%USERPROFILE%\.kaggle`
   - Press Enter
   - If the `.kaggle` folder doesn't exist, you'll need to create it (see below)

3. **Create .kaggle Folder (if it doesn't exist)**
   - If you see "This folder is empty" or get an error:
     - Go back to: `%USERPROFILE%` (your user folder)
     - Right-click → New → Folder
     - Name it: `.kaggle` (with the dot at the beginning)
     - Press Enter

4. **Copy kaggle.json**
   - Find the `kaggle.json` file you downloaded (usually in your Downloads folder)
   - Copy it (Ctrl+C)
   - Paste it into the `.kaggle` folder (Ctrl+V)

#### Option B: Using Command Prompt (Alternative)

1. **Open Command Prompt**
   - Press `Windows Key + R`
   - Type `cmd` and press Enter

2. **Create .kaggle folder**
   ```cmd
   mkdir %USERPROFILE%\.kaggle
   ```

3. **Copy kaggle.json**
   ```cmd
   copy "%USERPROFILE%\Downloads\kaggle.json" "%USERPROFILE%\.kaggle\kaggle.json"
   ```
   (Adjust the path if your kaggle.json is in a different location)

#### Option C: Using PowerShell (Recommended for Windows)

1. **Open PowerShell**
   - Press `Windows Key + X`
   - Select "Windows PowerShell" or "Terminal"

2. **Create directory and copy file**
   ```powershell
   # Create .kaggle directory if it doesn't exist
   New-Item -ItemType Directory -Force -Path "$env:USERPROFILE\.kaggle"
   
   # Copy kaggle.json (adjust source path if needed)
   Copy-Item "$env:USERPROFILE\Downloads\kaggle.json" "$env:USERPROFILE\.kaggle\kaggle.json"
   ```

### Step 3: Set File Permissions (Important!)

On Windows, you may need to set proper permissions:

1. **Right-click on `kaggle.json`**
2. **Select "Properties"**
3. **Go to "Security" tab**
4. **Click "Edit"**
5. **Select your user account**
6. **Check "Full control" or at least "Read"**
7. **Click "OK"**

### Step 4: Verify Setup

Test if everything works:

1. **Open Command Prompt or PowerShell**

2. **Install kagglehub** (if not already installed)
   ```bash
   pip install kagglehub
   ```

3. **Test the connection**
   ```python
   python -c "import kagglehub; print('Kaggle API setup successful!')"
   ```

   Or try downloading a small dataset:
   ```python
   python download_ua_detrac.py
   ```

### Troubleshooting

#### Issue: "kaggle.json not found"

**Solution**: 
- Verify the file is at: `C:\Users\<YourUsername>\.kaggle\kaggle.json`
- Check that the folder name is `.kaggle` (with the dot)
- Make sure the file is named exactly `kaggle.json` (not `kaggle.json.txt`)

#### Issue: "Permission denied"

**Solution**:
- Right-click `kaggle.json` → Properties → Security
- Make sure your user has read permissions
- Try running your Python script as Administrator

#### Issue: "Invalid API credentials"

**Solution**:
- Make sure you downloaded a fresh token from Kaggle
- Check that the `kaggle.json` file contains valid JSON:
  ```json
  {
    "username": "your_username",
    "key": "your_api_key"
  }
  ```
- Don't modify the file - use it exactly as downloaded

#### Issue: "ModuleNotFoundError: No module named 'kagglehub'"

**Solution**:
```bash
pip install kagglehub
```

### Quick Verification Script

Create a file `test_kaggle.py`:

```python
import os
from pathlib import Path

# Check if kaggle.json exists
kaggle_path = Path.home() / '.kaggle' / 'kaggle.json'

if kaggle_path.exists():
    print(f"✓ Found kaggle.json at: {kaggle_path}")
    
    # Check if it's readable
    try:
        import json
        with open(kaggle_path) as f:
            data = json.load(f)
            if 'username' in data and 'key' in data:
                print(f"✓ Valid kaggle.json file")
                print(f"  Username: {data['username']}")
                print(f"  API Key: {data['key'][:10]}...")
            else:
                print("✗ Invalid kaggle.json format")
    except Exception as e:
        print(f"✗ Error reading kaggle.json: {e}")
else:
    print(f"✗ kaggle.json not found at: {kaggle_path}")
    print(f"\nPlease download it from: https://www.kaggle.com/settings")
    print(f"And place it at: {kaggle_path}")

# Test kagglehub import
try:
    import kagglehub
    print("\n✓ kagglehub module installed successfully")
except ImportError:
    print("\n✗ kagglehub not installed. Run: pip install kagglehub")
```

Run it:
```bash
python test_kaggle.py
```

### Expected File Structure

After setup, your file structure should look like:

```
C:\Users\<YourUsername>\
└── .kaggle\
    └── kaggle.json
```

### Security Note

⚠️ **Important**: Never share your `kaggle.json` file or commit it to version control!
- Add `.kaggle/` to your `.gitignore` file
- Keep your API key private

### Next Steps

Once setup is complete:

1. **Download the UA-DETRAC dataset**:
   ```bash
   python download_ua_detrac.py
   ```

2. **Run the project**:
   ```bash
   python run_all_ua_detrac.py
   ```

