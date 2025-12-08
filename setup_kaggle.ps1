# PowerShell script to setup Kaggle API on Windows
# Run this script: powershell -ExecutionPolicy Bypass -File setup_kaggle.ps1

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "Kaggle API Setup Helper" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

$kaggleDir = "$env:USERPROFILE\.kaggle"
$kaggleJson = "$kaggleDir\kaggle.json"

# Create .kaggle directory if it doesn't exist
if (-not (Test-Path $kaggleDir)) {
    Write-Host "`nCreating .kaggle directory..." -ForegroundColor Yellow
    New-Item -ItemType Directory -Path $kaggleDir -Force | Out-Null
    Write-Host "✓ Created directory: $kaggleDir" -ForegroundColor Green
} else {
    Write-Host "`n✓ Directory exists: $kaggleDir" -ForegroundColor Green
}

# Check if kaggle.json exists
if (Test-Path $kaggleJson) {
    Write-Host "`n✓ Found kaggle.json at: $kaggleJson" -ForegroundColor Green
    
    # Verify it's valid JSON
    try {
        $content = Get-Content $kaggleJson | ConvertFrom-Json
        if ($content.username -and $content.key) {
            Write-Host "✓ Valid kaggle.json file" -ForegroundColor Green
            Write-Host "  Username: $($content.username)" -ForegroundColor Cyan
            Write-Host "  API Key: $($content.key.Substring(0, [Math]::Min(10, $content.key.Length)))..." -ForegroundColor Cyan
        } else {
            Write-Host "✗ Invalid kaggle.json format" -ForegroundColor Red
        }
    } catch {
        Write-Host "✗ Error reading kaggle.json: $_" -ForegroundColor Red
    }
} else {
    Write-Host "`n✗ kaggle.json not found!" -ForegroundColor Red
    Write-Host "`nPlease follow these steps:" -ForegroundColor Yellow
    Write-Host "1. Open your web browser" -ForegroundColor White
    Write-Host "2. Go to: https://www.kaggle.com/settings" -ForegroundColor White
    Write-Host "3. Scroll to 'API' section" -ForegroundColor White
    Write-Host "4. Click 'Create New Token' button" -ForegroundColor White
    Write-Host "5. This will download kaggle.json to your Downloads folder" -ForegroundColor White
    Write-Host "`n6. Then run this command:" -ForegroundColor Yellow
    Write-Host "   Copy-Item `"$env:USERPROFILE\Downloads\kaggle.json`" `"$kaggleJson`"" -ForegroundColor Cyan
    Write-Host "`nOr manually copy the file to: $kaggleJson" -ForegroundColor Yellow
}

# Check for kagglehub module
Write-Host "`nChecking for kagglehub module..." -ForegroundColor Cyan
try {
    $kagglehub = python -c "import kagglehub; print('installed')" 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✓ kagglehub is installed" -ForegroundColor Green
    } else {
        Write-Host "✗ kagglehub not installed" -ForegroundColor Red
        Write-Host "  Install with: pip install kagglehub" -ForegroundColor Yellow
    }
} catch {
    Write-Host "✗ Could not check kagglehub" -ForegroundColor Red
    Write-Host "  Install with: pip install kagglehub" -ForegroundColor Yellow
}

Write-Host "`n============================================================" -ForegroundColor Cyan
Write-Host "Setup check complete!" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

