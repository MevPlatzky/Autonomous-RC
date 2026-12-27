# Prepares a Windows computer for this project. Run from the repository folder:
#   powershell -ExecutionPolicy Bypass -File scripts\setup_pc.ps1          driving, simulator, tests
#   powershell -ExecutionPolicy Bypass -File scripts\setup_pc.ps1 -Gpu     also PyTorch and YOLO for an NVIDIA card
param([switch]$Gpu, [string]$TorchIndex = "https://download.pytorch.org/whl/cu132")
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

function Invoke-Step([string]$Name, [scriptblock]$Step) {
    Write-Host "== $Name"
    & $Step
    if ($LASTEXITCODE -ne 0) { throw "$Name failed (exit code $LASTEXITCODE)" }
}

$version = & python -c "import sys; print('%d.%d' % sys.version_info[:2])"
if ($LASTEXITCODE -ne 0) { throw "Python was not found. Install Python 3.13 from python.org and tick 'Add to PATH'." }
Write-Host "Python $version"
if ($Gpu -and [version]$version -lt [version]"3.12") { throw "The GPU packages used here need Python 3.12, 3.13 or 3.14." }

if (-not (Test-Path .venv)) { Invoke-Step "Create .venv" { python -m venv .venv } }
$py = ".venv\Scripts\python.exe"
Invoke-Step "Update pip" { & $py -m pip install --upgrade pip }
Invoke-Step "Install the project's packages" { & $py -m pip install -r requirements.txt }
if ($Gpu) {
    Invoke-Step "Install PyTorch ($TorchIndex)" { & $py -m pip install torch torchvision --index-url $TorchIndex }
    Invoke-Step "Install the detector" { & $py -m pip install -r requirements-ml.txt }
}
Invoke-Step "Check this computer" { & $py scripts\check_pc.py }
Write-Host "Done. Activate with: .venv\Scripts\Activate.ps1"
