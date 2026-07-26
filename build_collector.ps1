$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
$env:PYTHONUTF8 = "1"
$python = "D:\miniconda\envs\cs\python.exe"

& $python -m pip install "pyinstaller>=6.14,<7"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $python -m PyInstaller `
  --noconfirm `
  --clean `
  --onedir `
  --windowed `
  --name "CS2_Audio_Collector" `
  --paths (Join-Path $PSScriptRoot "src") `
  --exclude-module torch `
  --exclude-module torchaudio `
  --exclude-module transformers `
  --exclude-module pytest `
  --add-data "$(Join-Path $PSScriptRoot 'local_dataset\images');local_dataset\images" `
  (Join-Path $PSScriptRoot "collector_app.py")
exit $LASTEXITCODE
