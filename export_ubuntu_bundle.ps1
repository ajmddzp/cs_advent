$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
$env:PYTHONUTF8 = "1"
$env:HF_HOME = Join-Path $PSScriptRoot "model_artifacts\hf_cache"
& "D:\miniconda\envs\cs\python.exe" `
  (Join-Path $PSScriptRoot "scripts\export_ubuntu_bundle.py")
exit $LASTEXITCODE
