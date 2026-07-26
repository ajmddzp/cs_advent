$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
$env:PYTHONUTF8 = "1"
$env:HF_HOME = Join-Path $PSScriptRoot "model_artifacts\hf_cache"
& "D:\miniconda\envs\cs\python.exe" -m cs_advent.ml.training --yes
exit $LASTEXITCODE
