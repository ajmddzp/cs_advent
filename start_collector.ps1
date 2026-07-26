$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
$env:PYTHONUTF8 = "1"
& "D:\miniconda\envs\cs\python.exe" (Join-Path $PSScriptRoot "collector_app.py")
exit $LASTEXITCODE
