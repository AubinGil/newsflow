# Open the local Newsflow HTML demo.
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    throw "Newsflow is not set up yet. Run .\scripts\setup.ps1 first."
}

& .\.venv\Scripts\python.exe -m src.serve.local @args
