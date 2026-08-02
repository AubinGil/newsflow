# Create venv and install Phase-1 deps (run from repo root)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not (Test-Path ".venv")) {
    py -3.12 -m venv .venv
}
& .\.venv\Scripts\python -m pip install --upgrade pip
& .\.venv\Scripts\python -m pip install -r requirements.txt

Write-Host "`nDone. Next: .\.venv\Scripts\python src\data\download_mind.py"
