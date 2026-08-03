$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    throw "Newsflow is not set up. Run .\scripts\setup.ps1 first."
}
& .\.venv\Scripts\python.exe -m src.ingest.rss @args
