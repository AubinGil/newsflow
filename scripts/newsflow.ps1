# Open the local Newsflow HTML demo.
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    throw "Newsflow is not set up yet. Run .\scripts\setup.ps1 first."
}

if ($args.Count -eq 0) {
    & .\.venv\Scripts\python.exe -m src.serve.local --port 8765
} else {
    & .\.venv\Scripts\python.exe -m src.serve.local @args
}
