param([string]$TaskName = "Newsflow live ingestion")

$runner = Join-Path $PSScriptRoot "ingest.ps1"
$actionArgs = @{
    Execute = "powershell.exe"
    Argument = "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$runner`""
}
$action = New-ScheduledTaskAction @actionArgs
$triggerArgs = @{
    Once = $true
    At = (Get-Date).AddMinutes(1)
    RepetitionInterval = (New-TimeSpan -Minutes 30)
}
$trigger = New-ScheduledTaskTrigger @triggerArgs
$registerArgs = @{
    TaskName = $TaskName
    Action = $action
    Trigger = $trigger
    Description = "Refresh Newsflow's live RSS sidecar every 30 minutes."
    Force = $true
}
Register-ScheduledTask @registerArgs
Write-Host "Installed scheduled task: $TaskName"
