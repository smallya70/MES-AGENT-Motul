param(
    [int]$Port = 8501
)

$ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
& (Join-Path $ScriptRoot "mes-agent.ps1") start -Port $Port