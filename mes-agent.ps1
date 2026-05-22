param(
    [ValidateSet("start", "stop", "status")]
    [string]$Action = "start",

    [int]$Port = 8501
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonCandidates = @(
    (Join-Path $RepoRoot ".venv\Scripts\python.exe"),
    (Join-Path (Split-Path $RepoRoot -Parent) ".venv\Scripts\python.exe")
)
$PythonExe = $PythonCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $PythonExe) {
    $PythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if ($PythonCommand) {
        $PythonExe = $PythonCommand.Source
    }
}

$AppFile = Join-Path $RepoRoot "dashboard\mes_agent_app.py"
$RunDir = Join-Path $RepoRoot "run"
$StateFile = Join-Path $RunDir "mes-agent-app.json"
$StdOutLog = Join-Path $RunDir "mes-agent-app.out.log"
$StdErrLog = Join-Path $RunDir "mes-agent-app.err.log"

function Get-AppState {
    if (-not (Test-Path $StateFile)) {
        return $null
    }

    try {
        return Get-Content -Path $StateFile -Raw | ConvertFrom-Json
    }
    catch {
        Remove-Item -Path $StateFile -Force -ErrorAction SilentlyContinue
        return $null
    }
}

function Clear-AppState {
    Remove-Item -Path $StateFile -Force -ErrorAction SilentlyContinue
}

function Get-TrackedProcess {
    $state = Get-AppState
    if (-not $state) {
        return $null
    }

    $process = Get-Process -Id $state.pid -ErrorAction SilentlyContinue
    if (-not $process) {
        Clear-AppState
        return $null
    }

    return $process
}

switch ($Action) {
    "start" {
        if (-not (Test-Path $PythonExe)) {
            throw "Python executable not found at $PythonExe. Create the virtual environment first."
        }

        if (-not (Test-Path $AppFile)) {
            throw "Streamlit app not found at $AppFile."
        }

        New-Item -ItemType Directory -Path $RunDir -Force | Out-Null

        $existingState = Get-AppState
        $existingProcess = Get-TrackedProcess
        if ($existingProcess) {
            $existingPort = if ($existingState.port) { [int]$existingState.port } else { $Port }
            Write-Host "MES Agent dashboard is already running."
            Write-Host "PID: $($existingProcess.Id)"
            Write-Host "URL: http://localhost:$existingPort"
            exit 0
        }

        $arguments = @(
            "-m",
            "streamlit",
            "run",
            $AppFile,
            "--server.port",
            $Port.ToString()
        )

        $process = Start-Process `
            -FilePath $PythonExe `
            -ArgumentList $arguments `
            -WorkingDirectory $RepoRoot `
            -RedirectStandardOutput $StdOutLog `
            -RedirectStandardError $StdErrLog `
            -PassThru

        @{
            pid = $process.Id
            port = $Port
            started = (Get-Date).ToString("o")
            stdout_log = $StdOutLog
            stderr_log = $StdErrLog
        } | ConvertTo-Json | Set-Content -Path $StateFile

        Write-Host "Started MES Agent dashboard."
        Write-Host "PID: $($process.Id)"
        Write-Host "URL: http://localhost:$Port"
        Write-Host "Stdout log: $StdOutLog"
        Write-Host "Stderr log: $StdErrLog"
    }

    "stop" {
        $process = Get-TrackedProcess
        if (-not $process) {
            Write-Host "MES Agent dashboard is not running."
            exit 0
        }

        Stop-Process -Id $process.Id -Force
        Start-Sleep -Seconds 1
        Clear-AppState

        Write-Host "Stopped MES Agent dashboard (PID $($process.Id))."
    }

    "status" {
        $state = Get-AppState
        $process = Get-TrackedProcess
        if (-not $process) {
            Write-Host "MES Agent dashboard is not running."
            exit 0
        }

        $port = if ($state.port) { [int]$state.port } else { $Port }
        Write-Host "MES Agent dashboard is running."
        Write-Host "PID: $($process.Id)"
        Write-Host "URL: http://localhost:$port"
        Write-Host "Started: $($state.started)"
        Write-Host "Stdout log: $($state.stdout_log)"
        Write-Host "Stderr log: $($state.stderr_log)"
    }
}