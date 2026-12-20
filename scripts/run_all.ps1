# Reproduce the whole project from zero: venv, MLflow, data, models, explanations, API,
# tests, timing, demo. Windows PowerShell 5.1 compatible. Stops at the first error.
#
# Run from anywhere (the script moves to the repo root itself):
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
#
# Each run creates new model versions (aliases move to them) and a new time_split_check run.
# A second checkout on the same machine must use its own Compose project (and volume):
#   $env:COMPOSE_PROJECT_NAME = "x1-fresh"

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $Root
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"
$env:MLFLOW_DISABLE_AGENT_HINT = "1"
$Clock = [System.Diagnostics.Stopwatch]::StartNew()
$script:Step = 0

function Write-Step([string]$Title) {
    $script:Step++
    Write-Host ""
    Write-Host ("=" * 78) -ForegroundColor Cyan
    Write-Host ("[{0}] {1}   (elapsed {2})" -f $script:Step, $Title, $Clock.Elapsed.ToString("mm\:ss")) -ForegroundColor Cyan
    Write-Host ("=" * 78) -ForegroundColor Cyan
}

# Run a native command; fail on a non-zero exit code. (In PowerShell 5.1,
# $ErrorActionPreference does not apply to exit codes, and stderr output such as
# Python warnings or docker progress must not count as an error.)
function Invoke-Native([string]$Exe, [string[]]$Arguments) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { & $Exe @Arguments; $code = $LASTEXITCODE }
    finally { $ErrorActionPreference = $previous }
    if ($code -ne 0) { throw ("Command failed (exit code {0}): {1} {2}" -f $code, $Exe, ($Arguments -join " ")) }
}

# For steps that need the network (image pulls, base-image lookups): a transient
# Docker Desktop DNS failure ("no such host") should not fail a 15-minute run.
function Invoke-NativeRetry([string]$Exe, [string[]]$Arguments, [int]$Attempts = 3) {
    for ($i = 1; $i -le $Attempts; $i++) {
        try { Invoke-Native $Exe $Arguments; return }
        catch {
            if ($i -eq $Attempts) { throw }
            Write-Host ("  attempt {0} failed ({1}); retrying in 15 s" -f $i, $_.Exception.Message) -ForegroundColor Yellow
            Start-Sleep -Seconds 15
        }
    }
}

function Wait-Http([string]$Url, [int]$TimeoutSec) {
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        try {
            $r = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 5
            if ($r.StatusCode -eq 200) { Write-Host "  $Url responds"; return }
        } catch { }
        Start-Sleep -Seconds 2
    }
    throw "$Url did not respond within $TimeoutSec s"
}

function Invoke-Python([string]$Script, [string[]]$Arguments = @()) {
    Invoke-Native $Python (@($Script) + $Arguments)
}

try {
    Write-Step "Prerequisites: Docker and the virtual environment"
    Invoke-Native "docker" @("info", "--format", "Docker engine {{.ServerVersion}} is running")
    $composeName = ((& docker compose config --format json) | Out-String | ConvertFrom-Json).name
    Write-Host "  Compose project: $composeName  (volume ${composeName}_mlflow_data)"
    Write-Host "  Repo root: $Root"
    if (-not (Test-Path -LiteralPath $Python)) {
        Write-Host "  .venv not found: creating it with Python 3.13"
        Invoke-Native "py" @("-3.13", "-m", "venv", ".venv")
    }
    Invoke-Native $Python @("--version")
    Invoke-Native $Python @("-m", "pip", "install", "--quiet", "--disable-pip-version-check", "-r", "requirements-dev.txt")
    Write-Host "  requirements-dev.txt installed"

    Write-Step "MLflow server"
    Invoke-NativeRetry "docker" @("compose", "up", "-d", "mlflow")
    Wait-Http "http://localhost:5000/health" 120

    Write-Step "Download data";               Invoke-Python "src\download_data.py"
    Write-Step "Stratified 80/20 split";      Invoke-Python "src\split.py"
    Write-Step "Train and register A and B";  Invoke-Python "src\train.py"
    Write-Step "Verify models by alias";      Invoke-Python "src\verify_models.py"
    Write-Step "Global explanations (about 2 min)"; Invoke-Python "src\explain_global.py"
    Write-Step "Month analysis and time split"; Invoke-Python "src\month_analysis.py"

    Write-Step "API container (build, recreate so it loads the newest versions)"
    Invoke-NativeRetry "docker" @("compose", "up", "-d", "--build", "--force-recreate", "api")
    Wait-Http "http://localhost:8000/health" 180

    Write-Step "Tests";                       Invoke-Native $Python @("-m", "pytest", "-q", "-p", "no:cacheprovider")
    Write-Step "/explain timing";             Invoke-Python "scripts\time_explain.py"
    Write-Step "Demo";                        & (Join-Path $PSScriptRoot "demo.ps1")

    Write-Step "Summary"
    Invoke-Python "scripts\summary.py"
    Write-Host ""
    Write-Host ("All steps passed. Total run time: {0}" -f $Clock.Elapsed.ToString("mm\:ss")) -ForegroundColor Green
    Write-Host "MLflow UI: http://localhost:5000    Swagger UI: http://localhost:8000/docs"
}
catch {
    Write-Host ""
    Write-Host ("FAILED at step {0} after {1}: {2}" -f $script:Step, $Clock.Elapsed.ToString("mm\:ss"), $_.Exception.Message) -ForegroundColor Red
    exit 1
}
