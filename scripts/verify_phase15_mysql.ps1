param(
    [string]$Root = (Split-Path -Parent $PSScriptRoot),
    [string]$Python,
    [int]$ApiPort = 8014,
    [int]$BiApiPort = 8000,
    [int]$BiUiPort = 8501
)

$ErrorActionPreference = 'Stop'

# Required database credentials
$required = @(
    'OLIST_BI_MYSQL_HOST',
    'OLIST_BI_MYSQL_PORT',
    'OLIST_BI_MYSQL_DATABASE',
    'OLIST_BI_MYSQL_USER',
    'OLIST_BI_MYSQL_PASSWORD',
    'OLIST_AI_MYSQL_HOST',
    'OLIST_AI_MYSQL_PORT',
    'OLIST_AI_MYSQL_DATABASE',
    'OLIST_AI_MYSQL_USER',
    'OLIST_AI_MYSQL_PASSWORD'
)

$missing = @(
    $required | Where-Object {
        [string]::IsNullOrWhiteSpace(
            [Environment]::GetEnvironmentVariable($_)
        )
    }
)

if ($missing.Count -gt 0) {
    throw "Missing database variables: $($missing -join ', ')"
}

# Formal SQL must be explicitly enabled; do not silently fall back.
$sqlMode = [Environment]::GetEnvironmentVariable('OLIST_AI_SQL_MODE')
$formalEnabled = [Environment]::GetEnvironmentVariable('OLIST_AI_SQL_ENABLE_FORMAL')
if ($sqlMode -ne 'MYSQL' -or $formalEnabled -ne '1') {
    throw "Formal SQL not enabled: set OLIST_AI_SQL_MODE=MYSQL and OLIST_AI_SQL_ENABLE_FORMAL=1"
}

# Check required files
. (Join-Path $PSScriptRoot 'resolve_python.ps1')
$Python = Resolve-ProjectPython -RequestedPython $Python
$Root = (Resolve-Path -LiteralPath $Root).Path
$StopScript = Join-Path $Root 'scripts/stop_ai_dashboard.ps1'
$StartScript = Join-Path $Root 'scripts/start_ai_dashboard.ps1'
$StartBiScript = Join-Path $Root 'scripts/start_dashboard.ps1'
$StopBiScript = Join-Path $Root 'scripts/stop_dashboard.ps1'

if (-not (Test-Path -LiteralPath $StopScript -PathType Leaf)) {
    throw 'Stop script not found'
}

if (-not (Test-Path -LiteralPath $StartScript -PathType Leaf)) {
    throw 'Start script not found'
}

$oldPythonPath = $env:PYTHONPATH
$BiStarted = $false
$AiStarted = $false

Push-Location -LiteralPath $Root

try {
    # Stop existing service
    & $StopScript -ApiPort $ApiPort -Python $Python

    if ($LASTEXITCODE -ne 0) {
        throw 'Failed to stop existing dashboard'
    }

    # Start and verify the independent BI API before AI.
    $biHealthy = $false
    try {
        $health = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$BiApiPort/health" -TimeoutSec 3
        $biHealthy = $health.StatusCode -eq 200
    } catch {
        $biHealthy = $false
    }
    if (-not $biHealthy) {
        & $StartBiScript -DataSource MYSQL -ApiPort $BiApiPort -UiPort $BiUiPort -Python $Python
        if ($LASTEXITCODE -ne 0) {
            throw 'Failed to start BI API'
        }
        $BiStarted = $true
    }
    $biStatus = Invoke-RestMethod -Uri "http://127.0.0.1:$BiApiPort/api/v1/system/status" -TimeoutSec 5
    if ($biStatus.data.data_source -ne 'MYSQL' -or -not $biStatus.data.database.connected) {
        throw 'BI API is not in a verified MYSQL read-only state'
    }

    # Start formal MySQL service
    & $StartScript `
        -DataSource MYSQL `
        -SqlMode MYSQL `
        -ApiPort $ApiPort `
        -BiApiPort $BiApiPort `
        -Python $Python
    $AiStarted = $true

    if ($LASTEXITCODE -ne 0) {
        throw 'Failed to start MySQL dashboard'
    }

    # Configure Python imports
    $env:PYTHONPATH = ((Join-Path $Root '.bi_deps'), $Root) -join [IO.Path]::PathSeparator
    $RunFolder = Join-Path $Root ('reports/phase16_runs/mysql/{0}' -f (Get-Date -Format 'yyyyMMdd_HHmmss_fffffff'))

    # Run formal MySQL verification
    Write-Host 'Running formal MySQL verification...' -ForegroundColor Cyan

    & $Python -X utf8 -B -m scripts.verify_ai_mysql_formal `
        --api-port $ApiPort `
        --output-dir $RunFolder

    if ($LASTEXITCODE -ne 0) {
        throw 'Formal MySQL verification failed'
    }

    # Run Phase 15 chat regression
    Write-Host 'Running Phase 15 chat regression...' -ForegroundColor Cyan

    & $Python -X utf8 -B -m scripts.verify_phase15_chat `
        --base-url "http://127.0.0.1:$ApiPort" `
        --output (Join-Path $RunFolder 'phase15_chat_formal.json')

    if ($LASTEXITCODE -ne 0) {
        throw 'Phase 15 chat regression failed'
    }

    Write-Host "Phase 15 formal verification completed. Results: $RunFolder" -ForegroundColor Green

}
finally {
    if ($AiStarted) {
        try { & $StopScript -ApiPort $ApiPort -Python $Python | Out-Null } catch {}
    }
    if ($BiStarted) {
        try { & $StopBiScript -Python $Python | Out-Null } catch {}
    }
    $env:PYTHONPATH = $oldPythonPath
    Pop-Location
}
