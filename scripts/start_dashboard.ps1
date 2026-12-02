param(
  [ValidateSet('FROZEN_DEMO','MYSQL')][string]$DataSource = 'FROZEN_DEMO',
  [int]$ApiPort = 8000,
  [int]$UiPort = 8501,
  [string]$Python
)
. (Join-Path $PSScriptRoot 'resolve_python.ps1')
$Python = Resolve-ProjectPython -RequestedPython $Python
$Root = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $Root
try {
  & $Python -X utf8 -B (Join-Path $PSScriptRoot 'dashboard_lifecycle.py') start --data-source $DataSource --api-port $ApiPort --ui-port $UiPort
  $Result = $LASTEXITCODE
} finally { Pop-Location }
exit $Result
