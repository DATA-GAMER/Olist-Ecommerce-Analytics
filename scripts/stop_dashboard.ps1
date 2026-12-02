param([string]$Python)
. (Join-Path $PSScriptRoot 'resolve_python.ps1')
$Python = Resolve-ProjectPython -RequestedPython $Python
$Root = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $Root
try {
  & $Python -X utf8 -B (Join-Path $PSScriptRoot 'dashboard_lifecycle.py') stop
  $Result = $LASTEXITCODE
} finally { Pop-Location }
exit $Result
