param([int]$ApiPort=8014,[string]$Python)
. (Join-Path $PSScriptRoot 'resolve_python.ps1')
$Python = Resolve-ProjectPython -RequestedPython $Python
$Root = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $Root
try {
  & $Python -X utf8 -B -m scripts.ai_dashboard stop --api-port $ApiPort
  $Result=$LASTEXITCODE
} finally { Pop-Location }
exit $Result
