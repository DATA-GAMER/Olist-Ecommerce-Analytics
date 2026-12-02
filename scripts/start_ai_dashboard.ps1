param(
  [ValidateSet('FROZEN_DEMO','MYSQL')][string]$DataSource='FROZEN_DEMO',
  [ValidateSet('DISABLED','ISOLATED_MYSQL','MYSQL')][string]$SqlMode='DISABLED',
  [int]$ApiPort=8014,
  [int]$UiPort=8514,
  [int]$BiApiPort=8000,
  [string]$BiApiUrl,
  [string]$Python,
  [switch]$ModelOff
)
. (Join-Path $PSScriptRoot 'resolve_python.ps1')
$Python = Resolve-ProjectPython -RequestedPython $Python
$Root = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $Root
try {
  $Options = @('start','--source',$DataSource,'--sql-mode',$SqlMode,'--api-port',$ApiPort,'--ui-port',$UiPort,'--bi-api-port',$BiApiPort)
  if (-not [string]::IsNullOrWhiteSpace($BiApiUrl)) { $Options += @('--bi-api-url',$BiApiUrl) }
  if ($ModelOff) { $Options += '--model-off' }
  & $Python -X utf8 -B -m scripts.ai_dashboard @Options
  $Result=$LASTEXITCODE
} finally { Pop-Location }
exit $Result
