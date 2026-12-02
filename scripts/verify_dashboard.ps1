param(
  [ValidateSet('FROZEN_DEMO','MYSQL')][string]$DataSource = 'FROZEN_DEMO',
  [int]$ApiPort = 8000,
  [int]$UiPort = 8501,
  [string]$Python,
  [switch]$Browser,
  [switch]$DatabaseFingerprints
)
. (Join-Path $PSScriptRoot 'resolve_python.ps1')
$Python = Resolve-ProjectPython -RequestedPython $Python
$Project = Split-Path -Parent $PSScriptRoot
$OldPythonPath = $env:PYTHONPATH
$OldBytecode = $env:PYTHONDONTWRITEBYTECODE
$OldUTF8 = $env:PYTHONUTF8
Push-Location -LiteralPath $Project
try {
  $env:PYTHONPATH = (Join-Path $Project '.bi_deps') + ';' + $Project + ';' + $OldPythonPath
  $env:PYTHONDONTWRITEBYTECODE = '1'
  $env:PYTHONUTF8 = '1'
  $Release = & $Python -B -c 'from backend.governance import VERSION; print(VERSION)'
  if ($LASTEXITCODE -ne 0) { throw 'Cannot load the project version.' }
  $RunFolder = Join-Path $Project ('reports\bi_runs\{0}\{1}\{2}' -f $Release,$DataSource,(Get-Date -Format 'yyyyMMdd_HHmmss_fffffff'))
  $Options = @('--source', $DataSource, '--api-port', $ApiPort, '--ui-port', $UiPort, '--expected-version', $Release, '--output-dir', $RunFolder)
  if ($DatabaseFingerprints) { $Options += '--database-fingerprints' }
  & $Python -B -m scripts.benchmark_dashboard @Options
  $Result = $LASTEXITCODE
  if ($Browser -and $Result -eq 0) {
    & $Python -B -m scripts.browser_benchmark_bi --port $UiPort --api-port $ApiPort --source $DataSource --expected-version $Release --first-server-state already_running --output-dir (Join-Path $RunFolder 'browser')
    $Result = $LASTEXITCODE
  }
} finally {
  $env:PYTHONPATH = $OldPythonPath
  $env:PYTHONDONTWRITEBYTECODE = $OldBytecode
  $env:PYTHONUTF8 = $OldUTF8
  Pop-Location
}
exit $Result
