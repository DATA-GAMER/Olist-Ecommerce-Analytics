function Resolve-ProjectPython {
    param(
        [string]$RequestedPython = ''
    )

    $candidate = $RequestedPython

    # 优先使用脚本显式传入的 Python
    if ([string]::IsNullOrWhiteSpace($candidate)) {
        $candidate = $env:OLIST_PYTHON
    }

    # 其次使用系统 PATH 中的 Python
    if ([string]::IsNullOrWhiteSpace($candidate)) {
        $pythonCommand = Get-Command python.exe `
            -ErrorAction SilentlyContinue |
            Select-Object -First 1

        if ($pythonCommand) {
            $candidate = $pythonCommand.Source
        }
    }

    if ([string]::IsNullOrWhiteSpace($candidate)) {
        throw '未找到 Python，请设置 OLIST_PYTHON。'
    }

    if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) {
        throw "Python 文件不存在：$candidate"
    }

    return (Resolve-Path -LiteralPath $candidate).Path
}