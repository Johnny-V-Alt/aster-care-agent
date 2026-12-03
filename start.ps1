param(
    [int]$Port = 8765,
    [switch]$InstallDeps,
    [string]$IndexUrl = 'https://pypi.org/simple'
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$venvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $venvPython)) {
    & python -m venv (Join-Path $PSScriptRoot '.venv')
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the virtual environment. Install Python 3.11 or newer.' }
    $InstallDeps = $true
}
$lockFile = Join-Path $PSScriptRoot 'requirements.txt'
$marker = Join-Path $PSScriptRoot '.venv\requirements.sha256'
$currentHash = (Get-FileHash -LiteralPath $lockFile -Algorithm SHA256).Hash
$installedHash = if (Test-Path -LiteralPath $marker) { (Get-Content -LiteralPath $marker -Raw).Trim() } else { '' }
if ($InstallDeps -or $installedHash -ne $currentHash) {
    & $venvPython -m pip install --index-url $IndexUrl -r $lockFile
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. Check the network and run .\start.ps1 -InstallDeps again.' }
    Set-Content -LiteralPath $marker -Value $currentHash -Encoding ascii
}
Write-Host "Aster Care: http://127.0.0.1:$Port  (Ctrl+C to stop)"
& $venvPython -m uvicorn app.main:app --host 127.0.0.1 --port $Port
exit $LASTEXITCODE
