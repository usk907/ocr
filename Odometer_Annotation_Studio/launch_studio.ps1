param([int]$Port=8790,[string]$DataDirectory="",[string]$ConfigPath="")
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$studioPython=Join-Path (Split-Path -Parent $PSScriptRoot) '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $studioPython)) { throw 'Existing Python environment not found. No dependencies were installed. See README.' }
$env:ODO_STUDIO_PORT=[string]$Port
if ($DataDirectory) {$env:ODO_STUDIO_DATA=$DataDirectory}
Write-Host "Open http://127.0.0.1:$Port in your browser. Ctrl+C stops only this Studio server."
if ($ConfigPath) { & $studioPython -B app.py --config $ConfigPath }
else { & $studioPython -B app.py }
