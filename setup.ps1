$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

py -3.12 -m venv .venv

$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    throw "venv python not found: $py"
}

& $py -m pip install --upgrade pip
& $py -m pip install pysr pandas matplotlib scipy sympy pytest

& $py -c "import pysr"
if ($LASTEXITCODE -ne 0) {
    throw "pysr import failed (Julia initialization error)"
}

& $py -m pip freeze > requirements-lock.txt
