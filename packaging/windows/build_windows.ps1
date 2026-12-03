# Builds MWStudy.exe (and, if Inno Setup is installed, MWStudy-Setup.exe).
# Must run ON WINDOWS: PyInstaller cannot make a Windows .exe on Linux or Mac.
#
#   powershell -ExecutionPolicy Bypass -File packaging\windows\build_windows.ps1
#
# Needs: Python 3.12 (python.org installer, "py" launcher), internet for pip.
# Optional: Inno Setup 6 (https://jrsoftware.org/isinfo.php) for the installer.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..\..")

$py = ".venv-build\Scripts\python.exe"
if (-not (Test-Path $py)) { py -3.12 -m venv .venv-build }
& $py -m pip install --upgrade pip
& $py -m pip install -r requirements.txt pyinstaller

# Bundle the face model so the app never downloads anything at run time
New-Item -ItemType Directory -Force models | Out-Null
if (-not (Test-Path models\face_landmarker.task)) {
    Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task" -OutFile models\face_landmarker.task
}

# Tests must pass before packaging
& $py -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "Tests failed - not building." }

& $py -m PyInstaller --noconfirm --clean packaging\windows\MWStudy.spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed." }

# Smoke test: the frozen app must start and show its command help
& dist\MWStudy\MWStudy.exe study --help | Out-Null

$iscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
if (Test-Path $iscc) {
    & $iscc packaging\windows\installer.iss
    Write-Host "Installer: dist\MWStudy-Setup.exe"
} else {
    Write-Host "Inno Setup not found - skipping installer. App folder: dist\MWStudy\"
}
