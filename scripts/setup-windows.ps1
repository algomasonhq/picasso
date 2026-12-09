# Installs everything scripts\release-windows.ps1 needs, with winget.
# Run once, in an administrator PowerShell, then open a new terminal:
#
#   powershell -ExecutionPolicy Bypass -File scripts\setup-windows.ps1
$ErrorActionPreference = "Stop"

function Install($id, $extra = @()) {
    Write-Host "== $id"
    winget install --id $id --exact --silent --accept-package-agreements --accept-source-agreements @extra
    # 0 = installed; -1978335189 = already installed and up to date.
    if ($LASTEXITCODE -and $LASTEXITCODE -ne -1978335189) { throw "$id failed ($LASTEXITCODE)" }
}

Install Microsoft.VisualStudio.2022.BuildTools @("--override",
    "--quiet --wait --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended")
# CUDA 12.8: the oldest toolkit that knows RTX 50 cards, so the build runs on
# every driver from 570 on (a newer toolkit needs a newer driver).
Install Nvidia.CUDA @("--version", "12.8")
Install LLVM.LLVM
Install Kitware.CMake @("--override", "/quiet ADD_CMAKE_TO_PATH=System")
Install Ninja-build.Ninja
Install Git.Git
Install Python.Python.3.12 @("--override", "/quiet InstallAllUsers=1 PrependPath=1")
Install Rustlang.Rustup
Install JRSoftware.InnoSetup

git config --global core.autocrlf false
Write-Host ""
Write-Host "Done. Open a NEW terminal (so PATH is fresh), clone with submodules, then run"
Write-Host "  powershell -ExecutionPolicy Bypass -File scripts\release-windows.ps1"
