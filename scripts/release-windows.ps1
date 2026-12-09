# Builds the Windows release: dist\picasso-<version>-windows-x86_64-cuda.zip, and
# with Inno Setup installed also an installer (...-setup.exe).
#
#   powershell -ExecutionPolicy Bypass -File scripts\release-windows.ps1
#
# Needs: Rust (rustup), Visual Studio 2022 Build Tools with "Desktop development
# with C++", the CUDA Toolkit 12.8, CMake, Ninja, LLVM (for libclang), Git and
# Python 3. Optional: Inno Setup 6 for the installer.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

function Need($command, $hint) {
    if (-not (Get-Command $command -ErrorAction SilentlyContinue)) { throw "$command not found: $hint" }
}

# The MSVC compiler and Windows SDK, as a Developer Command Prompt sets them up.
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) { throw "Visual Studio Build Tools not found (install 'Desktop development with C++')" }
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "Visual Studio has no C++ tools (add 'Desktop development with C++')" }
cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && set" | ForEach-Object {
    if ($_ -match "^([^=]+)=(.*)$") { Set-Item "env:$($Matches[1])" $Matches[2] }
}

if (-not $env:CUDA_PATH) { throw "CUDA_PATH not set: install the CUDA Toolkit 12.8" }
# A newer toolkit would make the build need a newer driver than users have.
$nvcc = & "$env:CUDA_PATH\bin\nvcc.exe" --version | Out-String
if ($nvcc -notmatch "release 12\.8") { throw "CUDA_PATH points at another CUDA than 12.8: $env:CUDA_PATH" }
if (-not $env:LIBCLANG_PATH) { $env:LIBCLANG_PATH = "$env:ProgramFiles\LLVM\bin" }
if (-not (Test-Path "$env:LIBCLANG_PATH\libclang.dll")) { throw "libclang.dll not found: install LLVM or set LIBCLANG_PATH" }
Need cargo "install Rust from https://rustup.rs"
Need cmake "install CMake"
Need ninja "install Ninja (winget install Ninja-build.Ninja)"
Need git "install Git"
Need python "install Python 3"

# CUDA 12.8 predates the newest Visual Studio 2022 updates and refuses them by
# default; they work, so let it through.
if (-not $env:CUDAFLAGS) { $env:CUDAFLAGS = "-allow-unsupported-compiler" }

# Every GeForce/RTX card since Turing (RTX 20 / GTX 16), plus PTX for newer
# ones; not the datacenter-only A100 (sm_80).
if (-not $env:CUDAARCHS) { $env:CUDAARCHS = "75-real;86-real;89-real;120-real;120-virtual" }
$target = "target\dist-cuda"
cargo build --release -p picasso --no-default-features --features cuda --target-dir $target
if ($LASTEXITCODE) { throw "cargo build failed" }

$version = (Select-String -Path Cargo.toml -Pattern '^version = "(.+)"' | Select-Object -First 1).Matches.Groups[1].Value
$name = "picasso-$version-windows-x86_64-cuda"
$stage = "dist\$name"
Remove-Item -Recurse -Force $stage -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force $stage | Out-Null
Copy-Item "$target\release\picasso.exe", README.md, LICENSE $stage

# cuBLAS has no static library on Windows: its DLLs (NVIDIA lets programs
# redistribute them) go beside picasso.exe.
foreach ($dll in "cublas64_*.dll", "cublasLt64_*.dll") {
    $found = Get-ChildItem "$env:CUDA_PATH\bin" -Recurse -Filter $dll | Select-Object -First 1
    if (-not $found) { throw "$dll not found under $env:CUDA_PATH\bin" }
    Copy-Item $found.FullName $stage
}

python -I scripts\notices.py cuda "$stage\THIRD-PARTY-NOTICES.txt"
if ($LASTEXITCODE) { throw "notices failed" }
Add-Content "$stage\THIRD-PARTY-NOTICES.txt" @"

==============================================================================
NVIDIA cuBLAS (cublas64_*.dll, cublasLt64_*.dll)
==============================================================================
Distributed under the NVIDIA CUDA Toolkit End User License Agreement,
https://docs.nvidia.com/cuda/eula/, as redistributable software.
"@

$zip = "dist\$name.zip"
Remove-Item -Force $zip -ErrorAction SilentlyContinue
Compress-Archive -Path $stage -DestinationPath $zip
Write-Host "Built $zip"

$iscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
if (Test-Path $iscc) {
    & $iscc /Q "/DVersion=$version" "/DSource=$((Resolve-Path $stage).Path)" "/O$((Resolve-Path dist).Path)" "/F$name-setup" packaging\windows\picasso.iss
    if ($LASTEXITCODE) { throw "Inno Setup failed" }
    Write-Host "Built dist\$name-setup.exe"
} else {
    Write-Host "Inno Setup 6 not installed: no installer, only the zip."
}
