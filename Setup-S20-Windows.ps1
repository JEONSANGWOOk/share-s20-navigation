[CmdletBinding()]
param(
    [string]$IsaacDir = $env:ISAAC_DIR,
    [switch]$CheckOnly,
    [switch]$Launch
)

$ErrorActionPreference = 'Stop'
if ($CheckOnly -and $Launch) {
    throw 'Use -CheckOnly to verify an existing installation or -Launch to install and start.'
}
if (-not [Environment]::Is64BitOperatingSystem -or $env:OS -ne 'Windows_NT') {
    throw 'This project requires 64-bit Windows.'
}
if (-not $IsaacDir) {
    $IsaacDir = 'D:\isaac-sim-standalone-6.2.0-windows-x86_64'
}
if (-not (Test-Path -LiteralPath (Join-Path $IsaacDir 'python.bat') -PathType Leaf)) {
    throw "Isaac Sim python.bat was not found in '$IsaacDir'. Pass -IsaacDir with the extracted Isaac Sim 6.2.0 folder."
}

$git = Get-Command git.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
$python = Get-Command python.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $git -or -not $python) {
    throw 'Install Git for Windows and Python, add them to PATH, and reopen PowerShell. See INSTALL-WINDOWS.md.'
}
$pixiPath = Join-Path $PSScriptRoot '.tools\pixi\pixi.exe'
if (-not (Test-Path -LiteralPath $pixiPath -PathType Leaf)) {
    $pixi = Get-Command pixi.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $pixi) {
        throw 'Install Pixi and reopen PowerShell. See INSTALL-WINDOWS.md.'
    }
    $pixiPath = $pixi.Source
}

Push-Location -LiteralPath $PSScriptRoot
try {
    & $python.Source --version
    if ($LASTEXITCODE -ne 0) { throw 'Python is unavailable. Check PATH and Windows app execution aliases.' }
    & $git.Source lfs version
    if ($LASTEXITCODE -ne 0) { throw 'Git LFS is missing. See INSTALL-WINDOWS.md.' }
    & $git.Source rev-parse --is-inside-work-tree | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'Clone the repository with Git before running setup.' }

    if (-not $CheckOnly) {
        & $git.Source lfs install --local
        if ($LASTEXITCODE -ne 0) { throw 'Could not configure Git LFS for this checkout.' }
        & $git.Source lfs pull
        if ($LASTEXITCODE -ne 0) { throw 'Could not download scene assets. Check GitHub access and try again.' }
    }
    foreach ($asset in 'S20_navigation_follow.usdc', 'S20_epoch20_gaussians.usdc', 'MoMa.usdc') {
        $assetFile = Get-Item -LiteralPath $asset -ErrorAction SilentlyContinue
        if (-not $assetFile -or $assetFile.Length -lt 1024) {
            throw "Missing USD asset '$asset'. Run setup without -CheckOnly to fetch Git LFS assets."
        }
    }
    & $git.Source lfs fsck
    if ($LASTEXITCODE -ne 0) { throw 'Git LFS verification failed. Run git lfs pull and retry.' }

    if (-not $CheckOnly) {
        & $pixiPath install --locked
        if ($LASTEXITCODE -ne 0) { throw 'Pixi could not install the locked Windows ROS 2 environment.' }
    }
    & $pixiPath run --no-install python -c 'import rclpy, nav2_msgs.action, slam_toolbox.srv'
    if ($LASTEXITCODE -ne 0) { throw 'ROS 2 environment check failed. Run setup without -CheckOnly.' }
    Write-Host 'ROS 2, Nav2 and SLAM Toolbox imports OK.'
    Write-Host "Setup verified. Isaac Sim folder: $IsaacDir"
    if ($Launch) {
        $previousIsaacDir = $env:ISAAC_DIR
        try {
            $env:ISAAC_DIR = (Resolve-Path -LiteralPath $IsaacDir).Path
            & '.\Start-S20-SLAM-Nav2.bat'
            if ($LASTEXITCODE -ne 0) { throw 'S20 Navigation failed to start. See the console and nav2.log.' }
        } finally {
            $env:ISAAC_DIR = $previousIsaacDir
        }
    } else {
        Write-Host 'Run setup with -Launch or set ISAAC_DIR before starting Start-S20-SLAM-Nav2.bat.'
    }
} finally {
    Pop-Location
}
