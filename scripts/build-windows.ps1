$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $ScriptDir
$DesktopDir = Join-Path $RepoRoot "desktop"

Push-Location $DesktopDir
try {
    if (-not (Test-Path "node_modules")) {
        Write-Host "Installing desktop npm dependencies..."
        npm ci
    }

    Write-Host "Building Local Transcribe Windows installers (NSIS .exe + MSI)..."
    npm run build:windows

    $BundleRoot = Join-Path $DesktopDir "src-tauri\target\release\bundle"
    Write-Host ""
    Write-Host "Installers generated under: $BundleRoot"
    Get-ChildItem -Path $BundleRoot -Recurse -Include *.exe,*.msi | ForEach-Object {
        Write-Host "  - $($_.FullName)"
    }
} finally {
    Pop-Location
}
