<#
.SYNOPSIS
    Diagnoses Docker / WSL2 availability on Windows and optionally starts the lightweight GROBID CRF container.
.DESCRIPTION
    Docker and GROBID are OPTIONAL for BLUE_CARBON_KG (PyMuPDF works natively without Docker).
    Use this script to check why Docker failed and how to enable it on Windows 11 Home/Pro.
#>

$ErrorActionPreference = "Continue"

Write-Host "=== Blue Carbon KG - Docker & GROBID Diagnostic ===" -ForegroundColor Cyan

# 1. Check WSL2
$wslCheck = wsl --status 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "[MISSING] WSL2 is not installed." -ForegroundColor Yellow
    Write-Host "  On Windows 11 Home, Docker Desktop requires WSL2." -ForegroundColor Gray
    Write-Host "  Run in an ADMINISTRATOR PowerShell:" -ForegroundColor White
    Write-Host "    wsl --install" -ForegroundColor Green
    Write-Host "  Then REBOOT Windows before installing Docker Desktop." -ForegroundColor Yellow
} else {
    Write-Host "[OK] WSL is available." -ForegroundColor Green
}

# 2. Check Docker CLI
$dockerCmd = Get-Command docker -ErrorAction SilentlyContinue
if (-not $dockerCmd) {
    Write-Host "[MISSING] Docker CLI / Docker Desktop is not installed or not on PATH." -ForegroundColor Yellow
    Write-Host "  After installing WSL2 and rebooting, install Docker Desktop:" -ForegroundColor White
    Write-Host "    winget install Docker.DockerDesktop" -ForegroundColor Green
    Write-Host "  Or skip Docker entirely: keep 'use_grobid: false' in config/settings.yaml (PyMuPDF runs natively)." -ForegroundColor Cyan
    exit 0
}

Write-Host "[OK] Docker CLI found: $($dockerCmd.Source)" -ForegroundColor Green

# 3. Check Docker daemon
docker info *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[WARN] Docker daemon is not running. Start 'Docker Desktop' from the Start Menu and wait until Engine is ready." -ForegroundColor Yellow
    exit 1
}

Write-Host "[OK] Docker daemon is running." -ForegroundColor Green

# 4. Check or start GROBID CRF container
try {
    $alive = Invoke-WebRequest -Uri "http://localhost:8070/api/isalive" -TimeoutSec 3 -UseBasicParsing
    if ($alive.StatusCode -eq 200) {
        Write-Host "[OK] GROBID is already running at http://localhost:8070" -ForegroundColor Green
        exit 0
    }
} catch {
    Write-Host "[INFO] GROBID not running on port 8070. Starting lightweight CRF container (lfoppiano/grobid:0.8.0)..." -ForegroundColor Cyan
    docker compose up -d grobid
}
