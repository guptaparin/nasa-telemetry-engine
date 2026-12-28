<#
.SYNOPSIS
Set up and run the telemetry engine: API on port 8000, console on port 3000.
Needs Python 3.12 and Node 20.9 or newer. Ctrl+C stops both servers.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File .\start.ps1
#>
param([switch]$NoBrowser)

$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
$Web = Join-Path $Root 'web'
$Python = Join-Path $Root '.venv\Scripts\python.exe'
$ApiPort = 8000
$WebPort = 3000

function Stop-Launch([string]$Message) {
    Write-Host "ERROR: $Message" -ForegroundColor Red
    exit 1
}

function Invoke-Step([string]$What, [scriptblock]$Command) {
    Write-Host "==> $What"
    & $Command
    if ($LASTEXITCODE -ne 0) { Stop-Launch "$What failed (exit $LASTEXITCODE)." }
}

function Assert-PortFree([int]$Port) {
    $listener = Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if (-not $listener) { return }
    $owner = $listener.OwningProcess
    $process = Get-Process -Id $owner -ErrorAction SilentlyContinue
    $name = if ($process) { $process.ProcessName } else { 'an unknown process' }
    Stop-Launch "Port $Port is already in use by $name (PID $owner). Stop it and run start.ps1 again."
}

function Find-Python {
    foreach ($candidate in @(@('py', '-3.12'), @('python'))) {
        if (-not (Get-Command $candidate[0] -ErrorAction SilentlyContinue)) { continue }
        $exe = $candidate[0]
        $pre = @($candidate | Select-Object -Skip 1)
        $version = & $exe @pre -c "import sys; print('%d.%d' % sys.version_info[:2])"
        if ($LASTEXITCODE -eq 0 -and $version -eq '3.12') { return $candidate }
    }
    Stop-Launch 'Python 3.12 was not found. Install it from https://www.python.org/downloads/'
}

function Assert-Node {
    if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
        Stop-Launch 'Node.js was not found. Install Node 24 from https://nodejs.org/'
    }
    $version = [version](& node --version).TrimStart('v')
    if ($version -lt [version]'20.9') { Stop-Launch "Node $version is too old; 20.9 or newer is needed." }
}

function Wait-Ready([string]$Url, $Servers) {
    for ($i = 0; $i -lt 120; $i++) {
        if ($Servers | Where-Object { $_.HasExited }) { Stop-Launch 'A server stopped during startup.' }
        try {
            Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 5 | Out-Null
            return
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }
    Stop-Launch "$Url did not answer within a minute."
}

Assert-PortFree $ApiPort
Assert-PortFree $WebPort
$base = @(Find-Python)
Assert-Node

Push-Location -LiteralPath $Root
$servers = @()
try {
    if (-not (Test-Path -LiteralPath $Python)) {
        $exe = $base[0]
        $pre = @($base | Select-Object -Skip 1)
        Invoke-Step 'Creating the Python environment' { & $exe @pre -m venv .venv }
    }
    # Runtime packages only, at the versions in the lock file. PyTorch is not needed to run.
    Invoke-Step 'Installing Python packages' {
        & $Python -m pip install --quiet --disable-pip-version-check -c requirements.lock.txt -e .
    }
    Invoke-Step 'Downloading and verifying the data' {
        & $Python -m telemetry_engine.data.download
    }

    $env:NEXT_TELEMETRY_DISABLED = '1'
    Set-Location -LiteralPath $Web
    $installed = 'node_modules\.package-lock.json'
    if (-not (Test-Path $installed) -or
        (Get-Item $installed).LastWriteTime -lt (Get-Item package-lock.json).LastWriteTime) {
        Invoke-Step 'Installing console packages' { & npm.cmd ci --no-fund --no-audit }
    }
    Invoke-Step 'Building the console' { & npm.cmd run build }

    Assert-PortFree $ApiPort
    Assert-PortFree $WebPort
    Write-Host '==> Starting the API and the console'
    # Relative arguments: Start-Process does not quote, and the project path may hold spaces.
    $servers += Start-Process -FilePath $Python -ArgumentList '-m', 'telemetry_engine.api.app' `
        -WorkingDirectory $Root -NoNewWindow -PassThru
    $next = @('node_modules/next/dist/bin/next', 'start', '-H', '127.0.0.1', '-p', "$WebPort")
    $servers += Start-Process -FilePath node -ArgumentList $next `
        -WorkingDirectory $Web -NoNewWindow -PassThru

    Wait-Ready "http://127.0.0.1:$ApiPort/api/health" $servers
    Wait-Ready "http://127.0.0.1:$WebPort" $servers
    Write-Host "==> Console: http://localhost:$WebPort   (Ctrl+C stops both servers)"
    if (-not $NoBrowser) { Start-Process "http://localhost:$WebPort" }

    while (-not ($servers | Where-Object { $_.HasExited })) { Start-Sleep -Milliseconds 500 }
    Stop-Launch 'A server stopped. Shutting the other one down.'
} finally {
    $ErrorActionPreference = 'Continue'
    foreach ($server in $servers) {
        # /T takes the children too: the venv's python.exe starts the real interpreter.
        if (-not $server.HasExited) { & taskkill.exe /PID $server.Id /T /F *> $null }
    }
    Pop-Location
}
