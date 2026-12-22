[CmdletBinding()]
param(
    # Defaults to the repository that contains this script.
    [string]$Project
)

$ErrorActionPreference = 'Stop'
if (-not $Project) { $Project = Split-Path -Parent $PSScriptRoot }
$Project = (Resolve-Path -LiteralPath $Project).Path
Set-Location -LiteralPath $Project
$python = Join-Path $Project '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw "Project Python not found: $python"
}

function Get-GatewayOwner {
    $owners = @(
        Get-NetTCPConnection -LocalPort 8002 -State Listen -ErrorAction SilentlyContinue |
            Select-Object -ExpandProperty OwningProcess -Unique
    )
    if ($owners.Count -gt 1) {
        throw 'Port 8002 has multiple owners. Inspect them before restarting.'
    }
    if ($owners.Count -eq 1) {
        return [int]$owners[0]
    }
    return $null
}

$backendSnapshots = @()
foreach ($port in @(9931, 9932)) {
    $health = Invoke-RestMethod -Uri "http://127.0.0.1:$port/health" -TimeoutSec 5
    if ($health.status -ne 'ok') {
        throw "Backend on port $port is not ready."
    }
    $props = Invoke-RestMethod -Uri "http://127.0.0.1:$port/props" -TimeoutSec 5
    if ([int]$props.total_slots -lt 2) {
        throw "Backend on port $port has fewer than two slots."
    }
    if ([int]$props.default_generation_settings.n_ctx -lt 2048) {
        throw "Backend on port $port reports a context below 2048."
    }
    $backendSnapshots += [ordered]@{
        port = $port
        total_slots = $props.total_slots
        context = $props.default_generation_settings.n_ctx
    }
}

$oldOwner = Get-GatewayOwner
if ($null -ne $oldOwner) {
    $oldProcess = Get-CimInstance Win32_Process -Filter "ProcessId = $oldOwner"
    if ($oldProcess.Name -notmatch '^python(w)?\.exe$' -or
        $oldProcess.CommandLine -notmatch '(?i)\buvicorn\s+app\.main:app\b' -or
        $oldProcess.CommandLine -notmatch '(?i)--port\s+8002(?:\s|$)') {
        throw "PID $oldOwner does not match the expected ARCSPOT gateway."
    }

    # Do not interrupt an inference request that is already running.
    $metrics = (Invoke-WebRequest -Uri 'http://127.0.0.1:8002/metrics' `
        -UseBasicParsing -TimeoutSec 5).Content
    $activeSamples = 0
    foreach ($line in ($metrics -split "`n")) {
        if ($line -match '^arcspot_inference_(?:active|waiting)_requests\s+([0-9.eE+\-]+)') {
            $inflight = [double]::Parse($Matches[1], [Globalization.CultureInfo]::InvariantCulture)
            if ($inflight -gt 0) {
                throw 'Gateway has active or queued inference requests. Wait before restarting.'
            }
        }
        if ($line -match '^arcspot_worker_active_requests(?:\{.*\})?\s+([0-9.eE+\-]+)') {
            $activeSamples++
            $active = [double]::Parse($Matches[1], [Globalization.CultureInfo]::InvariantCulture)
            if ($active -gt 0) {
                throw 'Gateway has active inference requests. Wait for them to finish before restarting.'
            }
        }
    }
    if ($activeSamples -eq 0) {
        throw 'Cannot verify active worker requests from gateway metrics.'
    }
}

$workers = @(
    foreach ($port in @(9931, 9932)) {
        [ordered]@{
            worker_id = "llama-$port"
            provider = 'llama_cpp'
            max_concurrency = 2
            token_capacity = 2048
            provider_options = [ordered]@{
                base_url = "http://127.0.0.1:$port/v1"
                model = 'Qwen2.5-0.5B-Instruct'
                stream_include_usage = $true
            }
            runtime_options = [ordered]@{
                health_interval_seconds = 2
                health_timeout_seconds = 2
                health_failure_threshold = 2
                degraded_latency_seconds = 1.5
                circuit_failure_threshold = 2
                circuit_recovery_seconds = 5
            }
            models = @(
                [ordered]@{
                    id = 'arcspot-chat'
                    model_name = 'Qwen2.5-0.5B-Instruct'
                    capabilities = [ordered]@{
                        streaming = $true
                        tool_calling = $false
                        max_context_tokens = 2048
                        max_output_tokens = 128
                    }
                }
            )
        }
    }
)

$env:ARCSPOT_PROVIDER = 'llama_cpp'
$env:ARCSPOT_MAX_CONCURRENCY = '4'
$env:ARCSPOT_MAX_QUEUE_SIZE = '10'
$env:ARCSPOT_QUEUE_TIMEOUT_SECONDS = '30'
$env:ARCSPOT_RATE_LIMIT_CAPACITY = '200'
$env:ARCSPOT_RATE_LIMIT_REFILL_RATE = '20'
$env:ARCSPOT_WORKERS_JSON = ConvertTo-Json -InputObject $workers -Depth 12 -Compress

# The credential remains in this PowerShell session and the child environment.
# It is never printed, passed as a command-line argument or written to logs.
if ($env:ARCSPOT_ADMIN_TOKEN -notmatch '^[\x21-\x7E]{32,}$') {
    $tokenBytes = New-Object byte[] 32
    $random = [Security.Cryptography.RandomNumberGenerator]::Create()
    try { $random.GetBytes($tokenBytes) }
    finally { $random.Dispose() }
    $env:ARCSPOT_ADMIN_TOKEN = [Convert]::ToBase64String($tokenBytes)
    Write-Host 'Created an administrative credential for this PowerShell session.'
}

# Validate against the installed application before stopping the old gateway.
& $python -c "from app.worker_config import load_worker_configs; c = load_worker_configs(); assert len(c) == 2; assert sum(w['max_concurrency'] for w in c) == 4; print('Worker configuration validated.')"
if ($LASTEXITCODE -ne 0) {
    throw 'Worker configuration validation failed. Existing gateway was left running.'
}

$logDir = Join-Path $Project 'logs\services'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
$stdout = Join-Path $logDir "gateway-multiworker-$stamp.out.log"
$stderr = Join-Path $logDir "gateway-multiworker-$stamp.err.log"
$configPath = Join-Path $logDir "gateway-multiworker-$stamp.config.json"
$snapshot = [ordered]@{
    captured_at_utc = [DateTime]::UtcNow.ToString('o')
    gateway_port = 8002
    global_concurrency = 4
    rate_limit_capacity = 200
    rate_limit_refill = 20
    backends = $backendSnapshots
    workers = $workers
}
$snapshot | ConvertTo-Json -Depth 16 | Set-Content -LiteralPath $configPath -Encoding UTF8

if ($null -ne $oldOwner) {
    if ((Get-GatewayOwner) -ne $oldOwner) {
        throw 'Port 8002 changed owner during validation. Restart cancelled.'
    }
    Write-Host "Stopping experimental gateway PID $oldOwner on port 8002."
    Stop-Process -Id $oldOwner -ErrorAction Stop
    $timer = [Diagnostics.Stopwatch]::StartNew()
    while ($null -ne (Get-GatewayOwner)) {
        if ($timer.Elapsed.TotalSeconds -ge 15) {
            throw 'Port 8002 was not released within 15 seconds.'
        }
        Start-Sleep -Milliseconds 200
    }
}

Start-Process -FilePath $python `
    -ArgumentList @('-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', '8002') `
    -WorkingDirectory $Project `
    -WindowStyle Hidden `
    -RedirectStandardOutput $stdout `
    -RedirectStandardError $stderr | Out-Null

$ready = $false
$timer = [Diagnostics.Stopwatch]::StartNew()
$adminHeaders = @{ Authorization = "Bearer $env:ARCSPOT_ADMIN_TOKEN" }
$lastFailure = 'No readiness response.'
while ($timer.Elapsed.TotalSeconds -lt 60) {
    try {
        $availability = Invoke-RestMethod `
            -Uri 'http://127.0.0.1:8002/v1/models/arcspot-chat/availability' -TimeoutSec 3
        $workerHealth = Invoke-RestMethod `
            -Uri 'http://127.0.0.1:8002/workers/health' -Headers $adminHeaders -TimeoutSec 3
        $actualWorkers = @($workerHealth.workers | Sort-Object worker_id)
        if ($actualWorkers.Count -eq 2 -and
            $actualWorkers[0].worker_id -eq 'llama-9931' -and
            $actualWorkers[1].worker_id -eq 'llama-9932' -and
            @($actualWorkers | Where-Object { $_.status -ne 'HEALTHY' -or $_.max_concurrency -ne 2 -or $_.token_capacity -ne 2048 }).Count -eq 0 -and
            $availability.status -eq 'available' -and
            $availability.deployments.total -eq 2 -and
            $availability.available_capacity -eq 4) {
            $ready = $true
            break
        }
        $lastFailure = 'Waiting for two healthy workers and four available slots.'
    }
    catch { $lastFailure = $_.Exception.Message }
    Start-Sleep -Seconds 1
}
if (-not $ready) {
    throw "Multi-worker gateway readiness failed: $lastFailure. Logs: $stderr"
}

Write-Host 'Multi-worker gateway ready on port 8002.' -ForegroundColor Green
$actualWorkers |
    Select-Object worker_id, status, max_concurrency, token_capacity, available_tokens |
    Format-Table -AutoSize
$availability | ConvertTo-Json -Depth 6
Write-Host "Gateway PID: $(Get-GatewayOwner)"
Write-Host "Configuration: $configPath"
Write-Host "Gateway log: $stderr"

# A scrape can briefly be down while the gateway restarts.
try {
    $experimental = $null
    for ($attempt = 0; $attempt -lt 8; $attempt++) {
        $targets = Invoke-RestMethod -Uri 'http://127.0.0.1:9090/api/v1/targets' -TimeoutSec 5
        $experimental = $targets.data.activeTargets |
            Where-Object { $_.labels.job -eq 'arcspot-gateway-experimental' } |
            Select-Object -First 1
        if ($null -eq $experimental -or $experimental.health -eq 'up') { break }
        Start-Sleep -Seconds 2
    }
    if ($null -eq $experimental) {
        Write-Warning 'Experimental gateway target is not configured in Prometheus.'
    }
    else {
        $experimental | Select-Object Health, ScrapeUrl, LastError | Format-List
    }
}
catch {
    Write-Warning "Could not query Prometheus: $($_.Exception.Message)"
}
