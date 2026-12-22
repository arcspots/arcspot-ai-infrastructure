[CmdletBinding()]
param([string]$Project)

$ErrorActionPreference = 'Stop'
if (-not $Project) { $Project = Split-Path -Parent $PSScriptRoot }
Set-Location -LiteralPath $Project
$gateway = 'http://127.0.0.1:8002'
if ([string]::IsNullOrWhiteSpace($env:ARCSPOT_ADMIN_TOKEN)) {
    throw 'Use the PowerShell session that started the multi-worker gateway.'
}
$headers = @{ Authorization = "Bearer $env:ARCSPOT_ADMIN_TOKEN" }

function Read-Gateway([string]$Path) {
    Invoke-RestMethod -Uri "$gateway$Path" -Headers $headers -TimeoutSec 5
}
function Save-Json($Value, [string]$Name) {
    $Value | ConvertTo-Json -Depth 16 |
        Set-Content -LiteralPath (Join-Path $run $Name) -Encoding UTF8
}
function Get-PortOwner([int]$Port) {
    $owners = @(
        Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
            Select-Object -ExpandProperty OwningProcess -Unique
    )
    if ($owners.Count -ne 1) { throw "Expected one listener on port $Port." }
    return [int]$owners[0]
}

$gatewayProcessId = Get-PortOwner 8002
$primaryProcessId = Get-PortOwner 9931
$gatewayIdentity = Get-CimInstance Win32_Process -Filter "ProcessId = $gatewayProcessId"
$primaryIdentity = Get-CimInstance Win32_Process -Filter "ProcessId = $primaryProcessId"
if (Get-NetTCPConnection -LocalPort 9932 -State Listen -ErrorAction SilentlyContinue) {
    throw 'Port 9932 is already listening. Inspect the previous recovery attempt before rerunning.'
}
$health = Read-Gateway '/workers/health'
$primary = $health.workers | Where-Object { $_.worker_id -eq 'llama-9931' }
$secondary = $health.workers | Where-Object { $_.worker_id -eq 'llama-9932' }
if (@($health.workers).Count -ne 2 -or $primary.status -ne 'HEALTHY' -or
    $secondary.status -ne 'UNHEALTHY' -or
    @($health.workers | Where-Object { $_.active_requests -ne 0 }).Count -ne 0) {
    throw 'Expected an idle healthy primary and an unhealthy secondary before recovery.'
}
$memoryBefore = Get-CimInstance Win32_OperatingSystem
if ([double]$memoryBefore.FreePhysicalMemory * 1024 -lt 2GB) {
    throw 'Less than the conservative 2 GiB RAM target is available. Close unused applications and retry.'
}
$python = Join-Path $PWD '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Project Python was not found.' }
$llamaPath = (Get-Command llama.exe -ErrorAction Stop).Source
$primaryNativeHealth = Invoke-RestMethod -Uri 'http://127.0.0.1:9931/health' -TimeoutSec 5
if ($primaryNativeHealth.status -ne 'ok') { throw 'Primary backend is not ready.' }

$run = Join-Path $PWD ('results\multiworker_recovery\' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
New-Item -ItemType Directory -Force -Path $run | Out-Null
Save-Json $health 'health-before.json'
Save-Json (Read-Gateway '/v1/models/arcspot-chat/availability') 'availability-before.json'
Save-Json ([ordered]@{
    gateway = ($gatewayIdentity | Select-Object ProcessId, CreationDate)
    primary = ($primaryIdentity | Select-Object ProcessId, CreationDate)
    available_ram_mib = [math]::Round($memoryBefore.FreePhysicalMemory / 1KB)
}) 'host-before.json'

$stdout = Join-Path $run 'llama-secondary.out.log'
$stderr = Join-Path $run 'llama-secondary.err.log'
$arguments = @(
    'serve'
    '-hf', 'Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M'
    '--device', 'Vulkan0'
    '--gpu-layers', '99'
    '--threads', '2'
    '--ctx-size', '2048'
    '--predict', '128'
    '--host', '127.0.0.1'
    '--port', '9932'
    '--metrics'
)
$launchRequestedAt = [DateTime]::UtcNow.ToString('o')
$timer = [Diagnostics.Stopwatch]::StartNew()
Start-Process -FilePath $llamaPath -ArgumentList $arguments `
    -WorkingDirectory $PWD.Path -WindowStyle Hidden `
    -RedirectStandardOutput $stdout -RedirectStandardError $stderr | Out-Null

$ready = $false
$timeline = @()
$nativeReadyObservedSeconds = $null
while ($timer.Elapsed.TotalSeconds -lt 90) {
    $nativeReady = $false
    try {
        $nativeHealth = Invoke-RestMethod -Uri 'http://127.0.0.1:9932/health' -TimeoutSec 2
        $nativeReady = ($nativeHealth.status -eq 'ok')
        if ($nativeReady -and $null -eq $nativeReadyObservedSeconds) {
            $nativeReadyObservedSeconds = $timer.Elapsed.TotalSeconds
        }
    }
    catch { $nativeReady = $false }
    $health = Read-Gateway '/workers/health'
    $availability = Read-Gateway '/v1/models/arcspot-chat/availability'
    $timeline += [ordered]@{
        observed_at_utc = [DateTime]::UtcNow.ToString('o')
        seconds_since_launch_request = $timer.Elapsed.TotalSeconds
        native_ready = $nativeReady
        workers = $health.workers
        availability = $availability
    }
    Save-Json ([ordered]@{ launch_requested_at_utc = $launchRequestedAt; observations = $timeline }) 'recovery-timeline.json'
    $workers = @($health.workers)
    if ($nativeReady -and $workers.Count -eq 2 -and
        @($workers | Where-Object { $_.status -ne 'HEALTHY' -or $_.available_tokens -ne 2048 }).Count -eq 0 -and
        $availability.deployments.healthy -eq 2 -and $availability.available_capacity -eq 4 -and
        @($availability.routable_workers).Count -eq 2 -and
        $availability.routable_workers -contains 'llama-9931' -and
        $availability.routable_workers -contains 'llama-9932') {
        $ready = $true
        break
    }
    Start-Sleep -Milliseconds 500
}
Save-Json $health 'health-recovered.json'
Save-Json $availability 'availability-recovered.json'
if (-not $ready) { throw "Recovery readiness did not complete. Inspect $run and $stderr. The gateway was not restarted." }
$secondaryProcessId = Get-PortOwner 9932
$secondaryIdentity = Get-CimInstance Win32_Process -Filter "ProcessId = $secondaryProcessId"
Save-Json ($secondaryIdentity | Select-Object ProcessId, CreationDate, Name, CommandLine) 'started-process.json'
if ($secondaryIdentity.Name -ne 'llama.exe' -or
    $secondaryIdentity.CommandLine -notmatch '(?i)--port\s+9932(?:\s|$)' -or
    $secondaryIdentity.CommandLine -notmatch 'Qwen/Qwen2\.5-0\.5B-Instruct-GGUF:Q4_K_M') {
    throw 'Recovered listener does not match the expected llama.cpp backend.'
}
$props = Invoke-RestMethod -Uri 'http://127.0.0.1:9932/props' -TimeoutSec 5
Save-Json $props 'secondary-props.json'
if ([int]$props.total_slots -lt 2 -or [int]$props.default_generation_settings.n_ctx -lt 2048) {
    throw 'Recovered backend has an unexpected slot or context configuration.'
}
Write-Host 'Both workers are healthy. Starting recovery load.' -ForegroundColor Green
$availability | ConvertTo-Json -Depth 6

$before = Read-Gateway '/workers/performance'
Save-Json $before 'performance-before-load.json'
$benchArgs = @(
    '--url', $gateway
    '--engine', 'llama_cpp'
    '--model', 'arcspot-chat'
    '--requests', '40'
    '--concurrency', '4'
    '--warmup', '0'
    '--max-tokens', '64'
    '--prompt-mode', 'unique'
    '--timeout', '120'
    '--hardware', 'GTX 1050 / Vulkan / two local backends'
    '--monitor-process', "gateway=$gatewayProcessId"
    '--monitor-process', "llama_9931=$primaryProcessId"
    '--monitor-process', "llama_9932=$secondaryProcessId"
    '--output-dir', $run
)
& $python .\scripts\benchmark.py @benchArgs
$benchmarkExit = $LASTEXITCODE
Start-Sleep -Seconds 1
$after = Read-Gateway '/workers/performance'
$finalHealth = Read-Gateway '/workers/health'
$finalAvailability = Read-Gateway '/v1/models/arcspot-chat/availability'
Save-Json $after 'performance-after-load.json'
Save-Json $finalHealth 'health-after-load.json'
Save-Json $finalAvailability 'availability-after-load.json'
$distribution = @(
    foreach ($worker in $after.workers) {
        $previous = $before.workers | Where-Object { $_.worker_id -eq $worker.worker_id }
        [pscustomobject]@{
            Worker = $worker.worker_id
            Attempts = ([long]$worker.total_attempts - [long]$previous.total_attempts)
            Successful = ([long]$worker.successful_executions - [long]$previous.successful_executions)
            Failed = ([long]$worker.failed_executions - [long]$previous.failed_executions)
        }
    }
)
$distribution | Export-Csv -LiteralPath (Join-Path $run 'distribution.csv') -NoTypeInformation -Encoding UTF8
$distribution | Format-Table -AutoSize

$reports = @(Get-ChildItem -LiteralPath $run -Filter 'arcspot_*.json' -File)
$validReport = $false
if ($reports.Count -eq 1) {
    $report = Get-Content -LiteralPath $reports[0].FullName -Raw | ConvertFrom-Json
    $validReport = ($report.summary.requests_successful -eq 40 -and $report.summary.requests_failed -eq 0)
}
$sameGateway = ((Get-PortOwner 8002) -eq $gatewayProcessId)
$samePrimary = ((Get-PortOwner 9931) -eq $primaryProcessId)
if ($sameGateway) {
    $now = Get-CimInstance Win32_Process -Filter "ProcessId = $gatewayProcessId"
    $sameGateway = ($now.CreationDate -eq $gatewayIdentity.CreationDate)
}
if ($samePrimary) {
    $now = Get-CimInstance Win32_Process -Filter "ProcessId = $primaryProcessId"
    $samePrimary = ($now.CreationDate -eq $primaryIdentity.CreationDate)
}
$attempts = ($distribution | Measure-Object Attempts -Sum).Sum
$successes = ($distribution | Measure-Object Successful -Sum).Sum
$failures = ($distribution | Measure-Object Failed -Sum).Sum
$passed = ($benchmarkExit -eq 0 -and $validReport -and $sameGateway -and $samePrimary -and
    $distribution.Count -eq 2 -and $attempts -eq 40 -and $successes -eq 40 -and $failures -eq 0 -and
    @($distribution | Where-Object { $_.Successful -le 0 }).Count -eq 0 -and
    @($finalHealth.workers | Where-Object { $_.status -ne 'HEALTHY' -or $_.available_tokens -ne 2048 }).Count -eq 0 -and
    $finalAvailability.available_capacity -eq 4 -and $finalAvailability.deployments.healthy -eq 2)
$memoryAfter = Get-CimInstance Win32_OperatingSystem
Save-Json ([ordered]@{
    passed = $passed
    gateway_pid = $gatewayProcessId
    gateway_identity_unchanged = $sameGateway
    primary_identity_unchanged = $samePrimary
    secondary_pid = $secondaryProcessId
    benchmark_exit_code = $benchmarkExit
    native_ready_seconds_observed = $nativeReadyObservedSeconds
    gateway_recovery_seconds_observed = $timeline[-1].seconds_since_launch_request
    scope = 'Backend restart and health-based routing recovery, followed by streaming load.'
    distribution = $distribution
    available_ram_mib = [math]::Round($memoryAfter.FreePhysicalMemory / 1KB)
}) 'recovery-result.json'
Write-Host "Recovery passed: $passed"
Write-Host "Gateway PID unchanged: $sameGateway ($gatewayProcessId)"
Write-Host "Primary PID unchanged: $samePrimary ($primaryProcessId)"
Write-Host "Secondary PID: $secondaryProcessId"
Write-Host "Available RAM: $([math]::Round($memoryAfter.FreePhysicalMemory / 1KB)) MiB"
Write-Host "Results: $run"
if (-not $passed) { throw 'Recovery validation did not pass. Inspect the saved reports.' }
