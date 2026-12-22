[CmdletBinding()]
param([string]$Project)

$ErrorActionPreference = 'Stop'
if (-not $Project) { $Project = Split-Path -Parent $PSScriptRoot }
Set-Location -LiteralPath $Project
$gateway = 'http://127.0.0.1:8002'
if ([string]::IsNullOrWhiteSpace($env:ARCSPOT_ADMIN_TOKEN)) {
    throw 'Run this script in the PowerShell session that started the multi-worker gateway.'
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

$health = Read-Gateway '/workers/health'
$workers = @($health.workers)
if ($workers.Count -ne 2 -or
    @($workers | Where-Object { $_.status -ne 'HEALTHY' -or $_.active_requests -ne 0 }).Count -ne 0 -or
    @($workers | Where-Object { $_.worker_id -in @('llama-9931', 'llama-9932') }).Count -ne 2) {
    throw 'Both expected workers must be healthy and idle before fault injection.'
}

$gatewayProcessId = Get-PortOwner 8002
$primaryProcessId = Get-PortOwner 9931
$secondaryProcessId = Get-PortOwner 9932
$secondaryProcess = Get-CimInstance Win32_Process -Filter "ProcessId = $secondaryProcessId"
if ($secondaryProcess.Name -ne 'llama.exe' -or
    $secondaryProcess.CommandLine -notmatch '(?i)\bserve\b' -or
    $secondaryProcess.CommandLine -notmatch '(?i)--port\s+9932(?:\s|$)' -or
    $secondaryProcess.CommandLine -notmatch 'Qwen/Qwen2\.5-0\.5B-Instruct-GGUF:Q4_K_M') {
    throw 'Port 9932 does not match the expected secondary llama.cpp process.'
}

$metrics = (Invoke-WebRequest -Uri "$gateway/metrics" -UseBasicParsing -TimeoutSec 5).Content
$idleSamples = 0
foreach ($line in ($metrics -split "`n")) {
    if ($line -match '^arcspot_inference_(?:active|waiting)_requests\s+([0-9.eE+\-]+)') {
        $idleSamples++
        if ([double]::Parse($Matches[1], [Globalization.CultureInfo]::InvariantCulture) -gt 0) {
            throw 'Gateway has active or queued requests. Wait before injecting the failure.'
        }
    }
}
if ($idleSamples -ne 2) { throw 'Cannot verify global active and waiting request metrics.' }

$run = Join-Path $PWD ('results\multiworker_isolation\' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
New-Item -ItemType Directory -Force -Path $run | Out-Null
Save-Json $health 'health-before.json'
Save-Json (Read-Gateway '/v1/models/arcspot-chat/availability') 'availability-before.json'
Save-Json ($secondaryProcess | Select-Object ProcessId, Name, CreationDate, CommandLine) 'stopped-process.json'
$metrics | Set-Content -LiteralPath (Join-Path $run 'metrics-before.prom') -Encoding UTF8

# Stop only the validated secondary listener. The gateway stays running.
if ((Get-PortOwner 9932) -ne $secondaryProcessId) {
    throw 'Secondary port changed owner. Fault injection cancelled.'
}
$stoppedAt = [DateTime]::UtcNow.ToString('o')
Write-Host "Stopping secondary backend PID $secondaryProcessId on port 9932."
Stop-Process -Id $secondaryProcessId -ErrorAction Stop

$timer = [Diagnostics.Stopwatch]::StartNew()
$timeline = @()
$isolated = $false
while ($timer.Elapsed.TotalSeconds -lt 30) {
    $health = Read-Gateway '/workers/health'
    $timeline += [ordered]@{
        observed_at_utc = [DateTime]::UtcNow.ToString('o')
        seconds_since_stop = $timer.Elapsed.TotalSeconds
        workers = $health.workers
    }
    $primary = $health.workers | Where-Object { $_.worker_id -eq 'llama-9931' }
    $secondary = $health.workers | Where-Object { $_.worker_id -eq 'llama-9932' }
    if ($primary.status -eq 'HEALTHY' -and $secondary.status -eq 'UNHEALTHY') {
        $isolated = $true
        break
    }
    Start-Sleep -Milliseconds 500
}
Save-Json ([ordered]@{ stop_requested_at_utc = $stoppedAt; observations = $timeline }) 'detection.json'
Save-Json $health 'health-isolated.json'
if (-not $isolated) {
    throw "Expected health isolation was not observed. Results: $run. Secondary backend remains stopped."
}
$availability = Read-Gateway '/v1/models/arcspot-chat/availability'
Save-Json $availability 'availability-isolated.json'
if ($availability.status -ne 'available' -or $availability.available_capacity -ne 2 -or
    @($availability.routable_workers).Count -ne 1 -or $availability.routable_workers[0] -ne 'llama-9931') {
    throw "Unexpected routing state after isolation. Results: $run. Secondary backend remains stopped."
}
$availability | ConvertTo-Json -Depth 6

$before = Read-Gateway '/workers/performance'
Save-Json $before 'performance-before-load.json'
$benchArgs = @(
    '--url', $gateway
    '--engine', 'llama_cpp'
    '--model', 'arcspot-chat'
    '--requests', '20'
    '--concurrency', '2'
    '--warmup', '0'
    '--max-tokens', '64'
    '--prompt-mode', 'unique'
    '--timeout', '120'
    '--hardware', 'GTX 1050 / Vulkan / secondary backend stopped'
    '--monitor-process', "gateway=$gatewayProcessId"
    '--monitor-process', "llama_9931=$primaryProcessId"
    '--output-dir', $run
)
& .\.venv\Scripts\python.exe .\scripts\benchmark.py @benchArgs
$benchmarkExit = $LASTEXITCODE
Start-Sleep -Seconds 1
$after = Read-Gateway '/workers/performance'
Save-Json $after 'performance-after-load.json'
Save-Json (Read-Gateway '/workers/health') 'health-after-load.json'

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
    $validReport = ($report.summary.requests_successful -eq 20 -and $report.summary.requests_failed -eq 0)
}
$mainDelta = $distribution | Where-Object { $_.Worker -eq 'llama-9931' }
$secondaryDelta = $distribution | Where-Object { $_.Worker -eq 'llama-9932' }
$passed = ($benchmarkExit -eq 0 -and $validReport -and
    $mainDelta.Attempts -eq 20 -and $mainDelta.Successful -eq 20 -and $mainDelta.Failed -eq 0 -and
    $secondaryDelta.Attempts -eq 0 -and $secondaryDelta.Successful -eq 0 -and $secondaryDelta.Failed -eq 0 -and
    (Get-PortOwner 8002) -eq $gatewayProcessId -and (Get-PortOwner 9931) -eq $primaryProcessId)
Save-Json ([ordered]@{
    passed = $passed
    benchmark_exit_code = $benchmarkExit
    scope = 'Streaming requests after health isolation; not an in-flight retry experiment.'
    observed_detection_seconds = $timeline[-1].seconds_since_stop
    distribution = $distribution
    secondary_backend_left_stopped = $true
}) 'isolation-result.json'
Write-Host "Isolation passed: $passed"
Write-Host "Results: $run"
Write-Host 'Secondary backend on port 9932 remains stopped for this experiment.'
if (-not $passed) { throw 'Isolation validation did not pass. Inspect the saved reports.' }
