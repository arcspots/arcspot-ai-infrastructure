$ErrorActionPreference = "Stop"

$Project = Split-Path -Parent $PSScriptRoot
$LogDir = Join-Path $Project "logs\services"

$Ports = @{
    Gateway = 8001
    Llama = 9931
    Prometheus = 9090
    Grafana = 3000
}

function Get-PortOwner {
    param([int]$Port)

    $connection = Get-NetTCPConnection `
        -LocalPort $Port `
        -State Listen `
        -ErrorAction SilentlyContinue |
        Select-Object -First 1

    if ($connection) {
        return [int]$connection.OwningProcess
    }

    return $null
}

function Wait-Port {
    param(
        [int]$Port,
        [string]$Name,
        [int]$Timeout = 45
    )

    $timer = [Diagnostics.Stopwatch]::StartNew()

    while ($timer.Elapsed.TotalSeconds -lt $Timeout) {
        if (Get-PortOwner -Port $Port) {
            Write-Host "${Name}: port $Port is listening." -ForegroundColor Green
            return
        }

        Start-Sleep -Seconds 1
    }

    throw "$Name did not start on port $Port within the timeout."
}

function Start-ServiceIfMissing {
    param(
        [string]$Name,
        [int]$Port,
        [string]$FilePath,
        [string[]]$Arguments,
        [string]$WorkingDirectory
    )

    $owner = Get-PortOwner -Port $Port

    if ($owner) {
        Write-Host "$Name is already running (PID $owner)." -ForegroundColor Green
        return
    }

    Write-Host "Starting $Name..." -ForegroundColor Cyan

    $safeName = $Name.ToLower()
    $stdout = Join-Path $LogDir "$safeName.out.log"
    $stderr = Join-Path $LogDir "$safeName.err.log"

    Start-Process `
        -FilePath $FilePath `
        -ArgumentList $Arguments `
        -WorkingDirectory $WorkingDirectory `
        -WindowStyle Hidden `
        -RedirectStandardOutput $stdout `
        -RedirectStandardError $stderr | Out-Null

    Wait-Port -Port $Port -Name $Name
}

function Test-Endpoint {
    param(
        [string]$Name,
        [string]$Url
    )

    try {
        $response = Invoke-WebRequest `
            -Uri $Url `
            -UseBasicParsing `
            -TimeoutSec 5

        if ($response.StatusCode -ge 200 -and $response.StatusCode -lt 300) {
            Write-Host "${Name}: HEALTHY" -ForegroundColor Green
            return
        }
    }
    catch {
        throw "$Name failed its health check: $($_.Exception.Message)"
    }

    throw "$Name returned an unexpected HTTP status."
}

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$Python = Join-Path $Project ".venv\Scripts\python.exe"
$Llama = (Get-Command "llama.exe" -ErrorAction Stop).Source

$PrometheusDir = Join-Path $Project "tools\prometheus\prometheus-3.16.0.windows-amd64"
$Prometheus = Join-Path $PrometheusDir "prometheus.exe"
$PromConfig = Join-Path $Project "observability\prometheus.yml"
$PromData = Join-Path $Project "data\prometheus"

$GrafanaHome = Join-Path $Project "tools\grafana\grafana-13.3.1"
$Grafana = Join-Path $GrafanaHome "bin\grafana.exe"

foreach ($path in @($Python, $Llama, $Prometheus, $PromConfig, $Grafana)) {
    if (-not (Test-Path $path)) {
        throw "Required file not found: $path"
    }
}

Write-Host "`n========== VALIDATING PROMETHEUS ==========" -ForegroundColor Cyan

& (Join-Path $PrometheusDir "promtool.exe") check config $PromConfig

if ($LASTEXITCODE -ne 0) {
    throw "Invalid Prometheus configuration."
}

New-Item -ItemType Directory -Force -Path $PromData | Out-Null

Write-Host "`n========== STARTING ARCSPOT ==========" -ForegroundColor Cyan

Start-ServiceIfMissing `
    -Name "llama.cpp" `
    -Port 9931 `
    -FilePath $Llama `
    -Arguments @(
        "serve", "-hf", "Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M",
        "--device", "Vulkan0", "--gpu-layers", "99",
        "--threads", "4",
        "--ctx-size", "2048",
        "--predict", "128",
        "--host", "127.0.0.1",
        "--port", "9931",
        "--metrics"
    ) `
    -WorkingDirectory $Project

Start-ServiceIfMissing `
    -Name "Gateway" `
    -Port 8001 `
    -FilePath $Python `
    -Arguments @("-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8001") `
    -WorkingDirectory $Project

Start-ServiceIfMissing `
    -Name "Prometheus" `
    -Port 9090 `
    -FilePath $Prometheus `
    -Arguments @(
        "--config.file=`"$PromConfig`"",
        "--storage.tsdb.path=`"$PromData`"",
        "--web.listen-address=127.0.0.1:9090",
        "--config.auto-reload",
        "--config.auto-reload-interval=30s"
    ) `
    -WorkingDirectory $PrometheusDir

$env:GF_SERVER_HTTP_ADDR = "127.0.0.1"
# Resolves ${ARCSPOT_HOME} in the Grafana dashboard provisioning files.
$env:ARCSPOT_HOME = $Project

Start-ServiceIfMissing `
    -Name "Grafana" `
    -Port 3000 `
    -FilePath $Grafana `
    -Arguments @("server", "--homepath", "`"$GrafanaHome`"") `
    -WorkingDirectory $GrafanaHome

Write-Host "`n========== HEALTH CHECKS ==========" -ForegroundColor Cyan

Test-Endpoint -Name "Gateway" -Url "http://127.0.0.1:8001/health"
Test-Endpoint -Name "Prometheus" -Url "http://127.0.0.1:9090/-/healthy"
Test-Endpoint -Name "Grafana" -Url "http://127.0.0.1:3000/api/health"

Write-Host "`n========== PROMETHEUS TARGETS ==========" -ForegroundColor Cyan

$targets = Invoke-RestMethod "http://127.0.0.1:9090/api/v1/targets"

$targets.data.activeTargets |
    Select-Object @{N="Job";E={$_.labels.job}}, Health, ScrapeUrl |
    Format-Table -AutoSize

Write-Host "`nARCSPOT STARTED AND VALIDATED." -ForegroundColor Green
