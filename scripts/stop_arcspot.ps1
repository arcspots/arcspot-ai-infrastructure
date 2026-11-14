[CmdletBinding(SupportsShouldProcess = $true, ConfirmImpact = "High")]
param()

$ErrorActionPreference = "Stop"

$Services = @(
    @{
        Name = "Grafana"
        Port = 3000
        Pattern = '(?i)grafana\.exe.*server.*--homepath.*grafana-13\.3\.1'
    },
    @{
        Name = "Prometheus"
        Port = 9090
        Pattern = '(?i)prometheus\.exe.*--config\.file=.*observability\\prometheus\.yml'
    },
    @{
        Name = "Gateway"
        Port = 8001
        Pattern = '(?i)uvicorn\s+app\.main:app.*--port\s+8001'
    },
    @{
        Name = "llama.cpp"
        Port = 9931
        Pattern = '(?i)llama(\.exe)?.*serve.*Qwen/Qwen2\.5-0\.5B-Instruct-GGUF:Q4_K_M'
    }
)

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

foreach ($service in $Services) {
    $name = $service.Name
    $port = $service.Port

    Write-Host "`n========== $name ==========" -ForegroundColor Cyan

    $owner = Get-PortOwner -Port $port

    if (-not $owner) {
        Write-Host "Ja esta parado: porta $port livre." -ForegroundColor DarkGray
        continue
    }

    $process = Get-CimInstance Win32_Process `
        -Filter "ProcessId = $owner" `
        -ErrorAction SilentlyContinue

    if (-not $process) {
        Write-Warning "Processo PID $owner nao encontrado. Ignorando."
        continue
    }

    if ($process.CommandLine -notmatch $service.Pattern) {
        Write-Warning "PID $owner nao corresponde ao ARCSPOT. Processo preservado."
        continue
    }

    Write-Host "Processo ARCSPOT identificado: PID $owner" -ForegroundColor Yellow

    if ($PSCmdlet.ShouldProcess(
        "$name PID $owner",
        "Encerrar processo e seus processos filhos"
    )) {
        & taskkill.exe /PID $owner /T /F | Out-Host

        if ($LASTEXITCODE -ne 0) {
            throw "Falha ao encerrar $name (PID $owner)."
        }

        $timeout = [Diagnostics.Stopwatch]::StartNew()

        while ($timeout.Elapsed.TotalSeconds -lt 15) {
            if (-not (Get-PortOwner -Port $port)) {
                break
            }

            Start-Sleep -Milliseconds 500
        }

        if (Get-PortOwner -Port $port) {
            throw "A porta $port continua ocupada apos encerrar $name."
        }

        Write-Host "$name encerrado com sucesso." -ForegroundColor Green
    }
}

Write-Host "`n========== RESUMO ==========" -ForegroundColor Cyan

foreach ($service in $Services) {
    $owner = Get-PortOwner -Port $service.Port

    if ($owner) {
        Write-Host "$($service.Name): porta $($service.Port) ocupada (PID $owner)." -ForegroundColor Yellow
    }
    else {
        Write-Host "$($service.Name): parado." -ForegroundColor Green
    }
}

Write-Host "`nROTINA DE ENCERRAMENTO CONCLUIDA." -ForegroundColor Green
