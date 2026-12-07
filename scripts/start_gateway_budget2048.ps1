$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$env:ARCSPOT_PROVIDER = "llama_cpp"
$env:ARCSPOT_MAX_CONCURRENCY = "4"
$env:ARCSPOT_WORKERS_JSON = '[{"worker_id":"llama_cpp-local","provider":"llama_cpp","max_concurrency":4,"token_capacity":2048,"provider_options":{"base_url":"http://127.0.0.1:9931/v1","model":"Qwen2.5-0.5B-Instruct","stream_include_usage":true}}]'

& "$ProjectRoot\.venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8002
