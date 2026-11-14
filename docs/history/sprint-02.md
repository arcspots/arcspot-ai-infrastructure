# ARCSPOT AI Infrastructure — Sprint 02

## O que mudou

- Adicionado `LlamaCppProvider`, adapter assíncrono para a API OpenAI-compatible do llama.cpp.
- Seleção de provider por `ARCSPOT_PROVIDER`: `mock` ou `llama_cpp`.
- Streaming SSE encaminhado pelo gateway.
- Respostas não-streaming preservam `usage` e `finish_reason` reportados pelo llama.cpp.
- Métricas separam tokens reportados de fragmentos de streaming.
- O MockProvider continua disponível para testes sem modelo.

## Configuração

Copie `.env.example` para `.env` se quiser manter a configuração documentada. O projeto lê as variáveis do ambiente do processo; para carregar `.env` automaticamente, instale e configure `python-dotenv` em uma etapa posterior. Nesta sprint, configure-as no PowerShell.

## Executar no Windows

Terminal 1 — llama.cpp:
```powershell
llama serve -hf Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M --device none --threads 4 --ctx-size 2048 --predict 128 --host 127.0.0.1 --port 9931 --metrics
```

Terminal 2 — gateway:
```powershell
cd Z:\\arcspot_ai_infrastructure
.\\.venv\\Scripts\\Activate.ps1
$env:ARCSPOT_PROVIDER = "llama_cpp"
$env:LLAMA_CPP_BASE_URL = "http://127.0.0.1:9931/v1"
$env:LLAMA_CPP_MODEL = "Qwen2.5-0.5B-Instruct"
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

## Testes

```powershell
python -m pytest -v
```

Os testes usam o MockProvider e não precisam do servidor llama.cpp ativo.

## Teste de inferência pelo gateway

```powershell
$body = @{
    model = "arcspot-qwen"
    messages = @(
        @{ role = "user"; content = "Explique inferencia distribuida de LLMs em tres frases." }
    )
    temperature = 0.2
    max_tokens = 100
} | ConvertTo-Json -Depth 6

$utf8 = [System.Text.Encoding]::UTF8.GetBytes($body)

Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/v1/chat/completions" `
    -Method Post `
    -ContentType "application/json; charset=utf-8" `
    -Body $utf8
```

## Teste de streaming

```powershell
$body = @{
    model = "arcspot-qwen"
    messages = @(
        @{ role = "user"; content = "Describe how an inference gateway works." }
    )
    stream = $true
    temperature = 0.2
    max_tokens = 80
} | ConvertTo-Json -Depth 6

$utf8 = [System.Text.Encoding]::UTF8.GetBytes($body)

Invoke-WebRequest `
    -Uri "http://127.0.0.1:8000/v1/chat/completions" `
    -Method Post `
    -ContentType "application/json; charset=utf-8" `
    -Body $utf8
```

## Métricas e interpretação

- `arcspot_generation_tokens_total`: tokens informados pelo provider em respostas não-streaming.
- `arcspot_stream_chunks_total`: fragmentos de conteúdo recebidos durante streaming; não equivalem necessariamente a tokens.
- TTFT e inter-token latency serão medidos no benchmark de streaming da próxima etapa.

O projeto valida a integração de software com um modelo local. Não representa, por si só, experiência de produção com clusters distribuídos ou GPU.
