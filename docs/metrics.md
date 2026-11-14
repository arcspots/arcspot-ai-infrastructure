# ARCSPOT AI Infrastructure — atualização de métricas

Este pacote contém substituições para:

- `app/main.py`
- `app/providers/llama_cpp.py`

## Instalação

Faça uma cópia de segurança dos dois arquivos atuais e substitua-os pelos arquivos deste pacote, mantendo a estrutura de diretórios.

## Novas métricas

- `arcspot_time_to_first_chunk_seconds`: tempo até o primeiro fragmento de conteúdo.
- `arcspot_stream_chunk_interarrival_seconds`: intervalo entre fragmentos consecutivos; não representa latência entre tokens.
- `arcspot_generation_duration_seconds`: duração após o primeiro fragmento até o encerramento do stream, ou timing de geração reportado pelo llama.cpp em chamadas não-streaming.
- `arcspot_generation_tokens_per_second`: tokens reportados pelo provider divididos pela duração de geração, quando ambos existem.
- `arcspot_generation_tokens_total`: tokens de conclusão reportados pelo provider. Uso sintético do MockProvider é excluído.

As métricas anteriores de requisições, duração total, tokens reportados e fragmentos continuam disponíveis.

## Uso de usage no streaming

O suporte a `stream_options: {"include_usage": true}` depende da versão/build do servidor compatível com OpenAI. Por segurança, está desativado por padrão. Depois de confirmar que seu `llama.cpp` aceita essa opção e retorna `usage` no evento final, habilite na mesma sessão PowerShell:

```powershell
$env:LLAMA_CPP_STREAM_INCLUDE_USAGE = "true"
```

Sem esse metadado, o sistema mede TTFT, intervalos entre fragmentos e duração do stream, mas não inventa contagem de tokens nem tokens/s para streaming.

## Executar

Com o ambiente virtual ativado:

```powershell
$env:ARCSPOT_PROVIDER = "llama_cpp"
$env:LLAMA_CPP_BASE_URL = "http://127.0.0.1:9931/v1"
$env:LLAMA_CPP_MODEL = "Qwen2.5-0.5B-Instruct"
python -m pytest -v
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Consulte `http://127.0.0.1:8000/metrics` após chamadas de chat.

## Observações importantes

- O histograma de chunk inter-arrival mede fragmentos SSE de texto, não tokens individuais.
- O TTFT é medido no Gateway desde o início do tratamento da requisição até o primeiro fragmento não vazio.
- Em streaming, um erro ocorrido depois do início da resposta não pode alterar o status HTTP já enviado. Por isso a métrica usa `status="stream_error"` para esse caso.
- `arcspot_generation_duration_seconds` para streaming começa no primeiro fragmento; não inclui o tempo de prefill antes do primeiro fragmento.
- A duração não-streaming usa `timings.predicted_ms` quando o servidor o fornece. Não se usa a duração total HTTP como se fosse duração pura de geração.
