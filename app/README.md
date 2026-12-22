# ARCSPOT gateway

[`main.py`](main.py) defines the FastAPI endpoints and application lifecycle.
[`chat/`](chat/) contains the chat completion pipeline, independent of FastAPI.
[`api_keys.py`](api_keys.py) authenticates clients when API keys are configured, and [`token_quota.py`](token_quota.py) enforces their daily token limits.
[`coordination.py`](coordination.py) optionally shares client limits between gateways through Redis.
[`orchestration.py`](orchestration.py) selects a worker for each inference request.
[`providers/`](providers/) contains the backend integrations.

See the [project README](../README.md) for setup, architecture and validation results.
