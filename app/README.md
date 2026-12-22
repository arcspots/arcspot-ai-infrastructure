# ARCSPOT gateway

[`main.py`](main.py) defines the FastAPI endpoints and application lifecycle.
[`chat/`](chat/) contains the chat completion pipeline, independent of FastAPI.
[`orchestration.py`](orchestration.py) selects a worker for each inference request.
[`providers/`](providers/) contains the backend integrations.

See the [project README](../README.md) for setup, architecture and validation results.
