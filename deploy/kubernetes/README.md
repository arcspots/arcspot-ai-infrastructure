# ARCSPOT on Kubernetes

Two gateways with the mock provider behind one Service, and a Redis that shares their client limits.
No model, GPU or cloud account is needed.

```mermaid
flowchart LR
    client(["Client"]) --> svc["Service<br/>arcspot-gateway:8000"]
    svc --> a["gateway pod<br/>mock worker"]
    svc --> b["gateway pod<br/>mock worker"]
    a --> redis[("Redis<br/>client limits")]
    b --> redis
```

## Run it on your machine

You need Docker, [kind](https://kind.sigs.k8s.io/docs/user/quick-start/#installation) and
[kubectl](https://kubernetes.io/docs/tasks/tools/). From the root of the repository:

```bash
docker build -t arcspot-gateway:local .
kind create cluster --name arcspot
kind load docker-image arcspot-gateway:local --name arcspot
kubectl apply -k deploy/kubernetes
kubectl -n arcspot rollout status deployment/arcspot-gateway
```

Open a tunnel to the gateway and leave it running:

```bash
kubectl -n arcspot port-forward service/arcspot-gateway 8000:8000
```

In another terminal:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "mock", "messages": [{"role": "user", "content": "Hello"}]}'
```

`port-forward` connects to one pod only and breaks when that pod is replaced. Clients inside the cluster use
`http://arcspot-gateway.arcspot:8000`, which balances connections between the gateways.

Delete everything with `kind delete cluster --name arcspot`.

The manifests need Kubernetes 1.30 or later, because the shutdown delay uses the `sleep` hook.

## Configure it

| What | How |
|---|---|
| Gateway settings | Edit the values in [`kustomization.yaml`](kustomization.yaml) and apply again. The gateways restart by themselves. |
| API keys and admin token | Create the Secret below, then restart the gateways |
| Number of gateways | `replicas` in [`gateway.yaml`](gateway.yaml) |
| Image from a registry | `newName` and `newTag` under `images` in [`kustomization.yaml`](kustomization.yaml) |

The gateway is open until API keys are set, so the Service is reachable only from inside the cluster. Set keys
before you expose it. Create entries with `python scripts/generate_api_key.py team-a`, save the JSON list as
`api-keys.json` outside the repository, and run:

```bash
kubectl -n arcspot create secret generic arcspot-gateway --from-file=api-keys-json=api-keys.json
kubectl -n arcspot rollout restart deployment/arcspot-gateway
```

An `admin-token` entry in the same Secret sets `ARCSPOT_ADMIN_TOKEN`. Workers registered through the admin API are
known only to the pod that received the request.

## How it behaves

- **Limits:** request rate and daily tokens are shared. `ARCSPOT_MAX_CONCURRENCY` and `ARCSPOT_MAX_QUEUE_SIZE`
  apply to each gateway, so more replicas admit more requests. If several gateways use the same real model
  server, divide its slots between them.
- **Restarts:** a new gateway must be ready before an old one stops. The old one keeps serving for 5 seconds while
  the Service removes it, and then has up to 205 seconds to finish open requests.
- **Redis outage:** the gateways keep serving, each with its own limits, and set `arcspot_coordination_degraded` to 1.
  Pods stay ready.
- **Isolation:** all pods run without root, extra privileges or a service account token, on a read-only file system.
  A NetworkPolicy lets only the gateways reach Redis, if the cluster's network plugin enforces policies.

## Test it

```bash
python scripts/test_kubernetes.py --context kind-arcspot
```

The script sends requests through the Service and checks that:

1. JSON and streaming responses work.
2. Keys from the Secret are required.
3. Two gateways share one request limit.
4. No request fails while both gateways are replaced under load.
5. Requests still succeed while Redis is stopped.

It restarts the gateways and Redis, so use it only on a test cluster. CI runs it on a new kind cluster.

## Not covered

- Prometheus and Grafana. Every gateway pod serves `/metrics` on port 8000, and a scraper must read each pod
  separately. The [Docker Compose stack](../../README.md#run-the-whole-stack-with-docker-compose) includes both.
- Real models, GPU scheduling, Ingress, TLS and autoscaling.
- Clusters with several nodes. The manifests ask for gateways on different nodes, but only one node was tested.
