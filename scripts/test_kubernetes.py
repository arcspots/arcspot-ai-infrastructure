"""Checks the Kubernetes deployment on a local test cluster.

Expects the manifests in deploy/kubernetes to be applied. Uses only the
standard library and kubectl:

    python scripts/test_kubernetes.py --context kind-arcspot

It restarts the gateways, stops Redis for a moment and creates a temporary
Secret, so do not point it at a cluster that serves real clients.
"""

import argparse
import hashlib
import json
import secrets
import subprocess
import sys
import threading
import time

NAMESPACE = "arcspot"
GATEWAY = "deployment/arcspot-gateway"
REDIS = "statefulset/arcspot-redis"
SECRET = "arcspot-gateway"
CLIENT = "arcspot-smoke-client"
SERVICE_URL = "http://arcspot-gateway:8000"
SHARED_LIMIT = 6

# Runs inside the cluster, so requests go through the Service like those of a
# real client. Reads one JSON job from its arguments and prints a JSON result.
CLIENT_CODE = r"""
import json, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

job = json.loads(sys.argv[1])

def chat(url, stream=False):
    headers = {"Content-Type": "application/json", "Connection": "close"}
    if job.get("key"):
        headers["Authorization"] = "Bearer " + job["key"]
    body = {"model": "mock", "stream": stream, "max_tokens": 24,
            "messages": [{"role": "user", "content": "hello from kubernetes"}]}
    request = urllib.request.Request(
        url + "/v1/chat/completions", json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            text = response.read().decode()
            if stream:
                complete = text.rstrip().endswith("data: [DONE]")
                return response.status if complete and '"error"' not in text else "cut stream"
            return response.status if json.loads(text)["choices"] else "no choices"
    except urllib.error.HTTPError as error:
        return error.code
    except Exception as error:
        return repr(error)

if job["do"] == "each":
    result = [chat(url, stream) for url in job["urls"] for stream in job["streams"]]
elif job["do"] == "metric":
    result = []
    for url in job["urls"]:
        text = urllib.request.urlopen(url + "/metrics", timeout=5).read().decode()
        result += [float(line.split()[1]) for line in text.splitlines()
                   if line.startswith(job["name"] + " ")]
else:
    end = time.monotonic() + job["seconds"]

    def loop(_):
        statuses = []
        while time.monotonic() < end:
            statuses.append(chat(job["urls"][0], stream=len(statuses) % 2 == 0))
        return statuses

    # Four clients: the slots of the two gateways together.
    with ThreadPoolExecutor(4) as pool:
        result = sum(pool.map(loop, range(4)), [])

print(json.dumps(result))
"""

CLIENT_POD = {
    "apiVersion": "v1",
    "kind": "Pod",
    "metadata": {"name": CLIENT, "namespace": NAMESPACE},
    "spec": {
        "restartPolicy": "Never",
        "terminationGracePeriodSeconds": 0,
        "automountServiceAccountToken": False,
        "securityContext": {
            "runAsNonRoot": True,
            "runAsUser": 10001,
            "seccompProfile": {"type": "RuntimeDefault"},
        },
        "containers": [
            {
                "name": "client",
                "command": ["sleep", "900"],
                "securityContext": {
                    "allowPrivilegeEscalation": False,
                    "capabilities": {"drop": ["ALL"]},
                },
            }
        ],
    },
}


class Cluster:
    def __init__(self, context: str):
        self._base = ["kubectl", "--context", context, "--namespace", NAMESPACE]

    def run(self, *args: str, stdin: str | None = None) -> str:
        result = subprocess.run(
            [*self._base, *args], input=stdin, capture_output=True, text=True
        )
        if result.returncode != 0:
            raise RuntimeError(f"kubectl {args[0]} failed: {result.stderr.strip()}")
        return result.stdout

    def json(self, *args: str):
        return json.loads(self.run(*args, "--output", "json"))

    def client(self, **job) -> list:
        return json.loads(
            self.run("exec", CLIENT, "--", "python", "-c", CLIENT_CODE, json.dumps(job))
        )

    def wait(self, target: str) -> None:
        self.run("rollout", "status", target, "--timeout=120s")

    def restart_gateways(self) -> None:
        self.run("rollout", "restart", GATEWAY)
        self.wait(GATEWAY)

    def gateway_urls(self) -> list[str]:
        """Addresses of the current pods, without those that are shutting down."""
        pods = self.json(
            "get", "pods", "--selector", "app.kubernetes.io/name=arcspot-gateway"
        )["items"]
        return [
            f"http://{pod['status']['podIP']}:8000"
            for pod in pods
            if "deletionTimestamp" not in pod["metadata"]
        ]


def check(name: str, passed: bool, detail) -> None:
    print(f"{'PASS' if passed else 'FAIL'}  {name}: {detail}", flush=True)
    if not passed:
        raise SystemExit(1)


def api_key(key_id: str, capacity: int) -> tuple[str, dict]:
    key = secrets.token_urlsafe(32)
    return key, {
        "id": key_id,
        "key_sha256": hashlib.sha256(key.encode()).hexdigest(),
        "rate_limit_capacity": capacity,
        # Practically no refill during the test.
        "rate_limit_refill_rate": 0.0001,
    }


def run_checks(cluster: Cluster) -> None:
    statuses = cluster.client(do="each", urls=[SERVICE_URL], streams=[False, True])
    check("JSON and streaming through the Service", statuses == [200, 200], statuses)

    # New ids on every run, because Redis remembers the used limits.
    run = secrets.token_hex(4)
    limited_key, limited = api_key(f"smoke-limited-{run}", SHARED_LIMIT)
    traffic_key, traffic = api_key(f"smoke-traffic-{run}", 10_000)
    cluster.run(
        "create", "secret", "generic", SECRET,
        f"--from-literal=api-keys-json={json.dumps([limited, traffic])}",
    )
    cluster.restart_gateways()

    # Direct addresses: for a moment the Service can still reach a gateway that
    # is shutting down and has no keys.
    urls = cluster.gateway_urls()
    check("Two gateways are running", len(urls) == 2, len(urls))
    statuses = cluster.client(do="each", urls=urls, streams=[False])
    check("Keys from the Secret are required", statuses == [401, 401], statuses)

    statuses = cluster.client(
        do="each", urls=urls * SHARED_LIMIT, streams=[False], key=limited_key
    )
    check(
        f"Both gateways share one limit of {SHARED_LIMIT} requests",
        statuses == [200] * SHARED_LIMIT + [429] * SHARED_LIMIT,
        statuses,
    )

    before = set(urls)
    results: list = []
    traffic_job = threading.Thread(
        target=lambda: results.extend(
            cluster.client(do="loop", urls=[SERVICE_URL], seconds=30, key=traffic_key)
        )
    )
    traffic_job.start()
    time.sleep(2)
    started = time.monotonic()
    cluster.restart_gateways()
    took = time.monotonic() - started
    traffic_job.join()
    failed = [status for status in results if status != 200]
    check(
        "A rolling restart loses no request",
        len(results) > 20
        and not failed
        and took < 25
        and not before & set(cluster.gateway_urls()),
        f"{len(results)} requests, {len(failed)} failed {failed[:3]}, restart took {took:.0f} s",
    )

    cluster.run("scale", REDIS, "--replicas=0")
    cluster.run("wait", "--for=delete", "pod/arcspot-redis-0", "--timeout=60s")
    urls = cluster.gateway_urls()
    statuses = cluster.client(
        do="each", urls=urls, streams=[False, True], key=traffic_key
    )
    degraded = cluster.client(
        do="metric", urls=urls, name="arcspot_coordination_degraded"
    )
    check(
        "Gateways keep serving without Redis",
        statuses == [200] * 4 and degraded == [1.0, 1.0],
        f"{statuses}, degraded metric {degraded}",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--context", required=True, help="kubectl context of the test cluster")
    cluster = Cluster(parser.parse_args().context)

    if cluster.run("get", "secret", SECRET, "--ignore-not-found"):
        print(f"The Secret {SECRET} exists. Delete it first: this test replaces it.")
        return 2

    cluster.wait(REDIS)
    cluster.wait(GATEWAY)
    # The client runs the image that the gateways run.
    CLIENT_POD["spec"]["containers"][0]["image"] = cluster.json("get", GATEWAY)[
        "spec"]["template"]["spec"]["containers"][0]["image"]

    try:
        cluster.run("apply", "--filename=-", stdin=json.dumps(CLIENT_POD))
        cluster.run("wait", "--for=condition=Ready", f"pod/{CLIENT}", "--timeout=60s")
        run_checks(cluster)
    finally:
        cluster.run("delete", "pod", CLIENT, "--ignore-not-found")
        cluster.run("delete", "secret", SECRET, "--ignore-not-found")
        cluster.run("scale", REDIS, "--replicas=1")
        cluster.restart_gateways()

    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
