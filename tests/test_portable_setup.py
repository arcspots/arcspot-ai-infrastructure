import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GRAFANA_ROOTS = [
    (ROOT / "observability/grafana", "dashboards"),
    (ROOT / "monitoring/grafana", "provisioned"),
]


def _read(path):
    return path.read_text(encoding="utf-8-sig")


def _datasource_refs(node):
    if isinstance(node, dict):
        if "datasource" in node:
            yield node["datasource"]
        for value in node.values():
            yield from _datasource_refs(value)
    elif isinstance(node, list):
        for value in node:
            yield from _datasource_refs(value)


def test_setup_files_have_no_absolute_windows_paths():
    files = [
        path
        for folder in ("scripts", "observability", "monitoring")
        for path in (ROOT / folder).rglob("*")
        if path.suffix in {".ps1", ".yml", ".json"}
        and "data" not in path.relative_to(ROOT).parts
    ]
    assert files

    offenders = [
        str(path.relative_to(ROOT))
        for path in files
        if re.search(r"(?<![A-Za-z])[A-Za-z]:[\\/](?!/)", _read(path))
    ]
    assert offenders == []


@pytest.mark.parametrize(("grafana", "dashboards"), GRAFANA_ROOTS)
def test_provider_path_resolves_inside_the_repository(grafana, dashboards):
    provider = _read(grafana / "provisioning/dashboards/arcspot.yml")
    path = re.search(r'^\s+path:\s*"?([^"\r\n]+)', provider, re.M).group(1)

    assert path.startswith("${ARCSPOT_HOME}/")
    resolved = Path(path.replace("${ARCSPOT_HOME}", str(ROOT)))
    assert resolved == grafana / dashboards
    assert list(resolved.glob("*.json"))


@pytest.mark.parametrize(("grafana", "dashboards"), GRAFANA_ROOTS)
def test_dashboards_use_the_provisioned_datasource(grafana, dashboards):
    config = _read(grafana / "provisioning/datasources/prometheus.yml")
    uid = re.search(r"^\s+uid:\s*(\S+)", config, re.M).group(1)

    for path in (grafana / dashboards).glob("*.json"):
        # Grafana refuses to load dashboard JSON that starts with a UTF-8 BOM.
        assert not path.read_bytes().startswith(b"\xef\xbb\xbf"), path.name
        refs = list(_datasource_refs(json.loads(_read(path))))
        assert refs
        assert {ref.get("uid") for ref in refs} == {uid}, path.name
