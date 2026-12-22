"""Published benchmark data must be free of local paths and support the README."""
import json
import re
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "benchmarks"
RAW_FILES = sorted(
    path for path in EVIDENCE.rglob("*") if path.is_file() and path.suffix != ".md"
)
LOCAL_PATH = re.compile(
    r"(?<![A-Za-z])[A-Za-z]:(?:\\|/(?!/))|\\\\[A-Za-z0-9]|/(?:home|Users)/",
)


@pytest.mark.parametrize(
    "text",
    [r"Z:\\project", "C:/Users/someone", r"\\\\host\\share", "/home/someone/x"],
)
def test_local_path_pattern_finds_paths(text):
    assert LOCAL_PATH.search(text)


def test_local_path_pattern_allows_urls():
    assert not LOCAL_PATH.search("http://127.0.0.1:8000/v1/models")


def test_raw_files_have_no_local_paths():
    assert RAW_FILES
    offenders = [
        path.relative_to(ROOT).as_posix()
        for path in RAW_FILES
        if LOCAL_PATH.search(path.read_text(encoding="utf-8-sig"))
    ]
    assert offenders == []


def test_raw_files_are_listed_in_the_index():
    index = (EVIDENCE / "README.md").read_text(encoding="utf-8")
    missing = [
        path.relative_to(EVIDENCE).as_posix()
        for path in RAW_FILES
        if path.relative_to(EVIDENCE).as_posix() not in index
    ]
    assert missing == []


def test_overload_run_supports_the_readme_numbers():
    report = json.loads(
        (EVIDENCE / "mock-overload/overload_c20.json").read_text(encoding="utf-8")
    )
    outcomes = Counter(request["http_status"] for request in report["requests"])

    assert outcomes == {200: 14, 503: 6}
    assert report["summary"]["requests_successful"] == 14
    assert report["summary"]["requests_failed"] == 6
