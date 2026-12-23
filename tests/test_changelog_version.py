"""The version the gateway reports must match the latest CHANGELOG entry."""

import re
from pathlib import Path

from app.main import app

CHANGELOG = Path(__file__).resolve().parents[1] / "CHANGELOG.md"


def test_app_version_matches_latest_changelog_entry():
    match = re.search(r"^## \[(\d+\.\d+\.\d+)\]", CHANGELOG.read_text(encoding="utf-8"), re.M)
    assert match, "CHANGELOG.md has no released version heading"
    assert app.version == match.group(1)
