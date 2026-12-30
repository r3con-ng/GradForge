import re
from pathlib import Path

import gradforge


def test_package_version_matches_pyproject():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    match = re.search(r'(?m)^version = "([^"]+)"$', pyproject.read_text())
    assert match is not None
    assert gradforge.__version__ == match.group(1)
