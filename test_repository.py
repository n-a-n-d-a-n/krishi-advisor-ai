"""Check the entire Git index, including databases unchanged in this commit."""
from pathlib import Path
import subprocess

import pytest


def test_runtime_databases_are_untracked():
    root = Path(__file__).resolve().parent
    if not (root / ".git").exists():
        pytest.skip("Source archive without a Git index")
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "*.db", "*.db-*", "*.sqlite*"], cwd=root
    )
    assert not tracked, "Keep runtime databases outside version control"
