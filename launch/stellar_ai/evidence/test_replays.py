"""Run the stand-alone replay checks as part of the portable launcher tests."""
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("name", ["attribution", "discovery", "evidence", "outcomes", "solver"])
def test_offline_replay(name):
    script = Path(__file__).with_name(f"test_{name}.py")
    subprocess.run([sys.executable, str(script)], check=True, timeout=90)
