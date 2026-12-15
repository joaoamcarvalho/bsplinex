import subprocess
import sys
from pathlib import Path

import pytest


PACKAGE_DIR = Path(__file__).parents[1] / "bsplinex"
PACKAGE_SCRIPTS = sorted(PACKAGE_DIR.glob("*.py"))


@pytest.mark.parametrize("script", PACKAGE_SCRIPTS, ids=lambda script: script.name)
def test_package_file_runs_directly(script: Path):
    subprocess.run(
        [sys.executable, str(script)],
        cwd=PACKAGE_DIR.parent,
        check=True,
        capture_output=True,
        text=True,
    )
