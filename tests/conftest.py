import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# The project scripts live under src/ and are not installed as a package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from device.adb import AdbClient


@pytest.fixture
def fake_run():
    """Mock subprocess.run so no test ever talks to a real phone."""
    with patch("device.adb.subprocess.run", autospec=False) as mock:
        mock.return_value = MagicMock(returncode=0, stdout="", stderr="")
        yield mock


@pytest.fixture
def client(fake_run) -> AdbClient:
    return AdbClient(adb_path="adb", timeout=5)
