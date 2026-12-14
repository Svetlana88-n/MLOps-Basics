import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest


@pytest.mark.e2e
def test_generate_script(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    script = Path(__file__).resolve().parents[1] / "scripts" / "generate.py"

    result = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, f"stderr: {result.stderr}"

    raw = tmp_path / "data" / "raw.csv"
    assert raw.exists()
    data = pd.read_csv(raw)
    assert data.shape == (1000, 5)