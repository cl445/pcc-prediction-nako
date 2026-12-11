"""Every script answers ``--help`` without starting its work.

A script that ignores its command line treats ``--help`` as a request to
run: the data-processing script once rewrote every parquet that way. Each
script therefore parses its arguments before doing anything, and this test
holds all of them to it.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
SCRIPTS = sorted(
    p
    for p in SCRIPTS_DIR.rglob("*.py")
    if p.name != "__init__.py" and not p.name.startswith("_")
)


@pytest.mark.parametrize(
    "script", SCRIPTS, ids=[str(p.relative_to(SCRIPTS_DIR)) for p in SCRIPTS]
)
def test_help_exits_before_running(script: Path, tmp_path: Path) -> None:
    result = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tmp_path,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "usage:" in result.stdout, result.stdout[:500]
    assert not any(tmp_path.iterdir()), "--help wrote files"


@pytest.mark.parametrize(
    "script", SCRIPTS, ids=[str(p.relative_to(SCRIPTS_DIR)) for p in SCRIPTS]
)
def test_unknown_option_is_rejected(script: Path, tmp_path: Path) -> None:
    result = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [sys.executable, str(script), "--no-such-option"],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tmp_path,
        check=False,
    )
    assert result.returncode == 2, (result.stdout[-500:], result.stderr[-1500:])
