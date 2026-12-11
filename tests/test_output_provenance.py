"""Tests for the provenance file written beside a supplementary output."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from pcc_analysis._provenance import write_output_provenance
from pcc_analysis.config import load_config
from pcc_analysis.data_processing import orchestrator


def test_the_record_sits_beside_the_output_under_its_name(tmp_path: Path) -> None:
    output = tmp_path / "evalue.json"
    output.write_text("{}")

    written = write_output_provenance(output)

    assert written is not None
    assert written == tmp_path / "evalue.provenance.json"
    record = json.loads(written.read_text())
    assert {"git", "packages", "platform"} <= set(record)


def test_two_outputs_in_one_directory_keep_separate_records(tmp_path: Path) -> None:
    first = write_output_provenance(tmp_path / "a.json")
    second = write_output_provenance(tmp_path / "b.json")

    assert first != second
    assert first is not None
    assert second is not None
    assert first.exists()
    assert second.exists()


def test_a_failed_processor_fails_the_data_step(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One failing processor must not let the step report success."""

    def boom(*_args: object, **_kwargs: object) -> Path:
        raise ValueError("broken export")

    monkeypatch.setattr(orchestrator, "process_demographics", boom)

    def processed_dir(*_args: object, **_kwargs: object) -> Path:
        return tmp_path

    monkeypatch.setattr(orchestrator, "get_processed_dir", processed_dir)

    # An explicit configuration: a fresh checkout has no config.toml to load.
    def no_export(*_args: object, **_kwargs: object) -> pd.DataFrame:
        return pd.DataFrame()

    # The step must fail on the processor, not on the absent data export.
    monkeypatch.setattr(orchestrator, "_load_nako_csv", no_export)

    example = Path(__file__).resolve().parent.parent / "config.toml.example"
    config = load_config(example)

    with pytest.raises(RuntimeError, match="demographics"):
        orchestrator.process_all(config=config, only=["demographics"])
