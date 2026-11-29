"""Tests for dataset registry CRUD, comment preservation, source probing, and delete guards."""

from __future__ import annotations

import asyncio
from http import HTTPStatus
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import HTTPException

from api.routes import gui_registry
from core import paths
from core.presets_schema import load_dataset_presets
from core.yaml_patcher import delete_mapping_entry, replace_top_scalar, upsert_mapping_entry
from services import source_prober


def test_yaml_patcher_preserves_comments(tmp_path: Path) -> None:
    """Upsert, delete, and top-scalar updates keep unrelated comments intact."""
    del tmp_path
    sample = (
        "---\n"
        "# Top comment\n"
        "version: '1.0'\n"
        "default_preset: alpha\n"
        "presets:\n"
        "  # Keep alpha comment\n"
        "  alpha:\n"
        "    name: alpha\n"
        "    title: Alpha\n"
    )
    updated = replace_top_scalar(sample, "default_preset", "beta")
    updated = upsert_mapping_entry(
        updated,
        "presets",
        "beta",
        {"name": "beta", "title": "Beta"},
    )
    assert "# Top comment" in updated
    assert "# Keep alpha comment" in updated
    assert "default_preset: beta" in updated
    assert "beta:" in updated

    removed = delete_mapping_entry(updated, "presets", "alpha")
    assert "alpha:" not in removed
    assert "beta:" in removed


def test_presets_schema_validates_repo_file() -> None:
    """The repository's presets.yaml passes DatasetPresetsConfig validation."""
    cfg = load_dataset_presets(paths.PRESETS_FILE)
    assert cfg.default_preset in cfg.presets


def test_dataset_validation_rejects_forex_without_pairs() -> None:
    """Forex datasets require pairs and timeframe_rungs."""
    req = gui_registry.DatasetMutationRequest(
        key="test_forex_bad",
        is_new=True,
        entry={
            "name": "TestForexBad",
            "dataset_type": "forex",
            "task": "forex",
            "acquisition_mode": "mt5_terminal",
            "canonical_format": "parquet",
        },
    )
    res = asyncio.run(gui_registry.validate_dataset_entry(req))
    assert res["valid"] is False
    msgs = " ".join(e["message"] for e in res["errors"])
    assert "pairs" in msgs


def test_delete_dataset_blocked_when_referenced_by_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deleting a dataset referenced in unified_models_v2.yaml raises 409 Conflict."""
    fake_yaml = tmp_path / "unified_data.yaml"
    fake_yaml.write_text(paths.UNIFIED_DATA.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(paths, "UNIFIED_DATA", fake_yaml)

    with patch.object(
        gui_registry,
        "_find_dependent_models",
        return_value=["nima_aesthetic_mobile"],
    ):
        with pytest.raises(HTTPException) as exc:
            asyncio.run(gui_registry.delete_dataset_entry("nima_aesthetic"))
        assert exc.value.status_code == HTTPStatus.CONFLICT
        assert "nima_aesthetic_mobile" in exc.value.detail


def test_delete_default_preset_blocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deleting the active default_preset raises 409 Conflict."""
    fake_presets = tmp_path / "presets.yaml"
    fake_presets.write_text(paths.PRESETS_FILE.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(paths, "PRESETS_FILE", fake_presets)

    cfg = load_dataset_presets(fake_presets)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(gui_registry.delete_dataset_preset(cfg.default_preset))
    assert exc.value.status_code == HTTPStatus.CONFLICT


def test_source_prober_dispatches_schemes_and_rejects_abs_paths() -> None:
    """Relative path governance blocks absolute paths and schemes dispatch cleanly."""
    abs_res = source_prober.probe_source_ref("/etc/passwd")
    assert abs_res.accessible is False
    assert abs_res.status == "invalid"

    with patch.object(
        source_prober,
        "_probe_kaggle",
        return_value=source_prober.SourceProbeResult(
            ref="kaggle://owner/ds",
            scheme="kaggle",
            status="accessible",
            accessible=True,
            message="ok",
        ),
    ) as mk:
        res = source_prober.probe_source_ref("kaggle://owner/ds")
        mk.assert_called_once_with("kaggle://owner/ds")
        assert res.accessible is True
