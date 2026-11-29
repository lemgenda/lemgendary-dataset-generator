"""GUI-facing CRUD, schema introspection, and source probing for datasets and presets."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

import yaml
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field, ValidationError

from api.dataset_stats import clear_catalog_cache
from api.jobs import job_manager
from api.models import JobState
from core import ecosystem, paths
from core.config_schema import DatasetEntry, UnifiedData, load_unified_data
from core.presets_schema import DatasetPresetEntry, DatasetPresetsConfig, load_dataset_presets
from core.source_labels import SOURCE_LABEL_SCHEMES
from core.task_taxonomy import taxonomy
from core.yaml_patcher import (
    YamlPatchError,
    atomic_write_with_backup,
    delete_mapping_entry,
    replace_top_scalar,
    upsert_mapping_entry,
)
from services.source_prober import probe_knowledge_source, probe_mt5_source, probe_source_ref
from utils.label_json import LABEL_JSON_BUILDERS

logger = logging.getLogger("lemgendary.api.gui_registry")

router = APIRouter(prefix="/gui/registry", tags=["GUI Registry"])

_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
_EMOJI_RE = re.compile(
    "[\U0001f300-\U0001faff\U00002700-\U000027bf\U0001f000-\U0001f02f\U0001f0a0-\U0001f0ff]",
    flags=re.UNICODE,
)
_ABS_PATH_RE = re.compile(
    r"(?:^|[\s'\"])(?:[A-Za-z]:[/\\]|/(?:home|Users|root|var|opt|etc)/|file:///)",
    flags=re.MULTILINE,
)


class DatasetMutationRequest(BaseModel):
    """Payload for validating or creating a dataset entry."""

    key: str = Field(min_length=2, max_length=64)
    entry: dict[str, Any]
    is_new: bool = False


class DatasetUpdateRequest(BaseModel):
    """Payload for updating an existing dataset entry."""

    entry: dict[str, Any]


class ProbeSourcesRequest(BaseModel):
    """Payload for non-destructive source reachability probing."""

    refs: list[str] = Field(default_factory=list)
    acquisition_mode: str | None = None
    dataset_type: str | None = None
    knowledge_sources: list[dict[str, Any]] = Field(default_factory=list)


class PresetMutationRequest(BaseModel):
    """Payload for creating or updating a dataset preset."""

    name: str = Field(min_length=1, max_length=64)
    entry: dict[str, Any]


class DefaultPresetRequest(BaseModel):
    """Payload for changing ``default_preset`` in ``presets.yaml``."""

    default_preset: str = Field(min_length=1)


def _dataset_templates() -> dict[str, dict[str, Any]]:
    owner = ecosystem.kaggle_owner()
    return {
        "vision_restoration": {
            "name": "CustomRestorer",
            "dataset_type": "vision",
            "task": "restoration",
            "acquisition_mode": "kaggle",
            "kaggle_ref": f"kaggle://{owner}/lemgendizedcustomrestorer",
            "val_split": 0.1,
            "labeling": False,
            "vetting": True,
            "canonical_format": "webdataset",
            "container": {"primary": "webdataset"},
            "refs": [{"ref": "kaggle://owner/source-dataset", "tag": "sfw"}],
        },
        "vision_quality": {
            "name": "CustomQuality",
            "dataset_type": "vision",
            "task": "quality",
            "acquisition_mode": "kaggle",
            "kaggle_ref": f"kaggle://{owner}/lemgendizedcustomquality",
            "val_split": 0.12,
            "labeling": True,
            "vetting": True,
            "canonical_format": "webdataset",
            "container": {"primary": "webdataset"},
            "refs": [{"ref": "kaggle://owner/quality-dataset", "tag": "sfw"}],
        },
        "vision_detection": {
            "name": "CustomDetection",
            "dataset_type": "vision",
            "task": "detection",
            "acquisition_mode": "kaggle",
            "kaggle_ref": f"kaggle://{owner}/lemgendizedcustomdetection",
            "val_split": 0.12,
            "labeling": True,
            "vetting": True,
            "label_json": "detection",
            "canonical_format": "webdataset",
            "container": {"primary": "webdataset"},
            "refs": [{"ref": "kaggle://owner/detection-dataset", "tag": "sfw"}],
        },
        "vision_segmentation": {
            "name": "CustomSegmentation",
            "dataset_type": "vision",
            "task": "segmentation",
            "acquisition_mode": "kaggle",
            "kaggle_ref": f"kaggle://{owner}/lemgendizedcustomsegmentation",
            "val_split": 0.12,
            "labeling": True,
            "vetting": True,
            "canonical_format": "webdataset",
            "container": {"primary": "webdataset"},
            "refs": [{"ref": "kaggle://owner/segmentation-dataset", "tag": "sfw"}],
        },
        "vision_classification": {
            "name": "CustomClassification",
            "dataset_type": "vision",
            "task": "classification",
            "acquisition_mode": "kaggle",
            "kaggle_ref": f"kaggle://{owner}/lemgendizedcustomclassification",
            "val_split": 0.12,
            "labeling": True,
            "vetting": True,
            "label_json": "classification",
            "canonical_format": "webdataset",
            "container": {"primary": "webdataset"},
            "refs": [{"ref": "kaggle://owner/classification-dataset", "tag": "sfw"}],
        },
        "forex_mt5": {
            "name": "CustomForexUniverse",
            "dataset_type": "forex",
            "task": "forex",
            "acquisition_mode": "mt5_terminal",
            "kaggle_ref": f"kaggle://{owner}/lemgendizedcustomforex",
            "val_split": 0.15,
            "labeling": False,
            "vetting": False,
            "canonical_format": "parquet",
            "container": {"primary": "parquet"},
            "pairs": ["EURUSD", "GBPUSD", "USDJPY"],
            "timeframe_rungs": [1, 5, 15, 60, 240, 1440],
            "lookback_bars": 256,
            "refs": [],
        },
        "llm_knowledge": {
            "name": "CustomAIHelper",
            "dataset_type": "ai_helper",
            "task": "ai_helper",
            "acquisition_mode": "local",
            "kaggle_ref": f"kaggle://{owner}/lemgendizedcustomaihelper",
            "val_split": 0.1,
            "test_split": 0.1,
            "labeling": False,
            "vetting": False,
            "canonical_format": "jsonl",
            "container": {"primary": "jsonl"},
            "llm_pipeline": {
                "system_prompt": "You are a helpful LemGendary technical assistant.",
                "schema_format": "chatml_turn3",
                "knowledge_sources": [
                    {
                        "type": "markdown_dir",
                        "path": "../lemgendary-docs/MD-Papers",
                        "glob": "*.md",
                    }
                ],
            },
            "refs": [],
        },
    }


def _check_text_invariants(payload_yaml: str) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    if _EMOJI_RE.search(payload_yaml):
        errors.append({"field": "root", "message": "Emojis are prohibited in registry entries."})
    if _ABS_PATH_RE.search(payload_yaml):
        errors.append(
            {
                "field": "root",
                "message": "Absolute filesystem paths are prohibited; use relative paths.",
            }
        )
    return errors


def _check_folder_and_kaggle_collisions(
    key: str,
    validated_entry: DatasetEntry,
    data: UnifiedData,
    errors: list[dict[str, str]],
    warnings: list[str],
) -> None:
    meta = data.registry_metadata
    folder = validated_entry.modernized_folder or (
        f"{meta.name_prefix}{validated_entry.name}{meta.name_suffix}"
    )
    for other_key, other in data.datasets.items():
        if other_key == key:
            continue
        other_folder = other.modernized_folder or (
            f"{meta.name_prefix}{other.name}{meta.name_suffix}"
        )
        if folder == other_folder:
            errors.append(
                {
                    "field": "modernized_folder",
                    "message": f"modernized_folder '{folder}' collides with '{other_key}'.",
                }
            )
        if (
            validated_entry.kaggle_ref
            and other.kaggle_ref
            and validated_entry.kaggle_ref == other.kaggle_ref
        ):
            warnings.append(
                f"kaggle_ref '{validated_entry.kaggle_ref}' is also used by '{other_key}'."
            )


def _validate_full_unified_data(
    key: str,
    entry_raw: dict[str, Any],
    errors: list[dict[str, str]],
) -> None:
    raw_doc = yaml.safe_load(paths.UNIFIED_DATA.read_text(encoding="utf-8"))
    raw_datasets = dict(raw_doc.get("datasets") or {})
    raw_datasets[key] = entry_raw
    try:
        UnifiedData.model_validate({**raw_doc, "datasets": raw_datasets})
    except ValidationError as exc:
        for err in exc.errors():
            loc = ".".join(str(p) for p in err["loc"]) if err["loc"] else "root"
            errors.append({"field": loc, "message": err["msg"]})
    except ValueError as exc:
        errors.append({"field": "root", "message": str(exc)})


def _validate_dataset_candidate(
    key: str,
    entry_raw: dict[str, Any],
    *,
    is_new: bool,
) -> dict[str, Any]:
    errors: list[dict[str, str]] = []
    warnings: list[str] = []

    if not _KEY_RE.match(key):
        errors.append(
            {
                "field": "key",
                "message": "Dataset key must be snake_case (2-64 chars: a-z, 0-9, _).",
            }
        )

    yaml_preview = yaml.safe_dump(
        {key: entry_raw},
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
        width=92,
    )
    errors.extend(_check_text_invariants(yaml_preview))

    try:
        validated_entry = DatasetEntry.model_validate(entry_raw)
    except ValidationError as exc:
        for err in exc.errors():
            loc = ".".join(str(p) for p in err["loc"]) if err["loc"] else "entry"
            errors.append({"field": loc, "message": err["msg"]})
        return {
            "valid": False,
            "errors": errors,
            "warnings": warnings,
            "yaml_preview": yaml_preview,
        }

    data = load_unified_data(paths.UNIFIED_DATA)
    if is_new and key in data.datasets:
        errors.append({"field": "key", "message": f"Dataset '{key}' already exists."})
    if not is_new and key not in data.datasets:
        errors.append({"field": "key", "message": f"Dataset '{key}' does not exist."})

    _check_folder_and_kaggle_collisions(key, validated_entry, data, errors, warnings)

    if (
        validated_entry.acquisition_mode not in ("mt5_terminal", "local")
        and not validated_entry.refs
        and not validated_entry.source_manifolds
    ):
        errors.append(
            {
                "field": "refs",
                "message": "Provide at least one source ref or source_manifolds entry.",
            }
        )

    _validate_full_unified_data(key, entry_raw, errors)

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "yaml_preview": yaml_preview,
    }


def _assert_no_active_job(dataset_key: str) -> None:
    if job_manager.active_jobs_fast() == 0:
        return
    for job in job_manager.list_jobs(state=JobState.RUNNING):
        if str(job.parameters.get("model") or job.parameters.get("dataset") or "") == dataset_key:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Cannot modify dataset '{dataset_key}' while a compile job is active.",
            )


def _find_dependent_models(dataset_key: str, modernized_folder: str | None) -> list[str]:
    training_project = ecosystem.ecosystem().service("training-suite").project
    models_yaml = paths.PROJECT_ROOT.parent / training_project / "unified_models_v2.yaml"
    if not models_yaml.exists():
        return []
    raw = yaml.safe_load(models_yaml.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        return []
    targets = {dataset_key}
    if modernized_folder:
        targets.add(modernized_folder)
    dependents: list[str] = []
    for model_key, entry in raw.items():
        if model_key == "_registry_metadata" or not isinstance(entry, dict):
            continue
        ds_list = entry.get("datasets") or []
        if isinstance(ds_list, list) and any(str(d) in targets for d in ds_list):
            dependents.append(str(model_key))
    return sorted(dependents)


@router.get("/schema")
async def get_dataset_registry_schema() -> dict[str, Any]:
    """Return Pydantic JSON Schemas, taxonomy, label builders, and templates."""
    tax = taxonomy()
    return {
        "unified_data_schema": UnifiedData.model_json_schema(),
        "presets_schema": DatasetPresetsConfig.model_json_schema(),
        "tasks": [
            {
                "id": t.id,
                "layout_dir": t.layout_dir,
                "label_strategy": t.label_strategy,
                "mask_strategy": t.mask_strategy,
            }
            for t in tax.tasks
        ],
        "source_label_schemes": sorted(SOURCE_LABEL_SCHEMES),
        "label_json_builders": sorted(LABEL_JSON_BUILDERS),
        "dataset_types": ["vision", "forex", "diffusion", "vlm", "ai_helper", "nlp", "llm"],
        "acquisition_modes": ["kaggle", "hf", "gh", "gdrive", "mt5_terminal", "local"],
        "container_formats": ["webdataset", "mds", "litdata", "parquet", "jsonl", "directory"],
        "image_formats": ["webp", "jpeg", "png", "keep"],
        "mask_formats": ["webp-lossless", "png"],
        "kaggle_owner": ecosystem.kaggle_owner(),
        "templates": _dataset_templates(),
    }


@router.get("/datasets")
async def list_registry_datasets() -> dict[str, Any]:
    """Return ``_registry_metadata`` and raw ``datasets`` entries from ``unified_data.yaml``."""
    loop = asyncio.get_running_loop()
    raw = await loop.run_in_executor(
        None,
        lambda: yaml.safe_load(paths.UNIFIED_DATA.read_text(encoding="utf-8")) or {},
    )
    meta = raw.get("_registry_metadata") or {}
    datasets = raw.get("datasets") or {}
    output_root = (
        paths.PROJECT_ROOT / str(meta.get("output_folder_name", "../LemGendaryDatasets"))
    ).resolve()
    prefix = str(meta.get("name_prefix", "LemGendized"))
    suffix = str(meta.get("name_suffix", ""))
    compiled_map = {
        k: (
            output_root / str(v.get("modernized_folder") or f"{prefix}{v.get('name', '')}{suffix}")
        ).exists()
        for k, v in datasets.items()
        if isinstance(v, dict)
    }
    return {
        "registry_metadata": meta,
        "datasets": datasets,
        "compiled_on_disk": compiled_map,
    }


@router.post("/datasets/validate")
async def validate_dataset_entry(req: DatasetMutationRequest) -> dict[str, Any]:
    """Validate a dataset entry against ``UnifiedData`` without writing to disk."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None,
        lambda: _validate_dataset_candidate(req.key, req.entry, is_new=req.is_new),
    )


@router.post("/datasets")
async def create_dataset_entry(req: DatasetMutationRequest) -> dict[str, Any]:
    """Create a new dataset entry in ``unified_data.yaml`` with ``.bak`` backup."""
    _assert_no_active_job(req.key)
    loop = asyncio.get_running_loop()

    def _create() -> dict[str, Any]:
        report = _validate_dataset_candidate(req.key, req.entry, is_new=True)
        if not report["valid"]:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=report)
        raw_text = paths.UNIFIED_DATA.read_text(encoding="utf-8")
        try:
            updated_text = upsert_mapping_entry(raw_text, "datasets", req.key, req.entry)
        except YamlPatchError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        atomic_write_with_backup(paths.UNIFIED_DATA, updated_text)
        load_unified_data(paths.UNIFIED_DATA)
        clear_catalog_cache()
        return {"status": "created", "key": req.key}

    return await loop.run_in_executor(None, _create)


@router.put("/datasets/{dataset_key}")
async def update_dataset_entry(dataset_key: str, req: DatasetUpdateRequest) -> dict[str, Any]:
    """Update an existing dataset entry in ``unified_data.yaml`` preserving comments."""
    _assert_no_active_job(dataset_key)
    loop = asyncio.get_running_loop()

    def _update() -> dict[str, Any]:
        report = _validate_dataset_candidate(dataset_key, req.entry, is_new=False)
        if not report["valid"]:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=report)
        raw_text = paths.UNIFIED_DATA.read_text(encoding="utf-8")
        try:
            updated_text = upsert_mapping_entry(raw_text, "datasets", dataset_key, req.entry)
        except YamlPatchError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        atomic_write_with_backup(paths.UNIFIED_DATA, updated_text)
        load_unified_data(paths.UNIFIED_DATA)
        clear_catalog_cache()
        return {"status": "updated", "key": dataset_key}

    return await loop.run_in_executor(None, _update)


@router.delete("/datasets/{dataset_key}")
async def delete_dataset_entry(dataset_key: str) -> dict[str, Any]:
    """Delete a dataset entry from ``unified_data.yaml`` (registry-only; disk shards untouched)."""
    _assert_no_active_job(dataset_key)
    loop = asyncio.get_running_loop()

    def _delete() -> dict[str, Any]:
        data = load_unified_data(paths.UNIFIED_DATA)
        if dataset_key not in data.datasets:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Dataset '{dataset_key}' not found.",
            )
        entry = data.datasets[dataset_key]
        folder = entry.modernized_folder or (
            f"{data.registry_metadata.name_prefix}{entry.name}{data.registry_metadata.name_suffix}"
        )
        dependents = _find_dependent_models(dataset_key, folder)
        if dependents:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Cannot delete dataset '{dataset_key}'; referenced by model(s): "
                    f"{', '.join(dependents)}."
                ),
            )
        raw_text = paths.UNIFIED_DATA.read_text(encoding="utf-8")
        updated_text = delete_mapping_entry(raw_text, "datasets", dataset_key)
        atomic_write_with_backup(paths.UNIFIED_DATA, updated_text)
        load_unified_data(paths.UNIFIED_DATA)
        clear_catalog_cache()
        return {"status": "deleted", "key": dataset_key, "registry_only": True}

    return await loop.run_in_executor(None, _delete)


@router.post("/probe-sources")
async def probe_dataset_sources(req: ProbeSourcesRequest) -> dict[str, Any]:
    """Non-destructively verify reachability and auth for dataset source refs."""
    loop = asyncio.get_running_loop()

    def _run_probes() -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        if req.acquisition_mode == "mt5_terminal":
            results.append(probe_mt5_source().to_dict())
        for ref in req.refs:
            results.append(probe_source_ref(ref).to_dict())
        for ks in req.knowledge_sources:
            results.append(probe_knowledge_source(ks).to_dict())
        return results

    results = await loop.run_in_executor(None, _run_probes)
    return {
        "results": results,
        "all_accessible": all(bool(r["accessible"]) for r in results) if results else False,
    }


@router.get("/presets")
async def get_dataset_presets_registry() -> dict[str, Any]:
    """Return ``lemgendary-datasets/presets.yaml`` validated structure."""
    cfg = load_dataset_presets(paths.PRESETS_FILE)
    return cfg.model_dump(mode="json")


@router.put("/presets/default")
async def set_default_dataset_preset(req: DefaultPresetRequest) -> dict[str, Any]:
    """Update ``default_preset`` in ``lemgendary-datasets/presets.yaml``."""
    cfg = load_dataset_presets(paths.PRESETS_FILE)
    if req.default_preset not in cfg.presets:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Preset '{req.default_preset}' does not exist.",
        )
    raw_text = paths.PRESETS_FILE.read_text(encoding="utf-8")
    updated = replace_top_scalar(raw_text, "default_preset", req.default_preset)
    atomic_write_with_backup(paths.PRESETS_FILE, updated)
    load_dataset_presets(paths.PRESETS_FILE)
    return {"status": "updated", "default_preset": req.default_preset}


@router.post("/presets")
async def create_dataset_preset(req: PresetMutationRequest) -> dict[str, Any]:
    """Create a new dataset preset in ``lemgendary-datasets/presets.yaml``."""
    cfg = load_dataset_presets(paths.PRESETS_FILE)
    if req.name in cfg.presets:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Preset '{req.name}' already exists.",
        )
    payload = {**req.entry, "name": req.name}
    try:
        validated = DatasetPresetEntry.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=exc.errors(),
        ) from exc
    raw_text = paths.PRESETS_FILE.read_text(encoding="utf-8")
    updated = upsert_mapping_entry(raw_text, "presets", req.name, validated.model_dump(mode="json"))
    atomic_write_with_backup(paths.PRESETS_FILE, updated)
    load_dataset_presets(paths.PRESETS_FILE)
    return {"status": "created", "name": req.name}


@router.put("/presets/{preset_name}")
async def update_dataset_preset(preset_name: str, req: PresetMutationRequest) -> dict[str, Any]:
    """Update an existing dataset preset in ``lemgendary-datasets/presets.yaml``."""
    cfg = load_dataset_presets(paths.PRESETS_FILE)
    if preset_name not in cfg.presets:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Preset '{preset_name}' not found.",
        )
    payload = {**req.entry, "name": preset_name}
    try:
        validated = DatasetPresetEntry.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=exc.errors(),
        ) from exc
    raw_text = paths.PRESETS_FILE.read_text(encoding="utf-8")
    updated = upsert_mapping_entry(
        raw_text, "presets", preset_name, validated.model_dump(mode="json")
    )
    atomic_write_with_backup(paths.PRESETS_FILE, updated)
    load_dataset_presets(paths.PRESETS_FILE)
    return {"status": "updated", "name": preset_name}


@router.delete("/presets/{preset_name}")
async def delete_dataset_preset(preset_name: str) -> dict[str, Any]:
    """Delete a dataset preset from ``lemgendary-datasets/presets.yaml``."""
    cfg = load_dataset_presets(paths.PRESETS_FILE)
    if preset_name not in cfg.presets:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Preset '{preset_name}' not found.",
        )
    if cfg.default_preset == preset_name:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Cannot delete preset '{preset_name}' because it is currently the default_preset."
            ),
        )
    raw_text = paths.PRESETS_FILE.read_text(encoding="utf-8")
    updated = delete_mapping_entry(raw_text, "presets", preset_name)
    atomic_write_with_backup(paths.PRESETS_FILE, updated)
    load_dataset_presets(paths.PRESETS_FILE)
    return {"status": "deleted", "name": preset_name}
