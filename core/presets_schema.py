"""Pydantic v2 schema for ``lemgendary-datasets/presets.yaml``."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class DatasetPresetEntry(BaseModel):
    """Single dataset compilation preset entry."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    image_format: Literal["webp", "jpeg", "png", "keep"] = "webp"
    image_quality: int = Field(default=92, ge=1, le=100)
    target_quality: int = Field(default=95, ge=1, le=100)
    mask_format: Literal["webp-lossless", "png"] = "webp-lossless"
    min_resolution: int = Field(default=256, ge=16)
    resampling: Literal["lanczos", "bilinear", "bicubic", "nearest"] = "lanczos"
    vetting_enabled: bool = True
    labeling_enabled: bool = False
    hardlink_gate: bool = True
    containers: list[
        Literal["directory", "mds", "litdata", "webdataset", "parquet", "jsonl"]
    ] = Field(default_factory=list)


class DatasetPresetsConfig(BaseModel):
    """Root schema for ``lemgendary-datasets/presets.yaml``."""

    model_config = ConfigDict(extra="forbid")

    version: str = Field(min_length=1)
    default_preset: str = Field(min_length=1)
    presets: dict[str, DatasetPresetEntry] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_default_preset(self) -> DatasetPresetsConfig:
        if self.default_preset not in self.presets:
            raise ValueError(
                f"default_preset '{self.default_preset}' must reference a key in presets"
            )
        for key, entry in self.presets.items():
            if entry.name != key:
                raise ValueError(f"Preset '{key}' has mismatched name='{entry.name}'")
        return self


def load_dataset_presets(path: Path) -> DatasetPresetsConfig:
    """Load and validate ``presets.yaml``."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"presets.yaml root must be a mapping in {path}")
    return DatasetPresetsConfig.model_validate(raw)
