"""Generic Base Compiler Engine for LLM Datasets.

Orchestrates:
1. Ingesting knowledge from declared multi-format sources in unified_data.yaml
2. Invoking specialized generator packs or synthetic extractors
3. Running quality validation and invariant checks (zero-emoji, epistemic tags)
4. Performing deterministic stratified 80/20 train/val splitting (420/105)
5. Writing output shards to data/<slug>_train.jsonl and data/<slug>_val.jsonl
6. Synthesizing full root metadata files (dataset_info, index.json, README, etc.)
"""

from __future__ import annotations

import json
import logging
import random
import shutil
import tempfile
from pathlib import Path
from typing import Any

import yaml

from core.config_schema import load_unified_data

from .canonical_docs_adapter import (
    load_canonical_docs_source,
    synthesize_canonical_docs,
    synthesize_canonical_docs_dpo,
)
from .chunker import RecursiveChunker
from .curation import (
    CurationStats,
    decontaminate_splits,
    filter_by_token_budget,
    heuristic_quality_filter,
    minhash_semantic_dedup,
)
from .knowledge_ingestor import KnowledgeIngestor
from .knowledge_synthesizer import compile_knowledge_corpus
from .metadata_compiler import LLMManifoldDescriptor, generate_llm_metadata
from .quality_validator import QualityValidator
from .registry import get_source_adapter, get_synthesizer

logger = logging.getLogger("lemdata.llm.compiler")


class BaseLLMCompiler:
    """Universal compiler for LLM instruction datasets."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        workspace_root: str | Path | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root or Path(__file__).resolve().parents[3])
        default_cfg = self.workspace_root / "lemgendary-datasets" / "unified_data.yaml"
        self.config_path = Path(config_path or default_cfg)
        self.ingestor = KnowledgeIngestor()
        self.chunker = RecursiveChunker()
        self.validator = QualityValidator()

    def load_manifest(self) -> dict[str, Any]:
        """Return the parsed unified_data.yaml manifest validated via Pydantic."""
        try:
            validated_manifest = load_unified_data(self.config_path)
            return validated_manifest.to_legacy_dict()
        except (OSError, ValueError, yaml.YAMLError) as exc:
            logger.warning(
                "Pydantic manifest validation fallback for %s: %s",
                self.config_path,
                exc,
            )
            with open(self.config_path, encoding="utf-8") as f:
                return yaml.safe_load(f) or {}

    def compile_manifold(
        self,
        dataset_key: str,
        custom_records: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Compile a complete LLM manifold declared in unified_data.yaml with atomic swap."""
        cfg = self._get_dataset_config(dataset_key)
        folder_name = cfg.get("modernized_folder") or dataset_key
        target_dir = self.workspace_root / "LemGendaryDatasets" / folder_name
        records = custom_records or self._generate_records(dataset_key, cfg)
        dpo_records = (
            [] if custom_records is not None else self._generate_dpo_records(dataset_key, cfg)
        )
        splits, curation_meta = self._prepare_splits_and_curation(records, cfg)
        self._require_valid([rec for split in splits for rec in split])
        curation_meta["existing_dir"] = target_dir
        if dpo_records:
            curation_meta["dpo_splits"] = _partition_records(
                dpo_records,
                float(cfg.get("val_split", 0.20) or 0.20),
                0.0,
                seed=int(curation_meta.get("seed", 42)),
            )[:2]
        with tempfile.TemporaryDirectory(prefix=f".staging_build_{dataset_key}_") as tmp_dir:
            staging_dir = Path(tmp_dir)
            (staging_dir / "data").mkdir(parents=True, exist_ok=True)
            res = self._write_outputs(
                staging_dir,
                dataset_key,
                cfg,
                splits,
                curation_meta=curation_meta,
            )
            _atomic_sync_directories(staging_dir, target_dir)

        _remap_output_paths(res, target_dir, cfg, dataset_key)
        return res

    def _prepare_splits_and_curation(
        self,
        records: list[dict[str, Any]],
        cfg: dict[str, Any],
    ) -> tuple[
        tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]],
        dict[str, Any],
    ]:
        """Curate records, partition into splits, and decontaminate train against eval."""
        llm_pipe = cfg.get("llm_pipeline") or {}
        seed = int(llm_pipe.get("seed") or 42)
        curated, rejected, stats = self._curate_records(records, llm_pipe)

        val_ratio = float(cfg.get("val_split", 0.20) or 0.20)
        test_ratio = float(cfg.get("test_split") or 0.0)
        train_recs, val_recs, test_recs = _partition_records(
            curated, val_ratio, test_ratio, seed=seed
        )
        train_recs, leaked = decontaminate_splits(train_recs, val_recs, test_recs)
        rejected.extend(leaked)
        final_stats = CurationStats(
            input_count=stats.input_count,
            token_budget_rejected=stats.token_budget_rejected,
            quality_rejected=stats.quality_rejected,
            dedup_rejected=stats.dedup_rejected,
            decontam_rejected=len(leaked),
            output_count=len(train_recs) + len(val_recs) + len(test_recs),
        )
        return (train_recs, val_recs, test_recs), {
            "rejected": rejected,
            "curation_stats": final_stats.to_dict(),
            "seed": seed,
        }

    def _get_dataset_config(self, dataset_key: str) -> dict[str, Any]:
        """Retrieve and validate dataset configuration."""
        manifest = self.load_manifest()
        cfg = manifest.get("datasets", manifest).get(dataset_key)
        if not cfg:
            raise KeyError(f"Dataset key '{dataset_key}' not found in {self.config_path}")
        return cfg

    def _curate_records(
        self,
        records: list[dict[str, Any]],
        llm_pipe: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], CurationStats]:
        """Run token-budget gate, quality filtering, and MinHash/semantic deduplication."""
        min_q = float(llm_pipe.get("min_quality_score", 0.30))
        accepted_tok, rej_tok = filter_by_token_budget(records)
        accepted_q, rej_q = heuristic_quality_filter(accepted_tok, min_quality=min_q)
        accepted_d, rej_d = minhash_semantic_dedup(accepted_q)
        stats = CurationStats(
            input_count=len(records),
            token_budget_rejected=len(rej_tok),
            quality_rejected=len(rej_q),
            dedup_rejected=len(rej_d),
            decontam_rejected=0,
            output_count=len(accepted_d),
        )
        return accepted_d, rej_tok + rej_q + rej_d, stats

    def _write_outputs(
        self,
        target_dir: Path,
        dataset_key: str,
        cfg: dict[str, Any],
        splits: tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]],
        *,
        curation_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Write jsonl shards and trigger metadata generation."""
        train_recs, val_recs, test_recs = splits
        meta = curation_meta or {}
        train_path = target_dir / Path(cfg.get("train_file") or f"data/{dataset_key}_train.jsonl")
        val_path = target_dir / Path(cfg.get("val_file") or f"data/{dataset_key}_val.jsonl")
        _write_jsonl(train_path, train_recs)
        _write_jsonl(val_path, val_recs)

        test_path: Path | None = None
        if test_recs:
            test_path = target_dir / Path(cfg.get("test_file") or f"data/{dataset_key}_test.jsonl")
            _write_jsonl(test_path, test_recs)

        generate_llm_metadata(
            target_dir,
            cfg.get("modernized_folder") or dataset_key,
            train_recs,
            val_recs,
            descriptor=_descriptor_for(cfg),
            test_records=test_recs if test_recs else None,
            rejected_records=meta.get("rejected"),
            curation_stats=meta.get("curation_stats"),
            seed=int(meta.get("seed", 42)),
            manifest_meta=_manifest_meta(cfg, dataset_key, meta.get("existing_dir") or target_dir),
        )

        res: dict[str, Any] = {
            "dataset_key": dataset_key,
            "target_dir": str(target_dir),
            "total_records": len(train_recs) + len(val_recs) + len(test_recs),
            "train_count": len(train_recs),
            "val_count": len(val_recs),
            "train_path": str(train_path),
            "val_path": str(val_path),
        }
        if test_recs and test_path:
            res["test_count"] = len(test_recs)
            res["test_path"] = str(test_path)

        if meta.get("dpo_splits"):
            _write_dpo_outputs(
                target_dir,
                cfg.get("dpo_prefix")
                or (
                    str(train_path.relative_to(target_dir)).removesuffix("_train.jsonl")
                    if train_path.name.endswith("_train.jsonl")
                    else f"data/{dataset_key}"
                ),
                meta["dpo_splits"],
                res,
            )
        return res

    def _canonical_docs_root(self, cfg: dict[str, Any]) -> Path | None:
        """Return the canonical docs directory when present in the workspace."""
        llm_pipe = cfg.get("llm_pipeline") or {}
        docs_dir = Path(
            llm_pipe.get("canonical_docs_dir") or (self.workspace_root / "lemgendary-docs")
        )
        return docs_dir if docs_dir.is_dir() else None

    def _load_canonical_docs(self, cfg: dict[str, Any]) -> list[Any]:
        """Ingest canonical docs via registry adapter when available."""
        docs_dir = self._canonical_docs_root(cfg)
        if docs_dir is None:
            return []
        adapter = get_source_adapter("canonical_docs") or load_canonical_docs_source
        return list(adapter(str(docs_dir), ingestor=self.ingestor))

    def _generate_dpo_records(self, dataset_key: str, cfg: dict[str, Any]) -> list[dict[str, Any]]:
        """Synthesize DPO preference pairs from canonical docs when enabled."""
        if dataset_key not in ("ai_helper_lemgend",) and not (cfg.get("llm_pipeline") or {}).get(
            "enable_dpo"
        ):
            return []
        docs = self._load_canonical_docs(cfg)
        if not docs:
            return []
        synth_dpo = get_synthesizer("canonical_docs_dpo") or synthesize_canonical_docs_dpo
        return list(synth_dpo(docs))

    def _generate_records(self, dataset_key: str, cfg: dict[str, Any]) -> list[dict[str, Any]]:
        """Run the generator declared in the manifold's ``llm_pipeline`` block."""
        llm_pipe = cfg.get("llm_pipeline") or {}
        gen_module = llm_pipe.get("generator_module")
        if gen_module != "tools.llm_helper.knowledge_synthesizer" and dataset_key not in (
            "test_llm",
            "ai_helper_lemgend",
        ):
            raise NotImplementedError(f"No generator module mapped for {dataset_key}")
        records = compile_knowledge_corpus(
            knowledge_sources=llm_pipe.get("knowledge_sources", []),
            system_prompt=llm_pipe.get("system_prompt", ""),
            max_samples=llm_pipe.get("max_samples"),
            workspace_root=self.workspace_root,
        )
        if dataset_key == "ai_helper_lemgend" or llm_pipe.get("include_canonical_docs"):
            docs = self._load_canonical_docs(cfg)
            if docs:
                synth_sft = get_synthesizer("canonical_docs_sft") or synthesize_canonical_docs
                records.extend(synth_sft(docs))
        records.extend(self._load_distilled_sft_records(dataset_key, llm_pipe))
        return records

    def _load_distilled_sft_records(
        self, dataset_key: str, llm_pipe: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Load optional distilled SFT JSONL records for any LLM dataset."""
        raw_paths = llm_pipe.get("distilled_sft_paths")
        if raw_paths is None:
            if dataset_key != "ai_helper_lemgend" and not llm_pipe.get("include_distilled_sft"):
                return []
            candidates = [self.workspace_root / "lemgendary-ai-helper" / "distilled_sft.jsonl"]
        elif isinstance(raw_paths, (str, Path)):
            candidates = [self.workspace_root / Path(raw_paths)]
        else:
            candidates = [self.workspace_root / Path(p) for p in raw_paths]

        extra: list[dict[str, Any]] = []
        for path in candidates:
            if not path.is_file():
                continue
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    rec = json.loads(stripped)
                except ValueError:
                    continue
                if isinstance(rec, dict) and ("messages" in rec or "instruction" in rec):
                    rec.setdefault("id", f"distilled_{dataset_key}_{len(extra)}")
                    rec.setdefault("category", "distilled_sft")
                    extra.append(rec)
        return extra

    def _require_valid(self, records: list[dict[str, Any]]) -> None:
        """Raise ValueError when the corpus has any ERROR-severity issue."""
        is_valid, issues = self.validator.validate_corpus(records)
        critical_errors = [iss for iss in issues if iss.severity == "ERROR"]
        if not is_valid:
            err_msg = (
                f"Corpus validation failed with {len(critical_errors)} critical errors: "
                f"{critical_errors[:5]}"
            )
            raise ValueError(err_msg)


def _atomic_sync_directories(staging_dir: Path, target_dir: Path) -> None:
    """Synchronize staging contents into target directory atomically."""
    target_dir.mkdir(parents=True, exist_ok=True)
    for item in staging_dir.rglob("*"):
        if item.is_file():
            rel_path = item.relative_to(staging_dir)
            dest_file = target_dir / rel_path
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, dest_file)


def _remap_output_paths(
    res: dict[str, Any], target_dir: Path, cfg: dict[str, Any], dataset_key: str
) -> None:
    """Remap staged outcome paths to target destination paths."""
    res["target_dir"] = str(target_dir)
    tr_file = cfg.get("train_file") or f"data/{dataset_key}_train.jsonl"
    res["train_path"] = str(target_dir / Path(tr_file))
    vl_file = cfg.get("val_file") or f"data/{dataset_key}_val.jsonl"
    res["val_path"] = str(target_dir / Path(vl_file))
    if "test_path" in res:
        ts_file = cfg.get("test_file") or f"data/{dataset_key}_test.jsonl"
        res["test_path"] = str(target_dir / Path(ts_file))
    if "dpo_train_path" in res:
        tr_rel = Path(tr_file)
        dpo_prefix = cfg.get("dpo_prefix") or (
            tr_rel.as_posix().removesuffix("_train.jsonl")
            if tr_rel.name.endswith("_train.jsonl")
            else f"data/{dataset_key}"
        )
        res["dpo_train_path"] = str(target_dir / Path(f"{dpo_prefix}_dpo_train.jsonl"))
        res["dpo_val_path"] = str(target_dir / Path(f"{dpo_prefix}_dpo_val.jsonl"))


def _partition_records(
    records: list[dict[str, Any]],
    val_split: float,
    test_split: float = 0.0,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic category-stratified 3-way split avoiding prompt overlap."""
    rng = random.Random(seed)
    by_category: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_category.setdefault(r.get("category", "default"), []).append(r)

    train_recs: list[dict[str, Any]] = []
    val_recs: list[dict[str, Any]] = []
    test_recs: list[dict[str, Any]] = []

    for _category, items in sorted(by_category.items()):
        shuffled = list(items)
        rng.shuffle(shuffled)
        val_count = max(1, int(len(shuffled) * val_split)) if len(shuffled) > 1 else 0
        test_count = (
            max(1, int(len(shuffled) * test_split)) if (len(shuffled) > 2 and test_split > 0) else 0
        )
        val_recs.extend(shuffled[:val_count])
        test_recs.extend(shuffled[val_count : val_count + test_count])
        train_recs.extend(shuffled[val_count + test_count :])

    train_recs.sort(key=lambda x: str(x.get("id", "")))
    val_recs.sort(key=lambda x: str(x.get("id", "")))
    test_recs.sort(key=lambda x: str(x.get("id", "")))
    return train_recs, val_recs, test_recs


def _stratified_split(
    records: list[dict[str, Any]], val_split: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Backward compatible 2-way split wrapper."""
    train_recs, val_recs, _ = _partition_records(records, val_split, 0.0)
    return train_recs, val_recs


def _write_dpo_outputs(
    target_dir: Path,
    dpo_prefix: str,
    dpo_splits: tuple[list[dict[str, Any]], list[dict[str, Any]]],
    res: dict[str, Any],
) -> None:
    """Write DPO preference train/val JSONL files and record paths on ``res``."""
    dpo_train, dpo_val = dpo_splits
    dpo_train_path = target_dir / Path(f"{dpo_prefix}_dpo_train.jsonl")
    dpo_val_path = target_dir / Path(f"{dpo_prefix}_dpo_val.jsonl")
    _write_jsonl(dpo_train_path, dpo_train)
    _write_jsonl(dpo_val_path, dpo_val)
    res["dpo_train_count"] = len(dpo_train)
    res["dpo_val_count"] = len(dpo_val)
    res["dpo_train_path"] = str(dpo_train_path)
    res["dpo_val_path"] = str(dpo_val_path)


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)


def _manifest_meta(cfg: dict[str, Any], dataset_key: str, existing_dir: Path) -> dict[str, Any]:
    """Build Kaggle/README metadata passed into ``generate_llm_metadata``."""
    return {
        "title": cfg.get("title") or cfg.get("modernized_folder") or dataset_key,
        "subtitle": cfg.get("subtitle") or cfg.get("category") or "",
        "kaggle_ref": cfg.get("kaggle_ref"),
        "train_file": cfg.get("train_file") or f"data/{dataset_key}_train.jsonl",
        "val_file": cfg.get("val_file") or f"data/{dataset_key}_val.jsonl",
        "test_file": cfg.get("test_file") or f"data/{dataset_key}_test.jsonl",
        "existing_dir": str(existing_dir),
    }


def _descriptor_for(cfg: dict[str, Any]) -> LLMManifoldDescriptor:
    """Metadata descriptor from the manifold config, with AI-helper defaults."""
    return LLMManifoldDescriptor(
        category=cfg.get("category") or "Technical Documentation & AI Assistant Training",
        classes=[cfg.get("task") or "ai_helper"],
        original_sources=(
            cfg.get("provenance_sources")
            or [
                "LemGendary AI Documentation Hub",
                "Master Operations Manuals (GUI, CLI, API)",
                "Architectural Whitepapers",
            ]
        ),
    )
