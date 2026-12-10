"""Per-folder content scan of a compiled manifold for the desktop GUI catalog.

Counts shards, container files and loose image formats (mtime-cached) and
attributes JSONL samples to their SSOT provenance source document family.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from api.models import DatasetFormatStats
from utils.shard_offsets import OFFSETS_FILENAME

__all__ = [
    "DatasetFileStats",
    "calculate_dataset_file_stats",
    "count_jsonl_samples",
    "extract_jsonl_provenance_counts",
    "extract_manifold_provenance_counts",
    "jsonl_files",
]

logger = logging.getLogger("lemgendary.api.routes.gui.stats")

_CONTAINER_DIRS = ("shards", "mds", "wds", "litdata", "data")
_SHARD_EXTS = ("data", "tar", "bin", "mds", "parquet", "zstd")
_ROOT_SHARD_EXTS = (*_SHARD_EXTS, "jsonl")
_LOOSE_DIRS = ("images", "targets", "masks", "labels")
_LOOSE_FORMATS = {"webp": "webp", "jpg": "jpg", "jpeg": "jpg", "png": "png", "parquet": "parquet"}
_LOOSE_SKIP_EXTS = ("txt", "json", "yaml", "md", "ipynb")
# Metadata files next to shards whose names would pass the shard-name rule.
_NOT_SHARDS = ("index.json", OFFSETS_FILENAME)

_MODEL_FAMILY_MARKERS = (
    "NIMA", "NAFNET", "MPRNET", "MIRNET", "FFANET", "YOLO", "FOREX", "DEGRADATION",
    "RESTORATION", "ULTRAZOOM", "FACE_SUITE", "HYBRID", "CODEFORMER", "FILM_RESTORER",
    "NSFW_CLASSIFIER", "PARSENET", "RETINAFACE", "UPN_V2", "DETECTION",
)
# First matching rule wins; documents matching none fall back to _DEFAULT_PROVENANCE.
_PROVENANCE_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("ECOSYSTEM_ARCHITECTURE", "LEMGENDARY_CURRENT_STATE", "VERSIONING_POLICY",
         "GUI_CONTROL_REGISTRY"),
        "Ecosystem Architecture and Current State Manifest",
    ),
    (("GENERAL_AI_TRAINING_KNOWLEDGE",), "General AI Training Knowledge Reference"),
    (
        ("AI_HELPER_TROUBLESHOOTING", "GLOSSARY"),
        "Canonical Glossary and AI Helper Troubleshooting Knowledge Base",
    ),
    (
        ("MANUAL_AI_STUDIO_GUI", "PAPER_AI_STUDIO_GUI", "MANUAL_CLI", "MANUAL_API",
         "MANUALS_HUB"),
        "Master Operations Manuals (GUI, CLI, API)",
    ),
    (
        ("PAPER_DATASET_COMPILER", "PAPER_ENV_MANAGER"),
        "Dataset Compiler and Environment Manager Whitepapers",
    ),
    (
        ("PAPER_TRAINING_SUITE", "PAPER_TRAINING_PATHOLOGY"),
        "Training Suite and Training Pathology Documentation",
    ),
    (
        ("UNIFIED_DATA", "UNIFIED_MODELS_V2", "CANONICAL_CAPABILITIES"),
        "Unified Data & Model Registries (unified_data.yaml, unified_models_v2.yaml)",
    ),
    (_MODEL_FAMILY_MARKERS, "Model-Family Architecture Whitepapers"),
    (("PAPER_FOUNDATION_MODELS_MASTER", "MANUALS_HUB"), "LemGendary AI Documentation Hub"),
)
_DEFAULT_PROVENANCE = "Curated AI LemGend instruction and validation examples"

class DatasetFileStats(NamedTuple):
    """Result of :func:`calculate_dataset_file_stats` (unpacks like the legacy 6-tuple)."""

    formats: DatasetFormatStats
    file_count: int
    size_bytes: int
    has_hardlinks: bool
    hardlink_ratio: float
    shards_count: int


@dataclass
class _ScanTally:
    """Mutable counters accumulated while scanning one manifold folder."""

    format_counts: dict[str, int] = field(
        default_factory=lambda: {"webp": 0, "jpg": 0, "png": 0, "parquet": 0, "other": 0}
    )
    total_size: int = 0
    file_count: int = 0
    shards_count: int = 0


# Cached scans: key -> (directory signature, scan time, stats). A scan is
# reused while no directory down to the split level changed and it is younger
# than the TTL (in-place file rewrites do not touch directory mtimes).
_STATS_CACHE: dict[str, tuple[tuple[Any, ...], float, DatasetFileStats]] = {}
_STATS_CACHE_TTL_S = 300.0
_SIGNATURE_DEPTH = 2


def _dir_signature(path: Path, depth: int = _SIGNATURE_DEPTH) -> tuple[Any, ...]:
    """mtimes of ``path`` and its sub-directories down to ``depth`` levels (sorted by path)."""
    try:
        signature: list[Any] = [path.stat().st_mtime_ns]
        if depth > 0:
            with os.scandir(path) as entries:
                for entry in sorted(entries, key=lambda e: e.name):
                    if entry.is_dir(follow_symlinks=False):
                        signature.append((entry.name, _dir_signature(Path(entry.path), depth - 1)))
    except OSError as exc:
        logger.debug("Cannot stat %s for the scan cache: %s", path, exc)
        return ()
    return tuple(signature)

def _ext(fname: str) -> str:
    return fname.rsplit(".", 1)[-1].lower() if "." in fname else ""


def _is_container_shard(fname: str, ext: str, container_name: str) -> bool:
    if fname in _NOT_SHARDS or fname.endswith(".index.json"):
        return False
    return (
        ext in _SHARD_EXTS
        or (fname.startswith(("chunk", "shard")) and ext not in _LOOSE_SKIP_EXTS)
        or (container_name == "mds" and not ext)
    )


def _container_scan_dirs(c_dir: Path) -> list[Path]:
    """The container directory itself plus its immediate split sub-folders."""
    dirs_to_check = [c_dir]
    try:
        for sub in os.scandir(c_dir):
            if sub.is_dir():
                dirs_to_check.append(Path(sub.path))
    except OSError as exc:
        logger.debug("Could not scan subdirectories of %s: %s", c_dir, exc)
    return dirs_to_check


def _tally_container_file(tally: _ScanTally, entry: os.DirEntry, container_name: str) -> None:
    fname = entry.name
    ext = _ext(fname)
    if _is_container_shard(fname, ext, container_name):
        tally.shards_count += 1
    if ext == "parquet":
        tally.format_counts["parquet"] += 1
    tally.file_count += 1
    try:
        tally.total_size += entry.stat().st_size
    except OSError as stat_exc:
        logger.debug("Could not stat container file %s: %s", entry.path, stat_exc)


def _scan_containers(tally: _ScanTally, manifold_path: Path) -> None:
    """Inspect container directories (shards, mds, wds, litdata) and their split folders."""
    for container_name in _CONTAINER_DIRS:
        c_dir = manifold_path / container_name
        if not (c_dir.exists() and c_dir.is_dir()):
            continue
        for check_d in _container_scan_dirs(c_dir):
            try:
                for entry in os.scandir(check_d):
                    if entry.is_file():
                        _tally_container_file(tally, entry, container_name)
            except OSError as exc:
                logger.debug("Failed scanning container folder %s: %s", check_d, exc)


def _tally_root_file(tally: _ScanTally, entry: os.DirEntry) -> None:
    fname = entry.name
    ext = _ext(fname)
    if fname not in _NOT_SHARDS and (
        ext in _ROOT_SHARD_EXTS or fname.startswith(("shard", "chunk"))
    ):
        tally.shards_count += 1
    if ext == "parquet":
        tally.format_counts["parquet"] += 1
    try:
        tally.total_size += entry.stat().st_size
    except OSError as stat_exc:
        logger.debug("Could not stat root file %s: %s", entry.path, stat_exc)


def _scan_root_files(tally: _ScanTally, manifold_path: Path) -> None:
    """Check root-level files in the manifold (e.g. .parquet, dataset_info.yaml)."""
    try:
        for entry in os.scandir(manifold_path):
            if entry.is_file():
                _tally_root_file(tally, entry)
    except OSError as exc:
        logger.debug("Failed scanning root manifold path %s: %s", manifold_path, exc)


def _count_image_splits(tally: _ScanTally, manifold_path: Path) -> None:
    """Count split directories of directory-based manifolds (e.g. YOLO images/train)."""
    images_dir = manifold_path / "images"
    if not (images_dir.exists() and images_dir.is_dir()):
        return
    try:
        split_dirs = [s for s in os.scandir(images_dir) if s.is_dir()]
        if split_dirs:
            tally.shards_count = len(split_dirs)
    except OSError as exc:
        logger.debug("Failed scanning images directory %s: %s", images_dir, exc)


def _tally_loose_entry(tally: _ScanTally, entry: os.DirEntry[str]) -> None:
    ext = _ext(entry.name)
    if ext in _LOOSE_SKIP_EXTS:
        return
    tally.format_counts[_LOOSE_FORMATS.get(ext, "other")] += 1
    tally.file_count += 1
    try:
        tally.total_size += entry.stat(follow_symlinks=False).st_size
    except OSError as stat_exc:
        logger.debug("Could not stat file %s: %s", entry.path, stat_exc)


def _scan_loose_dirs(tally: _ScanTally, manifold_path: Path) -> None:
    """Scan loose image directories using os.scandir (zero extra stat syscalls on Windows)."""
    stack = [
        manifold_path / name
        for name in _LOOSE_DIRS
        if (manifold_path / name).is_dir()
    ]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        _tally_loose_entry(tally, entry)
        except OSError as scan_exc:
            logger.debug("Failed scanning %s: %s", current, scan_exc)


def calculate_dataset_file_stats(manifold_path: Path) -> DatasetFileStats:
    """Fast scan of manifold directory with container prioritization and mtime caching."""
    signature = _dir_signature(manifold_path)
    cache_key = str(manifold_path.resolve())
    cached = _STATS_CACHE.get(cache_key)
    if (cached is not None and signature and cached[0] == signature
            and time.monotonic() - cached[1] < _STATS_CACHE_TTL_S):
        return cached[2]

    tally = _ScanTally()
    _scan_containers(tally, manifold_path)
    _scan_root_files(tally, manifold_path)
    if tally.shards_count == 0:
        _count_image_splits(tally, manifold_path)
    # Loose files are only scanned when no shards were found or they hold few files
    if tally.shards_count == 0 or tally.file_count < 10:
        _scan_loose_dirs(tally, manifold_path)

    result = DatasetFileStats(
        formats=DatasetFormatStats(**tally.format_counts),
        file_count=tally.file_count,
        size_bytes=tally.total_size,
        has_hardlinks=False,
        hardlink_ratio=0.0,
        shards_count=tally.shards_count,
    )
    _STATS_CACHE[cache_key] = (signature, time.monotonic(), result)
    return result


def jsonl_files(manifold_dir: Path) -> list[Path]:
    """JSONL shards at the manifold root and in its data/ folder."""
    return list(manifold_dir.glob("*.jsonl")) + list(manifold_dir.glob("data/*.jsonl"))


def _provenance_label(doc: str) -> str:
    doc_upper = doc.upper()
    for markers, label in _PROVENANCE_RULES:
        if any(m in doc_upper for m in markers):
            return label
    return _DEFAULT_PROVENANCE


_JSONL_LOCK = threading.Lock()
_JSONL_CACHE: dict[
    str, tuple[tuple[tuple[str, int, int], ...], float, tuple[int, dict[str, int]]]
] = {}
_JSONL_CACHE_TTL_S = 600.0


def _jsonl_signature(files: list[Path]) -> tuple[tuple[str, int, int], ...]:
    sig: list[tuple[str, int, int]] = []
    for jf in sorted(files):
        try:
            st = jf.stat()
            sig.append((jf.name, st.st_mtime_ns, st.st_size))
        except OSError as exc:
            logger.debug("Could not stat JSONL file %s: %s", jf, exc)
    return tuple(sig)


def _scan_jsonl_cached(manifold_dir: Path) -> tuple[int, dict[str, int]]:
    """Compute (total_lines, provenance_counts) in one pass with mtime/size caching."""
    files = jsonl_files(manifold_dir)
    if not files:
        return 0, {}
    cache_key = str(manifold_dir.resolve())
    sig = _jsonl_signature(files)
    now = time.monotonic()
    with _JSONL_LOCK:
        cached = _JSONL_CACHE.get(cache_key)
        if cached and cached[0] == sig and (now - cached[1] < _JSONL_CACHE_TTL_S):
            return cached[2]

    total_lines = 0
    counts: Counter[str] = Counter()
    for jf in files:
        try:
            with open(jf, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    total_lines += 1
                    item = json.loads(line)
                    counts[_provenance_label(str(item.get("source_doc") or ""))] += 1
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, AttributeError) as exc:
            logger.debug("Failed extracting provenance from %s: %s", jf, exc)

    result = (total_lines, dict(counts))
    with _JSONL_LOCK:
        _JSONL_CACHE[cache_key] = (sig, time.monotonic(), result)
    return result


def count_jsonl_samples(manifold_dir: Path) -> int:
    """Return total non-empty sample lines across a manifold's JSONL files (cached)."""
    return _scan_jsonl_cached(manifold_dir)[0]


def extract_jsonl_provenance_counts(manifold_dir: Path) -> dict[str, int]:
    """Parse JSONL datasets and return exact sample count per SSOT provenance source."""
    return dict(_scan_jsonl_cached(manifold_dir)[1])


def _counts_from_index_data(data: Any) -> dict[str, int]:
    """Tally 'source' field values from list or dict index structure."""
    counts: Counter[str] = Counter()
    entries = data if isinstance(data, list) else (data.values() if isinstance(data, dict) else ())
    for item in entries:
        if isinstance(item, dict):
            src = item.get("source")
            if src:
                counts[str(src)] += 1
    return dict(counts)


_PROVENANCE_CACHE: dict[str, tuple[float, float, dict[str, int]]] = {}
_PROVENANCE_CACHE_TTL_S = 600.0
_INDEX_STREAM_THRESHOLD_BYTES = 4 * 1024 * 1024  # 4 MB
_INDEX_CHUNK_BYTES = 1024 * 1024  # 1 MB
_INDEX_SOURCE_RE = re.compile(rb'"source"\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)"')


def _stream_index_source_counts(index_file: Path) -> dict[str, int]:
    """Stream-tally ``"source"`` values from a large index.json with O(1) memory."""
    counts: Counter[str] = Counter()
    tail = b""
    with open(index_file, "rb") as f:
        while True:
            chunk = f.read(_INDEX_CHUNK_BYTES)
            if not chunk:
                break
            buf = tail + chunk
            last_end = 0
            for match in _INDEX_SOURCE_RE.finditer(buf):
                raw = match.group(1)
                if raw:
                    counts[raw.decode("utf-8", errors="replace")] += 1
                last_end = match.end()
            # Keep a small overlap so a match straddling a chunk boundary is not split.
            tail = buf[max(last_end, len(buf) - 256) :]
    return dict(counts)


def extract_manifold_provenance_counts(manifold_dir: Path) -> dict[str, int]:
    """Return exact sample count per source across index.json or JSONL files (cached)."""
    index_file = manifold_dir / "index.json"
    cache_key = str(manifold_dir.resolve())
    if index_file.is_file():
        try:
            stat = index_file.stat()
            mtime = stat.st_mtime
            cached = _PROVENANCE_CACHE.get(cache_key)
            if (
                cached
                and cached[0] == mtime
                and (time.monotonic() - cached[1] < _PROVENANCE_CACHE_TTL_S)
            ):
                return cached[2]
            if stat.st_size > _INDEX_STREAM_THRESHOLD_BYTES:
                counts = _stream_index_source_counts(index_file)
            else:
                with open(index_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                counts = _counts_from_index_data(data)
            # Only use index.json counts if they aren't just a single blanket entry
            # naming the manifold itself when JSONL files with real provenance are present.
            is_blanket = len(counts) == 1 and next(iter(counts.keys())) == manifold_dir.name
            if counts and not is_blanket:
                _PROVENANCE_CACHE[cache_key] = (mtime, time.monotonic(), counts)
                return counts
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            logger.debug(
                "Failed extracting provenance from index.json in %s: %s", manifold_dir, exc
            )

    return extract_jsonl_provenance_counts(manifold_dir)
