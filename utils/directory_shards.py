"""Pack and unpack directory-type datasets (e.g. YOLO) as obfuscated .data tar shards.

Kaggle auto-extracts .tar and .zip uploads into slow GCS FUSE loose files.
Packing ``images/`` and ``labels/`` into uncompressed ``.data`` tar shards with
preserved relative paths prevents Kaggle auto-extraction while allowing fast
sequential extraction to local disk or Kaggle ``/kaggle/temp/`` NVMe.
"""

from __future__ import annotations

import json
import tarfile
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

MARKER_FILENAME = "directory_shards_manifest.json"
DEFAULT_MAX_SHARD_BYTES = 1024 * 1024 * 1024  # 1 GiB per .data shard


def _format_bar(current: int, total: int, width: int = 24) -> str:
    """Format a pure-ASCII progress bar for GUI and CLI logs."""
    safe_total = max(1, total)
    ratio = min(1.0, max(0.0, current / safe_total))
    filled = round(ratio * width)
    return f"[{'#' * filled}{'-' * (width - filled)}] {ratio * 100.0:5.1f}% ({current}/{total})"


def is_directory_shard_bundle(directory: Path) -> bool:
    """Return True when ``directory`` contains a packed ``.data`` directory shard bundle."""
    marker = directory / MARKER_FILENAME
    if not marker.is_file():
        return False
    try:
        meta = json.loads(marker.read_text(encoding="utf-8"))
        return bool(meta.get("directory_shards") is True)
    except (OSError, ValueError, TypeError):
        return False


def _write_shards(
    source_dir: Path,
    output_dir: Path,
    files: list[Path],
    max_shard_bytes: int,
) -> list[str]:
    """Stream ``files`` into numbered ``shard_XXXX.data`` tar files with progress logs."""
    total_files = len(files)
    last_log = time.monotonic()
    shard_names: list[str] = []
    current_bytes = 0
    tar: tarfile.TarFile | None = None

    with ExitStack() as stack:
        for idx, file_path in enumerate(files, start=1):
            fsize = file_path.stat().st_size
            if tar is None or (current_bytes > 0 and current_bytes + fsize > max_shard_bytes):
                if tar is not None:
                    tar.close()
                shard_name = f"shard_{len(shard_names):04d}.data"
                shard_names.append(shard_name)
                current_bytes = 0
                tar = stack.enter_context(tarfile.open(output_dir / shard_name, mode="w"))
            tar.add(
                file_path,
                arcname=file_path.relative_to(source_dir).as_posix(),
                recursive=False,
            )
            current_bytes += fsize
            now = time.monotonic()
            if idx == total_files or now - last_log >= 1.0:
                print(
                    f"[SHARDING] {_format_bar(idx, total_files)} | {shard_names[-1]}",
                    flush=True,
                )
                last_log = now
    return shard_names


def pack_directory_shards(
    source_dir: Path,
    output_dir: Path,
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
) -> dict[str, Any]:
    """Pack all files under ``source_dir`` into ``shard_XXXX.data`` uncompressed tars."""
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in source_dir.rglob("*") if p.is_file())
    print(
        f"[SHARDING] Creating .data shards from {source_dir.name} ({len(files)} files)...",
        flush=True,
    )
    t_start = time.monotonic()
    shard_names = _write_shards(source_dir, output_dir, files, max_shard_bytes)
    elapsed = time.monotonic() - t_start
    print(
        f"[SHARDING] Created {len(shard_names)} .data shard(s) ({len(files)} files) "
        f"in {elapsed:.1f}s.",
        flush=True,
    )

    manifest: dict[str, Any] = {
        "directory_shards": True,
        "format": "tar_uncompressed_data",
        "file_count": len(files),
        "shards": shard_names,
    }
    (output_dir / MARKER_FILENAME).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def _safe_extract_tar(tar_path: Path, target_dir: Path) -> int:
    """Extract ``tar_path`` into ``target_dir`` while rejecting path traversal."""
    resolved_root = target_dir.resolve()
    extracted = 0
    with tarfile.open(tar_path, mode="r") as tar:
        for member in tar.getmembers():
            dest = (target_dir / member.name).resolve()
            if not dest.is_relative_to(resolved_root):
                raise ValueError(f"Unsafe path traversal in shard {tar_path.name}: {member.name}")
            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                dest.parent.mkdir(parents=True, exist_ok=True)
                src = tar.extractfile(member)
                if src is not None:
                    dest.write_bytes(src.read())
                    extracted += 1
    return extracted


def unpack_directory_shards(
    bundle_dir: Path,
    target_dir: Path,
    *,
    remove_shards: bool = False,
) -> dict[str, Any]:
    """Extract ``shard_*.data`` files from ``bundle_dir`` into ``target_dir``."""
    marker = bundle_dir / MARKER_FILENAME
    if not marker.is_file():
        raise FileNotFoundError(f"Missing {MARKER_FILENAME} in {bundle_dir}")
    manifest = json.loads(marker.read_text(encoding="utf-8"))
    shard_names: list[str] = list(manifest.get("shards") or [])
    expected_files = int(manifest.get("file_count") or 0)
    target_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[EXTRACTING] Extracting {len(shard_names)} .data shard(s) "
        f"({expected_files} files) into {target_dir.name}...",
        flush=True,
    )
    t_start = time.monotonic()

    total_files = 0
    for idx, name in enumerate(shard_names, start=1):
        shard_path = bundle_dir / name
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing declared shard: {shard_path}")
        total_files += _safe_extract_tar(shard_path, target_dir)
        if remove_shards:
            shard_path.unlink()
        progress_bar = _format_bar(
            total_files if expected_files else idx,
            expected_files if expected_files else len(shard_names),
        )
        print(f"[EXTRACTING] {progress_bar} | {name}", flush=True)

    if remove_shards and marker.is_file():
        marker.unlink()

    elapsed = time.monotonic() - t_start
    print(
        f"[EXTRACTING] Extracted {total_files} files from {len(shard_names)} .data shard(s) "
        f"in {elapsed:.1f}s.",
        flush=True,
    )

    return {
        "unpacked_files": total_files,
        "shards_processed": len(shard_names),
        "target_dir": str(target_dir),
    }
