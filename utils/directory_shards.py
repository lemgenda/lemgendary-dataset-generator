"""Pack and unpack directory-type datasets (e.g. YOLO) as obfuscated .data tar shards.

Kaggle auto-extracts .tar and .zip uploads into slow GCS FUSE loose files.
Packing ``images/`` and ``labels/`` into uncompressed ``.data`` tar shards with
preserved relative paths prevents Kaggle auto-extraction while allowing fast
sequential extraction to local disk or Kaggle ``/kaggle/temp/`` NVMe.
"""

from __future__ import annotations

import json
import tarfile
from pathlib import Path
from typing import Any

MARKER_FILENAME = "directory_shards_manifest.json"
DEFAULT_MAX_SHARD_BYTES = 1024 * 1024 * 1024  # 1 GiB per .data shard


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
    shard_names: list[str] = []
    shard_idx = 0
    current_bytes = 0
    tar: tarfile.TarFile | None = None

    def _open_next() -> tarfile.TarFile:
        nonlocal shard_idx, current_bytes
        name = f"shard_{shard_idx:04d}.data"
        shard_idx += 1
        current_bytes = 0
        shard_names.append(name)
        return tarfile.open(output_dir / name, mode="w")

    try:
        for file_path in files:
            fsize = file_path.stat().st_size
            if tar is None or (current_bytes > 0 and current_bytes + fsize > max_shard_bytes):
                if tar is not None:
                    tar.close()
                tar = _open_next()
            arcname = file_path.relative_to(source_dir).as_posix()
            tar.add(file_path, arcname=arcname, recursive=False)
            current_bytes += fsize
    finally:
        if tar is not None:
            tar.close()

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
    target_dir.mkdir(parents=True, exist_ok=True)

    total_files = 0
    for name in shard_names:
        shard_path = bundle_dir / name
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing declared shard: {shard_path}")
        total_files += _safe_extract_tar(shard_path, target_dir)
        if remove_shards:
            shard_path.unlink()

    if remove_shards and marker.is_file():
        marker.unlink()

    return {
        "unpacked_files": total_files,
        "shards_processed": len(shard_names),
        "target_dir": str(target_dir),
    }
