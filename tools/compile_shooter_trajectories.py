"""Compile StarEaterRetro BC trajectory JSONL files into a verified RL manifold."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

EGO_DIM = 16
MAX_ENTITIES = 32
ENTITY_DIM = 8


def _is_valid_transition(record: dict[str, Any]) -> bool:
    """Validate observation and action schema for a single BC transition."""
    obs = record.get("obs")
    action = record.get("action")
    if not isinstance(obs, dict) or not isinstance(action, dict):
        return False
    ego = obs.get("ego")
    entities = obs.get("entities")
    mask = obs.get("entity_mask")
    if not (isinstance(ego, list) and len(ego) == EGO_DIM):
        return False
    if not (isinstance(mask, list) and len(mask) == MAX_ENTITIES):
        return False
    if not (isinstance(entities, list) and len(entities) == MAX_ENTITIES):
        return False
    if any(not isinstance(row, list) or len(row) != ENTITY_DIM for row in entities):
        return False
    required_keys = ("move_dir", "aim_x", "aim_y", "fire", "dash")
    return all(key in action for key in required_keys)


def compile_trajectories(
    input_dir: Path,
    output_dir: Path,
    val_ratio: float = 0.1,
) -> dict[str, int]:
    """Validate and split raw StarEaterRetro .jsonl files into train/val shards."""
    output_dir.mkdir(parents=True, exist_ok=True)
    valid_records: list[str] = []
    rejected = 0

    for jsonl_file in sorted(input_dir.glob("*.jsonl")):
        for raw_line in jsonl_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                rejected += 1
                continue
            if isinstance(parsed, dict) and _is_valid_transition(parsed):
                valid_records.append(json.dumps(parsed, separators=(",", ":")))
            else:
                rejected += 1

    split_idx = max(1, int(len(valid_records) * (1.0 - val_ratio))) if valid_records else 0
    train_lines = valid_records[:split_idx]
    val_lines = valid_records[split_idx:]

    (output_dir / "train.jsonl").write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    (output_dir / "val.jsonl").write_text("\n".join(val_lines) + "\n", encoding="utf-8")

    summary = {
        "total_valid": len(valid_records),
        "train_frames": len(train_lines),
        "val_frames": len(val_lines),
        "rejected_frames": rejected,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    """CLI entry point for compiling StarEaterRetro BC trajectory manifolds."""
    parser = argparse.ArgumentParser(description="Compile StarEaterRetro BC trajectories.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Raw .jsonl folder.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Compiled output folder.")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split fraction.")
    args = parser.parse_args()
    stats = compile_trajectories(args.input_dir, args.output_dir, val_ratio=args.val_ratio)
    print(f"[SHOOTER-BC] Compiled manifold: {stats}")


if __name__ == "__main__":
    main()
