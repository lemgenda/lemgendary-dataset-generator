"""Comment-preserving YAML AST line-span patcher and atomic backup writer."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


class YamlPatchError(ValueError):
    """Raised when a YAML document cannot be parsed or patched."""


class _IndentedSafeDumper(yaml.SafeDumper):
    """SafeDumper subclass enforcing 2-space indentation on sequence items under mappings."""

    def increase_indent(self, flow: bool = False, indentless: bool = False) -> Any:
        return super().increase_indent(flow=False, indentless=False)


def _find_mapping_pair(
    mapping: yaml.MappingNode,
    key: str,
) -> tuple[yaml.Node, yaml.Node] | None:
    """Return the ``(key_node, value_node)`` pair for ``key`` inside ``mapping``."""
    for k_node, v_node in mapping.value:
        if isinstance(k_node, yaml.ScalarNode) and k_node.value == key:
            return k_node, v_node
    return None


def _render_entry_lines(entry_key: str, entry_value: Any, indent: int) -> list[str]:
    """Dump ``{entry_key: entry_value}`` as YAML lines indented by ``indent`` spaces."""
    dumped = yaml.dump(
        {entry_key: entry_value},
        Dumper=_IndentedSafeDumper,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
        width=92,
    )
    prefix = " " * indent
    return [f"{prefix}{line}" if line else "" for line in dumped.splitlines()]


def _entry_line_span(
    target_map: yaml.MappingNode,
    idx: int,
    total_lines: int,
) -> tuple[int, int]:
    """Return ``(start_line, end_line)`` for item ``idx`` in ``target_map``."""
    k_node, v_node = target_map.value[idx]
    start_line = k_node.start_mark.line
    if idx + 1 < len(target_map.value):
        end_line = target_map.value[idx + 1][0].start_mark.line
        return start_line, end_line
    end_line = v_node.end_mark.line
    if isinstance(v_node, yaml.ScalarNode) and v_node.end_mark.column > 0:
        end_line += 1
    return start_line, min(end_line, total_lines)


def _resolve_target_map(
    root: yaml.MappingNode, parent_key: str | None
) -> tuple[yaml.MappingNode | None, int]:
    if parent_key is None:
        return root, 0
    pair = _find_mapping_pair(root, parent_key)
    if pair is None:
        return None, 2
    _, parent_val = pair
    if not isinstance(parent_val, yaml.MappingNode):
        raise YamlPatchError(f"Key '{parent_key}' must be a mapping.")
    return parent_val, pair[0].start_mark.column + 2


def upsert_mapping_entry(
    yaml_text: str,
    parent_key: str | None,
    entry_key: str,
    entry_value: dict[str, Any],
) -> str:
    """Insert or replace ``entry_key`` under ``parent_key`` (or root if None), keeping comments."""
    root = yaml.compose(yaml_text)
    if not isinstance(root, yaml.MappingNode):
        raise YamlPatchError("Root YAML document must be a mapping.")

    lines = yaml_text.splitlines(keepends=False)
    had_trailing_nl = yaml_text.endswith("\n")
    target_map, indent = _resolve_target_map(root, parent_key)
    if target_map is None:
        lines.extend([f"{parent_key}:", *_render_entry_lines(entry_key, entry_value, indent)])
        return "\n".join(lines) + ("\n" if had_trailing_nl else "")

    existing_idx = next(
        (
            i
            for i, (k_node, _) in enumerate(target_map.value)
            if isinstance(k_node, yaml.ScalarNode) and k_node.value == entry_key
        ),
        None,
    )
    rendered = _render_entry_lines(entry_key, entry_value, indent)
    if existing_idx is not None:
        start_line, end_line = _entry_line_span(target_map, existing_idx, len(lines))
        updated = [*lines[:start_line], *rendered, *lines[end_line:]]
    else:
        insert_at = (
            _entry_line_span(target_map, len(target_map.value) - 1, len(lines))[1]
            if target_map.value
            else target_map.end_mark.line + 1
        )
        updated = [*lines[:insert_at], *rendered, *lines[insert_at:]]

    return "\n".join(updated) + ("\n" if had_trailing_nl else "")


def delete_mapping_entry(
    yaml_text: str,
    parent_key: str | None,
    entry_key: str,
) -> str:
    """Remove ``entry_key`` under ``parent_key`` (or root if None), keeping all other lines."""
    root = yaml.compose(yaml_text)
    if not isinstance(root, yaml.MappingNode):
        raise YamlPatchError("Root YAML document must be a mapping.")

    if parent_key is None:
        target_map = root
    else:
        pair = _find_mapping_pair(root, parent_key)
        if pair is None or not isinstance(pair[1], yaml.MappingNode):
            raise YamlPatchError(f"Mapping '{parent_key}' not found.")
        target_map = pair[1]

    existing_idx = next(
        (
            i
            for i, (k_node, _) in enumerate(target_map.value)
            if isinstance(k_node, yaml.ScalarNode) and k_node.value == entry_key
        ),
        None,
    )
    if existing_idx is None:
        raise YamlPatchError(f"Entry '{entry_key}' not found.")

    lines = yaml_text.splitlines(keepends=False)
    had_trailing_nl = yaml_text.endswith("\n")
    start_line, end_line = _entry_line_span(target_map, existing_idx, len(lines))
    updated = [*lines[:start_line], *lines[end_line:]]
    return "\n".join(updated) + ("\n" if had_trailing_nl else "")


def replace_top_scalar(yaml_text: str, key: str, new_value: Any) -> str:
    """Replace a top-level scalar value in-place while preserving surrounding comments."""
    root = yaml.compose(yaml_text)
    if not isinstance(root, yaml.MappingNode):
        raise YamlPatchError("Root YAML document must be a mapping.")
    pair = _find_mapping_pair(root, key)
    dumped_scalar = yaml.safe_dump(new_value, default_flow_style=True).splitlines()[0].rstrip(".")
    if dumped_scalar.endswith("..."):
        dumped_scalar = dumped_scalar[:-3].strip()
    if pair is None:
        lines = yaml_text.splitlines(keepends=False)
        lines.append(f"{key}: {dumped_scalar}")
        return "\n".join(lines) + ("\n" if yaml_text.endswith("\n") else "")

    _, v_node = pair
    start_idx = v_node.start_mark.index
    end_idx = v_node.end_mark.index
    return yaml_text[:start_idx] + dumped_scalar + yaml_text[end_idx:]


def atomic_write_with_backup(target_path: Path, content: str) -> None:
    """Write ``<target>.bak`` if target exists, then atomically replace target."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists():
        bak_path = target_path.with_suffix(target_path.suffix + ".bak")
        bak_path.write_bytes(target_path.read_bytes())
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, target_path)
