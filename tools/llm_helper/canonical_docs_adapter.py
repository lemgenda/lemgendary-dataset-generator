"""Canonical Documentation Source Adapter and SFT Synthesizer Plugin.

Bridges Documentation Architect outputs (canonical_capabilities.json,
manifest/documents.json, and flat MD-Papers/*.md) into lemdata.llm.ingestor
and tools.llm_helper.registry.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

from .knowledge_ingestor import KnowledgeDocument, KnowledgeIngestor
from .registry import register_source_adapter, register_synthesizer

logger = logging.getLogger("lemdata.llm.canonical_adapter")

SYSTEM_PROMPT = (
    "You are the canonical project technical assistant. Answer strictly "
    "from verified architecture whitepapers, control-plane registries, "
    "and pathology guides. Explicitly state operational limits and never "
    "fabricate unsupported flags, endpoints, or benchmarks."
)


_PAPER_ROLE_MAP: dict[str, str] = {
    "PROJECT_PATHOLOGY.md": "pathology_guide",
    "GLOSSARY.md": "glossary",
    "GUI_CONTROL_REGISTRY.md": "gui_manual",
    "MANUAL_GUI.md": "gui_manual",
    "MANUAL_CLI.md": "cli_manual",
    "MANUAL_API.md": "api_manual",
}


def _classify_paper_role(filename: str) -> str:
    """Maps flat MD-Papers filename to its canonical corpus role."""
    if filename in _PAPER_ROLE_MAP:
        return _PAPER_ROLE_MAP[filename]
    if filename.startswith("PAPER_"):
        return "component_whitepaper"
    return "general_manual"


@register_source_adapter("canonical_docs")
def load_canonical_docs_source(
    docs_root: str | Path,
    url_prefix: str | None = None,
    ingestor: KnowledgeIngestor | None = None,
) -> list[KnowledgeDocument]:
    """Ingests a canonical documentation suite into KnowledgeDocument records."""
    root = Path(docs_root)
    loader = ingestor or KnowledgeIngestor()
    documents: list[KnowledgeDocument] = []

    cap_file = root / "canonical_capabilities.json"
    if cap_file.exists():
        cap_docs = loader.ingest_path(cap_file, url_prefix=url_prefix)
        for doc in cap_docs:
            if doc.metadata is None:
                doc.metadata = {}
            doc.metadata["role"] = "capabilities_manifest"
        documents.extend(cap_docs)
    else:
        logger.warning("Missing canonical_capabilities.json in %s", root)

    manifest_file = root / "manifest" / "documents.json"
    if manifest_file.exists():
        man_docs = loader.ingest_path(manifest_file, url_prefix=url_prefix)
        for doc in man_docs:
            if doc.metadata is None:
                doc.metadata = {}
            doc.metadata["role"] = "document_registry"
        documents.extend(man_docs)

    md_dir = root / "MD-Papers"
    if md_dir.is_dir():
        paper_docs = loader.ingest_path(
            md_dir,
            glob_pattern="*.md",
            url_prefix=url_prefix,
        )
        for doc in paper_docs:
            if doc.metadata is None:
                doc.metadata = {}
            doc.metadata["role"] = _classify_paper_role(doc.doc_id)
        documents.extend(paper_docs)
    else:
        logger.warning("Missing MD-Papers directory in %s", root)

    return documents


def _chatml_item(
    category: str,
    user_text: str,
    assistant_text: str,
    doc: KnowledgeDocument,
) -> dict[str, Any]:
    """Formats a 3-turn ChatML record compatible with lemdata compilers."""
    user_clean = user_text.strip()
    digest = hashlib.sha256(
        f"{doc.doc_id}:{category}:{user_clean}".encode()
    ).hexdigest()[:16]
    return {
        "id": f"cdoc_{category}_{digest}",
        "category": category,
        "source_doc_id": doc.doc_id,
        "source_hash": doc.content_hash,
        "canonical_url": doc.canonical_url,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_clean},
            {"role": "assistant", "content": assistant_text.strip()},
        ],
    }


def _synth_component_records(
    comp: dict[str, Any],
    flags: tuple[bool, bool, bool],
    doc: KnowledgeDocument,
) -> list[dict[str, Any]]:
    """Synthesizes SFT records for one component from canonical_capabilities.json."""
    gui_on, cli_on, api_on = flags
    cid = comp.get("id", "unknown")
    name = comp.get("name", cid)
    c_planes = comp.get("control_planes", {})
    fmts = comp.get("supported_formats", {})
    records = [
        _chatml_item(
            "model_pipeline",
            f"Describe the architecture, codebase path, and hardware "
            f"constraints for {name} (`{cid}`).",
            f"**{name}** (`{cid}`) uses `{comp.get('architecture_type', 'Standard module')}` "
            f"implemented in `{comp.get('codebase_path', 'N/A')}`.\n"
            f"- **Supported Inputs**: `{fmts.get('input', [])}`\n"
            f"- **Hardware Constraints**: `{json.dumps(comp.get('hardware_constraints', {}))}`",
            doc,
        )
    ]
    if gui_on and c_planes.get("gui", {}).get("available"):
        records.append(
            _chatml_item(
                "gui_procedure",
                f"How do I trigger {name} (`{cid}`) in the GUI?",
                f"Trigger **{name}** in the GUI via control ID "
                f"`{c_planes['gui'].get('element_id', '')}`.",
                doc,
            )
        )
    if cli_on and c_planes.get("cli", {}).get("available"):
        records.append(
            _chatml_item(
                "cli_command",
                f"What is the canonical CLI command for {name} (`{cid}`)?",
                f"Execute:\n\n    {c_planes['cli'].get('command', '')}",
                doc,
            )
        )
    if api_on and c_planes.get("api", {}).get("available"):
        records.append(
            _chatml_item(
                "api_procedure",
                f"Which REST endpoint and port invoke {name} (`{cid}`)?",
                f"Call `{c_planes['api'].get('route', '')}` on port "
                f"`{c_planes['api'].get('port', '')}` with component `{cid}`.",
                doc,
            )
        )
    for limit in comp.get("limitations", []):
        records.append(
            _chatml_item(
                "boundary_and_negative",
                f"What operational constraints or limits apply to {name} (`{cid}`)?",
                f"**{name}** (`{cid}`) enforces this boundary: {limit}",
                doc,
            )
        )
    return records


def _synth_from_capabilities(doc: KnowledgeDocument) -> list[dict[str, Any]]:
    """Extracts pipeline, control-plane, and boundary records from structured JSON."""
    structured = (doc.metadata or {}).get("structured_data")
    if not isinstance(structured, dict):
        return []

    planes = structured.get("control_planes", {})
    flags = (
        bool(planes.get("gui", {}).get("available", False)),
        bool(planes.get("cli", {}).get("available", False)),
        bool(planes.get("api", {}).get("available", False)),
    )
    records: list[dict[str, Any]] = []
    for comp in structured.get("components", []):
        records.extend(_synth_component_records(comp, flags, doc))

    for key, label in (("gui", "GUI"), ("cli", "CLI"), ("api", "API")):
        if not planes.get(key, {}).get("available", False):
            records.append(
                _chatml_item(
                    "boundary_and_negative",
                    f"How do I operate components via the {label}?",
                    f"No {label} control plane is active in this project "
                    f"(`control_planes.{key}.available = false`).",
                    doc,
                )
            )

    return records


def _synth_from_markdown(doc: KnowledgeDocument) -> list[dict[str, Any]]:
    """Extracts pathology, glossary, and section pairs from MD-Papers."""
    role = (doc.metadata or {}).get("role", "general_manual")
    records: list[dict[str, Any]] = []

    if role == "pathology_guide":
        blocks = re.split(r"(?=^### \[?PATHOLOGY-)", doc.content, flags=re.MULTILINE)
        for blk in blocks:
            m = re.match(r"^### \[?(PATHOLOGY-[\w-]+)\]?:?\s*(.+)", blk)
            if not m:
                continue
            pid, title = m.group(1), m.group(2).strip()
            records.append(
                _chatml_item(
                    "troubleshooting_diagnostic",
                    f"How do I diagnose and remediate {title} ({pid})?",
                    blk.strip(),
                    doc,
                )
            )
        return records

    if role == "glossary":
        blocks = re.split(r"(?=^### )", doc.content, flags=re.MULTILINE)
        for blk in blocks:
            m = re.match(r"^### (.+)", blk)
            if not m:
                continue
            term = m.group(1).strip()
            records.append(
                _chatml_item(
                    "terminology_concept",
                    f"Define the canonical term '{term}'.",
                    blk.strip(),
                    doc,
                )
            )
        return records

    category = "model_pipeline" if role == "component_whitepaper" else "general_knowledge"
    sections = re.split(r"(?=^## )", doc.content, flags=re.MULTILINE)
    for sec in sections:
        m = re.match(r"^## (.+)", sec)
        if not m:
            continue
        heading = m.group(1).strip()
        body = sec[m.end() :].strip()
        if len(body) < 80:
            continue
        records.append(
            _chatml_item(
                category,
                f"Explain '{heading}' from `{doc.doc_id}`.",
                body,
                doc,
            )
        )
    return records


@register_synthesizer("canonical_docs_sft")
def synthesize_canonical_docs(
    documents: list[KnowledgeDocument],
    **_: Any,
) -> list[dict[str, Any]]:
    """Synthesizes deduplicated 3-turn ChatML SFT samples from KnowledgeDocuments."""
    raw: list[dict[str, Any]] = []
    for doc in documents:
        role = (doc.metadata or {}).get("role")
        if role == "capabilities_manifest":
            raw.extend(_synth_from_capabilities(doc))
        elif doc.source_type == "markdown":
            raw.extend(_synth_from_markdown(doc))

    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for item in raw:
        key = item["messages"][1]["content"].lower()
        if key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped


def _dpo_item(
    category: str,
    prompt_text: str,
    chosen_text: str,
    rejected_text: str,
    doc: KnowledgeDocument,
) -> dict[str, Any]:
    """Formats a DPO preference record with ChatML message lists."""
    prompt_clean = prompt_text.strip()
    digest = hashlib.sha256(
        f"{doc.doc_id}:{category}:{prompt_clean}".encode()
    ).hexdigest()[:16]
    return {
        "id": f"cdoc_dpo_{category}_{digest}",
        "category": category,
        "source_doc_id": doc.doc_id,
        "source_hash": doc.content_hash,
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt_clean},
        ],
        "chosen": [
            {"role": "assistant", "content": chosen_text.strip()},
        ],
        "rejected": [
            {"role": "assistant", "content": rejected_text.strip()},
        ],
    }


def _dpo_component_pairs(
    comp: dict[str, Any],
    flags: tuple[bool, bool, bool],
    doc: KnowledgeDocument,
) -> list[dict[str, Any]]:
    """Synthesizes DPO pairs for one component from canonical_capabilities.json."""
    gui_on, cli_on, api_on = flags
    cid = comp.get("id", "unknown")
    name = comp.get("name", cid)
    c_planes = comp.get("control_planes", {})
    pairs: list[dict[str, Any]] = []
    if cli_on and c_planes.get("cli", {}).get("available"):
        pairs.append(
            _dpo_item(
                "cli_command",
                f"What is the exact CLI command to run {name} (`{cid}`)?",
                f"Run the canonical CLI command:\n\n    {c_planes['cli'].get('command', '')}",
                f"Run:\n\n    python run_{cid}.py --mode=default --force",
                doc,
            )
        )
    if api_on and c_planes.get("api", {}).get("available"):
        pairs.append(
            _dpo_item(
                "api_procedure",
                f"Which REST endpoint and port invoke {name} (`{cid}`)?",
                f"Send a request to `{c_planes['api'].get('route', '')}` on port "
                f"`{c_planes['api'].get('port', '')}` targeting `{cid}`.",
                f"Send `POST /api/v1/models/{cid}/start` to the sidecar.",
                doc,
            )
        )
    if gui_on and c_planes.get("gui", {}).get("available"):
        pairs.append(
            _dpo_item(
                "gui_procedure",
                f"Which GUI control triggers {name} (`{cid}`)?",
                f"Trigger **{name}** using verified control element ID "
                f"`{c_planes['gui'].get('element_id', '')}`.",
                f"Click the 'Run {name}' button in the top navigation bar.",
                doc,
            )
        )
    for limit in comp.get("limitations", []):
        pairs.append(
            _dpo_item(
                "boundary_and_negative",
                f"Can I run {name} (`{cid}`) without restrictions on any input or hardware?",
                f"No. **{name}** (`{cid}`) enforces this operational constraint: {limit}",
                f"Yes, {name} automatically scales to any resolution and hardware "
                f"configuration without extra flags or limits.",
                doc,
            )
        )
    return pairs


def _dpo_from_capabilities(doc: KnowledgeDocument) -> list[dict[str, Any]]:
    """Synthesizes DPO pairs from control planes, IDs, and negative boundaries."""
    structured = (doc.metadata or {}).get("structured_data")
    if not isinstance(structured, dict):
        return []

    pairs: list[dict[str, Any]] = []
    planes = structured.get("control_planes", {})
    flags = (
        bool(planes.get("gui", {}).get("available", False)),
        bool(planes.get("cli", {}).get("available", False)),
        bool(planes.get("api", {}).get("available", False)),
    )

    active_labels = [
        lbl
        for key, lbl in (("gui", "GUI"), ("cli", "CLI"), ("api", "API"), ("sdk", "SDK"))
        if planes.get(key, {}).get("available", False)
    ]
    active_summary = ", ".join(active_labels) if active_labels else "the Python SDK"

    # 1. Phantom control-plane DPO pairs
    phantom_hallucinations = {
        "gui": "Open the web dashboard on port 3000 and click 'Start Run'.",
        "cli": "Run `lem-cli run --all --auto` in your terminal.",
        "api": "Send `POST /api/v1/execute` to `http://localhost:8080`.",
    }
    for key, label in (("gui", "GUI"), ("cli", "CLI"), ("api", "API")):
        if not planes.get(key, {}).get("available", False):
            pairs.append(
                _dpo_item(
                    "boundary_and_negative",
                    f"How do I trigger a workflow using the {label}?",
                    f"This project does not expose an active {label} control "
                    f"plane (`control_planes.{key}.available = false`). "
                    f"Please use one of the active interfaces: {active_summary}.",
                    phantom_hallucinations[key],
                    doc,
                )
            )

    for comp in structured.get("components", []):
        pairs.extend(_dpo_component_pairs(comp, flags, doc))

    return pairs


def _dpo_from_pathologies(doc: KnowledgeDocument) -> list[dict[str, Any]]:
    """Synthesizes DPO pairs contrasting documented pathology fixes vs generic guesses."""
    if (doc.metadata or {}).get("role") != "pathology_guide":
        return []

    pairs: list[dict[str, Any]] = []
    blocks = re.split(r"(?=^### \[?PATHOLOGY-)", doc.content, flags=re.MULTILINE)
    for blk in blocks:
        m = re.match(r"^### \[?(PATHOLOGY-[\w-]+)\]?:?\s*(.+)", blk)
        if not m:
            continue
        pid, title = m.group(1), m.group(2).strip()
        pairs.append(
            _dpo_item(
                "troubleshooting_diagnostic",
                f"How do I diagnose and fix {title} ({pid})?",
                blk.strip(),
                f"Restart the service, clear your temporary cache directory, and "
                f"reinstall dependencies with `--force-reinstall` to resolve {title}.",
                doc,
            )
        )
    return pairs


@register_synthesizer("canonical_docs_dpo")
def synthesize_canonical_docs_dpo(
    documents: list[KnowledgeDocument],
    **_: Any,
) -> list[dict[str, Any]]:
    """Synthesizes deduplicated DPO preference pairs from KnowledgeDocuments."""
    raw: list[dict[str, Any]] = []
    for doc in documents:
        role = (doc.metadata or {}).get("role")
        if role == "capabilities_manifest":
            raw.extend(_dpo_from_capabilities(doc))
        elif role == "pathology_guide":
            raw.extend(_dpo_from_pathologies(doc))

    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for item in raw:
        key = item["prompt"][1]["content"].lower()
        if key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped
