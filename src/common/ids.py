"""Deterministic, write-hotspot-free ID generators matching the GraphRAG TDD."""

from __future__ import annotations

import hashlib


def _sha256_hex(value: str, length: int = 32) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def make_doc_id(uri: str) -> str:
    """Deterministic document ID derived from canonical GCS URI."""
    return f"doc_{_sha256_hex(uri.strip())}"


def make_content_hash(raw_bytes: bytes) -> str:
    """Full SHA-256 content hash for document-level deduplication."""
    return hashlib.sha256(raw_bytes).hexdigest()


def make_chunk_id(doc_id: str, section_path: str, text: str) -> str:
    """Content-addressed chunk ID so unchanged chunks skip Stage 2 re-extraction."""
    normalized = f"{doc_id}||{section_path.strip()}||{text.strip()}"
    return f"chk_{_sha256_hex(normalized)}"


def normalize_entity_name(name: str) -> str:
    return " ".join(name.strip().lower().split())


def make_entity_id(name: str, entity_type: str) -> str:
    norm = f"{normalize_entity_name(name)}||{entity_type.strip().lower()}"
    return f"ent_{_sha256_hex(norm)}"


def make_rel_id(entity_id: str, rel_type: str, dst_entity_id: str, source_chunk_id: str) -> str:
    payload = f"{entity_id}||{rel_type.strip().upper()}||{dst_entity_id}||{source_chunk_id}"
    return f"rel_{_sha256_hex(payload)}"


def make_merge_id(kept_entity_id: str, merged_entity_id: str) -> str:
    payload = f"{kept_entity_id}<-{merged_entity_id}"
    return f"mrg_{_sha256_hex(payload)}"
