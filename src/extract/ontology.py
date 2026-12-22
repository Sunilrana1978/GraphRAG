"""Stage 2 Configurable Knowledge Graph Ontology & Strict Pydantic Extraction Schema.

Loads entity types, aliases, relationship verbs, and extraction guidance from the YAML pack
configured by `ONTOLOGY_PATH` (default: `configs/ontologies/default.yaml`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from pydantic import BaseModel, Field, field_validator, model_validator
import yaml

from src.common.config import get_settings

_BUILTIN_ENTITY_TYPES: tuple[str, ...] = (
    "Organization",
    "Person",
    "Role",
    "Policy",
    "Program",
    "System",
    "Protocol",
    "Requirement",
    "Document",
    "Location",
    "Event",
    "Metric",
    "Concept",
)

_BUILTIN_ALIASES: dict[str, str] = {
    "org": "Organization",
    "company": "Organization",
    "vendor": "Organization",
    "agency": "Organization",
    "team": "Organization",
    "employee": "Role",
    "job_title": "Role",
    "title": "Role",
    "plan": "Program",
    "benefit": "Program",
    "benefitplan": "Program",
    "service": "System",
    "platform": "System",
    "tool": "System",
    "software": "System",
    "product": "System",
    "agent": "System",
    "api": "Protocol",
    "standard": "Protocol",
    "auth": "Protocol",
    "rule": "Policy",
    "regulation": "Policy",
    "law": "Policy",
    "guideline": "Policy",
    "limit": "Metric",
    "rate": "Metric",
    "cost": "Metric",
    "amount": "Metric",
    "date": "Event",
    "deadline": "Event",
    "process": "Requirement",
    "eligibility": "Requirement",
    "guide": "Document",
    "handbook": "Document",
    "form": "Document",
    "topic": "Concept",
}

_BUILTIN_REL_TYPES: tuple[str, ...] = (
    "PROVIDES",
    "OFFERS",
    "COVERS",
    "REQUIRES",
    "APPLIES_TO",
    "GOVERNS",
    "INTEGRATES_WITH",
    "AUTHENTICATES_VIA",
    "ROUTES_TO",
    "DEPENDS_ON",
    "MANAGES",
    "ADMINISTERS",
    "PART_OF",
    "SUPERSEDES",
    "REFERENCES",
    "HAS_LIMIT",
    "HAS_METRIC",
    "RELATED_TO",
)

_BUILTIN_GUIDANCE = (
    "1. Extract concrete, meaningful entities. Avoid generic stop-words like 'User', 'Document', "
    "'Section', or 'Page' unless tied to a named actor or system.\n"
    "2. Keep entity names clean and canonical. Do NOT merge distinct versions, tiers, or years.\n"
    "3. Ground EVERY description strictly in the chunk text (include exact numbers/dates/rules).\n"
    "4. Every relationship `source` and `target` MUST exactly match a `name` in `entities`.\n"
    "5. Assign honest `confidence` between 0.5 and 1.0.\n"
    "6. If the chunk contains no substantive factual claims, return empty arrays."
)


@dataclass(frozen=True)
class OntologyPack:
    entity_types: tuple[str, ...]
    type_aliases: dict[str, str]
    recommended_rel_types: tuple[str, ...]
    fallback_entity_type: str
    extraction_guidance: str


def load_ontology_pack(path: str | Path | None = None) -> OntologyPack:
    """Load an ontology YAML pack from `path` (or `ONTOLOGY_PATH` in env / .env), with safe built-in defaults."""
    target = path or get_settings().ontology_path
    p = Path(target)
    if not p.is_file():
        return OntologyPack(
            entity_types=_BUILTIN_ENTITY_TYPES,
            type_aliases=dict(_BUILTIN_ALIASES),
            recommended_rel_types=_BUILTIN_REL_TYPES,
            fallback_entity_type="Concept",
            extraction_guidance=_BUILTIN_GUIDANCE,
        )
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    entity_types = tuple(str(x).strip() for x in raw.get("entity_types", _BUILTIN_ENTITY_TYPES) if str(x).strip())
    if not entity_types:
        entity_types = _BUILTIN_ENTITY_TYPES
    fallback = str(raw.get("fallback_entity_type", entity_types[-1])).strip()
    if fallback not in entity_types:
        fallback = entity_types[-1]
    aliases = {
        str(k).strip().lower(): str(v).strip()
        for k, v in (raw.get("type_aliases") or _BUILTIN_ALIASES).items()
        if str(v).strip() in entity_types
    }
    rel_types = tuple(
        str(x).strip().upper()
        for x in raw.get("recommended_rel_types", _BUILTIN_REL_TYPES)
        if str(x).strip()
    )
    guidance = str(raw.get("extraction_guidance", _BUILTIN_GUIDANCE)).strip()
    return OntologyPack(
        entity_types=entity_types,
        type_aliases=aliases,
        recommended_rel_types=rel_types or _BUILTIN_REL_TYPES,
        fallback_entity_type=fallback,
        extraction_guidance=guidance,
    )


ACTIVE_ONTOLOGY: OntologyPack = load_ontology_pack()
ENTITY_TYPES: tuple[str, ...] = ACTIVE_ONTOLOGY.entity_types
RECOMMENDED_REL_TYPES: tuple[str, ...] = ACTIVE_ONTOLOGY.recommended_rel_types
_TYPE_ALIAS_MAP: dict[str, str] = ACTIVE_ONTOLOGY.type_aliases


def coerce_entity_type(raw_type: str, pack: OntologyPack | None = None) -> str:
    ont = pack or ACTIVE_ONTOLOGY
    cleaned = raw_type.strip()
    if cleaned in ont.entity_types:
        return cleaned
    low = cleaned.lower().replace(" ", "_")
    for canonical in ont.entity_types:
        if canonical.lower() == low:
            return canonical
    for key in (low, low.replace("_", "")):  # "Benefit Plan" matches the "benefitplan" alias
        if key in ont.type_aliases:
            return ont.type_aliases[key]
    return ont.fallback_entity_type


def normalize_rel_type(raw_rel: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", raw_rel.strip()).strip("_").upper()
    return (cleaned or "RELATED_TO")[:128]


class ExtractedEntity(BaseModel):
    name: str = Field(..., min_length=1, max_length=512, description="Canonical entity name as stated in text.")
    type: str = Field(..., description="Entity ontology type from the active ontology pack.")
    description: str = Field(
        ...,
        min_length=1,
        max_length=1500,
        description="Concise factual description grounded strictly in this chunk.",
    )

    @field_validator("name", "description", mode="before")
    @classmethod
    def _strip_text(cls, v: object) -> str:
        return " ".join(str(v or "").split()).strip()

    @field_validator("description", mode="before")
    @classmethod
    def _cap_description(cls, v: object) -> str:
        return " ".join(str(v or "").split())[:1500]

    @field_validator("type", mode="before")
    @classmethod
    def _normalize_type(cls, v: object) -> str:
        return coerce_entity_type(str(v or ""))


class ExtractedRelationship(BaseModel):
    source: str = Field(..., min_length=1, max_length=512, description="Exact name of source entity from entities list.")
    target: str = Field(..., min_length=1, max_length=512, description="Exact name of target entity from entities list.")
    type: str = Field(..., min_length=1, max_length=128, description="UPPER_SNAKE_CASE relationship verb.")
    description: str = Field(
        ...,
        min_length=1,
        max_length=1500,
        description="Concise factual justification grounded strictly in this chunk.",
    )
    confidence: float = Field(default=0.85, ge=0.0, le=1.0, description="Extraction confidence in [0.0, 1.0].")

    @field_validator("source", "target", "description", mode="before")
    @classmethod
    def _strip_fields(cls, v: object) -> str:
        return " ".join(str(v or "").split()).strip()

    @field_validator("description", mode="before")
    @classmethod
    def _cap_description(cls, v: object) -> str:
        return " ".join(str(v or "").split())[:1500]

    @field_validator("type", mode="before")
    @classmethod
    def _norm_rel(cls, v: object) -> str:
        return normalize_rel_type(str(v or ""))


class ChunkExtractionResult(BaseModel):
    entities: list[ExtractedEntity] = Field(default_factory=list)
    relationships: list[ExtractedRelationship] = Field(default_factory=list)

    @model_validator(mode="after")
    def _drop_self_loops_and_dedup(self) -> "ChunkExtractionResult":
        ent_map: dict[tuple[str, str], ExtractedEntity] = {}
        name_lookup: dict[str, str] = {}
        for e in self.entities:
            key = (e.name.lower(), e.type)
            prev = ent_map.get(key)
            if prev is None or len(e.description) > len(prev.description):
                ent_map[key] = e
            name_lookup[e.name.lower()] = e.name
        self.entities = list(ent_map.values())

        clean_rels: list[ExtractedRelationship] = []
        seen_rel: set[tuple[str, str, str]] = set()
        for r in self.relationships:
            src_low = r.source.lower()
            dst_low = r.target.lower()
            if src_low == dst_low:
                continue
            if src_low not in name_lookup or dst_low not in name_lookup:
                continue
            r.source = name_lookup[src_low]
            r.target = name_lookup[dst_low]
            sig = (src_low, r.type, dst_low)
            if sig in seen_rel:
                continue
            seen_rel.add(sig)
            clean_rels.append(r)
        self.relationships = clean_rels
        return self
