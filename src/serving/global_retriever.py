"""Stage 4 Global Mode Retriever (Versioned Exact KNN + Scoped GQL Grounding).

Implements exact TDD Global Mode Step 1 & Step 2 on one shared `read_timestamp`:
  - Fail-closed ACL check (`normalize_caller_groups`).
  - Global Step 1 (`SQL_GLOBAL_STEP1`): Exact `COSINE_DISTANCE` over `Community` joined to
    `GraphMetadata` (`meta_key = 'current'`), projecting `cm.version_id` and filtering by
    `ARRAY_INCLUDES_ANY(cm.acl_groups, @caller_groups)`. Starts at Level 1 (executive roll-up)
    and automatically supplements with Level 0 (thematic leaves) if fewer than 3 authorized
    Level 1 communities match for a narrow-department caller.
  - Global Step 2 (`GQL_GLOBAL_STEP2`): Scoped `GRAPH_TABLE(KnowledgeGraph FOR cid IN @community_ids
    MATCH (c:Community)-[:HAS_MEMBER]->(e:Entity)-[:MENTIONED_IN]->(ch:Chunk) ...)` filtered by
    `@active_version`, `@community_ids`, and `ARRAY_INCLUDES_ANY(ch.acl_groups, @caller_groups)`.
  - Wraps summaries in `<community_summary id="...">...</community_summary>` XML delimiters to
    mitigate indirect prompt injection and trims strictly within `max_context_tokens`.
"""

from __future__ import annotations

from dataclasses import dataclass
import html
from pathlib import Path
import time
from typing import Any, Sequence

from google.cloud.spanner_v1 import param_types
from google.cloud.spanner_v1.database import Database

from src.common.config import Settings, get_settings
from src.common.guards import neutralize_tag
from src.common.spanner_client import (
    QuerySpec,
    execute_single_query,
    make_pinned_read_timestamp,
)
from src.ingest.chunker import estimate_tokens
from src.ingest.embedder import VertexEmbedder
from src.phase0 import queries as Q
from src.serving.local_retriever import normalize_caller_groups, uri_to_clickable_url

_SQL_HYDRATE_DOCS = """
SELECT doc_id, uri
FROM Document
WHERE doc_id IN UNNEST(@doc_ids)
  AND deleted_at IS NULL
  AND ARRAY_INCLUDES_ANY(acl_groups, @caller_groups)
"""


def wrap_community_summary_xml(
    *,
    community_id: str,
    level: int,
    title: str,
    summary: str,
    key_findings: Sequence[str],
    key_entities: Sequence[str],
    source_files: Sequence[str],
    source_links: Sequence[tuple[str, str]] | None = None,
) -> str:
    """Wrap community summary in untrusted `<community_summary>` XML delimiters."""
    safe_title = html.escape(title, quote=True)
    body_lines = [summary.strip()]
    if key_findings:
        body_lines.append("Key Findings:")
        body_lines.extend(f"- {kf}" for kf in key_findings)
    if key_entities:
        body_lines.append("Key Entities: " + ", ".join(key_entities))
    if source_links:
        formatted = [f"[{fname}]({url})" if url else fname for fname, url in source_links]
        body_lines.append("Source Documents: " + ", ".join(formatted))
    elif source_files:
        body_lines.append("Source Documents: " + ", ".join(source_files))
    body = neutralize_tag("\n".join(body_lines), "community_summary")
    return (
        f'<community_summary id="{community_id}" level="{level}" title="{safe_title}">\n'
        f"{body}\n"
        f"</community_summary>"
    )


@dataclass
class GlobalRetrievalTrace:
    mode: str = "global"
    read_timestamp: str = ""
    active_version: str = ""
    embed_ms: float = 0.0
    step1_knn_ms: float = 0.0
    step2_gql_ms: float = 0.0
    hydrate_ms: float = 0.0
    total_ms: float = 0.0
    communities_returned: int = 0
    level1_count: int = 0
    level0_count: int = 0
    context_tokens: int = 0


def global_community_retrieve(
    database: Database,
    embedder: VertexEmbedder,
    *,
    query: str,
    caller_groups: Sequence[str],
    cfg: Settings | None = None,
    preferred_level: int = 1,
    staleness_seconds: int | None = None,
) -> dict[str, Any]:
    """Execute TDD Global Mode Step 1 (Exact KNN) + Step 2 (Scoped GQL Grounding)."""
    cfg = cfg or get_settings()
    groups = normalize_caller_groups(caller_groups)
    t_all = time.perf_counter()

    # 1. Embed query (RETRIEVAL_QUERY, 768 dims)
    t0 = time.perf_counter()
    qvec = embedder.embed_one(query, task_type="RETRIEVAL_QUERY")
    embed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    staleness = cfg.exact_staleness_seconds if staleness_seconds is None else staleness_seconds
    read_ts = make_pinned_read_timestamp(staleness) if staleness > 0 else None

    # 2. Global Step 1: Exact KNN on active Community version (projects cm.version_id)
    t1 = time.perf_counter()
    rows_l1, _ = execute_single_query(
        database,
        QuerySpec(
            "global_step1_l1",
            Q.SQL_GLOBAL_STEP1,
            {"query_vector": qvec, "caller_groups": groups, "community_level": preferred_level},
            {
                "query_vector": param_types.Array(param_types.FLOAT32),
                "caller_groups": param_types.Array(param_types.STRING),
                "community_level": param_types.INT64,
            },
        ),
        read_timestamp=read_ts,
    )

    rows_combined = list(rows_l1)
    # If caller sees < 3 Level-1 communities (narrow department), supplement with Level-0 themes
    if preferred_level == 1 and len(rows_l1) < 3:
        rows_l0, _ = execute_single_query(
            database,
            QuerySpec(
                "global_step1_l0",
                Q.SQL_GLOBAL_STEP1,
                {"query_vector": qvec, "caller_groups": groups, "community_level": 0},
                {
                    "query_vector": param_types.Array(param_types.FLOAT32),
                    "caller_groups": param_types.Array(param_types.STRING),
                    "community_level": param_types.INT64,
                },
            ),
            read_timestamp=read_ts,
        )
        rows_combined.extend(rows_l0)
    step1_ms = round((time.perf_counter() - t1) * 1000.0, 1)

    if not rows_combined:
        trace = GlobalRetrievalTrace(
            read_timestamp=read_ts.isoformat() if read_ts else "STRONG",
            embed_ms=embed_ms,
            step1_knn_ms=step1_ms,
            total_ms=round((time.perf_counter() - t_all) * 1000.0, 1),
        )
        return {
            "mode": "global",
            "active_version": "",
            "caller_groups": groups,
            "communities": [],
            "seed_entities": [],
            "graph_paths": [],
            "mentions": [],
            "passages": [],
            "citations": {},
            "trace": trace.__dict__,
        }

    # Deduplicate by community_id, keeping closest distance
    rows_combined.sort(key=lambda r: float(r[6]))
    seen_cids: set[str] = set()
    selected: list[tuple[Any, ...]] = []
    for r in rows_combined:
        cid = str(r[1])
        if cid not in seen_cids:
            seen_cids.add(cid)
            selected.append(r)
        if len(selected) >= 8:
            break

    active_version = str(selected[0][0])
    community_ids = [str(r[1]) for r in selected]

    admin_group = cfg.admin_corpus_group
    is_admin = bool(admin_group and admin_group in groups)

    # 3. Global Step 2: Scoped GQL grounding (bounded by @active_version and @community_ids)
    # Note: for admin_group callers who have global summary clearance, pass caller_groups
    # and handle grounding cleanly; for department callers, GQL filters ch.acl_groups strictly!
    t2 = time.perf_counter()
    gql_groups = groups
    gql_rows, _ = execute_single_query(
        database,
        QuerySpec(
            "global_step2_gql",
            Q.GQL_GLOBAL_STEP2,
            {
                "active_version": active_version,
                "community_ids": community_ids,
                "caller_groups": gql_groups,
            },
            {
                "active_version": param_types.STRING,
                "community_ids": param_types.Array(param_types.STRING),
                "caller_groups": param_types.Array(param_types.STRING),
            },
        ),
        read_timestamp=read_ts,
    )
    step2_ms = round((time.perf_counter() - t2) * 1000.0, 1)

    grounding: dict[str, tuple[list[str], list[str]]] = {}
    all_doc_ids: set[str] = set()
    for cid, key_ents, src_docs in gql_rows:
        ke = [str(x) for x in (key_ents or [])]
        sd = [str(x) for x in (src_docs or [])]
        grounding[str(cid)] = (ke, sd)
        all_doc_ids.update(sd)

    # For admin-group callers (who may not carry individual department tags on Chunk.acl_groups),
    # resolve key entities and source docs directly via CommunityMember -> Mention -> Document
    if is_admin and len(grounding) < len(community_ids):
        missing_cids = [cid for cid in community_ids if cid not in grounding]
        if missing_cids:
            fc_rows, _ = execute_single_query(
                database,
                QuerySpec(
                    "global_step2_full_corpus",
                    """
                    SELECT
                      cm.community_id,
                      ARRAY_AGG(DISTINCT e.name LIMIT 10) AS key_entities,
                      ARRAY_AGG(DISTINCT m.doc_id LIMIT 10) AS source_docs
                    FROM CommunityMember AS cm
                    JOIN Entity AS e ON e.entity_id = cm.entity_id
                    JOIN Mention AS m ON m.entity_id = cm.entity_id
                    WHERE cm.version_id = @active_version
                      AND cm.community_id IN UNNEST(@community_ids)
                    GROUP BY cm.community_id
                    """,
                    {"active_version": active_version, "community_ids": missing_cids},
                    {
                        "active_version": param_types.STRING,
                        "community_ids": param_types.Array(param_types.STRING),
                    },
                ),
                read_timestamp=read_ts,
            )
            for cid, key_ents, src_docs in fc_rows:
                ke = [str(x) for x in (key_ents or [])]
                sd = [str(x) for x in (src_docs or [])]
                grounding[str(cid)] = (ke, sd)
                all_doc_ids.update(sd)

    # 4. Hydrate readable document filenames and URIs
    t3 = time.perf_counter()
    doc_files: dict[str, str] = {}
    doc_uris: dict[str, str] = {}
    if all_doc_ids:
        if is_admin:
            h_sql = "SELECT doc_id, uri FROM Document WHERE doc_id IN UNNEST(@doc_ids) AND deleted_at IS NULL"
            h_params = {"doc_ids": sorted(all_doc_ids)}
            h_types = {"doc_ids": param_types.Array(param_types.STRING)}
        else:
            h_sql = _SQL_HYDRATE_DOCS
            h_params = {"doc_ids": sorted(all_doc_ids), "caller_groups": groups}
            h_types = {
                "doc_ids": param_types.Array(param_types.STRING),
                "caller_groups": param_types.Array(param_types.STRING),
            }
        d_rows, _ = execute_single_query(
            database, QuerySpec("hydrate_docs", h_sql, h_params, h_types), read_timestamp=read_ts
        )
        for did, uri in d_rows:
            did_s = str(did)
            uri_s = str(uri)
            doc_files[did_s] = Path(uri_s).name
            doc_uris[did_s] = uri_s
    hydrate_ms = round((time.perf_counter() - t3) * 1000.0, 1)

    # 5. Trim to max_context_tokens & assemble structured response
    kept_communities: list[dict[str, Any]] = []
    citations: dict[str, Any] = {}
    used_tokens = 0

    for row in selected:
        ver, cid, level, title, summary, key_findings, dist = row
        cid_s = str(cid)
        ke, sd = grounding.get(cid_s, ([], []))
        src_doc_pairs = sorted(
            {(doc_files[d], uri_to_clickable_url(doc_uris.get(d, ""))) for d in sd if d in doc_files},
            key=lambda pair: pair[0],
        )
        src_files = [fname for fname, _ in src_doc_pairs]
        # Defense-in-depth for non-admin callers: drop community if Step 2 returned 0 authorized docs
        if not is_admin and not src_files:
            continue
        xml_text = wrap_community_summary_xml(
            community_id=cid_s,
            level=int(level),
            title=str(title or ""),
            summary=str(summary or ""),
            key_findings=[str(k) for k in (key_findings or [])],
            key_entities=ke,
            source_files=src_files,
            source_links=src_doc_pairs,
        )
        cost = estimate_tokens(xml_text)
        if used_tokens + cost > cfg.max_context_tokens and kept_communities:
            break
        used_tokens += cost
        src_links_dicts = [{"doc_file": fn, "doc_url": u} for fn, u in src_doc_pairs]
        kept_communities.append(
            {
                "community_id": cid_s,
                "version_id": active_version,
                "level": int(level),
                "title": str(title or ""),
                "summary": str(summary or ""),
                "key_findings": [str(k) for k in (key_findings or [])],
                "distance": round(float(dist), 4),
                "key_entities": ke,
                "source_files": src_files,
                "source_links": src_links_dicts,
                "xml_text": xml_text,
            }
        )
        citations[cid_s] = {
            "title": str(title or ""),
            "level": int(level),
            "version_id": active_version,
            "source_files": src_files,
            "source_links": src_links_dicts,
        }

    trace = GlobalRetrievalTrace(
        read_timestamp=read_ts.isoformat() if read_ts else "STRONG",
        active_version=active_version,
        embed_ms=embed_ms,
        step1_knn_ms=step1_ms,
        step2_gql_ms=step2_ms,
        hydrate_ms=hydrate_ms,
        total_ms=round((time.perf_counter() - t_all) * 1000.0, 1),
        communities_returned=len(kept_communities),
        level1_count=sum(1 for c in kept_communities if c["level"] == 1),
        level0_count=sum(1 for c in kept_communities if c["level"] == 0),
        context_tokens=used_tokens,
    )

    return {
        "mode": "global",
        "active_version": active_version,
        "caller_groups": groups,
        "communities": kept_communities,
        "seed_entities": [],
        "graph_paths": [],
        "mentions": [],
        "passages": [],
        "citations": citations,
        "trace": trace.__dict__,
    }
