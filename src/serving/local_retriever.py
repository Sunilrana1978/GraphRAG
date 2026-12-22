"""Stage 4 Local Graph Retrieval Engine (`local_graph_retrieve`) & Vector Backout Path.

Implements every TDD Stage 4 retrieval & security invariant:
  - Fail-closed ACL check (raises PermissionError if caller_groups is empty).
  - One shared `read_timestamp` (default `now - 15s` exact staleness) across separate single-use
    Spanner snapshots executed concurrently (thread-safe, point-in-time consistent).
  - Parallel hybrid seeds: Entity Vec (1a) + Entity FTS (1b) + Chunk Vec (1c) + Chunk FTS (1d),
    plus automatic high-selectivity `DocumentAcl` exact-KNN fallback (1e) + `MentionByChunkIdx`
    seed enrichment when caller has <= `exact_knn_doc_threshold` permitted docs.
  - Seeded Hop 1 (2a) -> cycle-safe Hop 2 (2b) + chunk-scoped Mention descriptions (2c), with
    edge deduplication keeping `MIN(hop_dist)` and defense-in-depth ACL checks on every table.
  - Token-budget trimming (`<= 8,000` tokens) and `<source_chunk>` XML prompt-injection delimiters.
  - Vector-only baseline retriever (`vector_only_retrieve`) behind feature flag for instant backout
    and side-by-side Phase 2 evaluation.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
import html
from pathlib import Path
import time
from typing import Any, Sequence
from urllib.parse import quote

from google.cloud.spanner_v1 import param_types
from google.cloud.spanner_v1.database import Database

from src.common.config import Settings, get_settings
from src.common.guards import neutralize_tag
from src.common.fts import sanitize_fts_query
from src.common.spanner_client import (
    QuerySpec,
    execute_single_query,
    make_pinned_read_timestamp,
)
from src.ingest.chunker import estimate_tokens
from src.ingest.embedder import VertexEmbedder
from src.phase0 import queries as Q

_SQL_PERMITTED_DOC_COUNT = """
SELECT COUNT(DISTINCT doc_id)
FROM DocumentAcl
WHERE acl_group IN UNNEST(@caller_groups)
"""

_SQL_MENTION_SEEDS_FOR_CHUNKS = """
SELECT DISTINCT m.entity_id, e.name, e.type
FROM Mention@{FORCE_INDEX=MentionByChunkIdx} AS m
JOIN Entity AS e ON e.entity_id = m.entity_id
WHERE m.doc_id IN UNNEST(@doc_ids)
  AND m.chunk_id IN UNNEST(@chunk_ids)
  AND ARRAY_INCLUDES_ANY(m.acl_groups, @caller_groups)
  AND ARRAY_INCLUDES_ANY(e.acl_groups, @caller_groups)
LIMIT 20
"""

_SQL_HYDRATE_ENTITIES = """
SELECT entity_id, name, type
FROM Entity
WHERE entity_id IN UNNEST(@entity_ids)
  AND ARRAY_INCLUDES_ANY(acl_groups, @caller_groups)
"""

_SQL_HYDRATE_DOCS = """
SELECT doc_id, uri
FROM Document
WHERE doc_id IN UNNEST(@doc_ids)
  AND deleted_at IS NULL
  AND ARRAY_INCLUDES_ANY(acl_groups, @caller_groups)
"""

_SQL_HYDRATE_CHUNKS = """
SELECT doc_id, chunk_id, parent_chunk_id, section_path, page, text
FROM Chunk
WHERE doc_id IN UNNEST(@doc_ids)
  AND chunk_id IN UNNEST(@chunk_ids)
  AND ARRAY_INCLUDES_ANY(acl_groups, @caller_groups)
"""


def normalize_caller_groups(caller_groups: Sequence[str] | None) -> list[str]:
    """Fail closed if caller_groups is missing or empty."""
    cleaned = sorted({str(g).strip() for g in (caller_groups or []) if str(g).strip()})
    if not cleaned:
        raise PermissionError("Access denied: verified caller_groups are required (fail-closed ACL).")
    return cleaned


def uri_to_clickable_url(uri: str, page: int | None = None) -> str:
    """Convert a stored Document.uri (`gs://...` or `https://...`) into a clickable browser URL.

    Percent-encodes spaces, parentheses `()`, `&`, etc. so Markdown hyperlinks `[title](url)`
    remain valid for filenames with spaces and parentheses (e.g., `Example Handbook (2025).pdf`).
    Appends `#page=<N>` for PDF documents when `page > 0`.
    """
    raw = str(uri or "").strip()
    if not raw:
        return ""
    if raw.startswith(("http://", "https://")):
        url = raw
        if page and page > 0 and "#" not in url and url.split("?", 1)[0].lower().endswith(".pdf"):
            url = f"{url}#page={int(page)}"
        return url
    if raw.startswith("gs://"):
        rest = raw[5:]
        if "/" not in rest:
            return f"https://storage.cloud.google.com/{quote(rest, safe='')}"
        bucket, obj_path = rest.split("/", 1)
        encoded_obj = quote(obj_path, safe="/")
        url = f"https://storage.cloud.google.com/{quote(bucket, safe='')}/{encoded_obj}"
        if page and page > 0 and obj_path.lower().endswith(".pdf"):
            url = f"{url}#page={int(page)}"
        return url
    return raw


def wrap_source_chunk_xml(
    *,
    chunk_id: str,
    doc_file: str,
    section_path: str,
    page: int,
    text: str,
    doc_url: str = "",
) -> str:
    """Wrap retrieved passage in untrusted `<source_chunk>` XML delimiters (prompt-injection defense)."""
    safe_doc = html.escape(doc_file, quote=True)
    safe_sec = html.escape(section_path, quote=True)
    safe_text = neutralize_tag(text, "source_chunk")
    url_attr = f' url="{html.escape(doc_url, quote=True)}"' if doc_url else ""
    return (
        f'<source_chunk id="{chunk_id}" doc="{safe_doc}" section="{safe_sec}" page="{page}"{url_attr}>\n'
        f"{safe_text}\n"
        f"</source_chunk>"
    )


@dataclass
class RetrievalTrace:
    mode: str
    read_timestamp: str
    permitted_doc_count: int = 0
    used_exact_fallback: bool = False
    embed_ms: float = 0.0
    seed_ms: float = 0.0
    hop1_mentions_ms: float = 0.0
    hop2_ms: float = 0.0
    hydrate_ms: float = 0.0
    total_ms: float = 0.0
    seed_entity_count: int = 0
    seed_chunk_count: int = 0
    hop1_edge_count: int = 0
    hop2_edge_count: int = 0
    passages_returned: int = 0
    context_tokens: int = 0


@dataclass
class _EdgeRec:
    hop_dist: int
    src_id: str
    rel_type: str
    rel_desc: str
    dst_id: str
    source_chunk_id: str
    doc_id: str
    confidence: float


def _run_specs_pinned(
    database: Database,
    specs: list[QuerySpec],
    read_ts: datetime | None,
) -> dict[str, list[tuple[Any, ...]]]:
    """Run independent QuerySpecs concurrently on separate single-use snapshots pinned to `read_ts`."""
    if not specs:
        return {}
    if len(specs) == 1:
        rows, _ = execute_single_query(database, specs[0], read_timestamp=read_ts)
        return {specs[0].name: rows}

    out: dict[str, list[tuple[Any, ...]]] = {}
    with ThreadPoolExecutor(max_workers=len(specs)) as pool:
        futs = {
            pool.submit(execute_single_query, database, spec, read_ts): spec.name
            for spec in specs
        }
        for fut, name in futs.items():
            rows, _ = fut.result()
            out[name] = rows
    return out


def _trim_to_token_budget(
    *,
    graph_paths: list[dict[str, Any]],
    mentions: list[dict[str, Any]],
    ordered_passages: list[dict[str, Any]],
    max_context_tokens: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], int]:
    """Trim graph paths (preserving both 1-hop & 2-hop), mentions, and passages within `max_context_tokens`."""
    used_tokens = 0
    path_budget = int(max_context_tokens * 0.28)
    mention_budget = int(max_context_tokens * 0.14)

    # Reserve slots for both 1-hop (up to 18) and 2-hop (up to 7) paths so 2-hop bridges aren't starved
    hop1_paths = [gp for gp in graph_paths if gp.get("hop_dist", 1) == 1][:18]
    hop2_paths = [gp for gp in graph_paths if gp.get("hop_dist", 1) >= 2][:7]
    balanced_paths = hop1_paths + hop2_paths

    kept_paths: list[dict[str, Any]] = []
    for gp in balanced_paths:
        cost = estimate_tokens(
            f"{gp['source']} -[{gp['rel_type']}]-> {gp['target']}: {gp['description']} [{gp['source_chunk_id']}]"
        )
        if used_tokens + cost > path_budget and kept_paths:
            break
        kept_paths.append(gp)
        used_tokens += cost

    kept_mentions: list[dict[str, Any]] = []
    mention_used = 0
    for m in mentions:
        cost = estimate_tokens(f"{m['entity_name']}: {m['description']} [{m['chunk_id']}]")
        if mention_used + cost > mention_budget and kept_mentions:
            break
        if used_tokens + cost > max_context_tokens:
            break
        kept_mentions.append(m)
        mention_used += cost
        used_tokens += cost

    kept_passages: list[dict[str, Any]] = []
    for p in ordered_passages:
        cost = estimate_tokens(p["xml_text"])
        if used_tokens + cost > max_context_tokens and kept_passages:
            break
        if used_tokens + cost > max_context_tokens:
            # Truncate single oversized passage safely if it's the only passage
            avail_chars = max(200, int((max_context_tokens - used_tokens) * 2.8))
            p = dict(p)
            p["text"] = p["text"][:avail_chars] + "..."
            p["xml_text"] = wrap_source_chunk_xml(
                chunk_id=p["chunk_id"],
                doc_file=p["doc_file"],
                section_path=p["section_path"],
                page=p["page"],
                text=p["text"],
                doc_url=p.get("doc_url", ""),
            )
            cost = estimate_tokens(p["xml_text"])
        kept_passages.append(p)
        used_tokens += cost

    return kept_paths, kept_mentions, kept_passages, used_tokens


def vector_only_retrieve(
    database: Database,
    embedder: VertexEmbedder,
    *,
    query: str,
    caller_groups: Sequence[str],
    cfg: Settings | None = None,
    staleness_seconds: int | None = None,
) -> dict[str, Any]:
    """Phase 0 hybrid vector + FTS baseline with no graph traversal (feature-flag backout path)."""
    cfg = cfg or get_settings()
    groups = normalize_caller_groups(caller_groups)
    t_all = time.perf_counter()

    # 1. Embed query
    t0 = time.perf_counter()
    qvec = embedder.embed_one(query, task_type="RETRIEVAL_QUERY")
    embed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    staleness = cfg.exact_staleness_seconds if staleness_seconds is None else staleness_seconds
    read_ts = make_pinned_read_timestamp(staleness) if staleness > 0 else None
    fts_q = sanitize_fts_query(query)

    # 2. Parallel pinned-snapshot chunk seeds (1c Vec + 1d FTS + permitted doc count)
    t1 = time.perf_counter()
    specs = [
        QuerySpec(
            "permitted_docs",
            _SQL_PERMITTED_DOC_COUNT,
            {"caller_groups": groups},
            {"caller_groups": param_types.Array(param_types.STRING)},
        ),
        QuerySpec(
            "1c_chunk_vec",
            Q.SQL_SEED_CHUNKS_VEC,
            {"query_vector": qvec, "caller_groups": groups, "top_k": cfg.seed_top_k},
            {
                "query_vector": param_types.Array(param_types.FLOAT32),
                "caller_groups": param_types.Array(param_types.STRING),
                "top_k": param_types.INT64,
            },
        ),
    ]
    if fts_q:
        specs.append(
            QuerySpec(
                "1d_chunk_fts",
                Q.SQL_SEED_CHUNKS_FTS,
                {"sanitized_fts_query": fts_q, "caller_groups": groups, "top_k": cfg.seed_top_k},
                {
                    "sanitized_fts_query": param_types.STRING,
                    "caller_groups": param_types.Array(param_types.STRING),
                    "top_k": param_types.INT64,
                },
            )
        )
    seed_res = _run_specs_pinned(database, specs, read_ts)
    permitted_docs = int(seed_res["permitted_docs"][0][0]) if seed_res.get("permitted_docs") else 0

    chunk_vec_rows = seed_res.get("1c_chunk_vec", [])
    chunk_fts_rows = seed_res.get("1d_chunk_fts", [])
    chunk_exact_rows: list[tuple[Any, ...]] = []
    used_exact = False

    if permitted_docs > 0 and (
        permitted_docs <= cfg.exact_knn_doc_threshold or len(chunk_vec_rows) < cfg.seed_top_k
    ):
        used_exact = True
        exact_res = _run_specs_pinned(
            database,
            [
                QuerySpec(
                    "1e_exact",
                    Q.SQL_SEED_CHUNKS_EXACT_FALLBACK,
                    {"query_vector": qvec, "caller_groups": groups, "top_k": cfg.seed_top_k},
                    {
                        "query_vector": param_types.Array(param_types.FLOAT32),
                        "caller_groups": param_types.Array(param_types.STRING),
                        "top_k": param_types.INT64,
                    },
                )
            ],
            read_ts,
        )
        chunk_exact_rows = exact_res["1e_exact"]
    seed_ms = round((time.perf_counter() - t1) * 1000.0, 1)

    chunk_map: dict[str, tuple[str, str, str | None, str, int, str]] = {}
    for row in chunk_vec_rows + chunk_fts_rows + chunk_exact_rows:
        cid = str(row[1])
        if cid not in chunk_map:
            chunk_map[cid] = (str(row[0]), cid, row[2], str(row[3] or ""), int(row[4] or 1), str(row[5] or ""))

    ranked_lists = [
        [str(r[1]) for r in chunk_vec_rows],
        [str(r[1]) for r in chunk_fts_rows],
    ]
    if chunk_exact_rows:
        ranked_lists.append([str(r[1]) for r in chunk_exact_rows])
    fused = Q.rrf_merge(ranked_lists)

    # Hydrate doc filenames and URIs
    t2 = time.perf_counter()
    doc_ids = sorted({chunk_map[cid][0] for cid, _ in fused if cid in chunk_map})
    doc_files: dict[str, str] = {}
    doc_uris: dict[str, str] = {}
    if doc_ids:
        hres = _run_specs_pinned(
            database,
            [
                QuerySpec(
                    "docs",
                    _SQL_HYDRATE_DOCS,
                    {"doc_ids": doc_ids, "caller_groups": groups},
                    {
                        "doc_ids": param_types.Array(param_types.STRING),
                        "caller_groups": param_types.Array(param_types.STRING),
                    },
                )
            ],
            read_ts,
        )
        for did, uri in hres["docs"]:
            did_s = str(did)
            uri_s = str(uri)
            doc_files[did_s] = Path(uri_s).name
            doc_uris[did_s] = uri_s
    hydrate_ms = round((time.perf_counter() - t2) * 1000.0, 1)

    passages_raw: list[dict[str, Any]] = []
    for cid, score in fused:
        doc_id, chunk_id, _parent, sec, page, txt = chunk_map[cid]
        if doc_id not in doc_files:
            continue  # Skip if doc was tombstoned/unauthorized at read_ts
        dfile = doc_files[doc_id]
        durl = uri_to_clickable_url(doc_uris.get(doc_id, ""), page=page)
        passages_raw.append(
            {
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "doc_file": dfile,
                "doc_url": durl,
                "section_path": sec,
                "page": page,
                "rrf_score": round(score, 5),
                "text": txt,
                "xml_text": wrap_source_chunk_xml(
                    chunk_id=chunk_id,
                    doc_file=dfile,
                    section_path=sec,
                    page=page,
                    text=txt,
                    doc_url=durl,
                ),
            }
        )

    _, _, kept_passages, ctx_tokens = _trim_to_token_budget(
        graph_paths=[],
        mentions=[],
        ordered_passages=passages_raw,
        max_context_tokens=cfg.max_context_tokens,
    )

    trace = RetrievalTrace(
        mode="vector",
        read_timestamp=read_ts.isoformat() if read_ts else "STRONG",
        permitted_doc_count=permitted_docs,
        used_exact_fallback=used_exact,
        embed_ms=embed_ms,
        seed_ms=seed_ms,
        hydrate_ms=hydrate_ms,
        total_ms=round((time.perf_counter() - t_all) * 1000.0, 1),
        seed_chunk_count=len(fused),
        passages_returned=len(kept_passages),
        context_tokens=ctx_tokens,
    )

    return {
        "mode": "vector",
        "caller_groups": groups,
        "seed_entities": [],
        "graph_paths": [],
        "mentions": [],
        "passages": kept_passages,
        "citations": {
            p["chunk_id"]: {
                "doc_file": p["doc_file"],
                "doc_url": p["doc_url"],
                "section_path": p["section_path"],
                "page": p["page"],
            }
            for p in kept_passages
        },
        "trace": trace.__dict__,
    }


def local_graph_retrieve(
    database: Database,
    embedder: VertexEmbedder,
    *,
    query: str,
    caller_groups: Sequence[str],
    cfg: Settings | None = None,
    staleness_seconds: int | None = None,
    include_parent_chunks: bool = True,
) -> dict[str, Any]:
    """Full TDD Stage 4 Local Graph Retrieval (Parallel Seeds -> 2-Hop GQL -> Mentions -> XML Budget)."""
    cfg = cfg or get_settings()
    groups = normalize_caller_groups(caller_groups)
    t_all = time.perf_counter()

    # 1. Embed query (RETRIEVAL_QUERY, 768-dim)
    t0 = time.perf_counter()
    qvec = embedder.embed_one(query, task_type="RETRIEVAL_QUERY")
    embed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    staleness = cfg.exact_staleness_seconds if staleness_seconds is None else staleness_seconds
    read_ts = make_pinned_read_timestamp(staleness) if staleness > 0 else None
    fts_q = sanitize_fts_query(query)

    # 2. Step 1: Parallel seed queries on separate snapshots pinned to ONE shared read_timestamp
    t1 = time.perf_counter()
    seed_specs = [
        QuerySpec(
            "permitted_docs",
            _SQL_PERMITTED_DOC_COUNT,
            {"caller_groups": groups},
            {"caller_groups": param_types.Array(param_types.STRING)},
        ),
        QuerySpec(
            "1a_entity_vec",
            Q.SQL_SEED_ENTITIES_VEC,
            {"query_vector": qvec, "caller_groups": groups, "top_k": cfg.seed_top_k},
            {
                "query_vector": param_types.Array(param_types.FLOAT32),
                "caller_groups": param_types.Array(param_types.STRING),
                "top_k": param_types.INT64,
            },
        ),
        QuerySpec(
            "1c_chunk_vec",
            Q.SQL_SEED_CHUNKS_VEC,
            {"query_vector": qvec, "caller_groups": groups, "top_k": cfg.seed_top_k},
            {
                "query_vector": param_types.Array(param_types.FLOAT32),
                "caller_groups": param_types.Array(param_types.STRING),
                "top_k": param_types.INT64,
            },
        ),
    ]
    if fts_q:
        seed_specs.extend(
            [
                QuerySpec(
                    "1b_entity_fts",
                    Q.SQL_SEED_ENTITIES_FTS,
                    {"sanitized_fts_query": fts_q, "caller_groups": groups, "top_k": cfg.seed_top_k},
                    {
                        "sanitized_fts_query": param_types.STRING,
                        "caller_groups": param_types.Array(param_types.STRING),
                        "top_k": param_types.INT64,
                    },
                ),
                QuerySpec(
                    "1d_chunk_fts",
                    Q.SQL_SEED_CHUNKS_FTS,
                    {"sanitized_fts_query": fts_q, "caller_groups": groups, "top_k": cfg.seed_top_k},
                    {
                        "sanitized_fts_query": param_types.STRING,
                        "caller_groups": param_types.Array(param_types.STRING),
                        "top_k": param_types.INT64,
                    },
                ),
            ]
        )

    seed_res = _run_specs_pinned(database, seed_specs, read_ts)
    permitted_docs = int(seed_res["permitted_docs"][0][0]) if seed_res.get("permitted_docs") else 0

    if permitted_docs == 0:
        trace = RetrievalTrace(
            mode="local",
            read_timestamp=read_ts.isoformat() if read_ts else "STRONG",
            permitted_doc_count=0,
            embed_ms=embed_ms,
            seed_ms=round((time.perf_counter() - t1) * 1000.0, 1),
            total_ms=round((time.perf_counter() - t_all) * 1000.0, 1),
        )
        return {
            "mode": "local",
            "caller_groups": groups,
            "seed_entities": [],
            "graph_paths": [],
            "mentions": [],
            "passages": [],
            "citations": {},
            "trace": trace.__dict__,
        }

    ent_vec_rows = seed_res.get("1a_entity_vec", [])
    ent_fts_rows = seed_res.get("1b_entity_fts", [])
    chk_vec_rows = seed_res.get("1c_chunk_vec", [])
    chk_fts_rows = seed_res.get("1d_chunk_fts", [])
    chk_exact_rows: list[tuple[Any, ...]] = []
    ent_fallback_rows: list[tuple[Any, ...]] = []
    used_exact = False

    # High-selectivity fallback (1e) via DocumentAcl + MentionByChunkIdx seed entity enrichment
    if permitted_docs <= cfg.exact_knn_doc_threshold or len(chk_vec_rows) < cfg.seed_top_k:
        used_exact = True
        exact_res = _run_specs_pinned(
            database,
            [
                QuerySpec(
                    "1e_exact",
                    Q.SQL_SEED_CHUNKS_EXACT_FALLBACK,
                    {"query_vector": qvec, "caller_groups": groups, "top_k": cfg.seed_top_k},
                    {
                        "query_vector": param_types.Array(param_types.FLOAT32),
                        "caller_groups": param_types.Array(param_types.STRING),
                        "top_k": param_types.INT64,
                    },
                )
            ],
            read_ts,
        )
        chk_exact_rows = exact_res["1e_exact"]
        exact_dids = sorted({str(r[0]) for r in chk_exact_rows})
        exact_cids = [str(r[1]) for r in chk_exact_rows]
        if exact_cids and exact_dids:
            mseed_res = _run_specs_pinned(
                database,
                [
                    QuerySpec(
                        "1e_mention_seeds",
                        _SQL_MENTION_SEEDS_FOR_CHUNKS,
                        {"doc_ids": exact_dids, "chunk_ids": exact_cids, "caller_groups": groups},
                        {
                            "doc_ids": param_types.Array(param_types.STRING),
                            "chunk_ids": param_types.Array(param_types.STRING),
                            "caller_groups": param_types.Array(param_types.STRING),
                        },
                    )
                ],
                read_ts,
            )
            ent_fallback_rows = mseed_res["1e_mention_seeds"]
    seed_ms = round((time.perf_counter() - t1) * 1000.0, 1)

    # Fuse seed entities & seed chunks with RRF
    entity_info: dict[str, tuple[str, str]] = {}
    for row in ent_vec_rows + ent_fts_rows + ent_fallback_rows:
        eid = str(row[0])
        if eid not in entity_info:
            entity_info[eid] = (str(row[1]), str(row[2]))

    ent_ranked_lists = [[str(r[0]) for r in ent_vec_rows], [str(r[0]) for r in ent_fts_rows]]
    if ent_fallback_rows:
        ent_ranked_lists.append([str(r[0]) for r in ent_fallback_rows])
    fused_entities = Q.rrf_merge(ent_ranked_lists)
    seed_entity_ids = [eid for eid, _ in fused_entities[: cfg.seed_top_k]]

    chunk_map: dict[str, tuple[str, str, str | None, str, int, str]] = {}
    for row in chk_vec_rows + chk_fts_rows + chk_exact_rows:
        cid = str(row[1])
        if cid not in chunk_map:
            chunk_map[cid] = (str(row[0]), cid, row[2], str(row[3] or ""), int(row[4] or 1), str(row[5] or ""))

    chk_ranked_lists = [[str(r[1]) for r in chk_vec_rows], [str(r[1]) for r in chk_fts_rows]]
    if chk_exact_rows:
        chk_ranked_lists.append([str(r[1]) for r in chk_exact_rows])
    fused_chunks = Q.rrf_merge(chk_ranked_lists)
    chunk_rrf_score: dict[str, float] = dict(fused_chunks)

    # 3. Step 2a (Hop 1 GQL) + Step 2c (Seed Mention descriptions) concurrently on read_ts
    t2 = time.perf_counter()
    hop1_rows: list[tuple[Any, ...]] = []
    mention_rows: list[tuple[Any, ...]] = []
    if seed_entity_ids:
        step2_res = _run_specs_pinned(
            database,
            [
                QuerySpec(
                    "2a_hop1",
                    Q.GQL_LOCAL_HOP1,
                    {"seed_entity_ids": seed_entity_ids, "caller_groups": groups},
                    {
                        "seed_entity_ids": param_types.Array(param_types.STRING),
                        "caller_groups": param_types.Array(param_types.STRING),
                    },
                ),
                QuerySpec(
                    "2c_mentions",
                    Q.SQL_LOCAL_SEED_MENTIONS,
                    {"seed_entity_ids": seed_entity_ids, "caller_groups": groups},
                    {
                        "seed_entity_ids": param_types.Array(param_types.STRING),
                        "caller_groups": param_types.Array(param_types.STRING),
                    },
                ),
            ],
            read_ts,
        )
        hop1_rows = step2_res["2a_hop1"]
        mention_rows = step2_res["2c_mentions"]
    hop1_mentions_ms = round((time.perf_counter() - t2) * 1000.0, 1)

    # 4. Step 2b (Cycle-safe Seeded Hop 2 GQL) on read_ts
    t3 = time.perf_counter()
    hop2_rows: list[tuple[Any, ...]] = []
    seed_set = set(seed_entity_ids)
    nbr_scores: dict[str, float] = defaultdict(float)
    for r in hop1_rows:
        nbr_id = str(r[2])
        if nbr_id not in seed_set:
            nbr_scores[nbr_id] += float(r[10] or 0.8)
    hop1_nbr_ids = [
        nid for nid, _ in sorted(nbr_scores.items(), key=lambda kv: kv[1], reverse=True)[: cfg.max_hop1_neighbors]
    ]
    if hop1_nbr_ids:
        h2_res = _run_specs_pinned(
            database,
            [
                QuerySpec(
                    "2b_hop2",
                    Q.GQL_LOCAL_HOP2,
                    {
                        "hop1_nbr_ids": hop1_nbr_ids,
                        "seed_entity_ids": seed_entity_ids,
                        "caller_groups": groups,
                    },
                    {
                        "hop1_nbr_ids": param_types.Array(param_types.STRING),
                        "seed_entity_ids": param_types.Array(param_types.STRING),
                        "caller_groups": param_types.Array(param_types.STRING),
                    },
                )
            ],
            read_ts,
        )
        hop2_rows = h2_res["2b_hop2"]
    hop2_ms = round((time.perf_counter() - t3) * 1000.0, 1)

    # Deduplicate combined edges keeping MIN(hop_dist) and MAX(confidence)
    edge_dedup: dict[tuple[str, str, str, str], _EdgeRec] = {}
    for row in hop1_rows + hop2_rows:
        hop_d = int(row[0])
        src_id = str(row[3])
        rel_type = str(row[5])
        rel_desc = str(row[6] or "")
        dst_id = str(row[7])
        scid = str(row[8])
        doc_id = str(row[9])
        conf = float(row[10] or 0.8)
        key = (src_id, rel_type, dst_id, scid)
        prev = edge_dedup.get(key)
        if prev is None or hop_d < prev.hop_dist or (hop_d == prev.hop_dist and conf > prev.confidence):
            edge_dedup[key] = _EdgeRec(hop_d, src_id, rel_type, rel_desc, dst_id, scid, doc_id, conf)

    # Boost chunks supported by 1-hop / 2-hop edges and mentions
    chunk_graph_boost: dict[str, float] = defaultdict(float)
    for edge in edge_dedup.values():
        chunk_graph_boost[edge.source_chunk_id] += (0.04 if edge.hop_dist == 1 else 0.015) * edge.confidence

    # Ingest chunk data already returned by Step 2c mentions
    for row in mention_rows:
        doc_id, cid, parent_cid, sec, page, txt = str(row[3]), str(row[4]), row[5], str(row[6] or ""), int(row[7] or 1), str(row[8] or "")
        if cid not in chunk_map:
            chunk_map[cid] = (doc_id, cid, parent_cid, sec, page, txt)
        chunk_graph_boost[cid] += 0.02

    # 5. Hydrate missing entity names, document filenames, graph-cited source chunks, and parent chunks on read_ts
    t4 = time.perf_counter()
    missing_eids = sorted(
        {eid for e in edge_dedup.values() for eid in (e.src_id, e.dst_id) if eid not in entity_info}
    )
    missing_cids_set = {e.source_chunk_id for e in edge_dedup.values() if e.source_chunk_id not in chunk_map}
    if include_parent_chunks:
        for cid, _ in fused_chunks[:6]:
            parent_cid = chunk_map[cid][2] if cid in chunk_map else None
            if parent_cid and parent_cid not in chunk_map:
                missing_cids_set.add(str(parent_cid))
    missing_cids = sorted(missing_cids_set)[:25]

    all_doc_ids = {v[0] for v in chunk_map.values()} | {e.doc_id for e in edge_dedup.values()}

    hydrate_specs: list[QuerySpec] = []
    if missing_eids:
        hydrate_specs.append(
            QuerySpec(
                "entities",
                _SQL_HYDRATE_ENTITIES,
                {"entity_ids": missing_eids, "caller_groups": groups},
                {
                    "entity_ids": param_types.Array(param_types.STRING),
                    "caller_groups": param_types.Array(param_types.STRING),
                },
            )
        )
    if missing_cids and all_doc_ids:
        hydrate_specs.append(
            QuerySpec(
                "chunks",
                _SQL_HYDRATE_CHUNKS,
                {"doc_ids": sorted(all_doc_ids), "chunk_ids": missing_cids, "caller_groups": groups},
                {
                    "doc_ids": param_types.Array(param_types.STRING),
                    "chunk_ids": param_types.Array(param_types.STRING),
                    "caller_groups": param_types.Array(param_types.STRING),
                },
            )
        )
    if all_doc_ids:
        hydrate_specs.append(
            QuerySpec(
                "docs",
                _SQL_HYDRATE_DOCS,
                {"doc_ids": sorted(all_doc_ids), "caller_groups": groups},
                {
                    "doc_ids": param_types.Array(param_types.STRING),
                    "caller_groups": param_types.Array(param_types.STRING),
                },
            )
        )

    hyd_res = _run_specs_pinned(database, hydrate_specs, read_ts)
    for eid, ename, etype in hyd_res.get("entities", []):
        entity_info[str(eid)] = (str(ename), str(etype))
    for doc_id, cid, parent_cid, sec, page, txt in hyd_res.get("chunks", []):
        cid_s = str(cid)
        chunk_map[cid_s] = (str(doc_id), cid_s, parent_cid, str(sec or ""), int(page or 1), str(txt or ""))
        all_doc_ids.add(str(doc_id))

    doc_files: dict[str, str] = {}
    doc_uris: dict[str, str] = {}
    for did, uri in hyd_res.get("docs", []):
        did_s = str(did)
        uri_s = str(uri)
        doc_files[did_s] = Path(uri_s).name
        doc_uris[did_s] = uri_s
    # If any newly hydrated chunk belonged to a doc_id not in the initial doc list, hydrate it too
    extra_docs = sorted(all_doc_ids - set(doc_files.keys()))
    if extra_docs:
        ed_res = _run_specs_pinned(
            database,
            [
                QuerySpec(
                    "extra_docs",
                    _SQL_HYDRATE_DOCS,
                    {"doc_ids": extra_docs, "caller_groups": groups},
                    {
                        "doc_ids": param_types.Array(param_types.STRING),
                        "caller_groups": param_types.Array(param_types.STRING),
                    },
                )
            ],
            read_ts,
        )
        for did, uri in ed_res["extra_docs"]:
            did_s = str(did)
            uri_s = str(uri)
            doc_files[did_s] = Path(uri_s).name
            doc_uris[did_s] = uri_s
    hydrate_ms = round((time.perf_counter() - t4) * 1000.0, 1)

    # 6. Assemble ranked graph paths, mentions, and passages (dropping anything lacking ACL-verified doc/entity)
    sorted_edges = sorted(
        edge_dedup.values(),
        key=lambda e: (e.hop_dist, -e.confidence, e.src_id, e.dst_id),
    )
    graph_paths: list[dict[str, Any]] = []
    for e in sorted_edges:
        if e.doc_id not in doc_files or e.src_id not in entity_info or e.dst_id not in entity_info:
            continue
        meta = chunk_map.get(e.source_chunk_id)
        pg = meta[4] if meta else None
        graph_paths.append(
            {
                "hop_dist": e.hop_dist,
                "source": entity_info[e.src_id][0],
                "source_type": entity_info[e.src_id][1],
                "rel_type": e.rel_type,
                "target": entity_info[e.dst_id][0],
                "target_type": entity_info[e.dst_id][1],
                "description": e.rel_desc,
                "confidence": round(e.confidence, 3),
                "source_chunk_id": e.source_chunk_id,
                "doc_file": doc_files[e.doc_id],
                "doc_url": uri_to_clickable_url(doc_uris.get(e.doc_id, ""), page=pg),
            }
        )

    mentions: list[dict[str, Any]] = []
    seen_mention: set[tuple[str, str]] = set()
    for row in mention_rows:
        eid, ename, mdesc, doc_id, cid = str(row[0]), str(row[1]), str(row[2] or ""), str(row[3]), str(row[4])
        if doc_id not in doc_files or (eid, cid) in seen_mention:
            continue
        seen_mention.add((eid, cid))
        meta = chunk_map.get(cid)
        pg = meta[4] if meta else None
        mentions.append(
            {
                "entity_id": eid,
                "entity_name": ename,
                "description": mdesc,
                "chunk_id": cid,
                "doc_file": doc_files[doc_id],
                "doc_url": uri_to_clickable_url(doc_uris.get(doc_id, ""), page=pg),
            }
        )

    # Scale-invariant RRF fusion: direct hybrid chunks + graph-supported chunks (prevents hub-entity eviction)
    direct_ranked_cids = [cid for cid, _ in fused_chunks]
    graph_ranked_cids = [
        cid for cid, _ in sorted(chunk_graph_boost.items(), key=lambda kv: kv[1], reverse=True)
    ]
    final_chunk_fusion = dict(Q.rrf_merge([direct_ranked_cids, graph_ranked_cids]))
    scored_cids = sorted(
        chunk_map.keys(),
        key=lambda cid: (final_chunk_fusion.get(cid, 0.0), chunk_rrf_score.get(cid, 0.0)),
        reverse=True,
    )
    ordered_passages: list[dict[str, Any]] = []
    for cid in scored_cids:
        doc_id, chunk_id, parent_cid, sec, page, txt = chunk_map[cid]
        if doc_id not in doc_files:
            continue
        dfile = doc_files[doc_id]
        durl = uri_to_clickable_url(doc_uris.get(doc_id, ""), page=page)
        ordered_passages.append(
            {
                "chunk_id": chunk_id,
                "parent_chunk_id": parent_cid,
                "doc_id": doc_id,
                "doc_file": dfile,
                "doc_url": durl,
                "section_path": sec,
                "page": page,
                "score": round(final_chunk_fusion.get(cid, 0.0), 5),
                "text": txt,
                "xml_text": wrap_source_chunk_xml(
                    chunk_id=chunk_id,
                    doc_file=dfile,
                    section_path=sec,
                    page=page,
                    text=txt,
                    doc_url=durl,
                ),
            }
        )

    kept_paths, kept_mentions, kept_passages, ctx_tokens = _trim_to_token_budget(
        graph_paths=graph_paths,
        mentions=mentions,
        ordered_passages=ordered_passages,
        max_context_tokens=cfg.max_context_tokens,
    )

    trace = RetrievalTrace(
        mode="local",
        read_timestamp=read_ts.isoformat() if read_ts else "STRONG",
        permitted_doc_count=permitted_docs,
        used_exact_fallback=used_exact,
        embed_ms=embed_ms,
        seed_ms=seed_ms,
        hop1_mentions_ms=hop1_mentions_ms,
        hop2_ms=hop2_ms,
        hydrate_ms=hydrate_ms,
        total_ms=round((time.perf_counter() - t_all) * 1000.0, 1),
        seed_entity_count=len(seed_entity_ids),
        seed_chunk_count=len(fused_chunks),
        hop1_edge_count=sum(1 for p in kept_paths if p["hop_dist"] == 1),
        hop2_edge_count=sum(1 for p in kept_paths if p["hop_dist"] == 2),
        passages_returned=len(kept_passages),
        context_tokens=ctx_tokens,
    )

    # Build complete authorized citations lookup across passages, graph paths, and mentions
    citations_map: dict[str, dict[str, Any]] = {}
    for p in kept_passages:
        citations_map[p["chunk_id"]] = {
            "doc_file": p["doc_file"],
            "doc_url": p["doc_url"],
            "section_path": p["section_path"],
            "page": p["page"],
        }
    for gp in kept_paths:
        scid = gp["source_chunk_id"]
        if scid not in citations_map:
            meta = chunk_map.get(scid)
            citations_map[scid] = {
                "doc_file": gp["doc_file"],
                "doc_url": gp.get("doc_url", ""),
                "section_path": meta[3] if meta else "",
                "page": meta[4] if meta else 0,
            }
    for m in kept_mentions:
        mcid = m["chunk_id"]
        if mcid not in citations_map:
            meta = chunk_map.get(mcid)
            citations_map[mcid] = {
                "doc_file": m["doc_file"],
                "doc_url": m.get("doc_url", ""),
                "section_path": meta[3] if meta else "",
                "page": meta[4] if meta else 0,
            }

    return {
        "mode": "local",
        "caller_groups": groups,
        "seed_entities": [
            {"entity_id": eid, "name": entity_info[eid][0], "type": entity_info[eid][1]}
            for eid in seed_entity_ids
            if eid in entity_info
        ],
        "graph_paths": kept_paths,
        "mentions": kept_mentions,
        "passages": kept_passages,
        "citations": citations_map,
        "trace": trace.__dict__,
    }
