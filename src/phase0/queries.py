"""SQL / GQL used by the Stage 4 retrievers, taken from the query patterns in the TDD.

Not yet verified against a live Spanner Enterprise instance (see TDD, Phase 0).
Column order matters: the retrievers read rows by position.
"""

from __future__ import annotations

from typing import Hashable, Sequence

# 1a. Seed entities (ScaNN). num_leaves_to_search must be a JSON literal, not a parameter.
SQL_SEED_ENTITIES_VEC = """
SELECT e.entity_id, e.name, e.type,
       APPROX_COSINE_DISTANCE(
         e.embedding, @query_vector,
         OPTIONS => JSON '{"num_leaves_to_search": 40}'
       ) AS distance
FROM Entity@{FORCE_INDEX=EntityEmbeddingIdx} AS e
WHERE e.embedding IS NOT NULL
  AND ARRAY_INCLUDES_ANY(e.acl_groups, @caller_groups)
ORDER BY distance
LIMIT @top_k
"""

# 1b. Seed entities (full-text on name)
SQL_SEED_ENTITIES_FTS = """
SELECT e.entity_id, e.name, e.type,
       SCORE(e.name_tokens, @sanitized_fts_query) AS fts_score
FROM Entity@{FORCE_INDEX=EntityNameIdx} AS e
WHERE SEARCH(e.name_tokens, @sanitized_fts_query)
  AND ARRAY_INCLUDES_ANY(e.acl_groups, @caller_groups)
ORDER BY fts_score DESC
LIMIT @top_k
"""

# 1c. Seed chunks (ScaNN)
SQL_SEED_CHUNKS_VEC = """
SELECT c.doc_id, c.chunk_id, c.parent_chunk_id, c.section_path, c.page, c.text,
       APPROX_COSINE_DISTANCE(
         c.embedding, @query_vector,
         OPTIONS => JSON '{"num_leaves_to_search": 40}'
       ) AS distance
FROM Chunk@{FORCE_INDEX=ChunkEmbeddingIdx} AS c
WHERE c.embedding IS NOT NULL
  AND ARRAY_INCLUDES_ANY(c.acl_groups, @caller_groups)
ORDER BY distance
LIMIT @top_k
"""

# 1d. Seed chunks (full-text)
SQL_SEED_CHUNKS_FTS = """
SELECT c.doc_id, c.chunk_id, c.parent_chunk_id, c.section_path, c.page, c.text,
       SCORE(c.text_tokens, @sanitized_fts_query) AS fts_score
FROM Chunk@{FORCE_INDEX=ChunkFullTextIdx} AS c
WHERE SEARCH(c.text_tokens, @sanitized_fts_query)
  AND ARRAY_INCLUDES_ANY(c.acl_groups, @caller_groups)
ORDER BY fts_score DESC
LIMIT @top_k
"""

# 1e. Exact-KNN fallback for callers who can see few documents
SQL_SEED_CHUNKS_EXACT_FALLBACK = """
WITH PermittedDocs AS (
  SELECT DISTINCT doc_id
  FROM DocumentAcl
  WHERE acl_group IN UNNEST(@caller_groups)
)
SELECT c.doc_id, c.chunk_id, c.parent_chunk_id, c.section_path, c.page, c.text,
       COSINE_DISTANCE(c.embedding, @query_vector) AS distance
FROM PermittedDocs AS acl
JOIN Chunk AS c ON c.doc_id = acl.doc_id
WHERE c.embedding IS NOT NULL
  AND ARRAY_INCLUDES_ANY(c.acl_groups, @caller_groups)
ORDER BY distance
LIMIT @top_k
"""

# 2a. Seeded 1-hop, top 15 edges per seed
GQL_LOCAL_HOP1 = """
WITH PerSeed AS (
  SELECT
    seed_id,
    ARRAY_AGG(
      STRUCT(hop1_nbr_id, src_id, rel_id, rel_type, rel_desc, dst_id, source_chunk_id, doc_id, confidence)
      ORDER BY confidence DESC
      LIMIT 15
    ) AS top_edges
  FROM GRAPH_TABLE(
    KnowledgeGraph
    FOR sid IN @seed_entity_ids
    MATCH (seed:Entity)-[r:RELATED_TO]-(nbr:Entity)
    WHERE seed.entity_id = sid
      AND nbr.entity_id <> seed.entity_id
      AND ARRAY_INCLUDES_ANY(seed.acl_groups, @caller_groups)
      AND ARRAY_INCLUDES_ANY(r.acl_groups, @caller_groups)
      AND ARRAY_INCLUDES_ANY(nbr.acl_groups, @caller_groups)
    RETURN
      seed.entity_id AS seed_id,
      nbr.entity_id AS hop1_nbr_id,
      r.entity_id AS src_id,
      r.rel_id AS rel_id,
      r.rel_type AS rel_type,
      r.description AS rel_desc,
      r.dst_entity_id AS dst_id,
      r.source_chunk_id AS source_chunk_id,
      r.doc_id AS doc_id,
      r.confidence AS confidence
  )
  GROUP BY seed_id
)
SELECT
  1 AS hop_dist, ps.seed_id, e.hop1_nbr_id, e.src_id, e.rel_id, e.rel_type,
  e.rel_desc, e.dst_id, e.source_chunk_id, e.doc_id, e.confidence
FROM PerSeed AS ps, UNNEST(ps.top_edges) AS e
ORDER BY e.confidence DESC
"""

# 2b. Seeded 2-hop from the 1-hop neighbours, excluding cycles back to the seeds
GQL_LOCAL_HOP2 = """
WITH PerMid AS (
  SELECT
    mid_id,
    ARRAY_AGG(
      STRUCT(nbr_id, src_id, rel_id, rel_type, rel_desc, dst_id, source_chunk_id, doc_id, confidence)
      ORDER BY confidence DESC
      LIMIT 15
    ) AS top_edges
  FROM GRAPH_TABLE(
    KnowledgeGraph
    FOR mid_key IN @hop1_nbr_ids
    MATCH (mid:Entity)-[r:RELATED_TO]-(nbr:Entity)
    WHERE mid.entity_id = mid_key
      AND nbr.entity_id <> mid.entity_id
      AND NOT ARRAY_INCLUDES(@seed_entity_ids, nbr.entity_id)
      AND ARRAY_INCLUDES_ANY(mid.acl_groups, @caller_groups)
      AND ARRAY_INCLUDES_ANY(r.acl_groups, @caller_groups)
      AND ARRAY_INCLUDES_ANY(nbr.acl_groups, @caller_groups)
    RETURN
      mid.entity_id AS mid_id,
      nbr.entity_id AS nbr_id,
      r.entity_id AS src_id,
      r.rel_id AS rel_id,
      r.rel_type AS rel_type,
      r.description AS rel_desc,
      r.dst_entity_id AS dst_id,
      r.source_chunk_id AS source_chunk_id,
      r.doc_id AS doc_id,
      r.confidence AS confidence
  )
  GROUP BY mid_id
)
SELECT
  2 AS hop_dist, pm.mid_id, e.nbr_id, e.src_id, e.rel_id, e.rel_type,
  e.rel_desc, e.dst_id, e.source_chunk_id, e.doc_id, e.confidence
FROM PerMid AS pm, UNNEST(pm.top_edges) AS e
ORDER BY e.confidence DESC
"""

# 2c. Mention descriptions and source chunks for the seeds
SQL_LOCAL_SEED_MENTIONS = """
SELECT
  m.entity_id, e.name AS entity_name, m.description AS mention_desc,
  c.doc_id, c.chunk_id, c.parent_chunk_id, c.section_path, c.page, c.text
FROM Mention AS m
JOIN Entity AS e ON e.entity_id = m.entity_id
JOIN Chunk AS c ON c.doc_id = m.doc_id AND c.chunk_id = m.chunk_id
WHERE m.entity_id IN UNNEST(@seed_entity_ids)
  AND ARRAY_INCLUDES_ANY(m.acl_groups, @caller_groups)
  AND ARRAY_INCLUDES_ANY(c.acl_groups, @caller_groups)
LIMIT 30
"""

# Global step 1. Hides a summary if it has no recorded sources, or if any source was
# deleted, re-permissioned or changed since the summary was written.
SQL_GLOBAL_STEP1 = """
SELECT
  cm.version_id, cm.community_id, cm.level, cm.title, cm.summary, cm.key_findings,
  COSINE_DISTANCE(cm.embedding, @query_vector) AS distance
FROM GraphMetadata AS gm
JOIN Community AS cm ON cm.version_id = gm.active_community_version
WHERE gm.meta_key = 'current'
  AND cm.level = @community_level
  AND cm.embedding IS NOT NULL
  AND ARRAY_INCLUDES_ANY(cm.acl_groups, @caller_groups)
  AND EXISTS (
    SELECT 1 FROM CommunitySource AS s
    WHERE s.version_id = cm.version_id AND s.community_id = cm.community_id
  )
  AND NOT EXISTS (
    SELECT 1
    FROM CommunitySource AS s
    LEFT JOIN Document AS d ON d.doc_id = s.doc_id
    WHERE s.version_id = cm.version_id AND s.community_id = cm.community_id
      AND (d.doc_id IS NULL OR d.deleted_at IS NOT NULL
           OR d.acl_epoch != s.acl_epoch OR d.content_hash != s.content_hash)
  )
ORDER BY distance
LIMIT 8
"""

# Global step 2: ground the chosen communities in chunks the caller can read
GQL_GLOBAL_STEP2 = """
SELECT
  gt.community_id,
  ARRAY_AGG(DISTINCT gt.entity_name LIMIT 10) AS key_entities,
  ARRAY_AGG(DISTINCT gt.doc_id LIMIT 10) AS source_docs
FROM GRAPH_TABLE(
  KnowledgeGraph
  FOR cid IN @community_ids
  MATCH (c:Community)-[:HAS_MEMBER]->(e:Entity)-[:MENTIONED_IN]->(ch:Chunk)
  WHERE c.version_id = @active_version
    AND c.community_id = cid
    AND ARRAY_INCLUDES_ANY(ch.acl_groups, @caller_groups)
  RETURN c.community_id AS community_id, e.name AS entity_name, ch.doc_id AS doc_id
) AS gt
GROUP BY gt.community_id
"""


def rrf_merge(ranked_lists: Sequence[Sequence[Hashable]], k: int = 60) -> list[tuple]:
    """Reciprocal Rank Fusion. Returns `[(id, score)]`, best first; ties keep first-seen order."""
    scores: dict = {}
    for ranked in ranked_lists:
        seen: set = set()
        for rank, item in enumerate(ranked, start=1):
            if item in seen:
                continue
            seen.add(item)
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])
