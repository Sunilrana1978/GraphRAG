# GraphRAG on Google Cloud: Technical Design Document (TDD)

| Field | Value |
| --- | --- |
| Version | 1.1 (Reference Architecture) |
| Status | Design only · No phase is built or verified yet |
| Last updated | 2026-12-21 |
| Audience | Cloud Architects, Platform Engineers, Security & App Teams |
| License | Apache-2.0 |

**Scope:** generic, zero-hardcoding reference design on Spanner Graph Enterprise, Vertex AI (regional `gemini-embedding-001` + `global` Gemini 3.5 models), Google ADK and Cloud Run (A2A + REST). Project IDs, buckets, OIDC/JWKS settings, domain ontologies (`configs/ontologies/default.yaml`) and evaluation suites (`examples/*.yaml`) are externalized.

## Architecture overview (HLD)

A dual-mode ingestion pipeline (bulk backfill and incremental updates/deletes) plus an ACL sync job writes all structured, vector, full-text and graph data into one Spanner Graph database. A combined A2A + REST ADK agent on Cloud Run (`src/serving/a2a_app.py`) serves it, integrated with Gemini Enterprise or any A2A client via 3-legged OAuth 2.0.

**One Spanner Graph database serves ingestion and query**

![High-level architecture of GraphRAG on Google Cloud](docs/diagrams/graphrag_hld.png)

All stages write to the same database, so queries combine vector, full-text and graph traversal with no ETL between stores. Query-time access runs only through the parameterized retrieval tool.

**Performance targets:** see the PRD. All figures, model behaviour and Spanner query patterns in this document are design assumptions until Phase 0 verifies them.


### Detailed data flow

```mermaid
flowchart TD
  subgraph L["1. Document landing and ACL events"]
    GCS["Cloud Storage bucket (PDF, DOCX, HTML, MD)"]
    FEED["Permission / ACL change feed"]
  end
  subgraph I["2. Dual-mode ingestion and sync"]
    BULK["Bulk backfill: Cloud Run jobs + Vertex AI Batch Inference (50% off)"]
    INC["Incremental (under 1 h): GCS notifications, Pub/Sub, Cloud Run service"]
    ACL["ACL sync job: batched updates (under 15k mutations per commit) across 6 tables"]
    ROUTER{"Tiered parser router (benchmark in Phase 0)"}
    P1["BS4 (HTML) + Docling do_ocr=False (digital PDF/DOCX) + page-level visual fallback"]
    P2["Gemini 3.5 Flash-Lite (visual or scanned PDFs, DOCX diagrams)"]
    S1["Stage 1: content-addressed chunker (under 1,900 tok) + gemini-embedding-001 (regional)"]
    Q["Pub/Sub Stage 2 queue (changed chunk IDs only)"]
    S2["Stage 2: YAML ontology + gemini-3.5-flash extract + top-3 / 40-pair batched merge"]
    S3["Stage 3: 2-level hierarchical Leiden (default) or Data Boost ModularityClustering (paid tier)"]
  end
  subgraph DB["3. Unified store: Spanner Graph (Enterprise edition)"]
    FTS["Full-text search indexes (chunk and entity name)"]
    TBL["12 relational tables, including DocumentAcl, merge audit and tombstones"]
    VEC["ScaNN vector indexes (STORING acl_groups)"]
    PG["Virtual property graph (KnowledgeGraph, ISO GQL)"]
  end
  subgraph SV["4. Serving path (Cloud Run A2A + REST, regional)"]
    CL["Gemini Enterprise / A2A client (3LO OAuth) / REST client"]
    AUTH["A2AJWTAuthMiddleware: IAM + Bearer RS256/ES256 JWKS, ContextVar"]
    AG["ADK agent: ACL and part-strip callbacks, gemini-3.5-flash"]
    TOOL["search_knowledge_graph tool: local 2-hop, global communities, vector backout"]
  end
  GCS --> BULK
  GCS --> INC
  FEED --> ACL
  BULK --> ROUTER
  INC --> ROUTER
  ROUTER -->|"HTML, digital PDF, DOCX"| P1
  ROUTER -->|"Visual or scanned PDF, diagrams"| P2
  P1 --> S1
  P2 --> S1
  S1 --> Q --> S2
  S1 --> DB
  S2 --> DB
  ACL --> DB
  S3 <--> DB
  CL --> AUTH --> AG --> TOOL --> DB
  classDef blue fill:#e8f0fd,stroke:#2563eb,stroke-width:1.5px,color:#111827
  classDef green fill:#e9f4e6,stroke:#2e6b2a,stroke-width:1.5px,color:#111827
  classDef red fill:#fbeae6,stroke:#a3361f,stroke-width:1.5px,color:#111827
  classDef amber fill:#fdf1da,stroke:#b45309,stroke-width:1.5px,color:#111827
  classDef purple fill:#efebfc,stroke:#4f35b8,stroke-width:1.5px,color:#111827
  class GCS,INC,BULK,CL blue
  class FEED,ACL,AUTH red
  class ROUTER,P2 amber
  class P1,S1,S3,AG green
  class Q,S2,FTS,TBL,VEC,PG,TOOL purple
  style L fill:#ffffff,stroke:#2563eb,stroke-width:2px,stroke-dasharray:6 4,color:#2563eb
  style I fill:#ffffff,stroke:#b45309,stroke-width:2px,stroke-dasharray:6 4,color:#b45309
  style DB fill:#ffffff,stroke:#4f35b8,stroke-width:2px,stroke-dasharray:6 4,color:#4f35b8
  style SV fill:#ffffff,stroke:#2e6b2a,stroke-width:2px,stroke-dasharray:6 4,color:#2e6b2a
```

### Component choices

| Layer | Choice (proposed) | Why, and what Phase 0 must confirm |
| --- | --- | --- |
| Parsing | `BeautifulSoup4` (HTML); `Docling` (`do_ocr=False`, digital PDF/DOCX) with page-level `gemini-3.5-flash-lite` fallback for image pages and DOCX diagrams; Flash-Lite in 12-page batches for scanned PDFs. No Document AI in v1. | Benchmark quality and cost per parser on the sample corpus, including merged table headers. |
| Embeddings and LLM | `gemini-embedding-001` (768 dims, regional); `gemini-3.5-flash-lite` (parse, merge judge) and `gemini-3.5-flash` (extract, answer), `thinking_level=MINIMAL`. Endpoint set by `GENAI_LOCATION`. | Model availability per region; whether the `global` endpoint meets residency rules. |
| Graph, vector and FTS store | Spanner Graph, Enterprise edition, GoogleSQL | ACL pushdown, query patterns and recall (see decision record). |
| Community clustering | 2-level hierarchical Leiden (`igraph` + `leidenalg`); optional Data Boost `ModularityClustering` adapter | Runtime and modularity on the sample graph. |
| Serving | A2A and REST FastAPI on Cloud Run, `google-adk` (pin the version in Phase 0), OIDC/JWKS | Gemini Enterprise registration and token flow. |

### Decision record: graph store (proposed, open)

| Criterion | Spanner Graph | Neo4j (Aura) |
| --- | --- | --- |
| Vector, full-text, graph in one store | Yes | Yes |
| Transactions across source tables, ACLs and graph | Native relational and graph | Property graph; ACLs modeled on nodes and edges |
| Built-in graph algorithms | Limited; Leiden runs in the application | Broader (Graph Data Science) |
| Operations on Google Cloud | Fully native IAM, CMEK, VPC-SC, Terraform | Separate vendor service and controls |
| Entry cost | Enterprise edition required | Separate subscription |

Proposed: Spanner Graph, for one Google Cloud security and operations model. Revisit if Phase 0 query verification fails or richer graph algorithms become a requirement. Confirm vendor details before closing this decision.

## Data model

Twelve tables back one virtual property graph (no data duplication), plus ACL lookup, entity merge audit and blue/green community versioning.

- **ACL isolation rule:** `Entity` stores only canonical, non-sensitive identifiers (`name`, `type`, embedded from `name + type` only, with `name` chosen from the least-restricted mention and re-derived when that mention is removed or restricted). Sensitive chunk-derived descriptions live only on `Mention` and `Relationship` rows, so merging an entity across public and restricted documents never leaks restricted text.
- **Interleaving and safe cascades:** `Chunk` is interleaved in `Document` and `Relationship` in `Entity`, both `ON DELETE CASCADE`. `EntityAlias` and `CommunityMember` do not cascade on `entity_id`, so merges and prunes never wipe the audit trail or mutate an active community version.

| Table | Role | Key columns |
| --- | --- | --- |
| Document | Node (with tombstone fields) | doc\_id, uri, content\_hash, gcs\_generation, gcs\_metageneration, acl\_epoch, deleted\_at, acl\_groups, updated\_at |
| DocumentAcl | ACL lookup (exact-KNN fallback) | acl\_group, doc\_id |
| Chunk | Node (interleaved in Document) | doc\_id, chunk\_id, parent\_chunk\_id, section\_path, page, text, text\_tokens, acl\_groups, embedding, embedding\_model, extraction\_status, extraction\_version, updated\_at |
| Entity | Node (canonical, non-sensitive) | entity\_id, name, name\_tokens, type, acl\_groups, embedding |
| Mention | Edge: Entity to Chunk (chunk-scoped facts) | entity\_id, doc\_id, chunk\_id, description, acl\_groups |
| Relationship | Edge: Entity to Entity (interleaved in Entity) | entity\_id, rel\_id, dst\_entity\_id, rel\_type, description, source\_chunk\_id, doc\_id, acl\_groups, confidence |
| EntityAlias | Resolution lookup | normalized\_name, type, entity\_id |
| EntityMergeAudit | Auditable merge log (PRD F4) | merge\_id, kept\_entity\_id, merged\_entity\_id, reason, similarity, model\_version, merged\_at |
| Community | Node (versioned) | version\_id, community\_id, level, parent\_community\_id, title, summary, key\_findings, acl\_groups, embedding |
| CommunityMember | Edge: Community to Entity (interleaved in Community) | version\_id, community\_id, entity\_id |
| CommunitySource | Sources behind each summary (interleaved in Community) | version\_id, community\_id, doc\_id, content\_hash, acl\_epoch |
| GraphMetadata | Blue/green community pointer | meta\_key, active\_community\_version, updated\_at |

### Spanner GoogleSQL DDL

Requires Spanner Enterprise or Enterprise Plus. Verify with `EXPLAIN ANALYZE` on a live instance.

```sql
-- All primary keys are deterministic hashes or UUIDs to avoid write hotspots.
-- Note: Spanner CREATE SEARCH INDEX does not support IF NOT EXISTS; manage DDL via versioned migrations.
CREATE TABLE Document (
  doc_id STRING(64) NOT NULL,
  uri STRING(2048) NOT NULL,
  content_hash STRING(64) NOT NULL,
  gcs_generation INT64 NOT NULL,
  gcs_metageneration INT64 NOT NULL,
  acl_epoch INT64 NOT NULL, -- Incremented on every permission change
  deleted_at TIMESTAMP, -- Short-TTL tombstone (> Pub/Sub retention) prevents stale FINALIZE resurrection
  acl_groups ARRAY<STRING(256)>,
  updated_at TIMESTAMP NOT NULL OPTIONS (allow_commit_timestamp=true)
) PRIMARY KEY (doc_id);

-- Normalized ACL lookup table for exact-KNN fallback (Spanner B-Tree indexes do not index ARRAY keys)
CREATE TABLE DocumentAcl (
  acl_group STRING(256) NOT NULL,
  doc_id STRING(64) NOT NULL,
  CONSTRAINT FK_DocAcl_Doc FOREIGN KEY (doc_id) REFERENCES Document (doc_id) ON DELETE CASCADE
) PRIMARY KEY (acl_group, doc_id);

-- Interleaved under Document; for very large documents, batch-delete chunks before deleting Document
-- to stay well under Spanner's 80,000 mutations-per-commit limit.
CREATE TABLE Chunk (
  doc_id STRING(64) NOT NULL,
  chunk_id STRING(64) NOT NULL, -- sha256(doc_id || section_path || occurrence_index || text)
  parent_chunk_id STRING(64),
  section_path STRING(1024),
  page INT64,
  text STRING(MAX),
  text_tokens TOKENLIST AS (TOKENIZE_FULLTEXT(text)) HIDDEN,
  acl_groups ARRAY<STRING(256)>,
  embedding ARRAY<FLOAT32>(vector_length=>768),
  embedding_model STRING(64),
  extraction_status STRING(32) NOT NULL DEFAULT ('PENDING'),
  extraction_version STRING(64),
  updated_at TIMESTAMP NOT NULL OPTIONS (allow_commit_timestamp=true)
) PRIMARY KEY (doc_id, chunk_id),
  INTERLEAVE IN PARENT Document ON DELETE CASCADE;

-- Canonical, non-sensitive entity identity (embed name + type only; sensitive facts live on Mention/Relationship)
CREATE TABLE Entity (
  entity_id STRING(64) NOT NULL,
  name STRING(512) NOT NULL,
  name_tokens TOKENLIST AS (TOKENIZE_FULLTEXT(name)) HIDDEN,
  type STRING(64) NOT NULL,
  acl_groups ARRAY<STRING(256)>,
  embedding ARRAY<FLOAT32>(vector_length=>768)
) PRIMARY KEY (entity_id);

-- Chunk-scoped entity mentions and descriptions (prevents cross-document ACL leakage)
CREATE TABLE Mention (
  entity_id STRING(64) NOT NULL,
  doc_id STRING(64) NOT NULL,
  chunk_id STRING(64) NOT NULL,
  description STRING(MAX),
  acl_groups ARRAY<STRING(256)>,
  CONSTRAINT FK_Mention_Entity FOREIGN KEY (entity_id) REFERENCES Entity (entity_id),
  CONSTRAINT FK_Mention_Chunk FOREIGN KEY (doc_id, chunk_id) REFERENCES Chunk (doc_id, chunk_id) ON DELETE CASCADE
) PRIMARY KEY (entity_id, doc_id, chunk_id);

-- Interleaved in source Entity (leading PK column MUST match parent column name `entity_id` and type).
-- This layout also satisfies Spanner Graph Data Boost community algorithms (e.g., ModularityClustering).
CREATE TABLE Relationship (
  entity_id STRING(64) NOT NULL, -- Source entity_id (matches parent Entity PK name & type)
  rel_id STRING(64) NOT NULL,
  dst_entity_id STRING(64) NOT NULL,
  rel_type STRING(128) NOT NULL,
  description STRING(MAX),
  source_chunk_id STRING(64) NOT NULL,
  doc_id STRING(64) NOT NULL,
  acl_groups ARRAY<STRING(256)>,
  confidence FLOAT64,
  CONSTRAINT FK_Rel_Dst FOREIGN KEY (dst_entity_id) REFERENCES Entity (entity_id),
  CONSTRAINT FK_Rel_Chunk FOREIGN KEY (doc_id, source_chunk_id) REFERENCES Chunk (doc_id, chunk_id) ON DELETE CASCADE
) PRIMARY KEY (entity_id, rel_id),
  INTERLEAVE IN PARENT Entity ON DELETE CASCADE;

-- Auditable entity resolution tables (PRD F4). No ON DELETE CASCADE so merges re-point aliases instead of wiping them.
CREATE TABLE EntityAlias (
  normalized_name STRING(512) NOT NULL,
  type STRING(64) NOT NULL,
  entity_id STRING(64) NOT NULL,
  CONSTRAINT FK_Alias_Entity FOREIGN KEY (entity_id) REFERENCES Entity (entity_id)
) PRIMARY KEY (normalized_name, type);

CREATE TABLE EntityMergeAudit (
  merge_id STRING(64) NOT NULL,
  kept_entity_id STRING(64) NOT NULL,
  merged_entity_id STRING(64) NOT NULL,
  reason STRING(MAX),
  similarity FLOAT64,
  model_version STRING(64),
  merged_at TIMESTAMP NOT NULL OPTIONS (allow_commit_timestamp=true)
) PRIMARY KEY (merge_id);

-- Versioned Community tables for atomic blue/green swaps

CREATE TABLE Community (
  version_id STRING(64) NOT NULL,
  community_id STRING(64) NOT NULL,
  level INT64 NOT NULL,
  parent_community_id STRING(64),
  title STRING(512),
  summary STRING(MAX),
  key_findings ARRAY<STRING(MAX)>,
  acl_groups ARRAY<STRING(256)>,
  embedding ARRAY<FLOAT32>(vector_length=>768)
) PRIMARY KEY (version_id, community_id);

-- No FK ON DELETE CASCADE on entity_id so pruning/merging entities never mutates an active community version;
-- old versions are purged via Partitioned DML after blue/green cutover.
CREATE TABLE CommunityMember (
  version_id STRING(64) NOT NULL,
  community_id STRING(64) NOT NULL,
  entity_id STRING(64) NOT NULL
) PRIMARY KEY (version_id, community_id, entity_id),
  INTERLEAVE IN PARENT Community ON DELETE CASCADE;

-- Every document that contributed to a community summary. Checked at query time.
CREATE TABLE CommunitySource (
  version_id STRING(64) NOT NULL,
  community_id STRING(64) NOT NULL,
  doc_id STRING(64) NOT NULL,
  content_hash STRING(64) NOT NULL,
  acl_epoch INT64 NOT NULL
) PRIMARY KEY (version_id, community_id, doc_id),
  INTERLEAVE IN PARENT Community ON DELETE CASCADE;

CREATE TABLE GraphMetadata (
  meta_key STRING(64) NOT NULL,
  active_community_version STRING(64) NOT NULL,
  updated_at TIMESTAMP NOT NULL OPTIONS (allow_commit_timestamp=true)
) PRIMARY KEY (meta_key);

-- Standard B-Tree Secondary Indexes (forward hops & Chunk-by-Doc already covered by INTERLEAVE PKs;
-- no monotonic (extraction_status, updated_at) index to avoid write hotspots - Stage 2 consumes Pub/Sub chunk IDs).
CREATE INDEX RelationshipByDstIdx
  ON Relationship(dst_entity_id, entity_id)
  STORING (rel_type, description, source_chunk_id, doc_id, acl_groups, confidence);

CREATE INDEX RelationshipByDocIdx ON Relationship(doc_id);
CREATE INDEX MentionByChunkIdx ON Mention(doc_id, chunk_id);
CREATE INDEX CommunityMemberByEntityIdx ON CommunityMember(version_id, entity_id);

-- ScaNN Vector Indexes (created after initial bulk load; omit num_leaves/tree_depth to let Spanner auto-tune.
-- Do NOT include PK columns like doc_id in STORING - Spanner stores PKs automatically and rejects duplicates.
-- Note: STORING avoids base-table lookups during leaf filtering; verify ARRAY_INCLUDES_ANY pushdown & recall
-- via EXPLAIN ANALYZE on a live Enterprise instance in Phase 0, and schedule periodic rebuilds after sustained inserts.)
CREATE VECTOR INDEX ChunkEmbeddingIdx
  ON Chunk(embedding)
  STORING (acl_groups)
  WHERE embedding IS NOT NULL
  OPTIONS (distance_type = 'COSINE');

CREATE VECTOR INDEX EntityEmbeddingIdx
  ON Entity(embedding)
  STORING (type, acl_groups)
  WHERE embedding IS NOT NULL
  OPTIONS (distance_type = 'COSINE');

-- Full-Text Search Indexes (exact IDs, policy names, acronyms, and exact entity names)
CREATE SEARCH INDEX ChunkFullTextIdx
  ON Chunk(text_tokens)
  STORING (acl_groups);

CREATE SEARCH INDEX EntityNameIdx
  ON Entity(name_tokens)
  STORING (type, acl_groups);

-- Virtual Property Graph schema projected over the relational tables
CREATE OR REPLACE PROPERTY GRAPH KnowledgeGraph
  NODE TABLES (
    Document
      KEY (doc_id)
      LABEL Document PROPERTIES ALL COLUMNS,
    Chunk
      KEY (doc_id, chunk_id)
      LABEL Chunk PROPERTIES ALL COLUMNS EXCEPT (text_tokens),
    Entity
      KEY (entity_id)
      LABEL Entity PROPERTIES ALL COLUMNS EXCEPT (name_tokens),
    Community
      KEY (version_id, community_id)
      LABEL Community PROPERTIES ALL COLUMNS
  )
  EDGE TABLES (
    Chunk AS ChunkPartOfDocument
      KEY (doc_id, chunk_id)
      SOURCE KEY (doc_id, chunk_id) REFERENCES Chunk (doc_id, chunk_id)
      DESTINATION KEY (doc_id) REFERENCES Document (doc_id)
      LABEL PART_OF NO PROPERTIES,
    Relationship
      KEY (entity_id, rel_id)
      SOURCE KEY (entity_id) REFERENCES Entity (entity_id)
      DESTINATION KEY (dst_entity_id) REFERENCES Entity (entity_id)
      LABEL RELATED_TO PROPERTIES ALL COLUMNS,
    Mention
      KEY (entity_id, doc_id, chunk_id)
      SOURCE KEY (entity_id) REFERENCES Entity (entity_id)
      DESTINATION KEY (doc_id, chunk_id) REFERENCES Chunk (doc_id, chunk_id)
      LABEL MENTIONED_IN PROPERTIES (description, acl_groups),
    CommunityMember
      KEY (version_id, community_id, entity_id)
      SOURCE KEY (version_id, community_id) REFERENCES Community (version_id, community_id)
      DESTINATION KEY (entity_id) REFERENCES Entity (entity_id)
      LABEL HAS_MEMBER NO PROPERTIES
  );
```

### Query patterns to verify on live Spanner in Phase 0

- **ScaNN ACL pushdown:** `ARRAY_INCLUDES_ANY(acl_groups, @caller_groups)` should run inside `VectorIndexLeafScan` before `Sort Limit`; measure recall under narrow filters.
- `QUALIFY` and `ROW_NUMBER()` are unsupported (501 `UNIMPLEMENTED`). Use `ARRAY_AGG(STRUCT(...) ORDER BY confidence DESC LIMIT 15)` + `UNNEST`.
- GQL `FOR`-bound variables (`sid`, `mid_key`, `cid`) must be filtered in the outermost `WHERE`, not inline node patterns.
- `GROUP BY` rejects `ARRAY` columns; wrap non-key arrays in `ANY_VALUE(acl_groups)`.
- `Document.deleted_at` uses `CURRENT_TIMESTAMP()` and typed empty arrays `ARRAY<STRING>[]`.
- Hydration queries on `MentionByChunkIdx` and `Chunk` must filter both `doc_id` and `chunk_id` to avoid full scans.
- Community search uses exact KNN (`COSINE_DISTANCE`) filtered by `version_id = @active_version` (faster than ScaNN with no recall loss below \~50k communities).
- Set `SPANNER_ENABLE_BUILTIN_METRICS=false` in short CLI scripts and Cloud Run containers.

## LLD Stage 1: ingestion, tiered parsing, chunking and embedding

![LLD Stage 1 diagram](docs/diagrams/lld_stage1.png)

Ingestion (`src/ingest/`) uses deterministic IDs (`doc_id = sha256(uri)`, `chunk_id = sha256(doc_id || section_path || occurrence_index || text)`), `force_reparse` for parser upgrades and event-aware GCS generation checks.

- **Bulk / backfill:** reads a GCS bucket or manifest; `write_batch_embedding_jsonl` writes shards (<= 950 MB, <= 1M rows/job) for Vertex AI Batch Inference (50% discount).
- **Incremental (< 1 h freshness):** Cloud Storage Pub/Sub notifications for `OBJECT_FINALIZE`, `OBJECT_METADATA_UPDATE` and `OBJECT_DELETE` go to Pub/Sub, which pushes to the ingestion service. Notifications (not Eventarc direct events) are used so the `overwrittenByGeneration` attribute is available. `handle_gcs_event` (`src/extract/pipeline.py`) branches on event type.
- **Overwrites:** ignore a delete that carries `overwrittenByGeneration`; the finalize for the new generation handles the change.
- **Permission-only changes:** arrive as `OBJECT_METADATA_UPDATE` (same generation, higher metageneration), or as a finalize with unchanged `content_hash`. Both run `_update_document_acls_only`, with no re-parsing or re-embedding.
- **Unchanged chunks:** always refresh `page` and `section_path`, even when `chunk_id` is unchanged, so citations stay correct.

### Pipeline steps

1. **Event and generation guard** (`lifecycle.py`). A true delete runs when `event.generation >= stored.gcs_generation`: it captures affected entities, deletes chunks in batches of 100 and `DocumentAcl`, writes a tombstone, recomputes `Entity.acl_groups` and prunes orphans. Finalize is skipped if `event.generation <= stored.gcs_generation`. A metadata update is applied only if its (generation, metageneration) is newer than stored.
2. **Parser routing** (`parser_router.py`):
   - HTML/Markdown: `BeautifulSoup4` DOM walker; falls back to `trafilatura` only under 200 chars.
   - DOCX: `Docling` + Flash-Lite on embedded `word/media/*` diagrams >= 4 KB ($0.004/doc).
   - Digital PDFs (`avg_chars >= 120`, any image ratio): `Docling` with `do_ocr=False`; Flash-Lite fallback for pages with images >= 200x100 px or under 120 chars.
   - Visual/scanned PDFs (`avg_chars < 120`, `images/pg >= 0.25` or short visual PDF): Flash-Lite in 12-page batches, $1.39/1k pages online, $0.70 Batch.
3. **Chunking** (`chunker.py`): 420 target tokens, 55 overlap, hard cap under 1,900 (below the 2,048 model limit). Split tables repeat the header; `parent_chunk_id` links sections.
4. **Embedding** (`embedder.py`): `RETRIEVAL_DOCUMENT`, 768 dims, shared thread-safe client pool, backoff + jitter on 429/503.
5. **Write, fail-closed ACL and DLQ** (`pipeline.py`): `resolve_acl_groups()` raises `ValueError` unless object metadata, `--acl-map` or `ACL_DEFAULT_GROUPS` supplies groups. Failures write JSON diagnostics to `gs://{dlq_bucket}/dlq/...`.

| Parameter | Proposed value (`src/common/config.py`) | Notes |
| --- | --- | --- |
| Chunk size / overlap / hard cap | 420 / 55 / < 1,900 tokens | Tables repeat header on split |
| Embedding model and endpoint | `gemini-embedding-001` (768 dims, `GCP_LOCATION`) | 8 workers online; <= 950 MB JSONL shards for Batch |
| Parser model and endpoint | `gemini-3.5-flash-lite` (global, `thinking_level=MINIMAL`, 12-page batches) | Document AI skipped for v1 |
| Spanner write batch cap | `max_mutations_per_commit = 15,000` (\~500 rows/txn) | Below the 80,000 hard limit |

## LLD Stage 2: entities and relationships

![LLD Stage 2 diagram](docs/diagrams/lld_stage2.png)

Stage 2 (`src/extract/`) extracts entities and directed relationships from changed chunks using `gemini-3.5-flash` (`thinking_level=MINIMAL`) against a YAML ontology pack (`ONTOLOGY_PATH`, default `configs/ontologies/default.yaml`).

**Default entity types (13):** Organization, Person, Role, Policy, Program, System, Protocol, Requirement, Document, Location, Event, Metric, Concept. Configurable `type_aliases`, `fallback_entity_type`, `recommended_rel_types` and `extraction_guidance`, with self-loop and dangling-reference pruning.

```json
{
  "entities": [
    { "name": "string", "type": "Organization | Person | Role | Policy | Program | System | ...", "description": "string" }
  ],
  "relationships": [
    { "source": "string", "target": "string", "type": "UPPER_SNAKE_CASE", "description": "string", "confidence": 0.85 }
  ]
}
```

1. **Extract and validate** (`extractor.py`): wraps chunk text in `<untrusted_document>` tags (escaping embedded closing tags), validates strict JSON via `ChunkExtractionResult`, retries once, then marks `FAILED` and writes to the DLQ.
2. **Auditable entity resolution** (`resolver.py`):
   - Exact alias lookup on `(normalize_entity_name(name), type)` against `EntityAlias`.
   - Top-3 neighbors per type at `sim >= 0.92`, then numeric/tier/antonym guards (e.g., “2025” vs “2026”, “Exempt” vs “Non-Exempt”), then 40 pairs per Flash-Lite call with union-find tracking.
   - Cap candidates per entity; all-pairs matching at a lower threshold grows quadratically.
   - Entity resolution runs as a single writer (job parallelism 1) so concurrent events cannot create duplicates.
   - If both merged entities are mentioned in the same chunk, combine the two `Mention` descriptions into one row.
3. **Canonical entity and 5-step transactional merge** (`merge_entities_transactional`):
   - Embeds `"{canonical_name} ({entity_type})"` only; the name comes from the broadest-ACL mention.
   - In one transaction: (1) re-key `Mention` and outgoing `Relationship` rows, (2) update incoming `dst_entity_id`, (3) re-point `EntityAlias` and insert `EntityMergeAudit`, (4) recompute `acl_groups`, (5) delete old mentions and the merged entity.
   - Orphan prune runs in slices of 50, deleting in FK order (`Relationship`, `EntityAlias`, `Entity`).

## LLD Stage 3: communities and versioned summaries

![LLD Stage 3 diagram](docs/diagrams/lld_stage3.png)

Stage 3 (`src/communities/`) supports two clustering backends with bottom-up summaries and zero-downtime blue/green swaps.

- **Spanner Data Boost `ModularityClustering`:** requires `EXPORT DATA OPTIONS(...) AS GRAPH KnowledgeGraph CALL ModularityClustering(...)`. Free instances reject it; the adapter targets paid Enterprise instances (>= 100 PUs).
- **Active backend, 2-level hierarchical Leiden** (`igraph` + `leidenalg`): parameters (`resolution0=1.0`, `resolution1=0.45`, `min_size=5`).

1. **ACL-safe community policy** (`compute_community_acl_groups`): never unions ACLs across different permission sets.
   - `acl_cohort` (default): documents with an identical ACL set form a cohort; cluster and summarize each cohort separately, using only its own `Mention` and `Relationship` rows. The community ACL is that set.
   - `strict_intersection` (option): cross-document clusters, with ACL = intersection of source ACLs plus `ADMIN_CORPUS_GROUP`.
   - `full_corpus_only`: every community is restricted to `ADMIN_CORPUS_GROUP`.
2. **Bottom-up summaries** (`summarizer.py`): Level 0 leaves in parallel (`gemini-3.5-flash`, `<untrusted_community_context>` delimiters, strict Pydantic output), then Level 1 roll-ups from Level 0 summaries of the same cohort. Each community records its sources in `CommunitySource` (Level 1 takes the union of its children).
3. **Publish** (`publish_community_version`): embed summaries, write under a new `version_id`, atomically update `GraphMetadata.active_community_version`, then purge old versions with Partitioned DML. Readers pinned to 15 s exact staleness see a consistent snapshot.

## LLD Stage 4: retrieval, ADK agent and Cloud Run A2A / REST serving

![LLD Stage 4 diagram](docs/diagrams/lld_stage4.png)

The ADK agent (`google-adk`, `gemini-3.5-flash`, `thinking_level=MINIMAL`) runs on Cloud Run as a combined A2A (v1.0 + v0.3 compat) + REST FastAPI app, deployed by `deploy_cloudrun_a2a.sh`.

**Every request is verified before retrieval runs**

```mermaid
%%{init: {"theme": "base", "themeVariables": {"actorBkg": "#ffffff", "actorBorder": "#374151", "actorTextColor": "#111827", "signalColor": "#374151", "signalTextColor": "#111827", "noteBkgColor": "#fdf1da", "noteBorderColor": "#b45309"}}}%%
sequenceDiagram
  box rgb(232,240,253) Client
    participant U as User / client
  end
  box rgb(251,234,230) Auth
    participant G as Auth gate (Cloud Run)
  end
  box rgb(233,244,230) Agent
    participant A as ADK agent
  end
  box rgb(239,235,252) Retrieval
    participant T as Search tool
    participant V as Embedder (Vertex AI)
    participant S as Spanner Graph
  end
  U->>G: 1. IAM + JWT (else 401)
  G->>A: 2. Run agent, enforce ACL
  A->>T: 3. Call tool
  T->>V: 4. Embed query (768-dim)
  T->>S: 5. Query graph
  S-->>T: Evidence
  T-->>A: 6. XML evidence
  A-->>U: 7. Cited answer
```

- **Edge access:** the service deploys with `--no-allow-unauthenticated`, so Cloud Run IAM applies to **every** path. Callers need `roles/run.invoker`; nothing is anonymously public.
- **Discovery:** `GET /.well-known/agent-card.json`, `/.well-known/agent.json` and `/.well-known/oauth-protected-resource` need IAM but no end-user JWT. Gemini Enterprise is registered by supplying the agent card JSON. `GET /health` serves Cloud Run probes.
- **Protected endpoints:** `POST /` (A2A JSON-RPC and streaming) and `POST /v1/query` also require the end-user JWT. `ENVIRONMENT=prod` forbids `JWT_SHARED_SECRET` and requires `JWT_JWKS_URL`.
- **Identity:** the token must be a verifiable JWT with groups. Reference default is Microsoft Entra ID (group object IDs). If a token signals group overage instead of listing groups, fail closed. Google OAuth access tokens cannot be used this way.
- **To prove in Phase 0:** that Gemini Enterprise sends both `X-Serverless-Authorization` (IAM) and `Authorization` (user token) to the A2A service.

### Query API contract

`POST /v1/query` request: `{"query": string (1-4000 chars), "mode_override": "local" | "global" | "vector" (optional), "request_id": string (optional)}`

Response `200`: `{"request_id", "mode", "answer", "citations": [{"n", "title", "url", "page"}], "reasoning_paths": [string], "trace_id"}`

Errors use `{"error": {"code", "message", "request_id"}}`: `400` invalid input, `401` missing or invalid token, `403` no usable groups, `429` quota (with `Retry-After`), `503` store or model unavailable. No match returns `200` with an answer saying no authorized evidence was found and empty citations. Error messages never reveal whether a restricted document exists.

### Local mode, step 1: hybrid seeds

Queries run concurrently on single-use snapshots pinned to one `read_timestamp` (e.g., now - 15s).

- Approximate distance must be the sole `ORDER BY` key, paired with `LIMIT`.
- `@sanitized_fts_query` strips DSL punctuation and joins keywords with explicit `OR`, avoiding implicit-`AND` zero matches.
- Tune `num_leaves_to_search` against total leaves (\~1% baseline, higher with strict filters) and route highly selective callers to the exact-KNN fallback (1e).

```sql
-- 1a. Seed Entities via ScaNN Vector Index
SELECT e.entity_id, e.name, e.type,
       APPROX_COSINE_DISTANCE(
         e.embedding, @query_vector,
         OPTIONS => JSON '{"num_leaves_to_search": 40}'
       ) AS distance
FROM Entity@{FORCE_INDEX=EntityEmbeddingIdx} AS e
WHERE e.embedding IS NOT NULL
  AND ARRAY_INCLUDES_ANY(e.acl_groups, @caller_groups)
ORDER BY distance
LIMIT 10;

-- 1b. Seed Entities via Exact-Name Full-Text Search (catches "Policy X", supplier names)
SELECT e.entity_id, e.name, e.type,
       SCORE(e.name_tokens, @sanitized_fts_query) AS fts_score
FROM Entity@{FORCE_INDEX=EntityNameIdx} AS e
WHERE SEARCH(e.name_tokens, @sanitized_fts_query)
  AND ARRAY_INCLUDES_ANY(e.acl_groups, @caller_groups)
ORDER BY fts_score DESC
LIMIT 10;

-- 1c. Seed Chunks via ScaNN Vector Index (merged with 1d via RRF in Python)
SELECT c.doc_id, c.chunk_id, c.parent_chunk_id, c.section_path, c.page, c.text,
       APPROX_COSINE_DISTANCE(
         c.embedding, @query_vector,
         OPTIONS => JSON '{"num_leaves_to_search": 40}'
       ) AS distance
FROM Chunk@{FORCE_INDEX=ChunkEmbeddingIdx} AS c
WHERE c.embedding IS NOT NULL
  AND ARRAY_INCLUDES_ANY(c.acl_groups, @caller_groups)
ORDER BY distance
LIMIT 10;

-- 1d. Seed Chunks via Full-Text Search
SELECT c.doc_id, c.chunk_id, c.parent_chunk_id, c.section_path, c.page, c.text,
       SCORE(c.text_tokens, @sanitized_fts_query) AS fts_score
FROM Chunk@{FORCE_INDEX=ChunkFullTextIdx} AS c
WHERE SEARCH(c.text_tokens, @sanitized_fts_query)
  AND ARRAY_INCLUDES_ANY(c.acl_groups, @caller_groups)
ORDER BY fts_score DESC
LIMIT 10;

-- 1e. Exact-KNN Fallback for High-Selectivity Callers (deduplicates multi-group docs via DISTINCT)
-- Seed entities in fallback mode are fetched via MentionByChunkIdx for the returned chunks.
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
  AND ARRAY_INCLUDES_ANY(c.acl_groups, @caller_groups) -- defense in depth during ACL sync
ORDER BY distance
LIMIT 10;
```

### Local mode, step 2: seeded 1-hop, 2-hop and mentions

Uses `ARRAY_AGG(STRUCT(...) ORDER BY confidence DESC LIMIT 15)` + `UNNEST` because Spanner has no `QUALIFY` or `ROW_NUMBER()`.

```sql
-- Step 2a: Seeded Hop 1 (verify in Phase 0)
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
ORDER BY e.confidence DESC;

-- Step 2b: Seeded Hop 2 (passes unique @hop1_nbr_ids from Step 2a -> zero unseeded scan;
-- excludes cycles back to @seed_entity_ids; verify in Phase 0)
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
ORDER BY e.confidence DESC;

-- Step 2c: Chunk-scoped Mention descriptions & source chunks for seed entities (ensures entities
-- with mentions but few/no Relationship edges still return ACL-filtered descriptions & citations)
SELECT
  m.entity_id, e.name AS entity_name, m.description AS mention_desc,
  c.doc_id, c.chunk_id, c.parent_chunk_id, c.section_path, c.page, c.text
FROM Mention AS m
JOIN Entity AS e ON e.entity_id = m.entity_id
JOIN Chunk AS c ON c.doc_id = m.doc_id AND c.chunk_id = m.chunk_id
WHERE m.entity_id IN UNNEST(@seed_entity_ids)
  AND ARRAY_INCLUDES_ANY(m.acl_groups, @caller_groups)
  AND ARRAY_INCLUDES_ANY(c.acl_groups, @caller_groups)
LIMIT 30;
```

### Global mode

Searches the active community version, then grounds the results with a scoped GQL query.

```sql
-- Global Step 1: Exact KNN over active Community version (projects version_id for Step 2)
SELECT
  cm.version_id, cm.community_id, cm.level, cm.title, cm.summary, cm.key_findings,
  COSINE_DISTANCE(cm.embedding, @query_vector) AS distance
FROM GraphMetadata AS gm
JOIN Community AS cm ON cm.version_id = gm.active_community_version
WHERE gm.meta_key = 'current'
  AND cm.level = @community_level
  AND cm.embedding IS NOT NULL
  AND ARRAY_INCLUDES_ANY(cm.acl_groups, @caller_groups)
  AND NOT EXISTS ( -- hide summaries whose sources changed since they were written
    SELECT 1
    FROM CommunitySource AS s
    LEFT JOIN Document AS d ON d.doc_id = s.doc_id
    WHERE s.version_id = cm.version_id AND s.community_id = cm.community_id
      AND (d.doc_id IS NULL OR d.deleted_at IS NOT NULL
           OR d.acl_epoch != s.acl_epoch OR d.content_hash != s.content_hash)
  )
ORDER BY distance
LIMIT 8;

-- Global Step 2: Scoped GQL grounding (bounded by @active_version and @community_ids from Step 1; verify in Phase 0)
SELECT
  gt.community_id,
  ARRAY_AGG(DISTINCT gt.entity_name LIMIT 10) AS key_entities,
  ARRAY_AGG(DISTINCT gt.doc_id LIMIT 10)      AS source_docs
FROM GRAPH_TABLE(
  KnowledgeGraph
  FOR cid IN @community_ids
  MATCH (c:Community)-[:HAS_MEMBER]->(e:Entity)-[:MENTIONED_IN]->(ch:Chunk)
  WHERE c.version_id = @active_version
    AND c.community_id = cid
    AND ARRAY_INCLUDES_ANY(ch.acl_groups, @caller_groups)
  RETURN c.community_id AS community_id, e.name AS entity_name, ch.doc_id AS doc_id
) AS gt
GROUP BY gt.community_id;
```

A hidden community returns after the next refresh, which runs hourly and on demand after a permission change. With reads pinned 15 s in the past, a change takes effect in queries within about 15 s of being written.

### ADK, A2A and function tool integration

| Step | Component | Planned pattern | Role and security boundary |
| --- | --- | --- | --- |
| 1. Dual-header auth | `A2AJWTAuthMiddleware` (`a2a_app.py`, `auth.py`) | `caller = verifier.verify_authorization_header(request.headers.get("Authorization"))`; `token = set_verified_caller(caller)` | Cloud Run validates IAM `X-Serverless-Authorization`; middleware verifies the 3LO JWT, rejects HS256 in prod, returns 401 with RFC 9728 `WWW-Authenticate` and binds the caller to a `ContextVar` |
| 2. Fail-closed ACL callback | `before_agent_callback` (`adk_agent.py`) | `enforce_acl`: reads `temp:caller_groups` or `get_verified_caller().groups`, then stores normalized groups | Raises `PermissionError` if groups are empty |
| 3. A2A Vertex compatibility | `before_model_callback` | `part.part_metadata = None` | Strips metadata from Gemini Enterprise that Vertex serialization rejects |
| 4. ADK agent and A2A card | `Agent` + `AgentCardBuilder` + `a2a_compat` | `Agent(name="graphrag_assistant", ...)` with both callbacks and `tools=[search_knowledge_graph]` | `max_output_tokens=1024`; OAuth2 3LO security scheme |
| 5. Tool entry, ACL and telemetry | `search_knowledge_graph(query, mode, context)` | Normalizes caller groups; merges citations, paths and trace | Context hidden from the LLM; `max_tool_calls=2`; `RETRIEVAL_MODE` backout |
| 6. Parallel Spanner and RRF | `local_retriever.py` / `global_retriever.py` | `read_ts = make_pinned_read_timestamp(15)`; `final = rrf_merge([direct_ranked_cids, graph_ranked_cids])` | Exact-KNN fallback (<= 25 docs); hop-1 (18) + hop-2 (7) budget |
| 7. Clickable cited synthesis | `uri_to_clickable_url` + XML delimiters | `https://storage.cloud.google.com/...#page=N`, `<source_chunk>` | Percent-encodes filenames; hides raw `chk_` / `comm_` IDs from prose |

## Security, access control, operations and infrastructure

### Access control and prompt-injection defense

- `Document.acl_groups` is the source of truth. Permission-only updates propagate to `Document`, `DocumentAcl`, `Chunk`, `Mention` and `Relationship`, then recompute `Entity.acl_groups` (batched under 15,000 mutations/commit). The first transaction updates `Document.acl_groups`, `DocumentAcl` and `acl_epoch`, which hides affected community summaries at once; the sync is retried until all rows are updated.
- `Entity` holds only non-sensitive identifiers; descriptions live on `Mention` and `Relationship`. Every hop in step 2 filters edge and node `acl_groups`.
- Service-to-service IAM (`roles/run.invoker` for the Discovery Engine service agent) is checked at Cloud Run’s edge. The end-user JWT is verified via JWKS on every request.
- Passages and summaries are wrapped in `<source_chunk>` and `<community_summary>` delimiters, with instructions not to follow document directives.

### Encryption, region, cost and capacity

- **Decide before creating the database:** instance region or multi-region, and CMEK. A Spanner database takes its CMEK key at creation, so Terraform exposes `kms_key_name` from Phase 0 (empty means Google-managed keys).
- **Model endpoint:** if data residency is required, set `GENAI_LOCATION` to a region that serves the chosen models; `global` gives no residency guarantee.
- **Spanner sizing:** production needs paid Enterprise PUs (>= 1,000 for managed autoscaling; paid tier for Data Boost). Plan storage at 5–15x raw text, plus index rebuilds, PITR and backups; VPC-SC in Phase 4.
- **Serving container:** `python:3.12-slim`, non-root `appuser`, `ENVIRONMENT=prod`, `--no-allow-unauthenticated`, 2 vCPU / 2 GiB (serving SA also gets log and trace writer roles); runtime SA has `roles/spanner.databaseReader` + `roles/aiplatform.user`.

### Infrastructure

| Module / asset | Resources | Status |
| --- | --- | --- |
| Core Terraform (`infra/terraform/`) | Optional Spanner instance (`create_spanner_instance` true or false), GoogleSQL DB, landing and DLQ buckets, Artifact Registry | Planned, Phase 0 |
| Serving deployment (`Dockerfile`, `deploy_cloudrun_a2a.sh`) | Cloud Run A2A + REST container, OIDC/JWKS settings, least-privilege SAs, `PUBLIC_BASE_URL` pinning | Planned |
| Open-source hygiene (`LICENSE`, `ci.yml`, `configs/`, `examples/`) | Apache-2.0, CI (`ruff` + `bash -n` + `pytest`), ontology pack, eval templates | Planned |
| Ingestion deployment | Ingestion container, Cloud Run service and jobs, Pub/Sub notifications | Planned, Phase 1 (dev), Phase 4 (prod) |
| Phase 4 production Terraform | VPC/PSC egress-restricted subnet, scheduled jobs (ACL reconciliation, tombstone GC, community refresh, ScaNN rebuild), trace and alert policies, PITR and backups, VPC-SC | Planned, Phase 4 |

## Evaluation, observability and rollout

| Gate / suite | Scope | Pass condition |
| --- | --- | --- |
| Offline unit and A2A tests (`pytest`) | All modules, including the prod HS256 guard | All pass in CI |
| Phase 0 | Identity spike, DDL, query patterns, parser benchmark, vector baseline | Open decisions closed; queries verified |
| Phase 1 | Ingestion and lifecycle probes, including overwrite and metadata-only ACL change | 0 failed chunks, orphans or self-loops |
| Phase 2 | Local GraphRAG vs. vector, adversarial ACL probes | PRD thresholds; 0 leaks |
| Phase 3 | Global retrieval, blue/green swap, revocation probes | PRD thresholds; 0 leaks |
| Phase 4 | Load test, DR drill | PRD non-functional targets |

Rollout follows the Implementation Plan, starting at Phase 0.

**Backout:** `vector_only_retrieve` stays deployed behind `RETRIEVAL_MODE=vector` (or per-request `mode_override="vector"`).
