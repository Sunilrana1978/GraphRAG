# GraphRAG on Google Cloud: Product Requirements Document (PRD)

| Field | Value |
| --- | --- |
| Version | 1.1 (Reference Architecture) |
| Status | Design approved for Phase 0 pending open decisions · No phase is built yet |
| Last updated | 2026-12-21 |
| Audience | Product Owners, Architects, Security & Engineering Leads |
| License | Apache-2.0 |

## Overview, problem and goals

This document defines a production-grade, domain-agnostic **GraphRAG reference platform on Google Cloud**. It answers multi-hop and cross-document questions that plain vector RAG misses, with clickable citations to exact document sections and pages.

**Problem.** Vector search returns similar chunks but cannot reliably follow multi-hop relationships: who owns what, which policy supersedes which, how components interact. Nor can it answer corpus-wide questions such as “what are the main themes across these documents?”

### Goals

- Ingest PDFs (digital, visual/mixed and embedded-image tables), DOCX (with embedded diagrams), HTML and Markdown into a structured corpus: hierarchy, content-addressed chunks, embeddings, canonical entities, chunk-scoped mentions, relationships and hierarchical versioned community summaries.
- Externalize environment settings, domain ontologies (`configs/ontologies/default.yaml`), ACL mappings and evaluation suites (`examples/*.yaml`), so any organization can adapt the platform with zero code changes.
- Answer local questions (entities, tables, multi-hop workflows) and global questions (corpus-wide and department-scoped themes) through one agent endpoint.
- Return every answer with numbered citations (`[1]`, `[2]`) linked to source URLs (with `#page=N` for PDFs) and concise graph reasoning paths. Raw internal IDs (`chk_...`, `comm_...`) stay in trace telemetry.
- Enforce fail-closed, per-user document-level access control at retrieval time using verified OAuth 2.0 / OIDC JWT `groups` claims. `ENVIRONMENT=prod` enforces JWKS RS256/ES256 and forbids HS256 shared secrets.
- Serve as both an A2A custom agent (`/.well-known/agent-card.json` + RFC 9728 3LO OAuth for Gemini Enterprise or any A2A client) and a REST API (`POST /v1/query`) on Cloud Run, backed by managed Google Cloud services defined in Terraform.

### Non-goals

- A general-purpose graph analytics product.
- Real-time streaming ingestion in v1 (batch and event-driven GCS file landing only).
- Replacing the existing vector RAG baseline. It stays deployed behind the `RETRIEVAL_MODE` feature flag as both benchmark and instant backout path.

## Users and use cases

| User | Example question | Retrieval mode |
| --- | --- | --- |
| Business analyst / Policy owner | Compare Plan Tier A vs. Plan Tier B across eligibility rules, providers and annual limits | Local: hybrid seed + 2-hop traversal |
| Platform engineer | Trace the end-to-end authentication and token-exchange flow from Gateway A through Service B to Backend C | Local: multi-hop relationship path + diagram extraction |
| Leader or program owner | Give an executive overview of all major themes across operational handbooks, policies and technical architecture docs | Global: versioned hierarchical community summaries |
| Agent / Application developer | Register GraphRAG as an A2A agent with 3LO OIDC/JWKS RBAC or call `POST /v1/query` | Both (`local` and `global`), via one ADK tool API |
| Platform admin | Re-ingest an updated document and re-process only changed chunks (skipping unchanged sections) | Content-addressed incremental ingestion and ACL sync |

## Functional requirements

All requirements are Planned. The last column lists the target module for each.

| ID | Area | Requirement | Target module |
| --- | --- | --- | --- |
| F1 | Structure | Parse PDFs, DOCX, HTML and Markdown into a hierarchical document tree (section, paragraph, table, page, plus embedded diagrams and image-embedded PDF tables), keeping parent chunk links. | `src/ingest/parser_router.py`, `chunker.py` |
| F2 | Chunk and embed | Create content-addressed, layout-aware chunks (300–500 tok, hard < 2,048-tok cap, repeating split table headers). Store one 768-dim `gemini-embedding-001` vector per chunk with file, page and section metadata. | `src/ingest/chunker.py`, `embedder.py` |
| F3 | Entities | Extract typed entities from a configurable YAML ontology pack (`ONTOLOGY_PATH`, default 13-type domain-agnostic pack in `configs/ontologies/default.yaml`) and directed relationships via `gemini-3.5-flash` with `<untrusted_document>` prompt-injection delimiters. | `src/extract/ontology.py`, `extractor.py` |
| F4 | Resolution | Deduplicate and merge entities via `EntityAlias` + type-partitioned top-3 nearest neighbors (`sim >= 0.92`) + deterministic numeric/antonym guards + batched LLM verification, logging every merge to `EntityMergeAudit`. | `src/extract/resolver.py` |
| F5 | Communities | Group the graph into 2-level hierarchical communities (Level 0 fine themes + Level 1 executive roll-ups) with bottom-up summaries, embeddings, atomic blue/green `GraphMetadata` cutover and Partitioned DML GC. | `src/communities/clustering.py`, `summarizer.py` |
| F6 | Local retrieval | Run `read_timestamp`-pinned parallel hybrid seeds (`ScaNN` + `FTS` + automatic `DocumentAcl` exact-KNN fallback), expand 1–2 hops via GQL + `Mention` descriptions, fuse passages via scale-invariant RRF and trim to token budget. | `src/serving/local_retriever.py` |
| F7 | Global retrieval | Answer corpus-wide and tier-authorized thematic questions from active versioned `Community` summaries (exact KNN + scoped GQL grounding). | `src/serving/global_retriever.py` |
| F8 | Answering | Generate grounded answers via `gemini-3.5-flash` with numbered inline citations, clickable document URLs (`https://storage.cloud.google.com/...#page=N`) and concise multi-hop paths. | `src/serving/adk_agent.py` |
| F9 | Incremental update | Branch on GCS `OBJECT_FINALIZE`, `OBJECT_METADATA_UPDATE` (permission change) and `OBJECT_DELETE` (tombstone; ignore deletes carrying `overwrittenByGeneration`), guarded by generation and metageneration. Re-parse/embed/extract only changed chunks, recompute surviving `Entity.acl_groups`, prune 0-mention orphans and refresh communities on schedule. Fail closed if a document lacks ACL metadata / `--acl-map` / `ACL_DEFAULT_GROUPS`. | `src/ingest/lifecycle.py`, `pipeline.py` |
| F10 | Access control | Enforce fail-closed per-request JWT verification (RS256/ES256 JWKS in prod; `ENVIRONMENT=prod` rejects HS256 shared secrets). Filter chunks, mentions, edges, entities and ACL-cohort communities before context assembly. Exclude any community whose source document was changed, deleted or re-permissioned since it was summarized. | `src/serving/auth.py`, `a2a_app.py` |
| F12 | Query API | `POST /v1/query` follows the request, response and error contract in the TDD. | `src/serving/app.py` |
| F11 | Agent integration | Expose retrieval as an ADK Function Tool (`search_knowledge_graph`) on Cloud Run via both A2A Protocol (configurable OIDC 3LO OAuth + RFC 9728 + `/health`) and REST (`POST /v1/query`). | `src/serving/a2a_app.py`, `app.py`, `deploy_cloudrun_a2a.sh` |

## Non-functional requirements

All values are **targets to be measured**. None has been measured on this project. Sizing values are proposed reference assumptions to confirm in Phase 0.

| Area | Requirement | Target | Verified in |
| --- | --- | --- | --- |
| Security | Fail-closed JWT verification (JWKS in prod); document-level ACL across chunks, mentions, triples, 2-hop paths and summaries | 0 leaked items in adversarial probes | Phases 1-4 |
| Revocation | Permission removal or document delete stops appearing in answers | < 15 min end to end; stale community summaries hidden within 60 s of the source row changing | Phases 1, 3 |
| Latency (local) | End to end | < 8 s at p95 | Phase 2, load-tested in Phase 4 |
| Latency (global) | End to end | < 15 s at p95 | Phase 3, load-tested in Phase 4 |
| Freshness | Incremental create, update, delete and permission change | < 1 hour | Phase 1 (handler), Phase 4 (production triggers) |
| Scale (assumed) | Reference sizing | 10,000 documents, 100,000 pages, 5 concurrent queries per second | Phase 4 |
| Cost | Parsing cost per 1k pages | < $2 online, measured per parser route | Phase 0 |
| Reliability | Idempotent, resumable steps; failures dead-lettered | No silent drops | Phase 1 |
| Observability | Seeds, hops, chunks and communities used, tokens, per-span latency | 100% of queries traced | Phase 2 onward |
| Data protection | Region and CMEK chosen before the database is created | Decision recorded | Phase 0 |
| Infrastructure | Terraform, reproducible container, CI | 100% of resources | Phase 0 onward |

## Scope and phased delivery

Delivery starts at Phase 0. Each phase must pass its exit gate before the next begins. Tasks and gates are in the Implementation Plan.

1. **Phase 0: foundations and proof.** Decisions, identity and Gemini Enterprise spike, Terraform, schema, live Spanner verification, parser benchmark, vector baseline.
2. **Phase 1: ingestion, graph build and lifecycle.**
3. **Phase 2: local retrieval, ADK agent, A2A and REST on Cloud Run.**
4. **Phase 3: communities, versioned summaries and global retrieval.**
5. **Phase 4: production hardening.**

**In scope:** batch and event-driven GCS ingestion (create, update, delete, permission change); dual A2A and REST agent service on Cloud Run; YAML-driven evaluation.

**Out of scope for v1:** real-time streaming ingestion, cross-lingual retrieval, general-purpose graph exploration UI.

## Success metrics and evaluation

Proposed thresholds, to be confirmed against the Phase 0 vector baseline. Each suite has at least 30 questions by its phase gate and 100-200 by Phase 4.

| Metric | How measured | Pass condition |
| --- | --- | --- |
| Multi-hop recall (local) | Expected facts found | >= 0.85 and >= baseline + 0.10 |
| Theme recall (global) | Expected themes found | >= 0.80 and above baseline |
| Groundedness | Claims supported by cited sources, judged and spot-checked | >= 0.90 |
| Citation accuracy | Citations resolve to an authorized document and page | >= 0.95, with 0 fabricated URLs or IDs |
| Graph integrity | Invariant queries and merge audit | 0 orphans, self-loops or dangling aliases; 0 false merges in a 100-merge sample |
| ACL leakage | Unit and live adversarial probes, including after revocation | 0 |
| Latency and cost | p95 latency, tokens, cost per 1k pages | Meets the non-functional targets |

## Risks, assumptions and open questions

| Risk | Impact | Planned mitigation |
| --- | --- | --- |
| Gemini Enterprise does not pass both IAM and end-user tokens as designed, or the token lacks groups | Serving design changes | Phase 0 end-to-end spike before any serving code |
| Stale community summaries after revocation or delete | Data leakage | Query-time source check against `CommunitySource` |
| LLM parsing and extraction cost | Budget overrun | Tiered parsers, `thinking_level=MINIMAL`, only changed chunks reprocessed |
| Image tables inside digital PDFs | Missing facts | Page-level visual fallback |
| False or quadratic entity merges | Corrupted graph | Top-3 neighbors per type, deterministic guards, LLM check, audit log |
| Too many distinct ACL sets | Many small communities, weak global answers | Measure cohort count in Phase 1; fall back to `strict_intersection` |
| Narrow ACL filters or hub entities | Lower recall | Exact-KNN fallback and rank fusion |

**Assumptions.** Documents land in Cloud Storage. Spanner Enterprise (or Enterprise Plus) is the graph, vector and full-text store (see the TDD decision record). Model IDs and regional availability are confirmed in Phase 0.

### Open decisions (due in Phase 0)

- [ ] Identity provider. Reference default: Microsoft Entra ID, which can emit group claims.
- [ ] Graph store. Proposed: Spanner Graph; confirm or choose Neo4j.
- [ ] Region, data residency (including use of the `global` model endpoint) and CMEK.
- [ ] Corpus size, QPS and revocation SLA (assumed values above).
- [ ] Sample corpus with at least three distinct permission sets.

