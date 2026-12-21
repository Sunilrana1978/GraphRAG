# GraphRAG on Google Cloud

A reference architecture for answering multi-hop and corpus-wide questions over your documents, with cited answers and document-level access control.

> **Status: design only.** No code is built yet. Performance and quality figures are targets, not measurements. Next step: Phase 0.

## Why GraphRAG

Vector search finds similar passages but does not reliably follow relationships across documents (who owns what, what supersedes what) or summarize themes across a whole corpus. This design combines vector, full-text and graph retrieval in one store.

## Architecture

![High-level architecture](graphrag_hld.svg)

1. **Ingest:** Cloud Storage notifications drive parsing, chunking and embedding of PDF, DOCX, HTML and Markdown.
2. **Build the graph:** Gemini extracts entities and relationships, then duplicates are resolved and audited.
3. **Summarize:** communities are clustered and summarized separately for each permission set.
4. **Serve:** an ADK agent on Cloud Run answers through A2A (for Gemini Enterprise) and REST (`POST /v1/query`).

| Layer | Choice |
| --- | --- |
| Graph, vector and full-text store | Spanner Graph Enterprise (proposed) |
| Models | `gemini-embedding-001`, `gemini-3.5-flash`, `gemini-3.5-flash-lite` on Vertex AI |
| Agent and serving | Google ADK, Cloud Run |
| Identity | OIDC / JWKS; reference default is Microsoft Entra ID |
| Infrastructure | Terraform |

## Security principles

- Access checks fail closed and are applied before content reaches the model.
- Community summaries are hidden when a source document changes, is deleted or has its permissions changed.
- Document text is treated as untrusted input to reduce prompt-injection risk.

## Documents

| Document | Contents |
| --- | --- |
| [PRD](GraphRAG%20on%20Google%20Cloud%20PRD.md) | Problem, requirements, targets, risks and open decisions |
| [TDD](GraphRAG%20on%20Google%20Cloud%20TDD.md) | Data model, pipeline design, queries, API contract and security |
| [Implementation Plan](GraphRAG%20on%20Google%20Cloud%20Implementation%20Plan.md) | Phase 0-4 tasks, owners, estimates and exit gates |

## Roadmap

| Phase | Scope | Status |
| --- | --- | --- |
| 0 | Decisions, identity spike, schema, parser benchmark, vector baseline | Not started |
| 1 | Ingestion, graph build and lifecycle | Not started |
| 2 | Local retrieval, ADK agent, A2A and REST | Not started |
| 3 | Communities and global retrieval | Not started |
| 4 | Production hardening | Not started |

## Open decisions

- Identity provider
- Graph store: Spanner Graph or Neo4j
- Region, data residency and customer-managed encryption keys (CMEK)
- Corpus size, query load and permission-revocation time limit
- Sample corpus with at least three permission sets

## License

Apache-2.0 is intended. A `LICENSE` file has not been added yet.
