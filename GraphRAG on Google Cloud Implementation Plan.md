# GraphRAG on Google Cloud: Implementation Plan

| Field | Value |
| --- | --- |
| Version | 1.1 (Reference Architecture) |
| Status | Not started. Next: Phase 0 |
| Last Updated | 2026-12-21 |
| Target Stack | Spanner Graph Enterprise (proposed) · Vertex AI · Google ADK · Cloud Run (A2A + REST) · Terraform |
| Related Docs | [PRD](GraphRAG%20on%20Google%20Cloud%20PRD.md) · [TDD](GraphRAG%20on%20Google%20Cloud%20TDD.md) |
| License | Apache-2.0 |

## How to read this plan

- **Owner roles:** ARC (architect), DE (data engineer), BE (backend / agent engineer), PE (platform / security engineer), QA. Assign names before Phase 0 starts.
- **Size:** rough planning estimate in person-days, to be re-estimated by the team.
- A phase starts only when the previous exit gate passes.

## Target repository structure

```text
graphrag-gcp/
├── README.md · LICENSE · .env.example · Dockerfile · Dockerfile.ingest
├── deploy_cloudrun_a2a.sh · .github/workflows/ci.yml
├── configs/ontologies/default.yaml
├── examples/            # acl_map, eval_local, eval_global
├── db/migrations/       # 001 tables, 002 secondary indexes, 003 vector + FTS, 004 property graph
├── infra/terraform/
├── src/{common,phase0,ingest,extract,communities,serving,acl_sync}/
└── tests/
```

## Phase 0: foundations and proof (about 16 days)

| ID | Task | Owner | Size | Depends on | Done when |
| --- | --- | --- | --- | --- | --- |
| P0.1 | Close open decisions: identity provider, graph store, region, residency, CMEK, scale, revocation SLA | ARC | 2 | - | Recorded in PRD and TDD |
| P0.2 | Sample corpus (all formats, 3+ permission sets) and 30 local + 30 global questions | DE, QA | 3 | - | Committed with expected answers and ACL map |
| P0.3 | Repo skeleton, settings, CI (`ruff`, `pytest`) | BE | 1 | - | CI passes |
| P0.4 | Identity and Gemini Enterprise spike: stub A2A service on Cloud Run | BE, PE | 3 | P0.1 | IAM token and user JWT with groups both reach the service |
| P0.5 | Terraform: APIs, service accounts, Spanner (with `kms_key_name`), buckets, Artifact Registry | PE | 2 | P0.1 | Clean apply and destroy in dev |
| P0.6 | Migrations for 12 tables, indexes and property graph | DE | 2 | P0.5 | Applied on live Spanner |
| P0.7 | Verify TDD query patterns, ACL pushdown and recall | DE | 1 | P0.6 | `PROFILE` output recorded |
| P0.8 | Parser benchmark, model and region availability, vector-only baseline | DE | 2 | P0.2, P0.6 | Parser route and baseline scores recorded |

**Exit gate:** all decisions closed, spike passes, schema and queries verified, baseline recorded. If the spike or query check fails, update the TDD before Phase 1.

## Phase 1: ingestion, graph build and lifecycle (about 22 days)

| ID | Task | Owner | Size | Depends on | Done when |
| --- | --- | --- | --- | --- | --- |
| P1.1 | Tiered parser router and chunker (occurrence index, page refresh) | DE | 5 | P0.8 | Unit tests per format |
| P1.2 | Embedder, Spanner upsert, fail-closed ACL resolution, DLQ | DE | 3 | P1.1 | No document stored without groups |
| P1.3 | GCS notifications, Pub/Sub, event handler (finalize, metadata update, delete, overwrite), ingestion deployment | DE, PE | 4 | P1.2 | Lifecycle probes pass in dev |
| P1.4 | Ontology loader and guarded extractor | BE | 3 | P1.2 | Schema-valid output; failures dead-lettered |
| P1.5 | Entity resolution, transactional merge, orphan pruning | DE | 5 | P1.4 | Integrity invariants pass |
| P1.6 | ACL-only update path with `acl_epoch` | DE | 2 | P1.3, P1.5 | Metadata-only revocation reaches all rows; cohort count measured |

**Exit gate:** sample corpus ingested with 0 failed chunks, orphans or self-loops; overwrite and revocation probes pass.

## Phase 2: local retrieval and serving (about 16 days)

| ID | Task | Owner | Size | Depends on | Done when |
| --- | --- | --- | --- | --- | --- |
| P2.1 | Local retriever: hybrid seeds, hops, mentions, RRF, exact-KNN fallback | BE | 5 | P1.5 | Tests on live data |
| P2.2 | JWT verification and ACL callback | PE, BE | 3 | P0.4 | Fails closed on missing groups or overage |
| P2.3 | ADK agent, search tool, citations | BE | 3 | P2.1, P2.2 | Cited answers on sample corpus |
| P2.4 | A2A and REST app with API contract, deploy script, Gemini Enterprise registration, traces | BE, PE | 3 | P2.3 | Works from Gemini Enterprise and REST |
| P2.5 | Local evaluation and adversarial ACL tests | QA | 2 | P2.4 | Report committed |

**Exit gate:** PRD local thresholds met, p95 < 8 s, 0 leaks.

## Phase 3: communities and global retrieval (about 13 days)

| ID | Task | Owner | Size | Depends on | Done when |
| --- | --- | --- | --- | --- | --- |
| P3.1 | Leiden clustering per ACL cohort | DE | 3 | P2 gate | Levels 0 and 1 created |
| P3.2 | Summarizer, `CommunitySource`, versioned publish and cleanup | BE | 3 | P3.1 | Atomic version swap verified |
| P3.3 | Global retriever with source-freshness check | BE | 3 | P3.2 | Changed or revoked sources are hidden |
| P3.4 | Community refresh job (hourly and on permission change) | DE, PE | 2 | P3.2 | Hidden communities return rebuilt |
| P3.5 | Global evaluation and revocation probes | QA | 2 | P3.3, P3.4 | Report committed |

**Exit gate:** PRD global thresholds met, p95 < 15 s, 0 leaks after revocation.

## Phase 4: production hardening (about 22 days)

| ID | Task | Owner | Size | Depends on | Done when |
| --- | --- | --- | --- | --- | --- |
| P4.1 | ACL reconciliation from the identity or source system; tombstone GC | DE | 4 | P3 gate | Revocation < 15 min |
| P4.2 | Scheduled ScaNN rebuild | DE | 1 | P3 gate | Recall checked after rebuild |
| P4.3 | Terraform modules: network, storage, spanner, pipeline, serving, monitoring; `deletion_protection` | PE | 7 | P3 gate | Fresh environment built from code |
| P4.4 | VPC-SC, egress restriction, Secret Manager, CMEK on remaining services | PE | 3 | P4.3 | Security review passed |
| P4.5 | Dashboards and alerts: 429s, DLQ depth, ACL lag, index age, p95 | PE | 2 | P4.3 | Test alerts fire |
| P4.6 | PITR and backup restore drill | PE | 1 | P4.3 | RPO and RTO recorded |
| P4.7 | 100-200 question evaluation and load test at target scale and QPS | QA | 4 | P4.1-P4.5 | PRD targets met |

**Exit gate:** all PRD non-functional targets met and recorded.

## Definition of done for every task

Code reviewed, tests in CI, settings externalized (no project IDs or client data in source), docs updated.
