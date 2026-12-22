<div align="center">

# GraphRAG on Google Cloud

**A domain-agnostic GraphRAG reference implementation on Cloud Spanner Graph, Vertex AI, Google ADK, and Cloud Run.**

![Google Cloud: Spanner Graph](https://img.shields.io/badge/Google%20Cloud-Spanner%20Graph-4285F4?labelColor=555555&logo=googlecloud&logoColor=white)
![Vertex AI: Gemini 3.5](https://img.shields.io/badge/Vertex%20AI-Gemini%203.5-5B6EE1?labelColor=555555&logo=googlegemini&logoColor=white)
![Python 3.11+: Cloud Run](https://img.shields.io/badge/Python%203.11%2B-Cloud%20Run-3776AB?labelColor=555555&logo=python&logoColor=white)
![Google ADK: A2A + REST](https://img.shields.io/badge/Google%20ADK-A2A%20%2B%20REST-6C8EEF?labelColor=555555)
<br>
![Identity: OIDC / JWT with document ACLs](https://img.shields.io/badge/Identity-OIDC%20%2F%20JWT%20%2B%20Document%20ACLs-4C9A52?labelColor=555555)
![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue?labelColor=555555)

[Architecture](#architecture) · [Targets](#targets) · [Quickstart](#quickstart) · [Configuration](#configuration-reference) · [Documentation](#documentation)

</div>

---

## Interactive Explorer

**[▶ Open the GraphRAG TDD Explorer in your browser](https://htmlpreview.github.io/?https://github.com/Sunilrana1978/GraphRAG/blob/main/graphrag-tdd-explorer.html)** — a 7-stage walkthrough of ingestion, the Spanner schema, the graph and retrieval.

The link uses the third-party [htmlpreview.github.io](https://htmlpreview.github.io/) viewer. Working from a local clone, open [`graphrag-tdd-explorer.html`](graphrag-tdd-explorer.html) in any browser instead. The figures shown in the explorer have not been measured against this code.

## Overview

Plain vector RAG retrieves isolated text chunks, which struggles with **multi-hop questions** (tracing dependencies across policies, systems, or contracts) and **corpus-wide themes** (synthesizing executive summaries across dozens of documents).

This reference implementation unifies **relational tables, ScaNN vector indexes, full-text search (FTS), and an ISO GQL property graph** inside a single **Cloud Spanner Graph (Enterprise)** database—eliminating ETL between separate stores—while enforcing **fail-closed, document-level ACLs** on every query through a **Cloud Run A2A + REST** service built with **Google ADK**.

- **Zero hardcoding:** No project IDs, buckets, IdP issuers, domain ontologies, or client documents live in source code.
- **Adaptable to any domain:** Swap entity types, relationship verbs, and extraction guidance via YAML (`configs/ontologies/default.yaml`).
- **Status:** offline tests pass; nothing has yet run against real Google Cloud. See [Status](#status).
- **Benchmark-ready:** Includes YAML-driven evaluation harnesses (`examples/*.yaml`) comparing Local GraphRAG, Global Communities, and Vector-only RAG.

## Architecture

![High-level architecture](docs/diagrams/graphrag_hld.svg)

<details>
<summary>View Low-Level Design (LLD) Diagrams — Stage 1 Ingestion &amp; Stage 4 Serving</summary>

![LLD Stage 1 ingestion](docs/diagrams/lld_stage1.png)

![LLD Stage 4 serving](docs/diagrams/lld_stage4.png)

</details>

## Targets

These are design targets. **None has been measured with this code.**

| Dimension | Target |
| --- | --- |
| Local retrieval (2-hop), end to end | `< 8 s` p95 |
| Global communities, end to end | `< 15 s` p95 |
| Recall and citation validity | `>=` vector baseline |
| ACL leakage | zero |

## Core Capabilities

| Area | Design Pattern |
| --- | --- |
| **Tiered Document Parsing** | `BeautifulSoup4` (HTML, `$0`) + `Docling do_ocr=False` (digital PDF/DOCX, `$0`) + automatic page-level `gemini-3.5-flash-lite` fallback on rasterized tables/diagrams + 12-page batched Flash-Lite for scanned PDFs (`thinking_budget=0`). |
| **Incremental Lifecycle** | Content-addressed SHA-256 chunking (`420` tok target, `55` overlap, `<1,900` hard cap repeating split table headers), generation-guarded create, permission-change and delete handling through a Pub/Sub push service, and fail-closed `resolve_acl_groups()`. |
| **Configurable KG & Resolution** | YAML-driven 13-type ontology pack (`ONTOLOGY_PATH`), `<untrusted_document>` prompt-injection guard, type-partitioned top-3 nearest neighbors (`sim >= 0.92`) + deterministic numeric/antonym guards + 40-pair batched LLM verification logged to `EntityMergeAudit`. |
| **Hierarchical Communities** | Active 2-level **Hierarchical Leiden** (`igraph` + `leidenalg`, works on free-tier Spanner) + paid-tier **Spanner Data Boost `ModularityClustering`** adapter. Enforces strict document-ACL intersection (`ADMIN_CORPUS_GROUP`), atomic blue/green `GraphMetadata` swap, and Partitioned DML garbage collection. |
| **Fail-Closed Serving (A2A + REST)** | Dual-header Cloud Run auth (`X-Serverless-Authorization` IAM + OIDC/JWKS `Authorization: Bearer` JWT). `ENVIRONMENT=prod` forbids HS256 shared secrets. ADK `before_agent_callback` (`enforce_acl`) & `before_model_callback` (A2A `part_metadata` sanitizer), Cloud Run-safe `/health` endpoint, clickable `#page=N` source citations, and `RETRIEVAL_MODE=vector` instant backout. |
| **Infrastructure as Code** | Terraform for an existing or new Spanner instance, buckets, service accounts, GCS notifications and a dead-letter topic. |

## Repository Structure

```text
.
├── LICENSE                             # Apache License 2.0
├── GraphRAG on Google Cloud PRD.md     # Product requirements
├── GraphRAG on Google Cloud TDD.md     # Technical design, DDL, SQL/GQL and security model
├── GraphRAG on Google Cloud Implementation Plan.md
├── graphrag-tdd-explorer.html          # Interactive walkthrough (open in a browser; figures not re-measured)
├── Dockerfile / Dockerfile.ingest      # Serving image / ingestion image
├── deploy_cloudrun_a2a.sh              # Serving deployment
├── deploy_cloudrun_ingest.sh           # Ingestion deployment
├── configs/ontologies/default.yaml     # 13-type ontology pack
├── db/migrations/                      # Spanner DDL (001 .. 004)
├── docs/diagrams/                      # HLD and LLD diagrams
├── examples/                           # ACL map and eval templates
├── infra/terraform/                    # Google Cloud infrastructure
├── src/
│   ├── common/                         # Config, IDs, FTS sanitizer, Spanner helper, prompt guards
│   ├── phase0/                         # Migration runner and retrieval queries
│   ├── ingest/                         # Events service, lifecycle, parser, chunker, embedder
│   ├── extract/                        # Ontology, extractor, resolver, pipeline
│   ├── communities/                    # Clustering, summarizer, evaluation
│   └── serving/                        # Auth, ADK agent, retrievers, A2A + REST
└── tests/                              # Offline tests (SQLite stand-in for Spanner)
```

## Quickstart

### Prerequisites

- Python **3.11+**
- Google Cloud project with **Cloud Spanner (Enterprise / Enterprise Plus)** and **Vertex AI** enabled
- Authenticated CLI & ADC (`gcloud auth login` and `gcloud auth application-default login`)
- Optional: Terraform **1.5+** for infrastructure provisioning

### 1. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[serving,communities,dev]"

# Add document parsing (large: pulls in Docling and torch)
# pip install -e ".[parsers]"
```

### 2. Configure Environment

```bash
cp .env.example .env
# Populate GCP_PROJECT, LANDING_BUCKET, DLQ_BUCKET, and optional ONTOLOGY_PATH / auth settings
```

### 3. Run Offline Tests & Lint

```bash
ruff check --select F,E9 src tests
pytest -v
```

### 4. Provision Infrastructure

```bash
cd infra/terraform
cp terraform.tfvars.example terraform.tfvars   # set project_id and region
terraform init && terraform plan && terraform apply
cd ../..
```

### 5. Apply Schema & Ingest Documents

Each document needs an `acl_groups` value (object metadata, `--acl-map` or `ACL_DEFAULT_GROUPS`), or it is skipped.

```bash
python -m src.phase0.apply_migrations
python -m src.extract.pipeline \
  --gcs-bucket "$LANDING_BUCKET" \
  --acl-map examples/acl_map.example.json
```

For automatic ingestion, deploy the events service, set `ingest_url` in `terraform.tfvars` to the URL it prints, and apply again. Do not run a bulk load while it is receiving events: entity resolution is single-writer.

```bash
PROJECT_ID=your-project LANDING_BUCKET=your-project-graphrag-landing \
DLQ_BUCKET=your-project-graphrag-dlq ./deploy_cloudrun_ingest.sh
```

### 6. Build Communities & Evaluate

```bash
python -m src.communities.summarizer      # build and publish communities
python -m src.communities.eval_phase3 --eval-file examples/eval_global.example.yaml
python -m src.serving.eval_phase2 --eval-file examples/eval_local.example.yaml
```

### 7. Deploy Cloud Run A2A + REST Service

```bash
PROJECT_ID=your-gcp-project-id \
JWT_JWKS_URL=https://idp.example.com/keys \
JWT_ISSUER=https://idp.example.com \
JWT_AUDIENCE=your-api-audience \
./deploy_cloudrun_a2a.sh
```

> Production refuses to start without `JWT_JWKS_URL`, `JWT_ISSUER` and `JWT_AUDIENCE`. The service runs one instance because A2A sessions are held in memory.

## CI/CD

No pipeline is included, because teams use different CI/CD tools (GitHub Actions, GitLab CI, Cloud Build, Jenkins and others). Set up these steps in yours, on Python 3.12, and run them on every pull request:

```bash
pip install -e ".[serving,communities,dev]"
ruff check --select F,E9 src tests
bash -n deploy_cloudrun_a2a.sh deploy_cloudrun_ingest.sh
pytest -q
```

A non-zero exit code from any step should fail the build. The tests run offline and need no Google Cloud credentials. Deployment is manual, using the steps in the Quickstart.

## Configuration Reference

| Variable | Default | Purpose |
| --- | --- | --- |
| `ENVIRONMENT` | `dev` | `dev` \| `staging` \| `prod` (`prod` requires JWKS, issuer and audience; forbids HS256) |
| `GCP_PROJECT` | *(required)* | Target Google Cloud project ID |
| `GCP_LOCATION` | `us-west1` | Regional endpoint for Spanner, GCS, and `gemini-embedding-001` |
| `GENAI_LOCATION` | `global` | Vertex AI endpoint for Gemini 3.5 generative models |
| `SPANNER_INSTANCE` / `SPANNER_DATABASE` | `graphrag` / `knowledge-graph` | Target Spanner Enterprise instance and GoogleSQL database |
| `LANDING_BUCKET` / `DLQ_BUCKET` | *(required)* | GCS source document bucket and parse/extract DLQ bucket |
| `ONTOLOGY_PATH` | `configs/ontologies/default.yaml` | YAML ontology pack (entity types, aliases, rel verbs, guidance) |
| `ADMIN_CORPUS_GROUP` | `full-corpus` | Group granted cross-document community summary access |
| `ACL_DEFAULT_GROUPS` | *(empty — fail-closed)* | Optional comma-separated fallback ACL groups for untagged docs |
| `RETRIEVAL_MODE` | `local` | Default mode: `local` \| `global` \| `vector` (instant backout) |
| `JWT_JWKS_URL` | *(required in prod)* | OIDC/IdP JWKS endpoint for RS256/ES256 Bearer token verification |
| `JWT_ISSUER` / `JWT_AUDIENCE` | *(required in prod)* | Expected token issuer and audience |
| `OAUTH_SCHEME_NAME` / `JWT_REALM` | `oauth2` / `graphrag` | A2A Agent Card security scheme name and HTTP 401 realm |

## Documentation

| Document | Audience | Description |
| --- | --- | --- |
| [Product Requirements (PRD)](GraphRAG%20on%20Google%20Cloud%20PRD.md) | Product & Stakeholders | Goals, functional/NFR requirements, phased delivery, and risks |
| [Technical Design (TDD)](GraphRAG%20on%20Google%20Cloud%20TDD.md) | Architects & Engineers | Full HLD, 12-table Spanner schema, Stage 1–4 LLDs, SQL/GQL, and security |
| [Implementation Plan](GraphRAG%20on%20Google%20Cloud%20Implementation%20Plan.md) | Delivery Teams | Phased delivery plan |
| [TDD Explorer](https://htmlpreview.github.io/?https://github.com/Sunilrana1978/GraphRAG/blob/main/graphrag-tdd-explorer.html) | Everyone | Interactive visual walkthrough of the design |

## Status

**Checked offline:** ingestion, entity resolution, permission changes, deletion, community publishing, sign-in checks and A2A session isolation, using fake models and a SQLite stand-in for Spanner.

**Not yet checked:**

- Any SQL, GQL or DDL against a real Spanner Enterprise instance (the TDD's Phase 0).
- Real Vertex AI calls, document parsing of PDF or DOCX, the container builds, Terraform and the deploy scripts.
- Latency, recall, cost and the evaluation suites.

**Known limits:**

- Permission changes to a very large document are written in one transaction and can exceed Spanner's mutation limit.
- An entity keeps its name if the document that introduced that spelling is later removed or restricted.
- Stale entity permissions left by an interrupted update are repaired at the start of each community build.
- Community rebuilds are run by hand; nothing schedules them.
- Not built: external IdP ACL sync, tombstone cleanup, ScaNN rebuilds, VPC-SC, alerting, load testing.

## License

Licensed under the **Apache License 2.0**. See [LICENSE](LICENSE) for full terms.

*Disclaimer: This repository is a reference architecture pattern and not an officially supported Google product. Review security, IAM, CMEK, and compliance settings for your target environment before production deployment.*
