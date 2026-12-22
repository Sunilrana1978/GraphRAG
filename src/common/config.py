"""Runtime configuration loaded strictly from environment variables / `.env`."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Core GCP & Spanner settings (set via environment or .env; no org-specific defaults)
    environment: str = "dev"  # "dev" | "staging" | "prod" ("prod" forbids HS256 shared-secret JWTs)
    gcp_project: str = ""
    gcp_location: str = "us-west1"
    genai_location: str = "global"
    spanner_instance: str = "graphrag"
    spanner_database: str = "knowledge-graph"

    # GCS buckets (set via environment or .env)
    landing_bucket: str = ""
    dlq_bucket: str = ""

    # Pinned Vertex AI models
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768
    parse_model: str = "gemini-3.5-flash-lite"
    extract_model: str = "gemini-3.5-flash"
    answer_model: str = "gemini-3.5-flash"
    extraction_version: str = "v1-gemini-3.5-flash"

    # Optional Document AI Layout Parser processor resource name
    docai_layout_processor_name: str = ""

    # Configurable domain ontology YAML pack
    ontology_path: str = "configs/ontologies/default.yaml"

    # Stage 1 chunking & batching limits (strictly < 2,048 tokens for gemini-embedding-001)
    chunk_target_tokens: int = 420
    chunk_overlap_tokens: int = 55
    chunk_hard_max_tokens: int = 1900
    pdf_gemini_batch_pages: int = 12
    embed_max_workers: int = 8
    extract_max_workers: int = 8
    gleaning_passes: int = 1

    # Spanner write batch limit (keep well below Spanner's 80,000 mutations/commit hard cap)
    max_mutations_per_commit: int = 15000

    # Stage 2 entity resolution thresholds (top-K nearest neighbors + batched LLM verification)
    entity_merge_cosine_threshold: float = 0.92
    entity_merge_llm_verify_min: float = 0.92
    entity_merge_top_k_neighbors: int = 3
    entity_merge_batch_size: int = 40

    # Retrieval & ADK serving defaults
    retrieval_mode: str = "local"  # Feature flag: "local" (GraphRAG) | "vector" (baseline)
    seed_top_k: int = 10
    num_leaves_to_search: int = 40
    exact_knn_doc_threshold: int = 25
    max_hop1_neighbors: int = 15
    exact_staleness_seconds: int = 15
    max_context_tokens: int = 5000
    max_tool_calls: int = 2
    request_timeout_seconds: float = 25.0

    # ACL configuration (fail-closed)
    admin_corpus_group: str = "full-corpus"
    acl_default_groups: str = ""  # Comma-separated fallback; empty means fail closed on untagged docs

    # Cloud Run HTTP JWT Auth Middleware settings (fail-closed)
    jwt_jwks_url: str = ""  # Production OIDC/IdP JWKS endpoint (RS256/ES256)
    jwt_shared_secret: str = ""  # Nonprod/local HS256 signing secret (when JWKS URL not set)
    jwt_issuer: str = ""
    jwt_audience: str = ""
    jwt_groups_claim: str = "groups"
    jwt_realm: str = "graphrag"

    # Cloud Run A2A / OAuth 2.0 discovery metadata
    public_base_url: str = ""
    oauth_scheme_name: str = "oauth2"
    oauth_authorization_url: str = ""
    oauth_token_url: str = ""
    oauth_scopes: str = "openid email profile offline_access"

    def require_gcp_project(self) -> str:
        if not self.gcp_project:
            raise ValueError("GCP_PROJECT environment variable is required (see .env.example).")
        return self.gcp_project

    def require_landing_bucket(self) -> str:
        if not self.landing_bucket:
            raise ValueError("LANDING_BUCKET environment variable is required (see .env.example).")
        return self.landing_bucket

    def default_acl_groups_list(self) -> list[str]:
        return sorted({g.strip() for g in self.acl_default_groups.split(",") if g.strip()})


def get_settings() -> Settings:
    return Settings()
