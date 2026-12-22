"""Cloud Run A2A (Agent-to-Agent) Server with configurable OIDC/JWKS JWT RBAC.

Exposes the existing ADK GraphRAG agent (`src/serving/adk_agent.py`) as an A2A-compliant server
for Gemini Enterprise (**Agents -> Add agent -> Custom agent via A2A**), while preserving strict
fail-closed per-request JWT ACL enforcement:

  - Public discovery & health endpoints (no user Bearer token required):
      * `GET /healthz`
      * `GET /.well-known/agent-card.json` (A2A v1.0 / v0.3 Agent Card with OAuth2 securitySchemes)
      * `GET /.well-known/agent.json`      (legacy alias serving the same Agent Card)
      * `GET /.well-known/oauth-protected-resource` (RFC 9728 metadata pointing to `JWT_ISSUER`)
  - Protected runtime endpoints (require cryptographically verified RS256/HS256 Bearer JWT):
      * `POST /`         (A2A JSON-RPC + streaming with v0.3 & v1.0 compatibility)
      * `POST /v1/query` (existing structured REST API preserved alongside A2A)

Security boundary on Cloud Run:
  - Service-to-service IAM auth from Gemini Enterprise uses `X-Serverless-Authorization`
    (validated by Cloud Run edge via `roles/run.invoker`).
  - End-user 3LO OAuth token arrives untouched in `Authorization: Bearer <USER_JWT>`, verified by
    `JWTAuthVerifier` (JWKS RS256 -> `groups` claim) and bound to a request-scoped `ContextVar`
    that `enforce_acl` (`before_agent_callback`) promotes into invocation-scoped `temp:caller_groups`.

Run locally:
  uvicorn src.serving.a2a_app:app --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any

from a2a.server.tasks import InMemoryPushNotificationConfigStore, InMemoryTaskStore
import a2a.types as a2a_types
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse
from google.adk.a2a import _compat as a2a_compat
from google.adk.a2a.executor.a2a_agent_executor import A2aAgentExecutor
from google.adk.a2a.utils.agent_card_builder import AgentCardBuilder
from google.adk.artifacts.in_memory_artifact_service import InMemoryArtifactService
from google.adk.auth.credential_service.in_memory_credential_service import InMemoryCredentialService
from google.adk.memory.in_memory_memory_service import InMemoryMemoryService
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.protobuf.json_format import MessageToDict
from starlette.authentication import AuthCredentials, SimpleUser
from starlette.middleware.base import BaseHTTPMiddleware

from src.common.config import Settings, get_settings
from src.serving.adk_agent import GraphRAGService
from src.serving.app import QueryRequest, QueryResponse
from src.serving.auth import (
    JWTAuthVerifier,
    VerifiedCaller,
    reset_verified_caller,
    set_verified_caller,
)

_PUBLIC_GET_PATHS = frozenset(
    {
        "/health",
        "/healthz",
        "/.well-known/agent-card.json",
        "/.well-known/agent.json",
        "/.well-known/oauth-protected-resource",
        "/docs",
        "/openapi.json",
        "/redoc",
    }
)


def _build_security_schemes(
    cfg: Settings,
) -> tuple[dict[str, a2a_types.SecurityScheme] | None, list[dict[str, list[str]]] | None]:
    """Advertise OAuth 2.0 Authorization Code (3LO) scheme in the A2A Agent Card when configured."""
    if not (cfg.oauth_authorization_url and cfg.oauth_token_url):
        return None, None

    scope_list = [s.strip() for s in cfg.oauth_scopes.split() if s.strip()]
    scope_descriptions = {s: f"OAuth2 scope '{s}'" for s in scope_list}
    scheme = a2a_types.SecurityScheme(
        oauth2_security_scheme=a2a_types.OAuth2SecurityScheme(
            description=(
                "3-Legged OAuth 2.0 (OIDC) issuing an RS256/ES256 JWT with verified `groups` "
                "claims for per-user Cloud Spanner GraphRAG ACL enforcement."
            ),
            flows=a2a_types.OAuthFlows(
                authorization_code=a2a_types.AuthorizationCodeOAuthFlow(
                    authorization_url=cfg.oauth_authorization_url,
                    token_url=cfg.oauth_token_url,
                    scopes=scope_descriptions,
                )
            ),
        )
    )
    scheme_name = cfg.oauth_scheme_name or "oauth2"
    return {scheme_name: scheme}, [{scheme_name: scope_list}]


class A2AJWTAuthMiddleware(BaseHTTPMiddleware):
    """Fail-closed HTTP middleware verifying Bearer JWT on all non-discovery routes."""

    def __init__(self, app, *, verifier: JWTAuthVerifier, cfg: Settings) -> None:
        super().__init__(app)
        self.verifier = verifier
        self.cfg = cfg

    async def dispatch(self, request: Request, call_next):
        if request.method == "OPTIONS" or (
            request.method == "GET" and request.url.path in _PUBLIC_GET_PATHS
        ):
            return await call_next(request)

        try:
            caller = self.verifier.verify_authorization_header(request.headers.get("Authorization"))
        except HTTPException as exc:
            headers = dict(exc.headers or {})
            if exc.status_code == status.HTTP_401_UNAUTHORIZED:
                base = (self.cfg.public_base_url or str(request.base_url)).rstrip("/")
                headers["WWW-Authenticate"] = (
                    f'Bearer realm="{self.cfg.jwt_realm}", '
                    f'resource_metadata="{base}/.well-known/oauth-protected-resource"'
                )
            return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail}, headers=headers)

        # The A2A SDK and ADK key sessions and tasks on request.user. Without this they fall back
        # to an identity derived from the client's contextId, which another user can reuse.
        request.scope["auth"] = AuthCredentials(["authenticated"])
        request.scope["user"] = SimpleUser(f"{caller.issuer or 'local'}|{caller.sub}")

        token = set_verified_caller(caller)
        try:
            return await call_next(request)
        finally:
            reset_verified_caller(token)


def create_a2a_app(
    cfg: Settings | None = None,
    *,
    service: GraphRAGService | None = None,
    verifier: JWTAuthVerifier | None = None,
) -> FastAPI:
    """Create the combined Cloud Run A2A + REST GraphRAG FastAPI application."""
    cfg = cfg or get_settings()
    jwt_verifier = verifier or JWTAuthVerifier(cfg)
    _state: dict[str, Any] = {"svc": service, "agent_card_dict": None}

    def _get_service() -> GraphRAGService:
        if _state["svc"] is None:
            _state["svc"] = GraphRAGService(cfg)
        return _state["svc"]

    def _build_runner() -> Runner:
        svc = _get_service()
        return Runner(
            app_name=svc.agent.name or "graphrag_assistant",
            agent=svc.agent,
            artifact_service=InMemoryArtifactService(),
            session_service=InMemorySessionService(),
            memory_service=InMemoryMemoryService(),
            credential_service=InMemoryCredentialService(),
        )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        svc = _get_service()
        base_url = (cfg.public_base_url or "http://localhost:8080").rstrip("/")
        rpc_url = f"{base_url}/"
        sec_schemes, default_sec = _build_security_schemes(cfg)

        card_builder = AgentCardBuilder(
            agent=svc.agent,
            rpc_url=rpc_url,
            agent_version="1.0.0",
            security_schemes=sec_schemes,
            default_skill_security=default_sec,
        )
        agent_card = await card_builder.build()
        _state["agent_card_dict"] = MessageToDict(agent_card, preserving_proto_field_name=False)

        executor = A2aAgentExecutor(runner=_build_runner)
        a2a_compat.attach_a2a_routes_to_app(
            application,
            agent_card=agent_card,
            agent_executor=executor,
            task_store=InMemoryTaskStore(),
            push_config_store=InMemoryPushNotificationConfigStore(),
            enable_v0_3_compat=True,
            prefix="",
        )
        yield

    application = FastAPI(
        title="GraphRAG Enterprise A2A Agent (ADK + Spanner Graph Enterprise)",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.add_middleware(A2AJWTAuthMiddleware, verifier=jwt_verifier, cfg=cfg)

    def _verify_caller(authorization: str | None = Header(default=None)) -> VerifiedCaller:
        return jwt_verifier.verify_authorization_header(authorization)

    @application.get("/health")
    @application.get("/healthz")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "protocol": "a2a+rest",
            "retrieval_mode": cfg.retrieval_mode,
            "answer_model": cfg.answer_model,
            "embedding_model": cfg.embedding_model,
        }

    @application.get("/.well-known/agent.json")
    async def legacy_agent_card() -> JSONResponse:
        if _state["agent_card_dict"] is None:
            raise HTTPException(status_code=503, detail="Agent card initializing.")
        return JSONResponse(content=_state["agent_card_dict"])

    @application.get("/.well-known/oauth-protected-resource")
    async def oauth_protected_resource(request: Request) -> JSONResponse:
        base = (cfg.public_base_url or str(request.base_url)).rstrip("/")
        scopes = [s.strip() for s in cfg.oauth_scopes.split() if s.strip()]
        return JSONResponse(
            content={
                "resource": base,
                "authorization_servers": [cfg.jwt_issuer] if cfg.jwt_issuer else [],
                "scopes_supported": scopes,
                "bearer_methods_supported": ["header"],
            }
        )

    @application.post("/v1/query", response_model=QueryResponse)
    async def query_endpoint(
        body: QueryRequest,
        caller: VerifiedCaller = Depends(_verify_caller),
    ) -> QueryResponse:
        svc = _get_service()
        try:
            res = await svc.ask(
                question=body.question,
                caller_sub=caller.sub,
                caller_groups=caller.groups,
                mode_override=body.mode_override,
                session_id=body.session_id,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except asyncio.TimeoutError as exc:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail=f"Query timed out after {cfg.request_timeout_seconds}s.",
            ) from exc

        trace = dict(res.retrieval_trace)
        trace["end_to_end_ms"] = res.total_ms
        return QueryResponse(
            answer=res.answer,
            mode_used=res.mode_used,
            caller_sub=caller.sub,
            caller_groups=res.caller_groups,
            citations=res.citations,
            graph_paths=res.graph_paths,
            seed_entities=res.seed_entities,
            communities=res.communities,
            tool_calls=res.tool_calls,
            trace=trace,
        )

    return application


app = create_a2a_app()
