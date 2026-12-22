"""Stage 4 Cloud Run FastAPI Serving Application with Per-Request JWT Verification & Feature Flag.

Run locally:
  JWT_SHARED_SECRET=<32-char-dev-secret> uvicorn src.serving.app:app --host 127.0.0.1 --port 8080
"""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field

from src.common.config import Settings, get_settings
from src.serving.adk_agent import GraphRAGService
from src.serving.auth import JWTAuthVerifier, VerifiedCaller


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    session_id: str | None = Field(default=None, max_length=128)
    # Optional per-request mode override (defaults to RETRIEVAL_MODE)
    mode_override: Literal["local", "global", "vector"] | None = None


class QueryResponse(BaseModel):
    answer: str
    mode_used: str
    caller_sub: str
    caller_groups: list[str]
    citations: dict[str, Any]
    graph_paths: list[dict[str, Any]]
    seed_entities: list[dict[str, Any]]
    communities: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: int
    trace: dict[str, Any]


def create_app(
    cfg: Settings | None = None,
    *,
    service: GraphRAGService | None = None,
    verifier: JWTAuthVerifier | None = None,
) -> FastAPI:
    cfg = cfg or get_settings()
    jwt_verifier = verifier or JWTAuthVerifier(cfg)
    _service_holder: dict[str, GraphRAGService | None] = {"svc": service}

    def _get_service() -> GraphRAGService:
        if _service_holder["svc"] is None:
            _service_holder["svc"] = GraphRAGService(cfg)
        return _service_holder["svc"]

    def _verify_caller(authorization: str | None = Header(default=None)) -> VerifiedCaller:
        return jwt_verifier.verify_authorization_header(authorization)

    application = FastAPI(
        title="GraphRAG on Google Cloud (ADK + Spanner Graph Enterprise)",
        version="0.2.0",
    )

    @application.get("/health")
    @application.get("/healthz")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "retrieval_mode": cfg.retrieval_mode,
            "answer_model": cfg.answer_model,
            "embedding_model": cfg.embedding_model,
        }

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


app = create_app()
