"""Cloud Run HTTP JWT Authentication & Caller Group Extraction (Fail-Closed).

Security boundary (matching TDD Stage 4):
  - Verifies `Authorization: Bearer <jwt>` cryptographically on EVERY HTTP request outside ADK.
  - Never accepts unsigned tokens (`alg=none`), raw `X-Groups` headers, or client-supplied session ACLs.
  - Supports RS256/ES256 via OIDC/IdP JWKS URL (`JWT_JWKS_URL`) in production and HS256 shared secret
    (`JWT_SHARED_SECRET`) for nonprod/integration tests.
  - Fails closed (HTTP 401/403) if token is missing, invalid, expired, or yields empty `groups`.
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import HTTPException, status
import jwt

from src.common.config import Settings, get_settings


@dataclass(frozen=True)
class VerifiedCaller:
    sub: str
    groups: list[str]
    email: str | None = None
    issuer: str | None = None


_VERIFIED_CALLER_VAR: ContextVar[VerifiedCaller | None] = ContextVar(
    "graphrag_verified_caller", default=None
)


def set_verified_caller(caller: VerifiedCaller) -> Token[VerifiedCaller | None]:
    """Bind a cryptographically verified caller to the current async request context."""
    return _VERIFIED_CALLER_VAR.set(caller)


def reset_verified_caller(token: Token[VerifiedCaller | None]) -> None:
    """Clear the request-scoped verified caller upon request completion."""
    _VERIFIED_CALLER_VAR.reset(token)


def get_verified_caller() -> VerifiedCaller | None:
    """Return the verified caller bound by HTTP auth middleware, if present."""
    return _VERIFIED_CALLER_VAR.get()


class JWTAuthVerifier:
    """Stateless, fail-closed JWT verifier for Cloud Run FastAPI middleware."""

    def __init__(self, cfg: Settings | None = None) -> None:
        self.cfg = cfg or get_settings()
        if self.cfg.environment.strip().lower() in {"prod", "production"}:
            if not self.cfg.jwt_jwks_url and self.cfg.jwt_shared_secret:
                raise ValueError(
                    "HS256 JWT_SHARED_SECRET is forbidden when ENVIRONMENT=prod; configure JWT_JWKS_URL instead."
                )
            missing = [
                name
                for name, value in (
                    ("JWT_JWKS_URL", self.cfg.jwt_jwks_url),
                    ("JWT_ISSUER", self.cfg.jwt_issuer),
                    ("JWT_AUDIENCE", self.cfg.jwt_audience),
                )
                if not value
            ]
            if missing:
                raise ValueError(f"ENVIRONMENT=prod requires {', '.join(missing)}.")
        self._jwks_client = jwt.PyJWKClient(self.cfg.jwt_jwks_url) if self.cfg.jwt_jwks_url else None

    def _extract_groups(self, payload: dict[str, Any]) -> list[str]:
        raw = payload.get(self.cfg.jwt_groups_claim)
        if isinstance(raw, str):
            items = [g.strip().lstrip("/") for g in raw.split(",") if g.strip().lstrip("/")]
        elif isinstance(raw, list):
            items = [str(g).strip().lstrip("/") for g in raw if str(g).strip().lstrip("/")]
        else:
            items = []
        return sorted(set(items))

    def verify_authorization_header(self, authorization: str | None) -> VerifiedCaller:
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing or malformed Authorization Bearer token.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        token = authorization.split(" ", 1)[1].strip()
        if not token:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Empty Bearer token.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return self.verify_token(token)

    def verify_token(self, token: str) -> VerifiedCaller:
        decode_options: dict[str, Any] = {
            "verify_signature": True,
            "verify_exp": True,
            "verify_aud": bool(self.cfg.jwt_audience),
            "verify_iss": bool(self.cfg.jwt_issuer),
            "require": ["sub", "exp"],
        }
        decode_kwargs: dict[str, Any] = {"options": decode_options}
        if self.cfg.jwt_audience:
            decode_kwargs["audience"] = self.cfg.jwt_audience
        if self.cfg.jwt_issuer:
            decode_kwargs["issuer"] = self.cfg.jwt_issuer

        try:
            if self._jwks_client is not None:
                signing_key = self._jwks_client.get_signing_key_from_jwt(token)
                payload = jwt.decode(
                    token,
                    signing_key.key,
                    algorithms=["RS256", "ES256"],
                    **decode_kwargs,
                )
            elif self.cfg.jwt_shared_secret:
                payload = jwt.decode(
                    token,
                    self.cfg.jwt_shared_secret,
                    algorithms=["HS256"],
                    **decode_kwargs,
                )
            else:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="JWT verifier not configured (set JWT_JWKS_URL or JWT_SHARED_SECRET).",
                )
        except HTTPException:
            raise
        except jwt.ExpiredSignatureError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Bearer token has expired.",
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc
        except jwt.InvalidTokenError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Invalid Bearer token: {exc}",
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc

        groups = self._extract_groups(payload)
        if not groups:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Token missing non-empty '{self.cfg.jwt_groups_claim}' claim (fail-closed ACL).",
            )
        return VerifiedCaller(
            sub=str(payload["sub"]),
            groups=groups,
            email=payload.get("email"),
            issuer=payload.get("iss"),
        )


def mint_dev_jwt(
    *,
    sub: str,
    groups: list[str],
    secret: str,
    email: str | None = None,
    issuer: str | None = None,
    audience: str | None = None,
    expires_in_seconds: int = 3600,
) -> str:
    """Create an HS256-signed JWT for local dev & integration tests (never used in prod JWKS mode)."""
    now = datetime.now(timezone.utc)
    claims: dict[str, Any] = {
        "sub": sub,
        "groups": groups,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(seconds=expires_in_seconds)).timestamp()),
    }
    if email:
        claims["email"] = email
    if issuer:
        claims["iss"] = issuer
    if audience:
        claims["aud"] = audience
    return jwt.encode(claims, secret, algorithm="HS256")
