FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SPANNER_ENABLE_BUILTIN_METRICS=false \
    OTEL_INSTRUMENTATION_A2A_SDK_ENABLED=false \
    PORT=8080

WORKDIR /app

# Install lean serving-only dependencies (excludes heavy ingestion ML packages like torch/docling)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
      "google-cloud-spanner>=3.52.0" \
      "google-cloud-storage>=2.18.0" \
      "google-genai>=1.0.0" \
      "google-adk[a2a]>=1.11.0" \
      "fastapi>=0.115.0" \
      "uvicorn[standard]>=0.32.0" \
      "PyJWT[crypto]>=2.9.0" \
      "pydantic>=2.9.0" \
      "pydantic-settings>=2.6.0" \
      "PyYAML>=6.0.0" \
      "httpx>=0.27.0"

COPY pyproject.toml ./
COPY configs ./configs
COPY src ./src

# Run as non-root user on Cloud Run
RUN useradd --create-home --shell /bin/bash appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8080

CMD ["sh", "-c", "uvicorn src.serving.a2a_app:app --host 0.0.0.0 --port ${PORT:-8080}"]
