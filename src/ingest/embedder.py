"""Stage 1 Dual-Mode `gemini-embedding-001` Client (Online Pool + <=1 GB Batch JSONL).

Respects Vertex AI's exact API constraints:
  - Online mode: 1 input text per request (max 2,048 tokens), bounded worker pool with
    exponential backoff + jitter on 429/503.
  - Bulk/Backfill mode: Shards JSONL payloads strictly <= 1 GB/file and <= 1,000,000 rows/job
    for Vertex AI Batch Inference (50% cost discount).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import threading
import time
from typing import Iterable

from google import genai
from google.genai import types

from src.common.config import Settings, get_settings

MAX_BATCH_FILE_BYTES = 950 * 1024 * 1024  # Safe margin under Vertex AI's 1 GB JSONL cap
MAX_BATCH_ROWS_PER_JOB = 1_000_000


class VertexEmbedder:
    """Thread-safe `gemini-embedding-001` embedder (1 text/call with 429 backoff & shared connection pool)."""

    def __init__(self, cfg: Settings | None = None) -> None:
        self.cfg = cfg or get_settings()
        self._lock = threading.Lock()
        self._shared_client: genai.Client | None = None

    def _client(self) -> genai.Client:
        if self._shared_client is None:
            with self._lock:
                if self._shared_client is None:
                    self._shared_client = genai.Client(
                        vertexai=True,
                        project=self.cfg.gcp_project,
                        location=self.cfg.gcp_location,
                    )
        return self._shared_client

    def embed_one(
        self,
        text: str,
        *,
        task_type: str = "RETRIEVAL_DOCUMENT",
        max_retries: int = 5,
    ) -> list[float]:
        """Embed a single text into 768-dim float32-compatible vector."""
        clean = text.strip() or "empty"
        last_exc: Exception | None = None
        for attempt in range(max_retries):
            try:
                resp = self._client().models.embed_content(
                    model=self.cfg.embedding_model,
                    contents=clean,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self.cfg.embedding_dim,
                    ),
                )
                return [float(v) for v in resp.embeddings[0].values]
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                retryable = any(k in msg for k in ("429", "resource_exhausted", "503", "504", "unavailable", "deadline"))
                if not retryable or attempt == max_retries - 1:
                    raise
                sleep_sec = min(30.0, (1.2 * (2**attempt)) + random.uniform(0.0, 0.75))
                time.sleep(sleep_sec)
        raise RuntimeError(f"Embedding failed after {max_retries} attempts: {last_exc}") from last_exc

    def embed_many(
        self,
        texts: list[str],
        *,
        task_type: str = "RETRIEVAL_DOCUMENT",
        max_workers: int | None = None,
    ) -> list[list[float]]:
        """Embed multiple texts concurrently (still 1 text/request per Vertex AI constraint)."""
        if not texts:
            return []
        workers = max(1, min(max_workers or self.cfg.embed_max_workers, len(texts)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda t: self.embed_one(t, task_type=task_type), texts))


def write_batch_embedding_jsonl(
    items: Iterable[tuple[str, str]],
    output_dir: Path,
    *,
    task_type: str = "RETRIEVAL_DOCUMENT",
    output_dim: int = 768,
    max_file_bytes: int = MAX_BATCH_FILE_BYTES,
    max_rows_per_file: int = MAX_BATCH_ROWS_PER_JOB,
    prefix: str = "embeddings_shard",
) -> list[Path]:
    """Write Vertex AI Batch Inference JSONL shards respecting <= 1 GB/file & <= 1M rows/job."""
    output_dir.mkdir(parents=True, exist_ok=True)
    shards: list[Path] = []
    shard_idx = 0
    cur_bytes = 0
    cur_rows = 0
    fh = None

    def _open_next():
        nonlocal shard_idx, cur_bytes, cur_rows, fh
        if fh is not None:
            fh.close()
        shard_idx += 1
        p = output_dir / f"{prefix}_{shard_idx:04d}.jsonl"
        shards.append(p)
        fh = p.open("w", encoding="utf-8")
        cur_bytes = 0
        cur_rows = 0

    try:
        for item_id, text in items:
            payload = {
                "custom_id": item_id,
                "content": text,
                "task_type": task_type,
                "output_dimensionality": output_dim,
            }
            line = json.dumps(payload, ensure_ascii=False) + "\n"
            line_bytes = len(line.encode("utf-8"))
            if fh is None or (cur_rows > 0 and (cur_bytes + line_bytes > max_file_bytes or cur_rows >= max_rows_per_file)):
                _open_next()
            assert fh is not None
            fh.write(line)
            cur_bytes += line_bytes
            cur_rows += 1
    finally:
        if fh is not None:
            fh.close()

    return shards
