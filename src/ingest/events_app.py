"""Pub/Sub push endpoint for Cloud Storage notifications (create, permission change, delete).

Deploy privately (`--no-allow-unauthenticated`) with `--concurrency=1 --max-instances=1`:
entity resolution is single-writer. A 2xx acknowledges the message; anything else makes
Pub/Sub redeliver it, and the subscription's dead-letter topic catches repeat failures.

    uvicorn src.ingest.events_app:app --port 8080
"""

from __future__ import annotations

import base64
import json
import logging

from fastapi import FastAPI, HTTPException, Request, Response
from google.api_core.exceptions import NotFound, PreconditionFailed
from starlette.concurrency import run_in_threadpool

from src.common.config import Settings, get_settings
from src.common.ids import make_doc_id
from src.extract.pipeline import handle_gcs_event
from src.ingest.lifecycle import write_dlq_record

log = logging.getLogger("graphrag.events")


def parse_push(envelope: dict) -> dict:
    """Turn a Pub/Sub push body for a GCS notification into `handle_gcs_event` arguments."""
    message = envelope["message"]
    attrs = message["attributes"]
    payload: dict = {}
    if message.get("data"):
        payload = json.loads(base64.b64decode(message["data"]))
    return {
        "event_type": attrs["eventType"],
        "bucket_name": attrs["bucketId"],
        "object_name": attrs["objectId"],
        "gcs_generation": int(attrs["objectGeneration"]),
        "gcs_metageneration": int(payload.get("metageneration") or 1),
        "overwritten": bool(attrs.get("overwrittenByGeneration")),
    }


def create_events_app(cfg: Settings | None = None, *, handler=handle_gcs_event) -> FastAPI:
    cfg = cfg or get_settings()
    application = FastAPI(title="GraphRAG ingestion events", docs_url=None, redoc_url=None)

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.post("/", status_code=204)
    async def receive(request: Request) -> Response:
        try:
            event = parse_push(await request.json())
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="Not a GCS notification.") from exc

        overwritten = event.pop("overwritten")
        if not cfg.landing_bucket or event["bucket_name"] != cfg.landing_bucket:
            log.warning("Ignoring event for unexpected bucket %s", event["bucket_name"])
            return Response(status_code=204)
        # An overwrite also sends a delete for the old generation; the new finalize covers it
        if overwritten and event["event_type"] in ("OBJECT_DELETE", "OBJECT_ARCHIVE"):
            return Response(status_code=204)
        if event["object_name"].endswith("/"):
            return Response(status_code=204)

        uri = f"gs://{event['bucket_name']}/{event['object_name']}"
        try:
            result = await run_in_threadpool(handler, cfg=cfg, **event)
            log.info("%s %s -> %s", event["event_type"], uri, result)
        except (NotFound, PreconditionFailed):
            log.info("%s no longer exists at that generation", uri)
        except ValueError as exc:  # permanent: no ACL, unsupported type. Retrying cannot help.
            log.error("Rejected %s: %s", uri, exc)
            await run_in_threadpool(
                write_dlq_record,
                stage="event",
                uri=uri,
                doc_id=make_doc_id(uri),
                error=str(exc),
                cfg=cfg,
            )
        return Response(status_code=204)

    return application


app = create_events_app()
