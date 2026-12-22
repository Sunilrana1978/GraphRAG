from __future__ import annotations

import base64
import json

from fastapi.testclient import TestClient

from src.common.config import Settings
from src.common.fts import sanitize_fts_query
from src.extract.ontology import ChunkExtractionResult, coerce_entity_type
from src.ingest.events_app import create_events_app
from src.phase0.queries import rrf_merge


def test_rrf_merge():
    assert [i for i, _ in rrf_merge([["a", "b"], ["b", "c"]])] == ["b", "a", "c"]
    assert rrf_merge([[], []]) == []


def test_accented_words_survive():
    assert sanitize_fts_query("résumé für Zürich") == "résumé OR für OR Zürich"


def test_ontology_alias_and_long_description():
    assert coerce_entity_type("Benefit Plan") == "Program"
    result = ChunkExtractionResult.model_validate(
        {"entities": [{"name": "A", "type": "Person", "description": "x" * 5000}]}
    )
    assert len(result.entities[0].description) == 1500


def _push(event_type, **extra):
    attrs = {"eventType": event_type, "bucketId": "land", "objectId": "a.md", "objectGeneration": "7", **extra}
    data = base64.b64encode(json.dumps({"metageneration": "3"}).encode()).decode()
    return {"message": {"attributes": attrs, "data": data}}


def test_events_endpoint():
    calls: list[dict] = []

    def handler(**kw):
        calls.append(kw)

    app = create_events_app(Settings(landing_bucket="land", _env_file=None), handler=handler)
    client = TestClient(app)
    assert client.post("/", json=_push("OBJECT_METADATA_UPDATE")).status_code == 204
    assert calls[-1]["gcs_generation"] == 7 and calls[-1]["gcs_metageneration"] == 3
    assert client.post("/", json=_push("OBJECT_DELETE")).status_code == 204
    assert calls[-1]["event_type"] == "OBJECT_DELETE"
    count = len(calls)
    assert client.post("/", json=_push("OBJECT_DELETE", overwrittenByGeneration="8")).status_code == 204
    assert client.post("/", json={"message": {"attributes": {**_push("OBJECT_FINALIZE")["message"]["attributes"], "bucketId": "other"}}}).status_code == 204
    assert len(calls) == count
    assert client.post("/", json={}).status_code == 400


def test_events_endpoint_asks_for_redelivery_on_transient_errors():
    def handler(**kw):
        raise RuntimeError("not ingested yet")

    app = create_events_app(Settings(landing_bucket="land", _env_file=None), handler=handler)
    client = TestClient(app, raise_server_exceptions=False)
    assert client.post("/", json=_push("OBJECT_FINALIZE")).status_code == 500
