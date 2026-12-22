"""`handle_gcs_event` with a fake bucket and database."""

from __future__ import annotations

from src.common.config import Settings
from src.extract import pipeline as P

from tests.fakes import FakeDatabase, FakeEmbedder

CFG = Settings(gcp_project="p", _env_file=None)


class Blob:
    name = "a.md"
    generation = 1
    metageneration = 1
    metadata: dict = {}

    def reload(self):
        pass

    def download_to_filename(self, path, **_):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("# A\nAcme.")


def test_upload_then_tag_then_untag(monkeypatch):
    db, blob = FakeDatabase(), Blob()

    class Client:
        def __init__(self, **_):
            pass

        def bucket(self, _):
            return self

        def blob(self, _):
            return blob

    class Extractor:
        def __init__(self, *_):
            pass

        def extract_many(self, chunks, **_):
            return []

    monkeypatch.setattr(P.storage, "Client", Client)
    monkeypatch.setattr(P, "get_database", lambda *a: db)
    monkeypatch.setattr(P, "VertexEmbedder", lambda cfg: FakeEmbedder())
    monkeypatch.setattr(P, "GeminiKGExtractor", Extractor)
    monkeypatch.setattr(P, "persist_extractions_and_resolve", lambda *a, **k: P.ResolutionStats())

    def event(kind, meta):
        return P.handle_gcs_event(event_type=kind, bucket_name="b", object_name="a.md",
                                  gcs_generation=1, gcs_metageneration=meta, cfg=CFG)

    blob.metadata, blob.metageneration = {"acl_groups": "fin"}, 2
    assert event("OBJECT_METADATA_UPDATE", 2)["stage1"] == "ingested"
    assert db.rows("SELECT acl_groups FROM Document") == [(["fin"],)]

    blob.metadata, blob.metageneration = {}, 3
    event("OBJECT_METADATA_UPDATE", 3)
    assert db.rows("SELECT acl_groups FROM Document") == [(["full-corpus"],)]
    assert db.rows("SELECT acl_groups FROM Chunk") == [(["full-corpus"],)]
