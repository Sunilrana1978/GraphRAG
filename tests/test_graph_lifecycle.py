"""Ingest -> extract -> resolve -> permissions -> delete -> communities, on the SQLite fake."""

from __future__ import annotations

import pytest

from src.common.config import Settings
from src.communities import summarizer as S
from src.communities.clustering import compute_community_acl_groups, load_graph_snapshot
from src.extract import resolver as R
from src.extract.extractor import ChunkExtractionOutcome
from src.extract.ontology import ChunkExtractionResult
from src.ingest import lifecycle as L
from src.phase0 import queries as Q

from tests.fakes import FakeDatabase, FakeEmbedder

CFG = Settings(gcp_project="p", _env_file=None)


@pytest.fixture
def db():
    return FakeDatabase()


def ingest(db, tmp_path, name, body, acls, generation=1, embedder=None):
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return L.process_object_finalize(
        db,
        uri=f"gs://b/{name}",
        local_path=path,
        gcs_generation=generation,
        acl_groups=acls,
        embedder=embedder or FakeEmbedder(),
        cfg=CFG,
        write_dlq_on_error=False,
    )


def extract(db, doc_id, names, relations=(), embedder=None, merge=False):
    """Pretend the model found `names` (all Organizations) in every pending chunk."""
    chunks, acls = R.load_pending_chunks(db, doc_id)
    outcomes = [
        ChunkExtractionOutcome(
            doc_id=c.doc_id,
            chunk_id=c.chunk_id,
            status="DONE",
            result=ChunkExtractionResult.model_validate(
                {
                    "entities": [
                        {"name": n, "type": "Organization", "description": f"{n} in {c.doc_id}"} for n in names
                    ],
                    "relationships": [
                        {"source": a, "target": b, "type": "MANAGES", "description": f"{a} manages {b}"}
                        for a, b in relations
                    ],
                }
            ),
        )
        for c in chunks
    ]
    return R.persist_extractions_and_resolve(
        db, outcomes, acls, embedder or FakeEmbedder(), cfg=CFG, run_semantic_merge=merge
    )


def entity_acls(db):
    return {name: acl for name, acl in db.rows("SELECT name, acl_groups FROM Entity")}


def test_ingest_and_extract(db, tmp_path):
    doc = ingest(db, tmp_path, "a.md", "# A\nAcme manages Beta.", ["fin"])
    assert doc.action == "ingested"
    stats = extract(db, doc.doc_id, ["Acme", "Beta"], [("Acme", "Beta")])
    assert (stats.entities_upserted, stats.mentions_upserted, stats.relationships_upserted) == (2, 2, 1)
    assert entity_acls(db) == {"Acme": ["fin"], "Beta": ["fin"]}
    assert R.load_pending_chunks(db, doc.doc_id)[0] == []


def test_permission_change_and_delete_keep_shared_entities(db, tmp_path):
    a = ingest(db, tmp_path, "a.md", "# A\nAcme and Secret.", ["fin"])
    extract(db, a.doc_id, ["Acme", "Secret"], [("Acme", "Secret")])
    b = ingest(db, tmp_path, "b.md", "# B\nAcme only.", ["eng"])
    extract(db, b.doc_id, ["Acme"])
    assert entity_acls(db)["Acme"] == ["eng", "fin"]

    L.process_object_metadata_update(
        db, uri="gs://b/a.md", gcs_generation=1, gcs_metageneration=2, acl_groups=["legal"], cfg=CFG
    )
    assert entity_acls(db) == {"Acme": ["eng", "legal"], "Secret": ["legal"]}
    for table in ("Chunk", "Mention", "Relationship"):
        rows = db.rows(f"SELECT acl_groups FROM {table} WHERE doc_id = @d", d=a.doc_id)
        assert rows and all(r[0] == ["legal"] for r in rows), table

    result = L.process_object_delete(db, uri="gs://b/a.md", gcs_generation=1, cfg=CFG)
    assert result.action == "deleted_tombstoned"
    assert entity_acls(db) == {"Acme": ["eng"]}  # Secret pruned with its alias and edge
    assert db.rows("SELECT COUNT(*) FROM Relationship")[0][0] == 0
    assert db.rows("SELECT COUNT(*) FROM EntityAlias")[0][0] == 1


def test_late_extraction_cannot_restore_old_permissions(db, tmp_path):
    doc = ingest(db, tmp_path, "a.md", "# A\nAcme.", ["fin"])
    chunks, stale_acls = R.load_pending_chunks(db, doc.doc_id)
    L.process_object_metadata_update(
        db, uri="gs://b/a.md", gcs_generation=1, gcs_metageneration=2, acl_groups=["legal"], cfg=CFG
    )
    extract(db, doc.doc_id, ["Acme"])
    assert stale_acls[(chunks[0].doc_id, chunks[0].chunk_id)] == ["fin"]
    assert db.rows("SELECT acl_groups FROM Mention") == [(["legal"],)]


def test_merge_never_widens_who_can_see_a_name(db, tmp_path, monkeypatch):
    monkeypatch.setattr(R, "_verify_pairs", lambda pairs, cfg: [True] * len(pairs))
    emb = FakeEmbedder({"Acme Inc (Organization)": "Acme (Organization)"})
    a = ingest(db, tmp_path, "a.md", "# A\none", ["fin"])
    extract(db, a.doc_id, ["Acme"], embedder=emb, merge=True)
    b = ingest(db, tmp_path, "b.md", "# B\ntwo", ["eng"])
    stats = extract(db, b.doc_id, ["Acme Inc"], embedder=emb, merge=True)
    assert stats.merges_applied == 0  # disjoint audiences
    assert set(entity_acls(db)) == {"Acme", "Acme Inc"}

    L.process_object_metadata_update(
        db, uri="gs://b/b.md", gcs_generation=1, gcs_metageneration=2, acl_groups=["eng", "fin"], cfg=CFG
    )
    ids = {n: i for i, n in db.rows("SELECT entity_id, name FROM Entity")}
    kept = R.merge_entities_transactional(
        db, ids["Acme"], ids["Acme Inc"], similarity=0.99, reason="t", model_version="m", cfg=CFG
    )
    assert kept == ids["Acme Inc"]  # the more widely readable name survives
    assert entity_acls(db) == {"Acme Inc": ["eng", "fin"]}
    assert db.rows("SELECT COUNT(*) FROM Mention")[0][0] == 2
    assert db.rows("SELECT COUNT(*) FROM EntityMergeAudit")[0][0] == 1
    assert {r[0] for r in db.rows("SELECT entity_id FROM EntityAlias")} == {kept}


@pytest.mark.parametrize("a,b", [("Plan 2025", "Plan 2026"), ("Exempt", "Non-Exempt"), ("Gold Plan", "Silver Plan")])
def test_merge_guards(a, b):
    assert not R.passes_merge_guards(a, b)


def test_untagged_source_makes_summary_admin_only():
    acls = {"d1": {"fin"}, "d2": set()}
    assert compute_community_acl_groups(["d1", "d2"], acls) == ["full-corpus"]
    assert compute_community_acl_groups(["d1", "missing"], acls) == ["full-corpus"]


def publish(db, monkeypatch):
    """Real clustering + publishing; only the model calls are faked."""
    monkeypatch.setattr(S, "get_database", lambda *a: db)
    monkeypatch.setattr(S, "VertexEmbedder", lambda cfg: FakeEmbedder())
    monkeypatch.setattr(S, "probe_spanner_databoost_modularity", lambda *a, **k: {"available": False, "error": ""})
    monkeypatch.setattr(
        S.CommunitySummarizer,
        "_call_summary_llm",
        lambda self, ctx, level: (
            S.CommunitySummaryOutput(title="Theme", summary=ctx[:2000].ljust(20), key_findings=["a", "b"]),
            1,
            1,
        ),
    )
    return S.build_and_publish_communities(cfg=CFG, min_community_size=2, report_dir=publish.dir)


def visible(db, groups):
    return db.rows(Q.SQL_GLOBAL_STEP1, query_vector=FakeEmbedder().embed_one("q"),
                   caller_groups=groups, community_level=0)


@pytest.fixture
def published(db, tmp_path, monkeypatch):
    publish.dir = tmp_path / "reports"
    doc = ingest(db, tmp_path, "a.md", "# A\nAcme manages Beta.", ["fin"])
    extract(db, doc.doc_id, ["Acme", "Beta"], [("Acme", "Beta")])
    report = publish(db, monkeypatch)
    assert visible(db, ["fin"]) and not visible(db, ["eng"])
    return report


def test_summary_hidden_after_permission_change(db, published):
    L.process_object_metadata_update(
        db, uri="gs://b/a.md", gcs_generation=1, gcs_metageneration=2, acl_groups=["legal"], cfg=CFG
    )
    assert not visible(db, ["fin"])


def test_summary_hidden_after_content_change(db, published, tmp_path):
    ingest(db, tmp_path, "a.md", "# A\nSomething else entirely.", ["fin"], generation=2)
    assert not visible(db, ["fin"])


def test_summary_hidden_after_delete_and_empty_run_keeps_version(db, published, monkeypatch):
    before = db.rows("SELECT active_community_version FROM GraphMetadata")
    L.process_object_delete(db, uri="gs://b/a.md", gcs_generation=1, cfg=CFG)
    assert not visible(db, ["fin"])
    assert publish(db, monkeypatch)["version_id"] is None
    assert db.rows("SELECT active_community_version FROM GraphMetadata") == before
    assert load_graph_snapshot(db).entities == {}
