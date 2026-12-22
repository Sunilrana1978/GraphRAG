"""Stage 1 GCS Event Guard, Tombstone Management, Content-Addressed Chunk Diffing & Delete Cascade.

Implements the exact TDD Stage 1 data-lifecycle guarantees:
  - OBJECT_FINALIZE:
      * Skip stale events when `event_generation <= stored.gcs_generation`.
      * Fast-path ACL/generation-only update when `content_hash` matches and `deleted_at IS NULL`
        (updates Document, DocumentAcl, Chunk, Mention, Relationship + recomputes affected Entity ACLs).
      * Content-addressed chunk diff: keeps unchanged chunks untouched, batch-deletes removed chunks
        (recomputing affected Entity ACLs & pruning orphans), and embeds ONLY new/changed chunks.
  - OBJECT_METADATA_UPDATE:
      * Permission-only update when (generation, metageneration) is newer than stored.
  - OBJECT_DELETE:
      * Skip stale deletes when `event_generation < stored.gcs_generation`.
      * Batch-delete Chunk rows (cascading Mention & Relationship), delete DocumentAcl, write
        short-TTL `Document.deleted_at` tombstone (preventing late FINALIZE resurrections), and
        recompute/prune affected entities.
  - DLQ Writer: writes structured JSON error payloads to `gs://{dlq_bucket}/...`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Sequence

from google.cloud import spanner, storage
from google.cloud.spanner_v1 import param_types
from google.cloud.spanner_v1.database import Database

from src.common.config import Settings, get_settings
from src.common.ids import make_content_hash, make_doc_id
from src.extract.resolver import recompute_acls_and_prune_orphans
from src.ingest.chunker import ChunkRecord, chunk_markdown
from src.ingest.embedder import VertexEmbedder
from src.ingest.parser_router import ParsedDocument, parse_document


@dataclass
class IngestFinalizeResult:
    uri: str
    doc_id: str
    action: str  # "skipped_stale" | "acl_only_update" | "ingested" | "failed_dlq"
    parser_used: str = ""
    total_chunks: int = 0
    new_chunks: list[ChunkRecord] = field(default_factory=list)
    unchanged_chunk_count: int = 0
    removed_chunk_count: int = 0
    parse_input_tokens: int = 0
    parse_output_tokens: int = 0
    elapsed_sec: float = 0.0
    error: str = ""


@dataclass
class DeleteResult:
    uri: str
    doc_id: str
    action: str  # "skipped_missing" | "skipped_stale" | "deleted_tombstoned"
    chunks_deleted: int = 0
    entities_recomputed: int = 0
    entities_pruned: int = 0


def write_dlq_record(
    *,
    stage: str,
    uri: str,
    doc_id: str,
    error: str,
    extra: dict | None = None,
    cfg: Settings | None = None,
) -> str:
    """Write a failure record to the GCS dead-letter bucket and return its gs:// URI."""
    cfg = cfg or get_settings()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    blob_name = f"dlq/{stage}/{ts}_{doc_id}.json"
    payload = {
        "timestamp_utc": ts,
        "stage": stage,
        "uri": uri,
        "doc_id": doc_id,
        "error": error,
        "extra": extra or {},
    }
    client = storage.Client(project=cfg.gcp_project)
    bucket = client.bucket(cfg.dlq_bucket)
    bucket.blob(blob_name).upload_from_string(
        json.dumps(payload, indent=2),
        content_type="application/json",
    )
    return f"gs://{cfg.dlq_bucket}/{blob_name}"


def _read_doc_state(database: Database, doc_id: str) -> tuple[str, int, datetime | None, list[str], int] | None:
    """Return `(content_hash, gcs_generation, deleted_at, acl_groups, gcs_metageneration)` if Document exists."""
    with database.snapshot() as snap:
        rows = list(
            snap.execute_sql(
                "SELECT content_hash, gcs_generation, deleted_at, acl_groups, gcs_metageneration "
                "FROM Document WHERE doc_id = @doc_id",
                params={"doc_id": doc_id},
                param_types={"doc_id": param_types.STRING},
            )
        )
    if not rows:
        return None
    h, gen, deleted_at, acls, metagen = rows[0]
    return str(h), int(gen), deleted_at, sorted(set(acls or [])), int(metagen)


def _acl_epoch_bump(transaction, doc_id: str, new_acls: list[str]) -> int:
    """1 if this write changes the document's permissions, else 0."""
    rows = list(
        transaction.execute_sql(
            "SELECT acl_groups FROM Document WHERE doc_id = @doc_id",
            params={"doc_id": doc_id},
            param_types={"doc_id": param_types.STRING},
        )
    )
    return int(bool(rows) and sorted(set(rows[0][0] or [])) != new_acls)


def _read_existing_chunk_ids(database: Database, doc_id: str) -> set[str]:
    with database.snapshot() as snap:
        rows = list(
            snap.execute_sql(
                "SELECT chunk_id FROM Chunk WHERE doc_id = @doc_id",
                params={"doc_id": doc_id},
                param_types={"doc_id": param_types.STRING},
            )
        )
    return {str(r[0]) for r in rows}


def _find_entities_for_chunks(database: Database, doc_id: str, chunk_ids: Sequence[str] | None = None) -> set[str]:
    """Find all Entity IDs referenced by Mentions or Relationships of given doc/chunks."""
    eids: set[str] = set()
    with database.snapshot(multi_use=True) as snap:
        if chunk_ids is None:
            for (eid,) in snap.execute_sql(
                "SELECT DISTINCT entity_id FROM Mention WHERE doc_id = @doc_id",
                params={"doc_id": doc_id},
                param_types={"doc_id": param_types.STRING},
            ):
                eids.add(str(eid))
            for src_id, dst_id in snap.execute_sql(
                "SELECT entity_id, dst_entity_id FROM Relationship@{FORCE_INDEX=RelationshipByDocIdx} "
                "WHERE doc_id = @doc_id",
                params={"doc_id": doc_id},
                param_types={"doc_id": param_types.STRING},
            ):
                eids.add(str(src_id))
                eids.add(str(dst_id))
        else:
            cids = list(chunk_ids)
            for (eid,) in snap.execute_sql(
                "SELECT DISTINCT entity_id FROM Mention@{FORCE_INDEX=MentionByChunkIdx} "
                "WHERE doc_id = @doc_id AND chunk_id IN UNNEST(@cids)",
                params={"doc_id": doc_id, "cids": cids},
                param_types={"doc_id": param_types.STRING, "cids": param_types.Array(param_types.STRING)},
            ):
                eids.add(str(eid))
            for src_id, dst_id in snap.execute_sql(
                "SELECT entity_id, dst_entity_id FROM Relationship@{FORCE_INDEX=RelationshipByDocIdx} "
                "WHERE doc_id = @doc_id AND source_chunk_id IN UNNEST(@cids)",
                params={"doc_id": doc_id, "cids": cids},
                param_types={"doc_id": param_types.STRING, "cids": param_types.Array(param_types.STRING)},
            ):
                eids.add(str(src_id))
                eids.add(str(dst_id))
    return eids


def _update_document_acls_only(
    database: Database,
    doc_id: str,
    gcs_generation: int,
    gcs_metageneration: int,
    new_acls: list[str],
    cfg: Settings,
    content_hash: str | None,
) -> None:
    """Fast permission-only update across Document, DocumentAcl, Chunk, Mention, Relationship & Entity."""
    affected_entities = _find_entities_for_chunks(database, doc_id, chunk_ids=None)

    def _txn(transaction) -> None:
        bump = _acl_epoch_bump(transaction, doc_id, new_acls)
        params = {"acls": new_acls, "bump": bump, "doc_id": doc_id}
        types = {
            "acls": param_types.Array(param_types.STRING),
            "bump": param_types.INT64,
            "doc_id": param_types.STRING,
        }
        # A finalize blanks content_hash until it completes. A metadata update leaves it alone and
        # records its metageneration last instead, so either kind of event can be redelivered.
        finalize_cols = ""
        if content_hash is not None:
            finalize_cols = "content_hash = '', gcs_generation = @gen, gcs_metageneration = @metagen, "
            params.update(gen=gcs_generation, metagen=gcs_metageneration)
            types.update(gen=param_types.INT64, metagen=param_types.INT64)
        transaction.execute_update(
            f"UPDATE Document SET {finalize_cols}acl_groups = @acls, acl_epoch = acl_epoch + @bump, "
            "updated_at = PENDING_COMMIT_TIMESTAMP() WHERE doc_id = @doc_id",
            params=params,
            param_types=types,
        )
        transaction.execute_update(
            "DELETE FROM DocumentAcl WHERE doc_id = @doc_id",
            params={"doc_id": doc_id},
            param_types={"doc_id": param_types.STRING},
        )
        for grp in new_acls:
            transaction.execute_update(
                "INSERT INTO DocumentAcl (acl_group, doc_id) VALUES (@g, @doc_id)",
                params={"g": grp, "doc_id": doc_id},
                param_types={"g": param_types.STRING, "doc_id": param_types.STRING},
            )
        transaction.execute_update(
            "UPDATE Chunk SET acl_groups = @acls, updated_at = PENDING_COMMIT_TIMESTAMP() WHERE doc_id = @doc_id",
            params={"acls": new_acls, "doc_id": doc_id},
            param_types={"acls": param_types.Array(param_types.STRING), "doc_id": param_types.STRING},
        )
        transaction.execute_update(
            "UPDATE Mention SET acl_groups = @acls WHERE doc_id = @doc_id",
            params={"acls": new_acls, "doc_id": doc_id},
            param_types={"acls": param_types.Array(param_types.STRING), "doc_id": param_types.STRING},
        )
        transaction.execute_update(
            "UPDATE Relationship SET acl_groups = @acls WHERE doc_id = @doc_id",
            params={"acls": new_acls, "doc_id": doc_id},
            param_types={"acls": param_types.Array(param_types.STRING), "doc_id": param_types.STRING},
        )

    database.run_in_transaction(_txn)
    recompute_acls_and_prune_orphans(database, affected_entities, cfg)
    if content_hash is not None:
        _mark_ingest_complete(database, doc_id, gcs_generation, content_hash)
        return

    def _record_metageneration(transaction) -> None:
        transaction.execute_update(
            "UPDATE Document SET gcs_metageneration = @metagen, updated_at = PENDING_COMMIT_TIMESTAMP() "
            "WHERE doc_id = @doc_id AND gcs_generation = @gen AND gcs_metageneration < @metagen "
            "AND deleted_at IS NULL",
            params={"metagen": gcs_metageneration, "doc_id": doc_id, "gen": gcs_generation},
            param_types={"metagen": param_types.INT64, "doc_id": param_types.STRING, "gen": param_types.INT64},
        )

    database.run_in_transaction(_record_metageneration)


def _mark_ingest_complete(database: Database, doc_id: str, gcs_generation: int, content_hash: str) -> None:
    """Record content_hash last, unless a newer event or a delete has taken over the document."""

    def _txn(transaction) -> None:
        transaction.execute_update(
            "UPDATE Document SET content_hash = @h, updated_at = PENDING_COMMIT_TIMESTAMP() "
            "WHERE doc_id = @doc_id AND gcs_generation = @gen AND deleted_at IS NULL",
            params={"h": content_hash, "doc_id": doc_id, "gen": gcs_generation},
            param_types={"h": param_types.STRING, "doc_id": param_types.STRING, "gen": param_types.INT64},
        )

    database.run_in_transaction(_txn)


def _batch_delete_chunks(database: Database, doc_id: str, chunk_ids: list[str], batch_size: int = 100) -> int:
    """Batch-delete Chunk rows (cascading Mention & Relationship) well below 80k mutations/commit."""
    deleted_total = 0
    for i in range(0, len(chunk_ids), batch_size):
        slice_ids = chunk_ids[i : i + batch_size]

        def _txn(transaction) -> int:
            return int(
                transaction.execute_update(
                    "DELETE FROM Chunk WHERE doc_id = @doc_id AND chunk_id IN UNNEST(@cids)",
                    params={"doc_id": doc_id, "cids": slice_ids},
                    param_types={
                        "doc_id": param_types.STRING,
                        "cids": param_types.Array(param_types.STRING),
                    },
                )
            )

        deleted_total += int(database.run_in_transaction(_txn))
    return deleted_total


def process_object_finalize(
    database: Database,
    *,
    uri: str,
    local_path: Path,
    gcs_generation: int,
    acl_groups: Sequence[str],
    embedder: VertexEmbedder,
    cfg: Settings | None = None,
    write_dlq_on_error: bool = True,
    force_reparse: bool = False,
    gcs_metageneration: int = 1,
) -> IngestFinalizeResult:
    """Handle GCS OBJECT_FINALIZE with generation guard, content-addressed diff, and embeddings."""
    cfg = cfg or get_settings()
    doc_id = make_doc_id(uri)
    clean_acls = sorted(set(acl_groups))
    if not clean_acls:
        raise ValueError(f"acl_groups cannot be empty for {uri} (fail-closed ACL invariant)")

    # 1. Event generation guard (`event.gen > stored.gen`)
    stored = _read_doc_state(database, doc_id)
    if stored is not None:
        stored_hash, stored_gen, deleted_at, stored_acls, stored_metagen = stored
        # An empty content_hash marks an ingest that did not finish: let the same event run again.
        incomplete = not stored_hash and deleted_at is None
        if gcs_generation < stored_gen or (gcs_generation == stored_gen and not incomplete):
            return IngestFinalizeResult(uri=uri, doc_id=doc_id, action="skipped_stale")
        if gcs_generation == stored_gen:
            # Resuming: Document already holds these permissions, or newer ones from a metadata update
            clean_acls = stored_acls
            gcs_metageneration = max(gcs_metageneration, stored_metagen)
        raw_bytes = local_path.read_bytes()
        new_hash = make_content_hash(raw_bytes)
        # Fast path: identical content & active doc -> ACL/generation update only
        if not force_reparse and deleted_at is None and new_hash == stored_hash:
            _update_document_acls_only(
                database, doc_id, gcs_generation, gcs_metageneration, clean_acls, cfg, new_hash
            )
            return IngestFinalizeResult(uri=uri, doc_id=doc_id, action="acl_only_update")
    else:
        raw_bytes = local_path.read_bytes()
        new_hash = make_content_hash(raw_bytes)
        stored_acls = []
        incomplete = False

    # 2. Tiered parse & content-addressed chunking
    try:
        parsed: ParsedDocument = parse_document(local_path, cfg=cfg)
        all_chunks = chunk_markdown(
            doc_id,
            parsed.markdown,
            target_tokens=cfg.chunk_target_tokens,
            overlap_tokens=cfg.chunk_overlap_tokens,
            hard_max_tokens=cfg.chunk_hard_max_tokens,
        )
    except Exception as exc:
        if write_dlq_on_error:
            try:
                write_dlq_record(stage="stage1_parse", uri=uri, doc_id=doc_id, error=str(exc), cfg=cfg)
            except Exception:
                pass
        return IngestFinalizeResult(uri=uri, doc_id=doc_id, action="failed_dlq", error=str(exc))

    # 3. Content-addressed chunk diff (keep unchanged, delete removed, embed ONLY new/changed)
    old_chunk_ids = _read_existing_chunk_ids(database, doc_id)
    new_chunk_ids = {c.chunk_id for c in all_chunks}
    removed_ids = sorted(old_chunk_ids - new_chunk_ids)
    chunks_to_embed = [c for c in all_chunks if c.chunk_id not in old_chunk_ids]
    unchanged_ids = sorted(old_chunk_ids & new_chunk_ids)

    # 4. Embed ONLY new/changed chunks via gemini-embedding-001
    try:
        embeddings = (
            embedder.embed_many([c.text for c in chunks_to_embed], task_type="RETRIEVAL_DOCUMENT")
            if chunks_to_embed
            else []
        )
    except Exception as exc:
        if write_dlq_on_error:
            try:
                write_dlq_record(stage="stage1_embed", uri=uri, doc_id=doc_id, error=str(exc), cfg=cfg)
            except Exception:
                pass
        return IngestFinalizeResult(uri=uri, doc_id=doc_id, action="failed_dlq", error=str(exc))

    # 5. Upsert Document (clears any previous tombstone) & replace DocumentAcl atomically
    def _upsert_doc_txn(transaction) -> None:
        exists = list(
            transaction.execute_sql(
                "SELECT 1 FROM Document WHERE doc_id = @doc_id",
                params={"doc_id": doc_id},
                param_types={"doc_id": param_types.STRING},
            )
        )
        if exists:
            bump = _acl_epoch_bump(transaction, doc_id, clean_acls)
            transaction.execute_update(
                "UPDATE Document SET uri = @uri, content_hash = '', gcs_generation = @gen, "
                "gcs_metageneration = @metagen, acl_epoch = acl_epoch + @bump, "
                "deleted_at = NULL, acl_groups = @acls, updated_at = PENDING_COMMIT_TIMESTAMP() "
                "WHERE doc_id = @doc_id",
                params={
                    "uri": uri,
                    "gen": gcs_generation,
                    "metagen": gcs_metageneration,
                    "bump": bump,
                    "acls": clean_acls,
                    "doc_id": doc_id,
                },
                param_types={
                    "uri": param_types.STRING,
                    "gen": param_types.INT64,
                    "metagen": param_types.INT64,
                    "bump": param_types.INT64,
                    "acls": param_types.Array(param_types.STRING),
                    "doc_id": param_types.STRING,
                },
            )
        else:
            transaction.execute_update(
                "INSERT INTO Document (doc_id, uri, content_hash, gcs_generation, gcs_metageneration, "
                "acl_epoch, deleted_at, acl_groups, updated_at) "
                "VALUES (@doc_id, @uri, '', @gen, @metagen, 1, NULL, @acls, PENDING_COMMIT_TIMESTAMP())",
                params={
                    "doc_id": doc_id,
                    "uri": uri,
                    "gen": gcs_generation,
                    "metagen": gcs_metageneration,
                    "acls": clean_acls,
                },
                param_types={
                    "doc_id": param_types.STRING,
                    "uri": param_types.STRING,
                    "gen": param_types.INT64,
                    "metagen": param_types.INT64,
                    "acls": param_types.Array(param_types.STRING),
                },
            )
        transaction.execute_update(
            "DELETE FROM DocumentAcl WHERE doc_id = @doc_id",
            params={"doc_id": doc_id},
            param_types={"doc_id": param_types.STRING},
        )
        for grp in clean_acls:
            transaction.execute_update(
                "INSERT INTO DocumentAcl (acl_group, doc_id) VALUES (@g, @doc_id)",
                params={"g": grp, "doc_id": doc_id},
                param_types={"g": param_types.STRING, "doc_id": param_types.STRING},
            )

    database.run_in_transaction(_upsert_doc_txn)

    # 6. Delete removed chunks (with entity ACL recompute + orphan prune)
    if removed_ids:
        affected_eids = _find_entities_for_chunks(database, doc_id, chunk_ids=removed_ids)
        _batch_delete_chunks(database, doc_id, removed_ids)
        recompute_acls_and_prune_orphans(database, affected_eids, cfg)

    # 7. If ACLs changed on unchanged chunks, propagate ACL update to unchanged chunks/mentions/rels
    if unchanged_ids and (incomplete or clean_acls != stored_acls):
        affected_eids = _find_entities_for_chunks(database, doc_id, chunk_ids=unchanged_ids)

        def _sync_unchanged_acls(transaction) -> None:
            transaction.execute_update(
                "UPDATE Chunk SET acl_groups = @acls, updated_at = PENDING_COMMIT_TIMESTAMP() "
                "WHERE doc_id = @doc_id AND chunk_id IN UNNEST(@cids)",
                params={"acls": clean_acls, "doc_id": doc_id, "cids": unchanged_ids},
                param_types={
                    "acls": param_types.Array(param_types.STRING),
                    "doc_id": param_types.STRING,
                    "cids": param_types.Array(param_types.STRING),
                },
            )
            transaction.execute_update(
                "UPDATE Mention SET acl_groups = @acls WHERE doc_id = @doc_id AND chunk_id IN UNNEST(@cids)",
                params={"acls": clean_acls, "doc_id": doc_id, "cids": unchanged_ids},
                param_types={
                    "acls": param_types.Array(param_types.STRING),
                    "doc_id": param_types.STRING,
                    "cids": param_types.Array(param_types.STRING),
                },
            )
            transaction.execute_update(
                "UPDATE Relationship SET acl_groups = @acls WHERE doc_id = @doc_id AND source_chunk_id IN UNNEST(@cids)",
                params={"acls": clean_acls, "doc_id": doc_id, "cids": unchanged_ids},
                param_types={
                    "acls": param_types.Array(param_types.STRING),
                    "doc_id": param_types.STRING,
                    "cids": param_types.Array(param_types.STRING),
                },
            )

        database.run_in_transaction(_sync_unchanged_acls)
        recompute_acls_and_prune_orphans(database, affected_eids, cfg)

    # 8. Batched upsert of new/changed Chunk rows (`extraction_status = 'PENDING'`)
    chunk_rows = [
        (
            c.doc_id,
            c.chunk_id,
            c.parent_chunk_id,
            c.section_path,
            c.page,
            c.text,
            clean_acls,
            emb,
            cfg.embedding_model,
            "PENDING",
            cfg.extraction_version,
            spanner.COMMIT_TIMESTAMP,
        )
        for c, emb in zip(chunks_to_embed, embeddings)
    ]
    batch_rows = max(50, cfg.max_mutations_per_commit // 30)
    for i in range(0, len(chunk_rows), batch_rows):
        with database.batch() as batch:
            batch.insert_or_update(
                table="Chunk",
                columns=(
                    "doc_id",
                    "chunk_id",
                    "parent_chunk_id",
                    "section_path",
                    "page",
                    "text",
                    "acl_groups",
                    "embedding",
                    "embedding_model",
                    "extraction_status",
                    "extraction_version",
                    "updated_at",
                ),
                values=chunk_rows[i : i + batch_rows],
            )

    # 9. Refresh citation fields on unchanged chunks (their page can move when the text does not)
    kept = set(unchanged_ids)
    kept_rows = [
        (c.doc_id, c.chunk_id, c.page, c.section_path, spanner.COMMIT_TIMESTAMP)
        for c in all_chunks
        if c.chunk_id in kept
    ]
    for i in range(0, len(kept_rows), batch_rows):
        with database.batch() as batch:
            batch.update(
                table="Chunk",
                columns=("doc_id", "chunk_id", "page", "section_path", "updated_at"),
                values=kept_rows[i : i + batch_rows],
            )

    # 10. Only now is this generation fully ingested
    _mark_ingest_complete(database, doc_id, gcs_generation, new_hash)

    return IngestFinalizeResult(
        uri=uri,
        doc_id=doc_id,
        action="ingested",
        parser_used=parsed.parser_used,
        total_chunks=len(all_chunks),
        new_chunks=chunks_to_embed,
        unchanged_chunk_count=len(unchanged_ids),
        removed_chunk_count=len(removed_ids),
        parse_input_tokens=parsed.input_tokens,
        parse_output_tokens=parsed.output_tokens,
        elapsed_sec=parsed.elapsed_sec,
    )


def process_object_metadata_update(
    database: Database,
    *,
    uri: str,
    gcs_generation: int,
    gcs_metageneration: int,
    acl_groups: Sequence[str],
    cfg: Settings | None = None,
) -> IngestFinalizeResult:
    """Handle GCS OBJECT_METADATA_UPDATE: permissions only, no re-parsing or re-embedding."""
    cfg = cfg or get_settings()
    doc_id = make_doc_id(uri)
    clean_acls = sorted(set(acl_groups))
    if not clean_acls:
        raise ValueError(f"acl_groups cannot be empty for {uri} (fail-closed ACL invariant)")

    skipped = IngestFinalizeResult(uri=uri, doc_id=doc_id, action="skipped_stale")
    stored = _read_doc_state(database, doc_id)
    if stored is None or gcs_generation > stored[1]:
        # The finalize for this generation has not landed: fail so that Pub/Sub redelivers
        raise RuntimeError(f"{uri} generation {gcs_generation} is not ingested yet; retry later")
    _stored_hash, stored_gen, deleted_at, _stored_acls, stored_metagen = stored
    if gcs_generation < stored_gen or deleted_at is not None or gcs_metageneration <= stored_metagen:
        return skipped

    _update_document_acls_only(database, doc_id, gcs_generation, gcs_metageneration, clean_acls, cfg, None)
    return IngestFinalizeResult(uri=uri, doc_id=doc_id, action="acl_only_update")


def process_object_delete(
    database: Database,
    *,
    uri: str,
    gcs_generation: int,
    cfg: Settings | None = None,
) -> DeleteResult:
    """Handle GCS OBJECT_DELETE with `>=` generation guard, tombstone, and safe orphan prune."""
    cfg = cfg or get_settings()
    doc_id = make_doc_id(uri)

    stored = _read_doc_state(database, doc_id)
    if stored is None:
        return DeleteResult(uri=uri, doc_id=doc_id, action="skipped_missing")

    _stored_hash, stored_gen, _deleted_at, _stored_acls, _stored_metagen = stored
    # TDD guard: GCS emits event.gen == stored.gen on delete; skip only if strictly older
    if gcs_generation < stored_gen:
        return DeleteResult(uri=uri, doc_id=doc_id, action="skipped_stale")

    # 1. Capture affected entities BEFORE deleting chunks (so surviving ACLs & orphans are exact)
    affected_entities = _find_entities_for_chunks(database, doc_id, chunk_ids=None)
    chunk_ids = sorted(_read_existing_chunk_ids(database, doc_id))

    # 2. Batch-delete all Chunk rows (cascading Mention and Relationship rows safely under 80k cap)
    chunks_deleted = _batch_delete_chunks(database, doc_id, chunk_ids)

    # 3. Delete DocumentAcl & write short-TTL Tombstone on Document (`deleted_at = COMMIT_TIMESTAMP`)
    def _tombstone_txn(transaction) -> None:
        transaction.execute_update(
            "DELETE FROM DocumentAcl WHERE doc_id = @doc_id",
            params={"doc_id": doc_id},
            param_types={"doc_id": param_types.STRING},
        )
        transaction.execute_update(
            "UPDATE Document SET gcs_generation = @gen, deleted_at = CURRENT_TIMESTAMP(), "
            "acl_groups = ARRAY<STRING>[], acl_epoch = acl_epoch + 1, updated_at = PENDING_COMMIT_TIMESTAMP() WHERE doc_id = @doc_id",
            params={"gen": gcs_generation, "doc_id": doc_id},
            param_types={"gen": param_types.INT64, "doc_id": param_types.STRING},
        )

    database.run_in_transaction(_tombstone_txn)

    # 4. Recompute surviving Entity.acl_groups & prune 0-mention orphan entities
    recomputed, pruned = recompute_acls_and_prune_orphans(database, affected_entities, cfg)

    return DeleteResult(
        uri=uri,
        doc_id=doc_id,
        action="deleted_tombstoned",
        chunks_deleted=chunks_deleted,
        entities_recomputed=recomputed,
        entities_pruned=pruned,
    )
