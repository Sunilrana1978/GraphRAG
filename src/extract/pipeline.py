"""End-to-End Stage 1 + Stage 2 Pipeline Runner (GCS Bucket Batch & Eventarc Event Handler).

Supports:
  1. Pilot / Backfill ingestion of a GCS bucket into Spanner:
       PYTHONDONTWRITEBYTECODE=1 SPANNER_ENABLE_BUILTIN_METRICS=false \
         python -m src.extract.pipeline \
         --gcs-bucket <your-landing-bucket> --acl-map acl_map.json
  2. Single GCS notification handling (finalize, metadata update, delete); see `src/ingest/events_app.py`.
  3. Optional Stage 2 gleaning A/B toggle (`--gleaning-passes 2`) and custom `--acl-map`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import tempfile
import time

from google.cloud import storage

from src.common.config import Settings, get_settings
from src.common.ids import make_doc_id
from src.common.spanner_client import get_database
from src.extract.extractor import GeminiKGExtractor
from src.extract.resolver import (
    ResolutionStats,
    load_pending_chunks,
    persist_extractions_and_resolve,
)
from src.ingest.embedder import VertexEmbedder
from src.ingest.lifecycle import (
    DeleteResult,
    IngestFinalizeResult,
    process_object_delete,
    process_object_finalize,
    process_object_metadata_update,
    write_dlq_record,
)

def resolve_acl_groups(
    blob,
    custom_map: dict[str, list[str]] | None = None,
    default_groups: list[str] | None = None,
) -> list[str]:
    """Determine ACL groups strictly from GCS metadata, explicit --acl-map, or ACL_DEFAULT_GROUPS.

    Fails closed (raises ValueError) if no ACL group source is configured for the document.
    """
    meta = getattr(blob, "metadata", None) or {}
    if meta.get("acl_groups"):
        groups = [g.strip() for g in str(meta["acl_groups"]).split(",") if g.strip()]
        if groups:
            return sorted(set(groups))
    fname = Path(blob.name).name
    if custom_map and fname in custom_map:
        groups = [g.strip() for g in custom_map[fname] if g.strip()]
        if groups:
            return sorted(set(groups))
    if default_groups:
        return sorted(set(default_groups))
    cfg_defaults = get_settings().default_acl_groups_list()
    if cfg_defaults:
        return cfg_defaults
    raise ValueError(
        f"No ACL groups found for '{blob.name}'. Set GCS object metadata `acl_groups`, "
        "pass --acl-map <json>, or configure ACL_DEFAULT_GROUPS."
    )


@dataclass
class DocRunSummary:
    file: str
    uri: str
    doc_id: str
    gcs_generation: int
    acl_groups: list[str]
    action: str
    parser_used: str
    total_chunks: int
    new_chunks: int
    unchanged_chunks: int
    removed_chunks: int
    parse_input_tokens: int
    parse_output_tokens: int
    parse_elapsed_sec: float
    error: str = ""


def handle_gcs_event(
    *,
    event_type: str,
    bucket_name: str,
    object_name: str,
    gcs_generation: int,
    gcs_metageneration: int = 1,
    acl_groups: list[str] | None = None,
    cfg: Settings | None = None,
    run_semantic_merge: bool = True,
) -> dict:
    """Handle one GCS notification: OBJECT_FINALIZE, OBJECT_METADATA_UPDATE or OBJECT_DELETE.

    Safe to redeliver. Callers must run one event at a time (entity resolution is single-writer).
    """
    cfg = cfg or get_settings()
    database = get_database(cfg.gcp_project, cfg.spanner_instance, cfg.spanner_database)
    uri = f"gs://{bucket_name}/{object_name}"

    if event_type in ("OBJECT_DELETE", "OBJECT_ARCHIVE"):
        res: DeleteResult = process_object_delete(
            database, uri=uri, gcs_generation=gcs_generation, cfg=cfg
        )
        return asdict(res)

    if event_type not in ("OBJECT_FINALIZE", "OBJECT_METADATA_UPDATE"):
        raise ValueError(f"Unsupported GCS event_type: {event_type}")

    gcs = storage.Client(project=cfg.gcp_project)
    blob = gcs.bucket(bucket_name).blob(object_name)
    blob.reload()
    if int(blob.generation or gcs_generation) != gcs_generation:
        # The object was overwritten; the newer generation sends its own event
        return {"stage1": "skipped_stale", "doc_id": make_doc_id(uri), "new_chunks": 0}

    if event_type == "OBJECT_METADATA_UPDATE":
        try:
            resolved_acls = sorted(set(acl_groups or resolve_acl_groups(blob)))
        except ValueError:
            # The permissions were removed: restrict to admins rather than keep the old access
            resolved_acls = [cfg.admin_corpus_group]
        try:
            fin = process_object_metadata_update(
                database,
                uri=uri,
                gcs_generation=gcs_generation,
                gcs_metageneration=int(blob.metageneration or gcs_metageneration),
                acl_groups=resolved_acls,
                cfg=cfg,
            )
            return {"stage1": fin.action, "doc_id": fin.doc_id, "new_chunks": 0}
        except RuntimeError:
            # Not ingested yet, e.g. uploaded without `acl_groups` and tagged afterwards:
            # ingest it now if it has permissions of its own
            resolve_acl_groups(blob)

    resolved_acls = sorted(set(acl_groups or resolve_acl_groups(blob)))
    embedder = VertexEmbedder(cfg)

    with tempfile.TemporaryDirectory(prefix="graphrag_event_") as tmp:
        local_path = Path(tmp) / Path(object_name).name
        blob.download_to_filename(str(local_path), if_generation_match=gcs_generation)
        fin = process_object_finalize(
            database,
            uri=uri,
            local_path=local_path,
            gcs_generation=gcs_generation,
            gcs_metageneration=int(blob.metageneration or gcs_metageneration),
            acl_groups=resolved_acls,
            embedder=embedder,
            cfg=cfg,
        )

    if fin.action == "failed_dlq":
        return {"stage1": fin.action, "doc_id": fin.doc_id, "new_chunks": 0, "error": fin.error}

    # Read pending chunks from Spanner, so a redelivered event finishes an interrupted Stage 2
    chunks, chunk_acls = load_pending_chunks(database, fin.doc_id)
    if not chunks:
        return {"stage1": fin.action, "doc_id": fin.doc_id, "new_chunks": 0}

    extractor = GeminiKGExtractor(cfg)
    outcomes = extractor.extract_many(chunks)
    for out in outcomes:
        if out.status == "FAILED":
            try:
                write_dlq_record(
                    stage="stage2_extract",
                    uri=uri,
                    doc_id=out.doc_id,
                    error=out.error,
                    extra={"chunk_id": out.chunk_id},
                    cfg=cfg,
                )
            except Exception:
                pass

    res_stats = persist_extractions_and_resolve(
        database,
        outcomes,
        chunk_acls,
        embedder,
        cfg=cfg,
        run_semantic_merge=run_semantic_merge,
    )
    return {"stage1": fin.action, "doc_id": fin.doc_id, "stage2": asdict(res_stats)}


def ingest_gcs_bucket(
    bucket_name: str,
    *,
    cfg: Settings | None = None,
    acl_map: dict[str, list[str]] | None = None,
    gleaning_passes: int | None = None,
    run_semantic_merge: bool = True,
    report_dir: Path = Path("phase1_reports"),
) -> dict:
    """Ingest all objects from a GCS bucket through Stage 1 + Stage 2 into Spanner."""
    cfg = cfg or get_settings()
    t_total = time.perf_counter()
    database = get_database(cfg.gcp_project, cfg.spanner_instance, cfg.spanner_database)
    embedder = VertexEmbedder(cfg)
    extractor = GeminiKGExtractor(cfg)

    gcs = storage.Client(project=cfg.gcp_project)
    blobs = sorted(
        [b for b in gcs.bucket(bucket_name).list_blobs() if not b.name.endswith("/")],
        key=lambda b: b.name.lower(),
    )
    print(f"[Stage 1] Found {len(blobs)} object(s) in gs://{bucket_name}", flush=True)

    doc_summaries: list[DocRunSummary] = []
    doc_uris: dict[str, str] = {}
    skipped: list[dict[str, str]] = []

    with tempfile.TemporaryDirectory(prefix="graphrag_ingest_") as tmp:
        for blob in blobs:
            fname = Path(blob.name).name
            uri = f"gs://{bucket_name}/{blob.name}"
            gen = int(blob.generation or 1)
            try:
                acls = resolve_acl_groups(blob, custom_map=acl_map)
            except ValueError as exc:  # fail closed for this object only
                print(f"\n==> [Stage 1] SKIPPED {blob.name}: {exc}", flush=True)
                skipped.append({"uri": uri, "error": str(exc)})
                continue
            local_path = Path(tmp) / fname
            blob.download_to_filename(str(local_path))

            print(f"\n==> [Stage 1] {fname} (gen={gen}, acl={acls})", flush=True)
            fin: IngestFinalizeResult = process_object_finalize(
                database,
                uri=uri,
                local_path=local_path,
                gcs_generation=gen,
                acl_groups=acls,
                embedder=embedder,
                cfg=cfg,
                gcs_metageneration=int(blob.metageneration or 1),
            )
            if fin.action == "skipped_stale":
                try:  # same content generation, but permissions may have changed since the last run
                    fin = process_object_metadata_update(
                        database,
                        uri=uri,
                        gcs_generation=gen,
                        gcs_metageneration=int(blob.metageneration or 1),
                        acl_groups=acls,
                        cfg=cfg,
                    )
                except RuntimeError:
                    pass
            print(
                f"    action={fin.action} | parser={fin.parser_used} | "
                f"chunks={fin.total_chunks} (new={len(fin.new_chunks)}, unchanged={fin.unchanged_chunk_count}, "
                f"removed={fin.removed_chunk_count}) | parse={fin.elapsed_sec:.2f}s",
                flush=True,
            )
            doc_summaries.append(
                DocRunSummary(
                    file=fname,
                    uri=uri,
                    doc_id=fin.doc_id,
                    gcs_generation=gen,
                    acl_groups=acls,
                    action=fin.action,
                    parser_used=fin.parser_used,
                    total_chunks=fin.total_chunks,
                    new_chunks=len(fin.new_chunks),
                    unchanged_chunks=fin.unchanged_chunk_count,
                    removed_chunks=fin.removed_chunk_count,
                    parse_input_tokens=fin.parse_input_tokens,
                    parse_output_tokens=fin.parse_output_tokens,
                    parse_elapsed_sec=fin.elapsed_sec,
                    error=fin.error,
                )
            )
            doc_uris[fin.doc_id] = uri

    # Stage 2: Extract entities & relationships from ONLY new/changed chunks
    all_new_chunks, chunk_acls = load_pending_chunks(database)
    chunk_uris = {(c.doc_id, c.chunk_id): doc_uris.get(c.doc_id, "") for c in all_new_chunks}
    t_ext = time.perf_counter()
    print(f"\n[Stage 2] Extracting KG from {len(all_new_chunks)} pending chunk(s) using {cfg.extract_model}...", flush=True)
    outcomes = extractor.extract_many(all_new_chunks, gleaning_passes=gleaning_passes)
    extract_sec = round(time.perf_counter() - t_ext, 2)

    ext_in_tok = sum(o.input_tokens for o in outcomes)
    ext_out_tok = sum(o.output_tokens for o in outcomes)
    raw_ents = sum(len(o.result.entities) for o in outcomes if o.status == "DONE")
    raw_rels = sum(len(o.result.relationships) for o in outcomes if o.status == "DONE")
    failed_outs = [o for o in outcomes if o.status == "FAILED"]
    for out in failed_outs:
        try:
            write_dlq_record(
                stage="stage2_extract",
                uri=chunk_uris.get((out.doc_id, out.chunk_id), ""),
                doc_id=out.doc_id,
                error=out.error,
                extra={"chunk_id": out.chunk_id},
                cfg=cfg,
            )
        except Exception:
            pass

    print(
        f"[Stage 2] Extracted {raw_ents} raw mentions & {raw_rels} raw relationships in {extract_sec:.2f}s "
        f"(done={len(outcomes)-len(failed_outs)}, failed={len(failed_outs)}, in_tok={ext_in_tok:,}, out_tok={ext_out_tok:,})",
        flush=True,
    )

    # Stage 2b: Auditable resolution, Spanner persistence & semantic merge
    t_res = time.perf_counter()
    print("[Stage 2] Resolving aliases, embedding canonical entities, writing Spanner & running semantic merge...", flush=True)
    res_stats: ResolutionStats = persist_extractions_and_resolve(
        database,
        outcomes,
        chunk_acls,
        embedder,
        cfg=cfg,
        run_semantic_merge=run_semantic_merge,
    )
    resolve_sec = round(time.perf_counter() - t_res, 2)

    # Read live final table counts from Spanner
    table_counts: dict[str, int] = {}
    with database.snapshot(multi_use=True) as snap:
        for tbl in (
            "Document",
            "DocumentAcl",
            "Chunk",
            "Entity",
            "Mention",
            "Relationship",
            "EntityAlias",
            "EntityMergeAudit",
        ):
            cnt = list(snap.execute_sql(f"SELECT COUNT(*) FROM {tbl}"))[0][0]
            table_counts[tbl] = int(cnt)

    total_sec = round(time.perf_counter() - t_total, 2)
    report = {
        "bucket": bucket_name,
        "elapsed_total_sec": total_sec,
        "stage2_extract_sec": extract_sec,
        "stage2_resolve_sec": resolve_sec,
        "models": {
            "parse_model": cfg.parse_model,
            "embedding_model": cfg.embedding_model,
            "extract_model": cfg.extract_model,
        },
        "documents": [asdict(d) for d in doc_summaries],
        "skipped_objects": skipped,
        "stage2_tokens": {"input_tokens": ext_in_tok, "output_tokens": ext_out_tok},
        "stage2_raw": {"mentions": raw_ents, "relationships": raw_rels, "failed_chunks": len(failed_outs)},
        "resolution": asdict(res_stats),
        "spanner_table_counts": table_counts,
    }

    report_dir.mkdir(exist_ok=True)
    out_json = report_dir / "ingestion_report.json"
    out_md = report_dir / "ingestion_report.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_markdown_report(report, out_md)
    print(f"\n[Done] Total time: {total_sec:.2f}s | Table counts: {table_counts}", flush=True)
    print(f"       Reports written to:\n         - {out_json.resolve()}\n         - {out_md.resolve()}", flush=True)
    return report


def _write_markdown_report(report: dict, out_md: Path) -> None:
    lines = [
        "# Phase 1 Live Ingestion & Knowledge Graph Build Report",
        "",
        f"- **GCS Source Bucket:** `gs://{report['bucket']}`",
        f"- **Models:** Parse=`{report['models']['parse_model']}`, Embed=`{report['models']['embedding_model']}`, Extract=`{report['models']['extract_model']}`",
        f"- **Total Runtime:** `{report['elapsed_total_sec']:.2f}s` (Stage 2 Extract: `{report['stage2_extract_sec']:.2f}s`, Resolve+Merge+Write: `{report['stage2_resolve_sec']:.2f}s`)",
        "",
        "## 1. Per-Document Stage 1 Routing & Chunking",
        "",
        "| File | ACL Groups | Action | Parser Used | Chunks (New/Unch/Rem) | Parse Time (s) | Parse Tokens (In/Out) |",
        "| --- | --- | --- | --- | --- | ---: | --- |",
    ]
    for d in report["documents"]:
        acls = ", ".join(d["acl_groups"])
        chk = f"{d['total_chunks']} ({d['new_chunks']}/{d['unchanged_chunks']}/{d['removed_chunks']})"
        toks = f"{d['parse_input_tokens']:,} / {d['parse_output_tokens']:,}"
        lines.append(
            f"| `{d['file']}` | `{acls}` | `{d['action']}` | `{d['parser_used']}` | {chk} | {d['parse_elapsed_sec']:.2f} | {toks} |"
        )

    tc = report["spanner_table_counts"]
    res = report["resolution"]
    lines += [
        "",
        "## 2. Live Spanner `knowledge-graph` Table Counts",
        "",
        "| Table | Live Row Count |",
        "| --- | ---: |",
    ]
    for tbl, cnt in tc.items():
        lines.append(f"| `{tbl}` | {cnt:,} |")

    lines += [
        "",
        "## 3. Stage 2 Extraction & Auditable Resolution Summary",
        "",
        f"- Chunks extracted (`DONE` / `FAILED`): **{res['chunks_marked_done']}** / **{res['chunks_marked_failed']}**",
        f"- Extraction tokens (`{report['models']['extract_model']}`): **{report['stage2_tokens']['input_tokens']:,}** in / **{report['stage2_tokens']['output_tokens']:,}** out",
        f"- Canonical entities upserted: **{res['entities_upserted']}** (aliases: **{res['aliases_upserted']}**, semantic merges audited: **{res['merges_applied']}**)",
        f"- Chunk-scoped mentions upserted: **{res['mentions_upserted']}** | Relationships upserted: **{res['relationships_upserted']}**",
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 GraphRAG ingestion & KG build.")
    parser.add_argument("--gcs-bucket", type=str, default="", help="GCS bucket to ingest.")
    parser.add_argument("--acl-map", type=Path, default=None, help="Optional JSON file mapping filename -> [acl_groups].")
    parser.add_argument("--gleaning-passes", type=int, default=1, help="Stage 2 extraction passes (1 default, 2 for gleaning A/B).")
    parser.add_argument("--no-semantic-merge", action="store_true", help="Skip semantic entity merge pass.")
    args = parser.parse_args()

    cfg = get_settings()
    bucket = args.gcs_bucket or cfg.landing_bucket
    acl_map = json.loads(args.acl_map.read_text(encoding="utf-8")) if args.acl_map else None
    ingest_gcs_bucket(
        bucket,
        cfg=cfg,
        acl_map=acl_map,
        gleaning_passes=args.gleaning_passes,
        run_semantic_merge=not args.no_semantic_merge,
    )


if __name__ == "__main__":
    main()
