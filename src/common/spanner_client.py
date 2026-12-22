"""Thread-safe Cloud Spanner helpers implementing the TDD's snapshot & DDL patterns."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from google.cloud import spanner
from google.cloud.spanner_v1.database import Database


@dataclass(frozen=True)
class QuerySpec:
    name: str
    sql: str
    params: dict[str, Any]
    param_types: dict[str, Any]


def get_database(project_id: str, instance_id: str, database_id: str) -> Database:
    client = spanner.Client(project=project_id)
    instance = client.instance(instance_id)
    return instance.database(database_id)


def make_pinned_read_timestamp(staleness_seconds: int = 15) -> datetime:
    """Return a shared UTC read_timestamp for consistent, thread-safe parallel reads."""
    return datetime.now(timezone.utc) - timedelta(seconds=staleness_seconds)


def execute_single_query(
    database: Database,
    spec: QuerySpec,
    read_timestamp: datetime | None = None,
    query_mode: str = "NORMAL",
) -> tuple[list[tuple[Any, ...]], dict[str, Any]]:
    """Run one SQL/GQL query on its own single-use snapshot (thread-safe)."""
    snap_kwargs: dict[str, Any] = {}
    if read_timestamp is not None:
        snap_kwargs["read_timestamp"] = read_timestamp

    with database.snapshot(**snap_kwargs) as snap:
        results = snap.execute_sql(
            spec.sql,
            params=spec.params,
            param_types=spec.param_types,
            query_mode=query_mode,
        )
        rows = list(results)
        stats: dict[str, Any] = {}
        if results.stats is not None:
            if results.stats.query_stats:
                stats["query_stats"] = dict(results.stats.query_stats)
            if results.stats.query_plan:
                stats["plan_nodes"] = [
                    {
                        "index": node.index,
                        "kind": str(node.kind),
                        "display_name": node.display_name,
                        "short_repr": (
                            node.short_representation.description
                            if node.short_representation
                            else ""
                        ),
                        "metadata": dict(node.metadata) if node.metadata else {},
                    }
                    for node in results.stats.query_plan.plan_nodes
                ]
        return rows, stats


def run_parallel_queries(
    database: Database,
    specs: list[QuerySpec],
    staleness_seconds: int = 15,
    query_mode: str = "NORMAL",
) -> dict[str, tuple[list[tuple[Any, ...]], dict[str, Any]]]:
    """Execute independent queries concurrently using separate snapshots pinned to one read_timestamp."""
    read_ts = make_pinned_read_timestamp(staleness_seconds=staleness_seconds)
    out: dict[str, tuple[list[tuple[Any, ...]], dict[str, Any]]] = {}

    with ThreadPoolExecutor(max_workers=max(1, len(specs))) as pool:
        futures = {
            pool.submit(execute_single_query, database, spec, read_ts, query_mode): spec.name
            for spec in specs
        }
        for fut, name in futures.items():
            out[name] = fut.result()
    return out


def parse_ddl_statements(sql_text: str) -> list[str]:
    """Strip `--` line comments and split a Spanner DDL file into clean statements."""
    cleaned_lines: list[str] = []
    for line in sql_text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("--"):
            continue
        # Remove inline `--` comments outside single-quoted strings
        in_single = False
        cut_idx = len(line)
        for i, ch in enumerate(line):
            if ch == "'":
                in_single = not in_single
            elif not in_single and ch == "-" and i + 1 < len(line) and line[i + 1] == "-":
                cut_idx = i
                break
        cleaned_lines.append(line[:cut_idx])

    joined = "\n".join(cleaned_lines)
    return [stmt.strip() for stmt in joined.split(";") if stmt.strip()]


def load_ddl_file(path: Path) -> list[str]:
    return parse_ddl_statements(path.read_text(encoding="utf-8"))
