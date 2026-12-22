"""Apply `db/migrations/*.sql` to Spanner, once each.

    python -m src.phase0.apply_migrations                 # everything
    python -m src.phase0.apply_migrations --skip 003      # before a bulk load; run again after it

Applied files are recorded in `SchemaMigration`. A file that fails half-way is not
recorded; fix the database by hand before running it again.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from google.cloud.spanner_v1 import param_types

from src.common.config import get_settings
from src.common.spanner_client import get_database, load_ddl_file

_TRACKING_DDL = """
CREATE TABLE IF NOT EXISTS SchemaMigration (
  name STRING(256) NOT NULL,
  applied_at TIMESTAMP NOT NULL OPTIONS (allow_commit_timestamp=true)
) PRIMARY KEY (name)
"""


def pending_migrations(directory: Path, applied: set[str], skip: list[str]) -> list[Path]:
    return [
        p
        for p in sorted(directory.glob("*.sql"))
        if p.name not in applied and not any(p.name.startswith(s) for s in skip)
    ]


def apply(database, directory: Path, skip: list[str], timeout: float = 1800.0) -> list[str]:
    database.update_ddl([_TRACKING_DDL]).result(timeout)
    with database.snapshot() as snap:
        applied = {r[0] for r in snap.execute_sql("SELECT name FROM SchemaMigration")}

    done: list[str] = []
    for path in pending_migrations(directory, applied, skip):
        print(f"Applying {path.name} ...", flush=True)
        database.update_ddl(load_ddl_file(path)).result(timeout)

        def _record(transaction, name=path.name) -> None:
            transaction.execute_update(
                "INSERT INTO SchemaMigration (name, applied_at) VALUES (@n, PENDING_COMMIT_TIMESTAMP())",
                params={"n": name},
                param_types={"n": param_types.STRING},
            )

        database.run_in_transaction(_record)
        done.append(path.name)
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply Spanner schema migrations.")
    parser.add_argument("--dir", type=Path, default=Path("db/migrations"))
    parser.add_argument("--skip", action="append", default=[], help="Filename prefix to leave for later.")
    args = parser.parse_args()

    if not list(args.dir.glob("*.sql")):
        raise SystemExit(f"No .sql files in {args.dir}")
    cfg = get_settings()
    cfg.require_gcp_project()
    database = get_database(cfg.gcp_project, cfg.spanner_instance, cfg.spanner_database)
    done = apply(database, args.dir, args.skip)
    print(f"Applied {len(done)} migration(s): {done}")


if __name__ == "__main__":
    main()
