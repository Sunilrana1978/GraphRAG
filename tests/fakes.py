"""An in-memory stand-in for Spanner, backed by SQLite, for offline tests.

It runs the project's real SQL after small dialect rewrites, with foreign keys and
cascades on. It does NOT check Spanner syntax, and it cannot run GQL.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import re
import sqlite3

SCHEMA = """
CREATE TABLE Document(doc_id TEXT PRIMARY KEY, uri, content_hash, gcs_generation, gcs_metageneration,
  acl_epoch, deleted_at, acl_groups, updated_at);
CREATE TABLE DocumentAcl(acl_group, doc_id REFERENCES Document ON DELETE CASCADE,
  PRIMARY KEY(acl_group, doc_id));
CREATE TABLE Chunk(doc_id REFERENCES Document ON DELETE CASCADE, chunk_id, parent_chunk_id, section_path,
  page, text, acl_groups, embedding, embedding_model, extraction_status DEFAULT 'PENDING',
  extraction_version, updated_at, PRIMARY KEY(doc_id, chunk_id));
CREATE TABLE Entity(entity_id TEXT PRIMARY KEY, name, type, acl_groups, embedding);
CREATE TABLE Mention(entity_id REFERENCES Entity DEFERRABLE INITIALLY DEFERRED, doc_id, chunk_id,
  description, acl_groups, PRIMARY KEY(entity_id, doc_id, chunk_id),
  FOREIGN KEY(doc_id, chunk_id) REFERENCES Chunk ON DELETE CASCADE);
CREATE TABLE Relationship(entity_id REFERENCES Entity ON DELETE CASCADE DEFERRABLE INITIALLY DEFERRED,
  rel_id, dst_entity_id REFERENCES Entity DEFERRABLE INITIALLY DEFERRED, rel_type, description,
  source_chunk_id, doc_id, acl_groups, confidence, PRIMARY KEY(entity_id, rel_id),
  FOREIGN KEY(doc_id, source_chunk_id) REFERENCES Chunk ON DELETE CASCADE);
CREATE TABLE EntityAlias(normalized_name, type, entity_id REFERENCES Entity DEFERRABLE INITIALLY DEFERRED,
  PRIMARY KEY(normalized_name, type));
CREATE TABLE EntityMergeAudit(merge_id TEXT PRIMARY KEY, kept_entity_id, merged_entity_id, reason,
  similarity, model_version, merged_at);
CREATE TABLE Community(version_id, community_id, level, parent_community_id, title, summary, key_findings,
  acl_groups, embedding, PRIMARY KEY(version_id, community_id));
CREATE TABLE CommunityMember(version_id, community_id, entity_id, PRIMARY KEY(version_id, community_id, entity_id));
CREATE TABLE CommunitySource(version_id, community_id, doc_id, content_hash, acl_epoch,
  PRIMARY KEY(version_id, community_id, doc_id));
CREATE TABLE GraphMetadata(meta_key TEXT PRIMARY KEY, active_community_version, updated_at);
"""

_JSON_COLUMNS = {"acl_groups", "embedding", "key_findings"}


def _cosine_distance(a, b):
    a, b = json.loads(a), json.loads(b)
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(x * x for x in b))
    return 1.0 - (sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0)


def _includes_any(a, b):
    return int(bool(set(json.loads(a or "[]")) & set(json.loads(b or "[]"))))


def _translate(sql: str) -> str:
    sql = re.sub(r"@\{[^}]*\}", "", sql)
    sql = re.sub(r"UNNEST\(@(\w+)\)", r"(SELECT value FROM json_each(:\1))", sql)
    sql = sql.replace("ARRAY<STRING>[]", "'[]'")
    sql = sql.replace("CURRENT_TIMESTAMP()", "CURRENT_TIMESTAMP")
    sql = sql.replace("PENDING_COMMIT_TIMESTAMP()", "CURRENT_TIMESTAMP")
    return re.sub(r"@(\w+)", r":\1", sql)


def _encode(value):
    return json.dumps(value) if isinstance(value, (list, tuple)) else value


class _Reader:
    def __init__(self, db):
        self.db = db

    def execute_sql(self, sql, params=None, param_types=None, **_):
        cursor = self.db.conn.execute(_translate(sql), {k: _encode(v) for k, v in (params or {}).items()})
        names = [d[0] for d in cursor.description or []]
        return [
            tuple(
                json.loads(v) if n in _JSON_COLUMNS and isinstance(v, str) else v
                for n, v in zip(names, row)
            )
            for row in cursor.fetchall()
        ]


class _Transaction(_Reader):
    def __init__(self, db):
        super().__init__(db)
        self.mutations = []

    def execute_update(self, sql, params=None, param_types=None):
        return self.db.conn.execute(
            _translate(sql), {k: _encode(v) for k, v in (params or {}).items()}
        ).rowcount

    def insert_or_update(self, table, columns, values):
        self.mutations.append(("upsert", table, columns, values))

    def update(self, table, columns, values):
        self.mutations.append(("update", table, columns, values))

    def delete(self, table, keyset):
        self.mutations.append(("delete", table, None, keyset.keys))

    def apply(self):
        conn = self.db.conn
        for kind, table, columns, values in self.mutations:
            info = conn.execute(f"PRAGMA table_info({table})").fetchall()
            key = [r[1] for r in sorted(info, key=lambda r: r[5]) if r[5]]
            for row in values:
                if kind == "delete":
                    conn.execute(
                        f"DELETE FROM {table} WHERE " + " AND ".join(f"{k} = ?" for k in key), list(row)
                    )
                    continue
                data = {c: _encode(v) for c, v in zip(columns, row)}
                rest = [c for c in columns if c not in key]
                if kind == "update":
                    cursor = conn.execute(
                        f"UPDATE {table} SET " + ", ".join(f"{c} = ?" for c in rest)
                        + " WHERE " + " AND ".join(f"{k} = ?" for k in key),
                        [data[c] for c in rest] + [data[k] for k in key],
                    )
                    assert cursor.rowcount == 1, f"update of missing row in {table}"
                    continue
                action = "UPDATE SET " + ", ".join(f"{c} = excluded.{c}" for c in rest) if rest else "NOTHING"
                conn.execute(
                    f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))}) "
                    f"ON CONFLICT({', '.join(key)}) DO {action}",
                    [data[c] for c in columns],
                )


class FakeDatabase:
    def __init__(self):
        self.conn = sqlite3.connect(":memory:", isolation_level=None, check_same_thread=False)
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        self.conn.create_function("COSINE_DISTANCE", 2, _cosine_distance)
        self.conn.create_function("ARRAY_INCLUDES_ANY", 2, _includes_any)

    @contextmanager
    def snapshot(self, **_):
        yield _Reader(self)

    def run_in_transaction(self, func, *args, **kwargs):
        txn = _Transaction(self)
        self.conn.execute("BEGIN")
        try:
            result = func(txn, *args, **kwargs)
            txn.apply()
            self.conn.execute("COMMIT")
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        return result

    @contextmanager
    def batch(self):
        txn = _Transaction(self)
        self.conn.execute("BEGIN")
        yield txn
        txn.apply()
        self.conn.execute("COMMIT")

    def execute_partitioned_dml(self, sql, params=None, param_types=None):
        count = self.conn.execute(_translate(sql), params or {}).rowcount
        # Interleaved children
        for child in ("CommunityMember", "CommunitySource"):
            self.conn.execute(
                f"DELETE FROM {child} WHERE version_id NOT IN (SELECT version_id FROM Community)"
            )
        return count

    def rows(self, sql, **params):
        with self.snapshot() as snap:
            return snap.execute_sql(sql, params=params)


class FakeEmbedder:
    """Deterministic vectors. Texts mapped to the same key in `same` get the same vector."""

    def __init__(self, same: dict[str, str] | None = None):
        self.same = same or {}

    def embed_one(self, text, **_):
        text = self.same.get(text, text)
        seed = sum((i + 1) * ord(c) for i, c in enumerate(text))
        return [math.sin(seed * (i + 1) * 0.7919) for i in range(16)]

    def embed_many(self, texts, **_):
        return [self.embed_one(t) for t in texts]
