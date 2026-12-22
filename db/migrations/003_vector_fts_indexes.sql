-- 003_vector_fts_indexes.sql
-- Apply AFTER loading initial pilot/bulk embeddings so ScaNN clusters fit real vector data.
-- Note: Base-table PK columns (e.g., Chunk.doc_id) are stored automatically and must NOT be listed in STORING.
-- Note: Spanner CREATE SEARCH INDEX does not support IF NOT EXISTS; apply via idempotent migration runner.

CREATE VECTOR INDEX ChunkEmbeddingIdx
  ON Chunk(embedding)
  STORING (acl_groups)
  WHERE embedding IS NOT NULL
  OPTIONS (distance_type = 'COSINE');

CREATE VECTOR INDEX EntityEmbeddingIdx
  ON Entity(embedding)
  STORING (type, acl_groups)
  WHERE embedding IS NOT NULL
  OPTIONS (distance_type = 'COSINE');

CREATE SEARCH INDEX ChunkFullTextIdx
  ON Chunk(text_tokens)
  STORING (acl_groups);

CREATE SEARCH INDEX EntityNameIdx
  ON Entity(name_tokens)
  STORING (type, acl_groups);
