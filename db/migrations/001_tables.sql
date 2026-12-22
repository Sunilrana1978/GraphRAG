-- 001_tables.sql
-- Target Spanner GoogleSQL DDL (Requires Spanner Enterprise or Enterprise Plus edition)
-- All primary keys use deterministic hashes or UUIDs to prevent write hotspots.

CREATE TABLE Document (
  doc_id STRING(64) NOT NULL,
  uri STRING(2048) NOT NULL,
  content_hash STRING(64) NOT NULL,
  gcs_generation INT64 NOT NULL,
  gcs_metageneration INT64 NOT NULL,
  acl_epoch INT64 NOT NULL, -- Incremented on every permission change
  deleted_at TIMESTAMP,
  acl_groups ARRAY<STRING(256)>,
  updated_at TIMESTAMP NOT NULL OPTIONS (allow_commit_timestamp=true)
) PRIMARY KEY (doc_id);

CREATE TABLE DocumentAcl (
  acl_group STRING(256) NOT NULL,
  doc_id STRING(64) NOT NULL,
  CONSTRAINT FK_DocAcl_Doc FOREIGN KEY (doc_id) REFERENCES Document (doc_id) ON DELETE CASCADE
) PRIMARY KEY (acl_group, doc_id);

CREATE TABLE Chunk (
  doc_id STRING(64) NOT NULL,
  chunk_id STRING(64) NOT NULL,
  parent_chunk_id STRING(64),
  section_path STRING(1024),
  page INT64,
  text STRING(MAX),
  text_tokens TOKENLIST AS (TOKENIZE_FULLTEXT(text)) HIDDEN,
  acl_groups ARRAY<STRING(256)>,
  embedding ARRAY<FLOAT32>(vector_length=>768),
  embedding_model STRING(64),
  extraction_status STRING(32) NOT NULL DEFAULT ('PENDING'),
  extraction_version STRING(64),
  updated_at TIMESTAMP NOT NULL OPTIONS (allow_commit_timestamp=true)
) PRIMARY KEY (doc_id, chunk_id),
  INTERLEAVE IN PARENT Document ON DELETE CASCADE;

CREATE TABLE Entity (
  entity_id STRING(64) NOT NULL,
  name STRING(512) NOT NULL,
  name_tokens TOKENLIST AS (TOKENIZE_FULLTEXT(name)) HIDDEN,
  type STRING(64) NOT NULL,
  acl_groups ARRAY<STRING(256)>,
  embedding ARRAY<FLOAT32>(vector_length=>768)
) PRIMARY KEY (entity_id);

CREATE TABLE Mention (
  entity_id STRING(64) NOT NULL,
  doc_id STRING(64) NOT NULL,
  chunk_id STRING(64) NOT NULL,
  description STRING(MAX),
  acl_groups ARRAY<STRING(256)>,
  CONSTRAINT FK_Mention_Entity FOREIGN KEY (entity_id) REFERENCES Entity (entity_id),
  CONSTRAINT FK_Mention_Chunk FOREIGN KEY (doc_id, chunk_id) REFERENCES Chunk (doc_id, chunk_id) ON DELETE CASCADE
) PRIMARY KEY (entity_id, doc_id, chunk_id);

-- Interleaved in parent Entity: leading PK column matches Entity(entity_id) in name & type
CREATE TABLE Relationship (
  entity_id STRING(64) NOT NULL,
  rel_id STRING(64) NOT NULL,
  dst_entity_id STRING(64) NOT NULL,
  rel_type STRING(128) NOT NULL,
  description STRING(MAX),
  source_chunk_id STRING(64) NOT NULL,
  doc_id STRING(64) NOT NULL,
  acl_groups ARRAY<STRING(256)>,
  confidence FLOAT64,
  CONSTRAINT FK_Rel_Dst FOREIGN KEY (dst_entity_id) REFERENCES Entity (entity_id),
  CONSTRAINT FK_Rel_Chunk FOREIGN KEY (doc_id, source_chunk_id) REFERENCES Chunk (doc_id, chunk_id) ON DELETE CASCADE
) PRIMARY KEY (entity_id, rel_id),
  INTERLEAVE IN PARENT Entity ON DELETE CASCADE;

-- No ON DELETE CASCADE so entity merges re-point aliases instead of wiping audit history
CREATE TABLE EntityAlias (
  normalized_name STRING(512) NOT NULL,
  type STRING(64) NOT NULL,
  entity_id STRING(64) NOT NULL,
  CONSTRAINT FK_Alias_Entity FOREIGN KEY (entity_id) REFERENCES Entity (entity_id)
) PRIMARY KEY (normalized_name, type);

CREATE TABLE EntityMergeAudit (
  merge_id STRING(64) NOT NULL,
  kept_entity_id STRING(64) NOT NULL,
  merged_entity_id STRING(64) NOT NULL,
  reason STRING(MAX),
  similarity FLOAT64,
  model_version STRING(64),
  merged_at TIMESTAMP NOT NULL OPTIONS (allow_commit_timestamp=true)
) PRIMARY KEY (merge_id);

CREATE TABLE Community (
  version_id STRING(64) NOT NULL,
  community_id STRING(64) NOT NULL,
  level INT64 NOT NULL,
  parent_community_id STRING(64),
  title STRING(512),
  summary STRING(MAX),
  key_findings ARRAY<STRING(MAX)>,
  acl_groups ARRAY<STRING(256)>,
  embedding ARRAY<FLOAT32>(vector_length=>768)
) PRIMARY KEY (version_id, community_id);

-- No FK ON DELETE CASCADE on entity_id so pruning entities never mutates an active community version
CREATE TABLE CommunityMember (
  version_id STRING(64) NOT NULL,
  community_id STRING(64) NOT NULL,
  entity_id STRING(64) NOT NULL
) PRIMARY KEY (version_id, community_id, entity_id),
  INTERLEAVE IN PARENT Community ON DELETE CASCADE;

-- Every document that contributed to a community summary. Checked at query time.
CREATE TABLE CommunitySource (
  version_id STRING(64) NOT NULL,
  community_id STRING(64) NOT NULL,
  doc_id STRING(64) NOT NULL,
  content_hash STRING(64) NOT NULL,
  acl_epoch INT64 NOT NULL
) PRIMARY KEY (version_id, community_id, doc_id),
  INTERLEAVE IN PARENT Community ON DELETE CASCADE;

CREATE TABLE GraphMetadata (
  meta_key STRING(64) NOT NULL,
  active_community_version STRING(64) NOT NULL,
  updated_at TIMESTAMP NOT NULL OPTIONS (allow_commit_timestamp=true)
) PRIMARY KEY (meta_key);
