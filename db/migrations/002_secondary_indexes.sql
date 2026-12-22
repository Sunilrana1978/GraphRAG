-- 002_secondary_indexes.sql
-- Forward edge hops and Chunk-by-Doc lookups are already covered by INTERLEAVE PKs.
-- No monotonic (extraction_status, updated_at) index to prevent write hotspots.

CREATE INDEX RelationshipByDstIdx
  ON Relationship(dst_entity_id, entity_id)
  STORING (rel_type, description, source_chunk_id, doc_id, acl_groups, confidence);

CREATE INDEX RelationshipByDocIdx
  ON Relationship(doc_id);

CREATE INDEX MentionByChunkIdx
  ON Mention(doc_id, chunk_id);

CREATE INDEX CommunityMemberByEntityIdx
  ON CommunityMember(version_id, entity_id);
