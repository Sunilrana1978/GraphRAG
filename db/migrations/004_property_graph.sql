-- 004_property_graph.sql
-- Zero-copy Property Graph schema projected over the relational tables.

CREATE OR REPLACE PROPERTY GRAPH KnowledgeGraph
  NODE TABLES (
    Document
      KEY (doc_id)
      LABEL Document PROPERTIES ALL COLUMNS,
    Chunk
      KEY (doc_id, chunk_id)
      LABEL Chunk PROPERTIES ALL COLUMNS EXCEPT (text_tokens),
    Entity
      KEY (entity_id)
      LABEL Entity PROPERTIES ALL COLUMNS EXCEPT (name_tokens),
    Community
      KEY (version_id, community_id)
      LABEL Community PROPERTIES ALL COLUMNS
  )
  EDGE TABLES (
    Chunk AS ChunkPartOfDocument
      KEY (doc_id, chunk_id)
      SOURCE KEY (doc_id, chunk_id) REFERENCES Chunk (doc_id, chunk_id)
      DESTINATION KEY (doc_id) REFERENCES Document (doc_id)
      LABEL PART_OF NO PROPERTIES,
    Relationship
      KEY (entity_id, rel_id)
      SOURCE KEY (entity_id) REFERENCES Entity (entity_id)
      DESTINATION KEY (dst_entity_id) REFERENCES Entity (entity_id)
      LABEL RELATED_TO PROPERTIES ALL COLUMNS,
    Mention
      KEY (entity_id, doc_id, chunk_id)
      SOURCE KEY (entity_id) REFERENCES Entity (entity_id)
      DESTINATION KEY (doc_id, chunk_id) REFERENCES Chunk (doc_id, chunk_id)
      LABEL MENTIONED_IN PROPERTIES (description, acl_groups),
    CommunityMember
      KEY (version_id, community_id, entity_id)
      SOURCE KEY (version_id, community_id) REFERENCES Community (version_id, community_id)
      DESTINATION KEY (entity_id) REFERENCES Entity (entity_id)
      LABEL HAS_MEMBER NO PROPERTIES
  );
