"""Stage 3 Community Detection: Hierarchical Leiden (Active) + Spanner Data Boost Adapter.

Implements:
  - Live graph snapshot loader from Cloud Spanner (`Entity`, `Relationship`, `Mention`, `Document`).
  - 2-Level Hierarchical Leiden (`igraph` + `leidenalg` RBConfigurationVertexPartition):
      * Level 0: Fine thematic communities (resolution=1.0, min_size=4)
      * Level 1: Coarse executive/domain parent communities built over the contracted Level 0 graph
  - Strict ACL-Safe Community Labeling (`compute_community_acl_groups`):
      * `full_corpus_only`: strictly `["full-corpus"]` (TDD v1 strict policy)
      * `strict_intersection`: `INTERSECTION(Document.acl_groups across all source docs) | {"full-corpus"}`
        Guarantees mathematically that every authorized group can already read 100% of the underlying
        documents summarized in that community (zero cross-department summary leakage).
  - Spanner Graph Data Boost `ModularityClustering` adapter (`EXPORT DATA ... AS GRAPH KnowledgeGraph
    CALL ModularityClustering(...)`) ready for paid Enterprise instances (>= 100 PUs), with graceful
    detection when executed on a free-tier Spanner instance.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import time
from typing import Literal, Sequence

from google.cloud.spanner_v1.database import Database

AclPolicy = Literal["strict_intersection", "full_corpus_only"]


@dataclass(frozen=True)
class GraphSnapshot:
    entities: dict[str, tuple[str, str, list[str]]]  # entity_id -> (name, type, acl_groups)
    edges: list[tuple[str, str, float, str, str, str]]  # (src_id, dst_id, conf, rel_type, desc, doc_id)
    entity_docs: dict[str, set[str]]  # entity_id -> set of doc_ids mentioning/linking it
    doc_acls: dict[str, set[str]]  # doc_id -> set of acl_groups
    doc_uris: dict[str, str]  # doc_id -> uri
    doc_versions: dict[str, tuple[str, int]] = field(default_factory=dict)  # doc_id -> (content_hash, acl_epoch)
    mentions: dict[str, list[str]] = field(default_factory=dict)  # entity_id -> up to 3 descriptions


@dataclass
class DetectedCommunity:
    community_id: str
    level: int  # 0 = leaf thematic cluster, 1 = parent executive meta-cluster
    parent_community_id: str | None
    entity_ids: list[str]
    source_doc_ids: list[str]
    acl_groups: list[str]
    internal_edge_count: int = 0


@dataclass
class ClusteringResult:
    backend: str
    elapsed_sec: float
    entity_count: int
    edge_count: int
    level0_count: int
    level1_count: int
    level0_modularity: float
    level1_modularity: float
    communities: list[DetectedCommunity] = field(default_factory=list)
    notes: str = ""


def _make_community_id(level: int, entity_ids: Sequence[str]) -> str:
    payload = f"L{level}||" + ",".join(sorted(entity_ids))
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    return f"comm_L{level}_{digest}"


def compute_community_acl_groups(
    source_doc_ids: Sequence[str],
    doc_acls: dict[str, set[str]],
    *,
    policy: AclPolicy = "strict_intersection",
    admin_group: str = "full-corpus",
) -> list[str]:
    """Compute ACL-safe `Community.acl_groups` (NEVER unions ACLs across documents!).

    - `full_corpus_only`: returns `[admin_group]`.
    - `strict_intersection`: returns `INTERSECTION(doc_acls[d] for d in source_doc_ids) | {admin_group}`.
      If any two source docs belong to disjoint departments, the intersection is empty and ONLY
      `admin_group` callers can read the cross-department summary.
    """
    if policy == "full_corpus_only" or not source_doc_ids:
        return [admin_group]

    sets = [doc_acls.get(d) or set() for d in source_doc_ids]
    if not all(sets):  # any untagged or unknown source makes the summary admin-only
        return [admin_group]

    common = set.intersection(*sets)
    return sorted(common | {admin_group})


def load_graph_snapshot(database: Database) -> GraphSnapshot:
    """Load active entities, relationships, mention->doc provenance, and Document ACLs."""
    entities: dict[str, tuple[str, str, list[str]]] = {}
    edges: list[tuple[str, str, float, str, str, str]] = []
    entity_docs: dict[str, set[str]] = defaultdict(set)
    doc_acls: dict[str, set[str]] = {}
    doc_uris: dict[str, str] = {}

    doc_versions: dict[str, tuple[str, int]] = {}
    mentions: dict[str, list[str]] = defaultdict(list)

    # One snapshot, so the summaries, their ACLs and their recorded sources all agree
    with database.snapshot(multi_use=True) as snap:
        for doc_id, uri, acls, content_hash, acl_epoch in snap.execute_sql(
            "SELECT doc_id, uri, acl_groups, content_hash, acl_epoch FROM Document "
            "WHERE deleted_at IS NULL AND content_hash != ''"  # '' means an ingest is half done
        ):
            doc_uris[str(doc_id)] = str(uri)
            doc_acls[str(doc_id)] = set(acls or [])
            doc_versions[str(doc_id)] = (str(content_hash), int(acl_epoch))

        for eid, name, etype, acls in snap.execute_sql(
            "SELECT entity_id, name, type, acl_groups FROM Entity"
        ):
            entities[str(eid)] = (str(name), str(etype), sorted(set(acls or [])))

        for eid, doc_id, desc in snap.execute_sql("SELECT entity_id, doc_id, description FROM Mention"):
            if str(doc_id) in doc_acls:
                entity_docs[str(eid)].add(str(doc_id))
                text = str(desc or "").strip()
                if text and len(mentions[str(eid)]) < 3:
                    mentions[str(eid)].append(text[:280])

        for src_id, dst_id, conf, rtype, desc, doc_id in snap.execute_sql(
            "SELECT entity_id, dst_entity_id, confidence, rel_type, description, doc_id FROM Relationship"
        ):
            s_id, d_id, did = str(src_id), str(dst_id), str(doc_id)
            if s_id in entities and d_id in entities and s_id != d_id and did in doc_acls:
                edges.append((s_id, d_id, float(conf or 0.8), str(rtype), str(desc or ""), did))
                entity_docs[s_id].add(did)
                entity_docs[d_id].add(did)

    entities = {eid: v for eid, v in entities.items() if entity_docs.get(eid)}
    edges = [e for e in edges if e[0] in entities and e[1] in entities]

    return GraphSnapshot(
        doc_versions=doc_versions,
        mentions=dict(mentions),
        entities=entities,
        edges=edges,
        entity_docs=dict(entity_docs),
        doc_acls=doc_acls,
        doc_uris=doc_uris,
    )


def run_hierarchical_leiden(
    snap: GraphSnapshot,
    *,
    level0_resolution: float = 1.0,
    level1_resolution: float = 0.45,
    min_community_size: int = 4,
    acl_policy: AclPolicy = "strict_intersection",
    admin_group: str = "full-corpus",
    seed: int = 42,
) -> ClusteringResult:
    """Execute 2-level hierarchical Leiden clustering (Level 0 fine -> Level 1 executive roll-up)."""
    import igraph as ig
    import leidenalg

    t0 = time.perf_counter()
    entity_ids = sorted(snap.entities.keys())
    idx_by_eid = {eid: i for i, eid in enumerate(entity_ids)}

    # Build undirected weighted graph (summing parallel edge confidences)
    undirected_weights: dict[tuple[int, int], float] = defaultdict(float)
    for src_id, dst_id, conf, _rt, _desc, _did in snap.edges:
        u = idx_by_eid[src_id]
        v = idx_by_eid[dst_id]
        a, b = (u, v) if u < v else (v, u)
        undirected_weights[(a, b)] += max(0.1, conf)

    g = ig.Graph(n=len(entity_ids), edges=list(undirected_weights.keys()), directed=False)
    weights = list(undirected_weights.values())
    g.es["weight"] = weights

    if g.ecount() == 0:
        return ClusteringResult(
            backend="leiden",
            elapsed_sec=round(time.perf_counter() - t0, 3),
            entity_count=len(entity_ids),
            edge_count=0,
            level0_count=0,
            level1_count=0,
            level0_modularity=0.0,
            level1_modularity=0.0,
            communities=[],
            notes="Graph has 0 edges; no communities detected.",
        )

    # Level 0: Fine-grained Leiden communities
    part0 = leidenalg.find_partition(
        g,
        leidenalg.RBConfigurationVertexPartition,
        weights=weights,
        resolution_parameter=level0_resolution,
        seed=seed,
    )
    mod0 = float(g.modularity(part0.membership, weights=weights))

    # Group entities into Level 0 clusters meeting `min_community_size`
    raw_l0: dict[int, list[str]] = defaultdict(list)
    for v_idx, cid_int in enumerate(part0.membership):
        raw_l0[int(cid_int)].append(entity_ids[v_idx])

    kept_l0_ints = sorted(c for c, members in raw_l0.items() if len(members) >= min_community_size)
    eid_to_l0_int: dict[str, int] = {}
    for c_int in kept_l0_ints:
        for eid in raw_l0[c_int]:
            eid_to_l0_int[eid] = c_int

    # Count internal edges & inter-cluster edges for Level 1 contraction
    l0_internal_edges: dict[int, int] = defaultdict(int)
    inter_l0_weights: dict[tuple[int, int], float] = defaultdict(float)
    for src_id, dst_id, conf, _rt, _desc, _did in snap.edges:
        c1 = eid_to_l0_int.get(src_id)
        c2 = eid_to_l0_int.get(dst_id)
        if c1 is None or c2 is None:
            continue
        if c1 == c2:
            l0_internal_edges[c1] += 1
        else:
            a, b = (c1, c2) if c1 < c2 else (c2, c1)
            inter_l0_weights[(a, b)] += max(0.1, conf)

    # Level 1: Contract Level 0 clusters into a meta-graph and run coarse Leiden
    l0_pos = {c_int: i for i, c_int in enumerate(kept_l0_ints)}
    meta_edges = [(l0_pos[a], l0_pos[b]) for (a, b) in inter_l0_weights.keys()]
    meta_weights = list(inter_l0_weights.values())
    mg = ig.Graph(n=len(kept_l0_ints), edges=meta_edges, directed=False)

    if mg.vcount() >= 2 and mg.ecount() > 0:
        part1 = leidenalg.find_partition(
            mg,
            leidenalg.RBConfigurationVertexPartition,
            weights=meta_weights,
            resolution_parameter=level1_resolution,
            seed=seed,
        )
        l1_membership = [int(x) for x in part1.membership]
        mod1 = float(mg.modularity(l1_membership, weights=meta_weights))
    else:
        # Each disconnected component becomes its own Level 1 parent
        l1_membership = list(range(len(kept_l0_ints)))
        mod1 = mod0

    # Group Level 0 clusters by Level 1 parent
    l1_groups: dict[int, list[int]] = defaultdict(list)
    for pos, l1_int in enumerate(l1_membership):
        l1_groups[l1_int].append(kept_l0_ints[pos])

    # Build DetectedCommunity objects for Level 1 first, then Level 0 with parent_community_id links
    level1_comms: list[DetectedCommunity] = []
    l0_to_parent_id: dict[int, str] = {}

    for l1_int in sorted(l1_groups.keys()):
        child_l0s = l1_groups[l1_int]
        all_eids = sorted({eid for c_int in child_l0s for eid in raw_l0[c_int]})
        all_docs = sorted({d for eid in all_eids for d in snap.entity_docs.get(eid, set())})
        parent_id = _make_community_id(1, all_eids)
        parent_acls = compute_community_acl_groups(
            all_docs, snap.doc_acls, policy=acl_policy, admin_group=admin_group
        )

        # Count internal edges inside the entire Level 1 super-cluster
        all_eids_set = set(all_eids)
        l1_edges = sum(1 for s, d, *_ in snap.edges if s in all_eids_set and d in all_eids_set)
        level1_comms.append(
            DetectedCommunity(
                community_id=parent_id,
                level=1,
                parent_community_id=None,
                entity_ids=all_eids,
                source_doc_ids=all_docs,
                acl_groups=parent_acls,
                internal_edge_count=l1_edges,
            )
        )
        for c_int in child_l0s:
            l0_to_parent_id[c_int] = parent_id

    level0_comms: list[DetectedCommunity] = []
    for c_int in kept_l0_ints:
        eids = sorted(raw_l0[c_int])
        docs = sorted({d for eid in eids for d in snap.entity_docs.get(eid, set())})
        cid = _make_community_id(0, eids)
        acls = compute_community_acl_groups(
            docs, snap.doc_acls, policy=acl_policy, admin_group=admin_group
        )
        level0_comms.append(
            DetectedCommunity(
                community_id=cid,
                level=0,
                parent_community_id=l0_to_parent_id[c_int],
                entity_ids=eids,
                source_doc_ids=docs,
                acl_groups=acls,
                internal_edge_count=l0_internal_edges.get(c_int, 0),
            )
        )

    elapsed = round(time.perf_counter() - t0, 3)
    return ClusteringResult(
        backend="leiden",
        elapsed_sec=elapsed,
        entity_count=len(entity_ids),
        edge_count=g.ecount(),
        level0_count=len(level0_comms),
        level1_count=len(level1_comms),
        level0_modularity=round(mod0, 4),
        level1_modularity=round(mod1, 4),
        communities=level1_comms + level0_comms,
        notes=(
            f"Hierarchical Leiden (res0={level0_resolution}, res1={level1_resolution}, "
            f"min_size={min_community_size}, acl_policy={acl_policy})."
        ),
    )


def build_spanner_databoost_export_sql(gcs_uri_prefix: str, *, resolution: float = 1.0) -> str:
    """Canonical Spanner Enterprise Data Boost ModularityClustering EXPORT DATA statement.

    Note: Requires a paid provisioned Spanner Enterprise/Enterprise Plus instance (>= 100 PUs);
    free-tier Spanner instances reject Data Boost (`400 DataBoost is not supported on free instances`).
    """
    return f"""EXPORT DATA OPTIONS(
  uri = '{gcs_uri_prefix.rstrip('/')}/modularity_clusters_*.csv',
  format = 'csv'
)
AS GRAPH KnowledgeGraph
CALL ModularityClustering(
  node_labels => ['Entity'],
  edge_labels => ['RELATED_TO'],
  resolution => {resolution}
)
YIELD node, cluster
RETURN node.entity_id AS entity_id, cluster AS cluster_id"""


def probe_spanner_databoost_modularity(
    database: Database,
    gcs_uri_prefix: str,
    *,
    resolution: float = 1.0,
) -> dict[str, object]:
    """Probe whether Spanner Graph Data Boost ModularityClustering is available on this instance."""
    sql = build_spanner_databoost_export_sql(gcs_uri_prefix, resolution=resolution)
    t0 = time.perf_counter()
    try:
        with database.snapshot() as snap:
            list(snap.execute_sql(sql, data_boost_enabled=True))
        return {
            "available": True,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "sql": sql,
            "error": "",
        }
    except Exception as exc:
        return {
            "available": False,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "sql": sql,
            "error": str(exc),
        }
