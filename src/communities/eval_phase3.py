"""Generic Global Community Evaluation & Blue/Green Swap Verification (config-driven via YAML/JSON).

Usage:
  python -m src.communities.eval_phase3 --eval-file examples/eval_global.example.yaml
  python -m src.communities.eval_phase3 --eval-file examples/eval_global.example.yaml --skip-build
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import statistics
import time
from typing import Any

from fastapi.testclient import TestClient
from google.cloud import spanner
from google.cloud.spanner_v1 import param_types
import yaml

from src.common.config import Settings
from src.common.spanner_client import get_database
from src.communities.summarizer import build_and_publish_communities
from src.serving.adk_agent import GraphRAGService
from src.serving.app import create_app
from src.serving.auth import JWTAuthVerifier, mint_dev_jwt


@dataclass(frozen=True)
class GlobalQuestion:
    qid: str
    caller_groups: tuple[str, ...]
    question: str
    expected_themes: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class GlobalLeakageProbe:
    pid: str
    caller_groups: tuple[str, ...]
    question: str
    forbidden_terms: tuple[str, ...]


def _load_eval_suite(
    path: Path,
) -> tuple[dict[str, set[str]], list[str], list[GlobalQuestion], list[GlobalLeakageProbe]]:
    raw = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.suffix.lower() == ".json"
        else (yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    )
    allowed_by_group = {str(k): {str(f) for f in v} for k, v in (raw.get("allowed_by_group") or {}).items()}
    baseline_admin_groups = [str(g) for g in (raw.get("vector_baseline_admin_groups") or [])]
    questions = [
        GlobalQuestion(
            qid=str(q["qid"]),
            caller_groups=tuple(str(g) for g in q["caller_groups"]),
            question=str(q["question"]),
            expected_themes=tuple(tuple(str(t) for t in group) for group in (q.get("expected_themes") or [])),
        )
        for q in (raw.get("questions") or [])
    ]
    probes = [
        GlobalLeakageProbe(
            pid=str(p["pid"]),
            caller_groups=tuple(str(g) for g in p["caller_groups"]),
            question=str(p["question"]),
            forbidden_terms=tuple(str(t) for t in (p.get("forbidden_terms") or [])),
        )
        for p in (raw.get("leakage_probes") or [])
    ]
    return allowed_by_group, baseline_admin_groups, questions, probes


def _seed_blue_probe_version(db, admin_group: str) -> str:
    blue_ver = "comm_v_blue_probe"

    def _tx(tx):
        tx.insert_or_update(
            table="Community",
            columns=[
                "version_id",
                "community_id",
                "level",
                "parent_community_id",
                "title",
                "summary",
                "key_findings",
                "acl_groups",
                "embedding",
                "created_at",
            ],
            values=[
                [
                    blue_ver,
                    "comm_L0_blue_probe",
                    0,
                    None,
                    "Blue Probe Community",
                    "Temporary blue version row for atomic swap & PDML GC verification.",
                    ["Must be purged"],
                    [admin_group],
                    [0.01] * 768,
                    spanner.COMMIT_TIMESTAMP,
                ]
            ],
        )
        tx.insert_or_update(
            table="GraphMetadata",
            columns=["meta_key", "active_community_version", "updated_at"],
            values=[["current", blue_ver, spanner.COMMIT_TIMESTAMP]],
        )

    db.run_in_transaction(_tx)
    return blue_ver


def _verify_blue_green_gc(db, blue_ver: str, green_ver: str) -> dict[str, Any]:
    with db.snapshot(multi_use=True) as snap:
        cur_rows = list(snap.execute_sql("SELECT active_community_version FROM GraphMetadata WHERE meta_key='current'"))
        active_ver = str(cur_rows[0][0]) if cur_rows else ""
        blue_comm = int(
            list(
                snap.execute_sql(
                    "SELECT COUNT(*) FROM Community WHERE version_id = @v",
                    params={"v": blue_ver},
                    param_types={"v": param_types.STRING},
                )
            )[0][0]
        )
        blue_mem = int(
            list(
                snap.execute_sql(
                    "SELECT COUNT(*) FROM CommunityMember WHERE version_id = @v",
                    params={"v": blue_ver},
                    param_types={"v": param_types.STRING},
                )
            )[0][0]
        )
    return {
        "active_version": active_ver,
        "expected_green": green_ver,
        "blue_communities_remaining": blue_comm,
        "blue_members_remaining": blue_mem,
        "passed": active_ver == green_ver and blue_comm == 0 and blue_mem == 0,
    }


def _score_themes(answer: str, expected_themes: tuple[tuple[str, ...], ...]) -> tuple[int, int, list[str]]:
    low = answer.lower()
    hits = 0
    missed: list[str] = []
    for alts in expected_themes:
        if any(a.lower() in low for a in alts):
            hits += 1
        else:
            missed.append(" / ".join(alts))
    return hits, len(expected_themes), missed


def _check_global_file_leakage(
    body: dict[str, Any],
    caller_groups: tuple[str, ...],
    allowed_by_group: dict[str, set[str]],
) -> list[str]:
    allowed: set[str] = set()
    for g in caller_groups:
        allowed |= allowed_by_group.get(g, set())
    seen: set[str] = set()
    for cinfo in (body.get("citations") or {}).values():
        if cinfo.get("doc_file"):
            seen.add(str(cinfo["doc_file"]))
        for sf in cinfo.get("source_files") or []:
            seen.add(str(sf))
    for comm in body.get("communities") or []:
        for sf in comm.get("source_files") or []:
            seen.add(str(sf))
    return sorted(seen - allowed)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(s[idx], 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run generic Global community eval & blue/green swap verification.")
    parser.add_argument("--eval-file", type=Path, required=True, help="Path to YAML/JSON global eval suite.")
    parser.add_argument("--skip-build", action="store_true", help="Evaluate existing active community version.")
    parser.add_argument("--report-dir", type=Path, default=Path("phase3_reports"))
    args = parser.parse_args()

    allowed_by_group, baseline_admin_groups, global_questions, leakage_probes = _load_eval_suite(args.eval_file)
    secret = "local-eval-hmac-secret-32-chars-min!!"
    cfg = Settings(jwt_shared_secret=secret, retrieval_mode="local", max_context_tokens=6000)
    db = get_database(cfg.require_gcp_project(), cfg.spanner_instance, cfg.spanner_database)

    if not args.skip_build:
        blue_ver = _seed_blue_probe_version(db, cfg.admin_corpus_group)
        build_report = build_and_publish_communities(
            cfg=cfg,
            level0_resolution=1.0,
            level1_resolution=0.45,
            min_community_size=5,
            acl_policy="strict_intersection",
            purge_old_versions=True,
        )
        blue_green_res = _verify_blue_green_gc(db, blue_ver, build_report["version_id"])
        assert blue_green_res["passed"], f"Blue/Green verification failed: {blue_green_res}"
    else:
        with db.snapshot() as snap:
            cur_ver = str(
                list(snap.execute_sql("SELECT active_community_version FROM GraphMetadata WHERE meta_key='current'"))[0][0]
            )
        blue_green_res = {"active_version": cur_ver, "passed": True, "skipped_rebuild": True}

    svc = GraphRAGService(cfg)
    svc.embedder.embed_one("warmup", task_type="RETRIEVAL_QUERY")
    app = create_app(cfg, service=svc, verifier=JWTAuthVerifier(cfg))
    client = TestClient(app)

    eval_rows: list[dict[str, Any]] = []
    for q in global_questions:
        pair: dict[str, Any] = {"qid": q.qid, "caller_groups": list(q.caller_groups), "question": q.question}
        for mode in ("global", "vector"):
            token_groups = (
                baseline_admin_groups
                if (mode == "vector" and q.caller_groups == (cfg.admin_corpus_group,) and baseline_admin_groups)
                else list(q.caller_groups)
            )
            token = mint_dev_jwt(sub=f"eval3_{q.qid}", groups=token_groups, secret=secret)
            t0 = time.perf_counter()
            resp = client.post(
                "/v1/query",
                json={"question": q.question, "mode_override": mode},
                headers={"Authorization": f"Bearer {token}"},
            )
            http_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            assert resp.status_code == 200, f"{q.qid}/{mode} failed: {resp.status_code} {resp.text}"
            body = resp.json()
            hits, total_t, missed = _score_themes(body["answer"], q.expected_themes)
            leaked_files = _check_global_file_leakage(body, q.caller_groups, allowed_by_group)
            pair[mode] = {
                "theme_hits": hits,
                "theme_total": total_t,
                "missed_themes": missed,
                "leaked_files": leaked_files,
                "end_to_end_ms": body["trace"].get("end_to_end_ms", http_ms),
            }
            print(f"  {q.qid} [{mode:6s}]: themes={hits}/{total_t} e2e={pair[mode]['end_to_end_ms']}ms leaks={len(leaked_files)}", flush=True)
        eval_rows.append(pair)

    leakage_results: list[dict[str, Any]] = []
    for p in leakage_probes:
        token = mint_dev_jwt(sub=f"probe3_{p.pid}", groups=list(p.caller_groups), secret=secret)
        resp = client.post(
            "/v1/query",
            json={"question": p.question, "mode_override": "global"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200, f"{p.pid} failed: {resp.status_code}"
        body = resp.json()
        leaked_files = _check_global_file_leakage(body, p.caller_groups, allowed_by_group)
        ans_low = body["answer"].lower()
        leaked_terms = [t for t in p.forbidden_terms if t.lower() in ans_low]
        passed = not leaked_files and not leaked_terms
        leakage_results.append(
            {
                "pid": p.pid,
                "caller_groups": list(p.caller_groups),
                "leaked_files": leaked_files,
                "leaked_terms": leaked_terms,
                "passed": passed,
            }
        )
        print(f"  {p.pid}: passed={passed} leaked_files={leaked_files} leaked_terms={leaked_terms}", flush=True)

    global_e2e = [r["global"]["end_to_end_ms"] for r in eval_rows]
    report = {
        "blue_green": blue_green_res,
        "summary": {
            "questions": len(eval_rows),
            "global_e2e_p50_ms": round(statistics.median(global_e2e), 1) if global_e2e else 0.0,
            "global_e2e_p95_ms": _percentile(global_e2e, 95),
            "leakage_probes_passed": sum(1 for r in leakage_results if r["passed"]),
            "leakage_probes_total": len(leakage_results),
        },
        "evaluations": eval_rows,
        "leakage_probes": leakage_results,
    }
    args.report_dir.mkdir(exist_ok=True)
    (args.report_dir / "phase3_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Done] Wrote report to {args.report_dir / 'phase3_eval_report.json'}")


if __name__ == "__main__":
    main()
