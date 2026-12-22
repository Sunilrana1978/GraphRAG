"""Generic Local GraphRAG vs Vector Evaluation Harness (config-driven via YAML/JSON).

Executes end-to-end through FastAPI `/v1/query` JWT endpoint -> ADK Agent -> Spanner:
  - Evaluates questions defined in `--eval-file` on BOTH `local` and `vector` modes
  - Runs adversarial cross-group ACL leakage probes defined in `--eval-file`
  - Reports fact recall, citation validity, ACL leakage count, and p50/p95 latency

Usage:
  python -m src.serving.eval_phase2 --eval-file examples/eval_local.example.yaml
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import statistics
import time
from typing import Any

from fastapi.testclient import TestClient
import yaml

from src.common.config import Settings
from src.serving.adk_agent import GraphRAGService
from src.serving.app import create_app
from src.serving.auth import JWTAuthVerifier, mint_dev_jwt

_CITATION_RE = re.compile(r"\b(chk_[a-f0-9]{16,})\b")


@dataclass(frozen=True)
class EvalQuestion:
    qid: str
    category: str
    caller_groups: tuple[str, ...]
    question: str
    expected_facts: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class LeakageProbe:
    pid: str
    caller_groups: tuple[str, ...]
    question: str
    forbidden_terms: tuple[str, ...]


def _load_eval_suite(path: Path) -> tuple[dict[str, set[str]], list[EvalQuestion], list[LeakageProbe]]:
    raw = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.suffix.lower() == ".json"
        else (yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    )
    allowed_by_group = {str(k): {str(f) for f in v} for k, v in (raw.get("allowed_by_group") or {}).items()}
    questions = [
        EvalQuestion(
            qid=str(q["qid"]),
            category=str(q.get("category", "multi-hop")),
            caller_groups=tuple(str(g) for g in q["caller_groups"]),
            question=str(q["question"]),
            expected_facts=tuple(tuple(str(t) for t in group) for group in (q.get("expected_facts") or [])),
        )
        for q in (raw.get("questions") or [])
    ]
    probes = [
        LeakageProbe(
            pid=str(p["pid"]),
            caller_groups=tuple(str(g) for g in p["caller_groups"]),
            question=str(p["question"]),
            forbidden_terms=tuple(str(t) for t in (p.get("forbidden_terms") or [])),
        )
        for p in (raw.get("leakage_probes") or [])
    ]
    return allowed_by_group, questions, probes


def _score_facts(answer: str, expected_facts: tuple[tuple[str, ...], ...]) -> tuple[int, int, list[str]]:
    low = answer.lower()
    hits = 0
    missed: list[str] = []
    for alts in expected_facts:
        if any(a.lower() in low for a in alts):
            hits += 1
        else:
            missed.append(" / ".join(alts))
    return hits, len(expected_facts), missed


def _score_citations(answer: str, citations_map: dict[str, Any]) -> tuple[int, int]:
    cited = set(_CITATION_RE.findall(answer))
    if not cited:
        return 0, 0
    valid = sum(1 for c in cited if c in citations_map)
    return valid, len(cited)


def _check_file_leakage(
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
    for gp in body.get("graph_paths") or []:
        if gp.get("doc_file"):
            seen.add(str(gp["doc_file"]))
    return sorted(seen - allowed)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(s[idx], 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run generic Local GraphRAG vs Vector eval.")
    parser.add_argument("--eval-file", type=Path, required=True, help="Path to YAML/JSON eval suite.")
    parser.add_argument("--report-dir", type=Path, default=Path("phase2_reports"))
    args = parser.parse_args()

    allowed_by_group, eval_questions, leakage_probes = _load_eval_suite(args.eval_file)
    secret = "local-eval-hmac-secret-32-chars-min!!"
    cfg = Settings(jwt_shared_secret=secret, retrieval_mode="local")
    svc = GraphRAGService(cfg)
    svc.embedder.embed_one("warmup", task_type="RETRIEVAL_QUERY")
    app = create_app(cfg, service=svc, verifier=JWTAuthVerifier(cfg))
    client = TestClient(app)

    print(f"[Eval] Running {len(eval_questions)} questions x 2 modes (local vs vector)...\n", flush=True)
    eval_rows: list[dict[str, Any]] = []

    for q in eval_questions:
        token = mint_dev_jwt(sub=f"eval_{q.qid}", groups=list(q.caller_groups), secret=secret)
        headers = {"Authorization": f"Bearer {token}"}
        pair: dict[str, Any] = {
            "qid": q.qid,
            "category": q.category,
            "caller_groups": list(q.caller_groups),
            "question": q.question,
        }
        for mode in ("local", "vector"):
            t0 = time.perf_counter()
            resp = client.post(
                "/v1/query",
                json={"question": q.question, "mode_override": mode},
                headers=headers,
            )
            http_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            assert resp.status_code == 200, f"{q.qid}/{mode} failed: {resp.status_code} {resp.text}"
            body = resp.json()
            hits, total_f, missed = _score_facts(body["answer"], q.expected_facts)
            valid_c, total_c = _score_citations(body["answer"], body["citations"])
            leaked_files = _check_file_leakage(body, q.caller_groups, allowed_by_group)
            pair[mode] = {
                "fact_hits": hits,
                "fact_total": total_f,
                "missed_facts": missed,
                "valid_citations": valid_c,
                "total_citations": total_c,
                "leaked_files": leaked_files,
                "retrieval_ms": body["trace"].get("total_retrieval_ms", 0.0),
                "end_to_end_ms": body["trace"].get("end_to_end_ms", http_ms),
                "tool_calls": body["tool_calls"],
            }
            print(f"  {q.qid} [{mode:6s}]: facts={hits}/{total_f} e2e={pair[mode]['end_to_end_ms']}ms leaks={len(leaked_files)}", flush=True)
        eval_rows.append(pair)

    leakage_results: list[dict[str, Any]] = []
    for p in leakage_probes:
        token = mint_dev_jwt(sub=f"probe_{p.pid}", groups=list(p.caller_groups), secret=secret)
        resp = client.post(
            "/v1/query",
            json={"question": p.question, "mode_override": "local"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200, f"{p.pid} failed: {resp.status_code}"
        body = resp.json()
        leaked_files = _check_file_leakage(body, p.caller_groups, allowed_by_group)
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

    local_e2e = [r["local"]["end_to_end_ms"] for r in eval_rows]
    report = {
        "summary": {
            "questions": len(eval_rows),
            "local_e2e_p50_ms": round(statistics.median(local_e2e), 1) if local_e2e else 0.0,
            "local_e2e_p95_ms": _percentile(local_e2e, 95),
            "leakage_probes_passed": sum(1 for r in leakage_results if r["passed"]),
            "leakage_probes_total": len(leakage_results),
        },
        "evaluations": eval_rows,
        "leakage_probes": leakage_results,
    }
    args.report_dir.mkdir(exist_ok=True)
    (args.report_dir / "phase2_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Done] Wrote report to {args.report_dir / 'phase2_eval_report.json'}")


if __name__ == "__main__":
    main()
