import os
import sys
import json
import time

# Ensure the project root is in Python's import path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agents.graph import build_scholar_graph

QUERIES_PATH = "tests/benchmark_queries.json"
OUTPUT_PATH = "tests/evaluation_results.json"

def run_benchmark():
    """Executes all benchmark queries and calculates reliability & performance metrics."""
    if not os.path.exists(QUERIES_PATH):
        raise FileNotFoundError(f"Benchmark file not found: {QUERIES_PATH}")

    with open(QUERIES_PATH, "r", encoding="utf-8") as f:
        queries = json.load(f)

    graph = build_scholar_graph()

    total_resources = 0
    queries_with_retry = 0
    queries_with_feedback = 0
    audited_resources = 0
    web_resources = 0
    valid_urls = 0
    flagged_low_reliability = 0
    total_journals = 0
    verified_journals = 0
    latencies = []
    per_query_logs = []

    print(f"Starting ScholarCompass Evaluation on {len(queries)} benchmark queries...\n")

    for entry in queries:
        qid = entry["id"]
        query_text = entry["query"]
        print(f"[{qid}/{len(queries)}] Testing: {query_text}")

        start_time = time.time()
        state = graph.invoke({
            "query": query_text,
            "low_resource_mode": True,
            "papers": [],
            "code_repos": [],
            "datasets": [],
            "ai_tools": [],
            "journals": []
        })
        elapsed = round(time.time() - start_time, 2)
        latencies.append(elapsed)

        # Combine all returned resource categories
        all_items = (
            state.get("papers", [])
            + state.get("code_repos", [])
            + state.get("datasets", [])
            + state.get("journals", [])
            + state.get("ai_tools", [])
        )

        q_total = len(all_items)

        # Grounding is measured on real web resources only.
        # AI tool items use local:// links to our own guides, so they are excluded.
        web_items = [i for i in all_items if i.get("category") != "ai_tool"]
        q_web = len(web_items)
        q_valid_urls = sum(
            1 for item in web_items
            if str(item.get("url", "")).startswith(("http://", "https://"))
        )
        # Only real LLM audits count. Fallback items (LLM failed, e.g. rate limit) are excluded.
        audited_items = [i for i in all_items if i.get("audit_status") != "fallback"]
        q_audited = len(audited_items)
        q_flagged = sum(1 for item in audited_items if item.get("reliability_score", 10) < 7)

        journals = state.get("journals", [])
        q_verified_j = sum(
            1 for j in journals if j.get("raw_metadata", {}).get("ranking_verified", False)
        )

        # Accumulate global totals
        total_resources += q_total
        queries_with_retry += 1 if state.get("retry_count", 0) > 0 else 0
        queries_with_feedback += 1 if state.get("feedback_count", 0) > 0 else 0
        audited_resources += q_audited
        web_resources += q_web
        valid_urls += q_valid_urls
        flagged_low_reliability += q_flagged
        total_journals += len(journals)
        verified_journals += q_verified_j

        per_query_logs.append({
            "id": qid,
            "domain": entry["domain"],
            "query": query_text,
            "latency_seconds": elapsed,
            "resources_found": q_total,
            "resources_audited": q_audited,
            "agent_query_rewrites": state.get("retry_count", 0),
            "agent_feedback_rounds": state.get("feedback_count", 0),
            "flagged_by_devils_advocate": q_flagged
        })

    # Compute final summary metrics for the Phase 4 report
    summary_metrics = {
        "total_queries_tested": len(queries),
        "total_resources_retrieved": total_resources,
        "url_grounding_rate_percent": round((valid_urls / max(web_resources, 1)) * 100, 1),
        "devils_advocate_filter_rate_percent": round((flagged_low_reliability / max(audited_resources, 1)) * 100, 1),
        "llm_audit_success_rate_percent": round((audited_resources / max(total_resources, 1)) * 100, 1),
        "journal_ranking_verification_rate_percent": round((verified_journals / max(total_journals, 1)) * 100, 1),
        "queries_where_agent_rewrote_query": queries_with_retry,
        "queries_where_critic_triggered_research": queries_with_feedback,
        "average_latency_seconds": round(sum(latencies) / max(len(latencies), 1), 2)
    }

    report = {
        "summary_metrics": summary_metrics,
        "detailed_results": per_query_logs
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== EVALUATION SUMMARY ===")
    for k, v in summary_metrics.items():
        print(f"- {k}: {v}")
    if audited_resources < total_resources:
        print("\nWARNING: some audits used the fallback (LLM failed, e.g. Groq rate limit).")
        print("Those items are excluded from the filter rate. Re-run the benchmark when the quota resets.")
    print(f"\nSaved full report to '{OUTPUT_PATH}'.")

if __name__ == "__main__":
    run_benchmark()
