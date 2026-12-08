import json
import time
from pathlib import Path
from typing import Dict, Any, List
from langsmith import traceable

import backend.src.agents as agents_mod
from backend.src.agents import (
    build_research_graph,
    build_fixed_workflow_graph,
    tool_registry,
)
from backend.src.evaluation import LLMJudge


@traceable(name="eval.run_failure_scenarios", run_type="chain")
def run_failure_scenarios() -> List[Dict[str, Any]]:
    """Tests all 5 required failure/edge-case scenarios without crashing or infinite loops."""
    results = []
    hybrid_graph = build_research_graph()

    # 1. Database unavailable
    tool_registry.simulate_db_unavailable = True
    try:
        res_db = tool_registry.execute("retrieve_economic_data", {"indicator": "inflation", "year": "2024"})
        assert res_db["success"] is False
        assert res_db["error"]["code"] == "DATABASE_UNAVAILABLE"
        results.append({"scenario": "1. Database Unavailable", "passed": True, "detail": res_db["error"]})
    finally:
        tool_registry.simulate_db_unavailable = False

    # 2. Document retrieval returns no results
    tool_registry.simulate_empty_retrieval = True
    try:
        res_empty = tool_registry.execute("search_documents", {"query": "nonexistent metric xyz"})
        assert res_empty["success"] is False
        assert res_empty["error"]["code"] == "NO_RESULTS"
        results.append({"scenario": "2. Empty Document Retrieval", "passed": True, "detail": res_empty["error"]})
    finally:
        tool_registry.simulate_empty_retrieval = False

    # 3. Search tool returns an error
    tool_registry.simulate_search_error = True
    try:
        res_err = tool_registry.execute("search_documents", {"query": "Pakistan inflation"})
        assert res_err["success"] is False
        assert res_err["error"]["code"] == "SEARCH_TOOL_ERROR"
        results.append({"scenario": "3. Search Tool Error", "passed": True, "detail": res_err["error"]})
    finally:
        tool_registry.simulate_search_error = False

    # 4. Invalid structured LLM response
    orig_gen = agents_mod.generate_with_fallback
    def _mock_bad_json(prompt: str) -> str:
        if "Reply ONLY in valid JSON" in prompt:
            return "NOT VALID JSON {{{ broken output"
        return orig_gen(prompt)

    agents_mod.generate_with_fallback = _mock_bad_json
    try:
        out_bad = hybrid_graph.invoke(
            {"user_id": "test_failure_4", "query": "What was Pakistan inflation rate in 2024?", "max_iterations": 1},
            config={"configurable": {"thread_id": "fail_test_4"}},
        )
        assert bool(out_bad.get("final_report"))
        assert any(e.get("code") == "INVALID_STRUCTURED_RESPONSE" for e in out_bad.get("node_errors", []))
        results.append({
            "scenario": "4. Invalid Structured LLM Response",
            "passed": True,
            "detail": f"Recovered gracefully with {len(out_bad.get('node_errors', []))} logged fallback(s)",
        })
    finally:
        agents_mod.generate_with_fallback = orig_gen

    # 5. Agent reaches maximum iteration limit
    tool_registry.simulate_empty_retrieval = True
    tool_registry.simulate_db_unavailable = True
    try:
        out_max = hybrid_graph.invoke(
            {"user_id": "test_failure_5", "query": "What was Pakistan inflation rate in 2024?", "max_iterations": 2},
            config={"configurable": {"thread_id": "fail_test_5"}},
        )
        assert out_max.get("iteration_count", 0) <= 2
        assert bool(out_max.get("final_report"))
        results.append({
            "scenario": "5. Max Iteration Limit",
            "passed": True,
            "detail": f"Stopped cleanly at iteration_count={out_max.get('iteration_count')} without infinite loop",
        })
    finally:
        tool_registry.simulate_empty_retrieval = False
        tool_registry.simulate_db_unavailable = False

    return results


def _build_eval_context(out: Dict[str, Any]) -> str:
    parts = [c["content"] for c in out.get("retrieved_documents", [])]
    if out.get("economic_data"):
        parts.append("Structured Economic Data:\n" + json.dumps(out["economic_data"], indent=2))
    if out.get("research_findings"):
        parts.append("Research Findings:\n" + "\n".join(out["research_findings"]))
    return "\n\n".join(parts)


@traceable(name="eval.compare_fixed_vs_hybrid", run_type="chain")
def compare_fixed_vs_hybrid() -> Dict[str, Any]:
    """Compares Fixed Workflow vs Hybrid Workflow + Research Agent on accuracy, latency, and tool usage."""
    query = (
        "How did Pakistan's broad money (M2) growth and weighted average lending rate (WALR) perform in FY 2024, "
        "and how do those compare with May 2024 CPI inflation and FY24 real GDP growth?"
    )
    judge = LLMJudge()

    # 1. Fixed Workflow Baseline
    fixed_graph = build_fixed_workflow_graph()
    t0 = time.time()
    fixed_out = fixed_graph.invoke(
        {"user_id": "eval_fixed", "query": query},
        config={"configurable": {"thread_id": "eval_fixed_1"}},
    )
    fixed_time = round(time.time() - t0, 2)
    fixed_ctx = _build_eval_context(fixed_out)
    fixed_scores = judge.evaluate(query, fixed_ctx, fixed_out.get("final_report", ""))

    # 2. Hybrid Workflow + Agentic Research
    hybrid_graph = build_research_graph()
    t1 = time.time()
    hybrid_out = hybrid_graph.invoke(
        {"user_id": "eval_hybrid", "query": query, "max_iterations": 3},
        config={"configurable": {"thread_id": "eval_hybrid_1"}},
    )
    hybrid_time = round(time.time() - t1, 2)
    hybrid_ctx = _build_eval_context(hybrid_out)
    hybrid_scores = judge.evaluate(query, hybrid_ctx, hybrid_out.get("final_report", ""))

    comparison = {
        "query": query,
        "fixed_workflow": {
            "execution_time_s": fixed_time,
            "iterations": fixed_out.get("iteration_count", 0),
            "tools_selected": [t["tool"] for t in fixed_out.get("tool_history", [])],
            "node_errors": fixed_out.get("node_errors", []),
            "scores": fixed_scores,
        },
        "hybrid_workflow_agent": {
            "execution_time_s": hybrid_time,
            "iterations": hybrid_out.get("iteration_count", 0),
            "tools_selected": [t["tool"] for t in hybrid_out.get("tool_history", [])],
            "decision_reason": hybrid_out.get("agent_decision_reason", ""),
            "node_errors": hybrid_out.get("node_errors", []),
            "scores": hybrid_scores,
        },
    }
    return comparison


if __name__ == "__main__":
    print("=" * 65)
    print("🧪 PART 1: FAILURE SCENARIOS & RETRY VERIFICATION")
    print("=" * 65)
    failure_results = run_failure_scenarios()
    for r in failure_results:
        status = "✅ PASS" if r["passed"] else "❌ FAIL"
        print(f"{status} | {r['scenario']}: {r['detail']}")

    print("\n" + "=" * 65)
    print("⚖️ PART 2: FIXED WORKFLOW vs HYBRID WORKFLOW+AGENT COMPARISON")
    print("=" * 65)
    comp = compare_fixed_vs_hybrid()

    out_path = Path("backend/data/processed/hybrid_vs_fixed_comparison.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"failures": failure_results, "comparison": comp}, f, indent=2)

    for mode in ("fixed_workflow", "hybrid_workflow_agent"):
        m = comp[mode]
        print(f"\n📌 {mode.upper()}:")
        print(f"   Execution Time : {m['execution_time_s']}s")
        print(f"   Agent Iterations: {m['iterations']}")
        print(f"   Tools Selected : {m['tools_selected']}")
        print(f"   Overall Score  : {m['scores'].get('overall_score')}")
        print(f"   Faithfulness   : {m['scores'].get('faithfulness')} | Relevance: {m['scores'].get('answer_relevance')} | Citations: {m['scores'].get('citation_accuracy')}")

    print(f"\n💾 Full trace & comparison report saved to {out_path}")
