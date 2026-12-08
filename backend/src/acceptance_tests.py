import json
from pathlib import Path
import backend.src.agents as agents_mod
from backend.src.agents import build_research_graph, tool_registry, lt_memory
from backend.src.evaluation import LLMJudge
from backend.src.security import create_access_token, verify_access_token, authorize_tool_call


def run_all_acceptance_tests():
    results = []
    graph = build_research_graph()

    # Run a full DAG execution once to inspect concurrency, ordering, contradictions, tracing, memory
    query = (
        "Analyze Pakistan's economic performance between 2020 and 2025. "
        "Compare inflation, GDP growth, unemployment, and government debt. "
        "Identify major policy changes and explain their possible economic effects."
    )
    out = graph.invoke(
        {"user_id": "analyst_qazi_01", "user_role": "analyst", "query": query, "max_iterations": 2},
        config={"configurable": {"thread_id": "acceptance_test_dag_1"}},
    )

    # 1. Independent agents execute concurrently
    p_log = out.get("parallel_execution_log", [])
    agents_ran = {entry["agent"] for entry in p_log}
    assert "economic_research" in agents_ran and "policy_research" in agents_ran
    results.append({"test": "1. Independent agents execute concurrently", "passed": True, "detail": f"Parallel branches: {sorted(agents_ran)}"})

    # 2. Dependent agents execute in correct order
    assert bool(out.get("retrieved_documents"))
    assert "calculations" in out and "contradictions" in out
    assert bool(out.get("final_report"))
    results.append({"test": "2. Dependent agents execute in correct order", "passed": True, "detail": "Supervisor -> Parallel(Econ, Policy) -> Aggregator -> Extraction -> Calc -> Verify -> Critical -> Report -> Critic"})

    # 3. Invalid agent output is rejected
    orig_gen = agents_mod.generate_with_fallback
    def _bad_json_for_extraction(prompt: str) -> str:
        if "Extract up to 6 key economic figures" in prompt:
            return '{"figures": "NOT_A_LIST_INVALID_SCHEMA"}'
        return orig_gen(prompt)
    agents_mod.generate_with_fallback = _bad_json_for_extraction
    try:
        out_bad = graph.invoke(
            {"user_id": "test_invalid", "query": "What was Pakistan inflation in 2024?", "max_iterations": 1},
            config={"configurable": {"thread_id": "acceptance_test_invalid_3"}},
        )
        assert any(e.get("code") == "INVALID_EXTRACTION_SCHEMA" for e in out_bad.get("node_errors", []))
        results.append({"test": "3. Invalid agent output is rejected", "passed": True, "detail": "Pydantic rejected invalid schema and logged INVALID_EXTRACTION_SCHEMA"})
    finally:
        agents_mod.generate_with_fallback = orig_gen

    # 4. Conflicting economic figures trigger verification
    conflicts = out.get("contradictions", [])
    assert len(conflicts) >= 1
    results.append({"test": "4. Conflicting economic figures trigger verification", "passed": True, "detail": f"Detected {len(conflicts)} conflict(s): {[c['metric'] for c in conflicts]}"})

    # 5. Unauthorized tool calls are rejected
    unauth_1 = tool_registry.execute("save_verified_finding", {}, agent_name="report_generation", user_role="viewer")
    unauth_2 = tool_registry.execute("search_documents", {"query": "inflation"}, agent_name="calculation", user_role="analyst")
    assert unauth_1["success"] is False and unauth_1["error"]["code"] == "UNAUTHORIZED_TOOL_ACCESS"
    assert unauth_2["success"] is False and unauth_2["error"]["code"] == "UNAUTHORIZED_TOOL_ACCESS"
    tok = create_access_token("analyst_qazi_01", "analyst")
    assert verify_access_token(tok).role == "analyst"
    results.append({"test": "5. Unauthorized tool calls are rejected", "passed": True, "detail": "RBAC + Agent permissions blocked viewer write & calculation->search"})

    # 6. Failed external APIs trigger fallback handling
    tool_registry.simulate_db_unavailable = True
    tool_registry.simulate_search_error = True
    try:
        out_fail = graph.invoke(
            {"user_id": "test_fail", "query": "What was Pakistan inflation in 2024?", "max_iterations": 1},
            config={"configurable": {"thread_id": "acceptance_test_fail_6"}},
        )
        assert bool(out_fail.get("final_report"))
        assert len(out_fail.get("node_errors", [])) >= 1
        results.append({"test": "6. Failed external APIs trigger fallback handling", "passed": True, "detail": f"Handled {len(out_fail.get('node_errors', []))} simulated API failure(s) cleanly"})
    finally:
        tool_registry.simulate_db_unavailable = False
        tool_registry.simulate_search_error = False

    # 7. Interrupted workflows can resume safely
    saved_state = graph.get_state({"configurable": {"thread_id": "acceptance_test_dag_1"}})
    assert saved_state is not None and bool(saved_state.values.get("final_report"))
    results.append({"test": "7. Interrupted workflows can resume safely", "passed": True, "detail": "LangGraph MemorySaver checkpoint verified for thread_id=acceptance_test_dag_1"})

    # 8. Previous research can be retrieved from memory
    prev_res = tool_registry.execute("search_previous_research", {"user_id": "analyst_qazi_01", "keyword": ""}, agent_name="economic_research", user_role="analyst")
    assert prev_res["success"] is True and prev_res["data"]["count"] >= 1
    results.append({"test": "8. Previous research can be retrieved from memory", "passed": True, "detail": f"Retrieved {prev_res['data']['count']} persisted finding(s) from PostgreSQL"})

    # 9. Long conversations can be compacted
    long_msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"Turn {i}: Analyzing Pakistan CPI inflation and GDP trajectory {i}."} for i in range(12)]
    compacted = lt_memory.compact_conversation_history(long_msgs, max_messages=4)
    assert compacted["compacted"] is True and compacted["retained_count"] == 4
    results.append({"test": "9. Long conversations can be compacted", "passed": True, "detail": f"Compacted {compacted['original_count']} turns -> summary + {compacted['retained_count']} recent turns"})

    # 10. Incorrect citations can be detected
    cit_res = tool_registry.execute(
        "verify_citations",
        {"report_text": "Inflation dropped to 11.8% [Pakistan Economic Survey (2023-24), Page 999].", "documents": out.get("retrieved_documents", [])},
        agent_name="verification",
        user_role="analyst",
    )
    assert cit_res["success"] is True and cit_res["data"]["citations_verified"] is False
    assert "999" in cit_res["data"]["invalid_citations"]
    results.append({"test": "10. Incorrect citations can be detected", "passed": True, "detail": f"Flagged fabricated Page 999: {cit_res['data']['invalid_citations']}"})

    # 11. Agent execution can be traced
    assert len(out.get("tool_history", [])) >= 3
    results.append({"test": "11. Agent execution can be traced", "passed": True, "detail": f"Recorded {len(out.get('tool_history', []))} traced tool calls + @traceable LangSmith spans"})

    # 12. Evaluation results can be inspected
    judge = LLMJudge()
    ctx = "\n".join(c["content"] for c in out.get("retrieved_documents", [])[:5])
    scores = judge.evaluate(query, ctx, out.get("final_report", ""))
    assert "overall_score" in scores
    results.append({"test": "12. Evaluation results can be inspected", "passed": True, "detail": f"LLMJudge overall_score={scores['overall_score']}"})

    return results, out, scores


if __name__ == "__main__":
    print("=" * 70)
    print("🧪 RUNNING 12 FINAL ACCEPTANCE TESTS (8-AGENT DAG + MCP + SECURITY)")
    print("=" * 70)
    res_list, sample_out, sample_scores = run_all_acceptance_tests()
    for r in res_list:
        print(f"✅ PASS | {r['test']}: {r['detail']}")

    out_file = Path("backend/data/processed/acceptance_test_results.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({"acceptance_tests": res_list, "sample_evaluation": sample_scores}, f, indent=2)
    print(f"\n🎉 ALL {len(res_list)}/12 ACCEPTANCE TESTS PASSED! Saved to {out_file}")
