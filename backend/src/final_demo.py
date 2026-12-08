import json
import time
from pathlib import Path
from backend.src.agents import build_research_graph
from backend.src.evaluation import LLMJudge

SCENARIOS = [
    {
        "id": "scenario_1_historical_comparison",
        "title": "1. Historical Economic Comparison (2020-2025)",
        "query": (
            "Analyze Pakistan's economic performance between 2020 and 2025. "
            "Compare inflation, GDP growth, unemployment, and government debt. "
            "Identify major policy changes and explain their possible economic effects."
        ),
    },
    {
        "id": "scenario_2_policy_impact",
        "title": "2. Government Policy Impact Analysis",
        "query": (
            "How did the State Bank of Pakistan's 22% monetary policy rate and IMF stabilization "
            "policies impact CPI inflation and broad money (M2) growth in FY 2024?"
        ),
    },
    {
        "id": "scenario_3_conflicting_statistics",
        "title": "3. Conflicting Economic Statistics Requiring Verification",
        "query": (
            "Compare FY 2024 CPI inflation (24.5% Jul-May PES vs 23.4% SBP full-year) and "
            "FY 2024 real GDP growth (2.38% provisional vs 2.52% NAC revised) and flag any contradictions."
        ),
    },
]


def run_final_demonstration():
    graph = build_research_graph()
    judge = LLMJudge()
    outputs = []

    for sc in SCENARIOS:
        print("=" * 70)
        print(f"🚀 RUNNING: {sc['title']}")
        print("=" * 70)
        t0 = time.time()
        res = graph.invoke(
            {"user_id": "analyst_qazi_01", "user_role": "analyst", "query": sc["query"], "max_iterations": 2},
            config={"configurable": {"thread_id": sc["id"]}},
        )
        elapsed = round(time.time() - t0, 2)
        ctx = "\n".join(c["content"] for c in res.get("retrieved_documents", [])[:6])
        scores = judge.evaluate(sc["query"], ctx, res.get("final_report", ""))

        entry = {
            "scenario": sc["title"],
            "query": sc["query"],
            "execution_time_s": elapsed,
            "parallel_branches": [p["agent"] for p in res.get("parallel_execution_log", [])],
            "calculations": res.get("calculations", []),
            "contradictions_detected": res.get("contradictions", []),
            "tools_executed": [f"{t.get('agent')}:{t.get('tool')}" for t in res.get("tool_history", [])],
            "evaluation": scores,
            "final_report": res.get("final_report", ""),
        }
        outputs.append(entry)
        print(f"✅ Completed in {elapsed}s | Contradictions: {len(entry['contradictions_detected'])} | Judge Score: {scores.get('overall_score')}")

    out_path = Path("backend/data/processed/final_demo_3_scenarios.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(outputs, f, indent=2)
    print(f"\n💾 All 3 demonstration scenarios saved to {out_path}")


if __name__ == "__main__":
    run_final_demonstration()
