import asyncio
import json
import os
import sys
from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from backend.src.mcp_client import mcp_host
from backend.src.agents import build_research_graph

PROJECT_ROOT = str(Path(__file__).resolve().parents[2])


async def test_mcp_resources_and_prompts():
    """Tests native MCP Resources and Prompts directly via mcp.ClientSession."""
    print("=" * 65)
    print("🔌 PART 1: DIRECT MCP PROTOCOL (TOOLS, RESOURCES, PROMPTS)")
    print("=" * 65)

    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "backend.mcp_servers.economic_knowledge_server"],
        cwd=PROJECT_ROOT,
        env={**os.environ, "PYTHONPATH": PROJECT_ROOT},
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            resources = await session.list_resources()
            prompts = await session.list_prompts()

            print(f"✅ Connected to economic-knowledge-mcp:")
            print(f"   Tools     : {[t.name for t in tools.tools]}")
            print(f"   Resources : {[str(r.uri) for r in resources.resources]}")
            print(f"   Prompts   : {[p.name for p in prompts.prompts]}")

            # Read MCP Resource: pes://catalog/indicators
            res_content = await session.read_resource("pes://catalog/indicators")
            catalog = json.loads(res_content.contents[0].text)
            print(f"   📖 Read Resource pes://catalog/indicators -> {len(catalog)} indicators")

            # Read MCP Resource template: pes://2023-24/pages/1
            page_content = await session.read_resource("pes://2023-24/pages/1")
            page_data = json.loads(page_content.contents[0].text)
            print(f"   📖 Read Resource pes://2023-24/pages/1 -> {page_data['count']} official chunk(s)")


def test_mcp_mesh_discovery_and_calls():
    print("\n" + "=" * 65)
    print("🕸️ PART 2: MULTI-SERVER MCP MESH & TOOL EXECUTION")
    print("=" * 65)

    status = mcp_host.get_status()
    print(f"✅ MCP Mesh Status: {status['total_servers']} servers, {status['total_tools']} tools discovered")
    for s_name, info in status["servers"].items():
        print(f"   - {s_name}: {info['tools']}")

    # Call tool on quant-analytics-mcp
    real_rate_res = mcp_host.call_tool("compute_real_rate", {"nominal_rate": 22.0, "cpi_inflation": 11.8})
    assert real_rate_res["success"] is True
    print(f"   🧮 quant-analytics-mcp -> compute_real_rate(22.0, 11.8) = {real_rate_res['data']}")

    # Call tool on memory-audit-mcp
    mem_res = mcp_host.call_tool("get_analyst_context", {"user_id": "analyst_qazi_01"})
    assert mem_res["success"] is True
    print(f"   🧠 memory-audit-mcp -> get_analyst_context succeeded")


def test_langgraph_with_native_mcp():
    print("\n" + "=" * 65)
    print("🤖 PART 3: LANGGRAPH HYBRID AGENT WITH NATIVE MCP TOOL CALLING")
    print("=" * 65)

    graph = build_research_graph()
    query = (
        "What was Pakistan's May 2024 CPI inflation and SBP policy rate in FY 2024, "
        "and what is the exact real policy rate using the Fisher equation?"
    )
    out = graph.invoke(
        {"user_id": "analyst_qazi_01", "query": query, "max_iterations": 3},
        config={"configurable": {"thread_id": "mcp_demo_run_1"}},
    )

    print("\n📊 Execution Summary:")
    print(f"   Iterations   : {out.get('iteration_count', 0)}")
    print(f"   Tool History :")
    for t in out.get("tool_history", []):
        print(f"     - [{t.get('phase')}] {t.get('mcp_server')}:{t.get('tool')} (success={t.get('success')}, {t.get('latency_s')}s)")
    print(f"   Node Errors  : {len(out.get('node_errors', []))}")
    print(f"   Final Report Preview:\n{out.get('final_report', '')[:450]}...")


if __name__ == "__main__":
    asyncio.run(test_mcp_resources_and_prompts())
    test_mcp_mesh_discovery_and_calls()
    test_langgraph_with_native_mcp()
