import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
from langchain_mcp_adapters.client import MultiServerMCPClient
from langsmith import traceable

PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
PYTHON_EXE = sys.executable

MCP_SERVER_CONNECTIONS: Dict[str, Dict[str, Any]] = {
    "economic-knowledge-mcp": {
        "transport": "stdio",
        "command": PYTHON_EXE,
        "args": ["-m", "backend.mcp_servers.economic_knowledge_server"],
        "cwd": PROJECT_ROOT,
        "env": {**os.environ, "PYTHONPATH": PROJECT_ROOT},
    },
    "quant-analytics-mcp": {
        "transport": "stdio",
        "command": PYTHON_EXE,
        "args": ["-m", "backend.mcp_servers.quant_analytics_server"],
        "cwd": PROJECT_ROOT,
        "env": {**os.environ, "PYTHONPATH": PROJECT_ROOT},
    },
    "memory-audit-mcp": {
        "transport": "stdio",
        "command": PYTHON_EXE,
        "args": ["-m", "backend.mcp_servers.memory_audit_server"],
        "cwd": PROJECT_ROOT,
        "env": {**os.environ, "PYTHONPATH": PROJECT_ROOT},
    },
}

TOOL_TO_SERVER_MAP: Dict[str, str] = {
    "search_documents": "economic-knowledge-mcp",
    "retrieve_economic_data": "economic-knowledge-mcp",
    "retrieve_pdf_document": "economic-knowledge-mcp",
    "extract_tables_from_document": "economic-knowledge-mcp",
    "calculate_statistics": "quant-analytics-mcp",
    "compute_real_rate": "quant-analytics-mcp",
    "compare_historical_datasets": "quant-analytics-mcp",
    "get_analyst_context": "memory-audit-mcp",
    "save_verified_finding": "memory-audit-mcp",
}


def _run_coro(coro):
    """Runs an async coroutine safely from synchronous LangGraph nodes."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class EnterpriseMCPHost:
    """
    Enterprise MCP Host/Client using langchain-mcp-adapters MultiServerMCPClient.
    Discovers tools dynamically from the 3 MCP servers over stdio JSON-RPC
    and executes tool calls through the MCP protocol.
    """

    def __init__(self):
        self._tools_cache: Optional[List[Any]] = None
        self._tool_map: Dict[str, Any] = {}

    async def _discover_tools_async(self) -> List[Any]:
        client = MultiServerMCPClient(MCP_SERVER_CONNECTIONS)
        tools = await client.get_tools()
        return tools

    def get_tools(self, force_refresh: bool = False) -> List[Any]:
        """Discovers and caches LangChain BaseTool wrappers from all MCP servers."""
        if self._tools_cache is None or force_refresh:
            tools = _run_coro(self._discover_tools_async())
            self._tools_cache = tools
            self._tool_map = {t.name: t for t in tools}
        return self._tools_cache

    @traceable(name="mcp.call_tool", run_type="tool")
    def call_tool(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Invokes a discovered MCP tool over the MCP stdio protocol."""
        if not self._tool_map:
            self.get_tools()

        tool = self._tool_map.get(tool_name)
        if not tool:
            return {
                "success": False,
                "data": None,
                "error": {"code": "UNKNOWN_MCP_TOOL", "message": f"MCP tool '{tool_name}' not discovered."},
                "mcp_server": None,
            }

        async def _invoke():
            return await tool.ainvoke(args)

        try:
            raw_result = _run_coro(_invoke())
            # FastMCP returns stringified JSON or list of content blocks
            if isinstance(raw_result, list) and raw_result and isinstance(raw_result[0], dict):
                raw_text = raw_result[0].get("text", "")
            else:
                raw_text = str(raw_result)

            parsed = json.loads(raw_text)
            parsed["mcp_server"] = TOOL_TO_SERVER_MAP.get(tool_name, "unknown-mcp")
            return parsed
        except Exception as e:
            return {
                "success": False,
                "data": None,
                "error": {"code": "MCP_EXECUTION_ERROR", "message": str(e)},
                "mcp_server": TOOL_TO_SERVER_MAP.get(tool_name, "unknown-mcp"),
            }

    def get_status(self) -> Dict[str, Any]:
        """Returns live MCP server inventory and discovered tools for API/UI."""
        try:
            tools = self.get_tools()
            servers = {}
            for s_name in MCP_SERVER_CONNECTIONS:
                servers[s_name] = {
                    "status": "online",
                    "transport": "stdio",
                    "tools": [t.name for t in tools if TOOL_TO_SERVER_MAP.get(t.name) == s_name],
                }
            return {
                "mcp_protocol": "enabled",
                "total_servers": len(MCP_SERVER_CONNECTIONS),
                "total_tools": len(tools),
                "servers": servers,
                "resources": [
                    "pes://catalog/indicators",
                    "pes://2023-24/pages/{page_num}",
                    "memory://analyst/{user_id}/history",
                ],
                "prompts": ["policy_briefing_template"],
            }
        except Exception as e:
            return {
                "mcp_protocol": "degraded",
                "error": str(e),
                "total_servers": len(MCP_SERVER_CONNECTIONS),
                "total_tools": 0,
                "servers": {},
            }


mcp_host = EnterpriseMCPHost()
