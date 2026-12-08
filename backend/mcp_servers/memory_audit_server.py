import contextlib
import json
import sys
from mcp.server.fastmcp import FastMCP

with contextlib.redirect_stdout(sys.stderr):
    from backend.src.memory import LongTermMemory

mcp = FastMCP("memory-audit-mcp")

with contextlib.redirect_stdout(sys.stderr):
    _memory = LongTermMemory()


@mcp.tool()
def get_analyst_context(user_id: str) -> str:
    """
    Retrieve an analyst's saved profile and recent verified research findings
    from Neon Serverless PostgreSQL without exposing raw SQL.
    """
    try:
        summary = _memory.get_user_memory_summary(user_id)
        return json.dumps({"success": True, "data": {"user_id": user_id, "summary": summary}, "error": None})
    except Exception as e:
        return json.dumps({"success": False, "data": None, "error": {"code": "DATABASE_UNAVAILABLE", "message": str(e)}})


@mcp.tool()
def save_verified_finding(user_id: str, topic: str, finding: str, citation: str = "") -> str:
    """
    Persist a verified, grounded economic finding to Neon PostgreSQL long-term memory.
    """
    try:
        entry = _memory.save_finding(user_id=user_id, topic=topic[:200], finding=finding, citation=citation[:300])
        return json.dumps({
            "success": True,
            "data": {"id": entry.id, "user_id": user_id, "topic": entry.topic},
            "error": None,
        })
    except Exception as e:
        return json.dumps({"success": False, "data": None, "error": {"code": "DATABASE_UNAVAILABLE", "message": str(e)}})


@mcp.resource("memory://analyst/{user_id}/history")
def get_analyst_history_resource(user_id: str) -> str:
    """Read-only MCP resource exposing an analyst's research history."""
    try:
        summary = _memory.get_user_memory_summary(user_id)
        return json.dumps({"user_id": user_id, "history": summary}, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


if __name__ == "__main__":
    transport = "streamable-http" if "--http" in sys.argv else "stdio"
    mcp.run(transport=transport)
