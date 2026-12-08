import contextlib
import json
import sys
from pathlib import Path
from typing import Optional
from mcp.server.fastmcp import FastMCP

# Ensure stdout stays clean for MCP stdio JSON-RPC during module initialization
with contextlib.redirect_stdout(sys.stderr):
    from backend.src.tools import BackendToolRegistry, VERIFIED_ECONOMIC_INDICATORS

mcp = FastMCP("economic-knowledge-mcp")

with contextlib.redirect_stdout(sys.stderr):
    _registry = BackendToolRegistry()


@mcp.tool()
def search_documents(
    query: str,
    top_k: int = 5,
    fiscal_year: Optional[str] = None,
) -> str:
    """
    Search official Pakistan Economic Survey (2023-24) and SBP reports using
    Hybrid Vector + BM25 Reciprocal Rank Fusion (RRF).
    Returns JSON with {success, data, error}.
    """
    with contextlib.redirect_stdout(sys.stderr):
        res = _registry.search_documents(query=query, top_k=top_k, fiscal_year=fiscal_year)
    return json.dumps(res, ensure_ascii=False)


@mcp.tool()
def retrieve_economic_data(
    indicator: str,
    year: Optional[str] = None,
) -> str:
    """
    Retrieve verified macroeconomic indicators (CPI inflation, GDP growth,
    SBP policy rate, MPC targets) from the backend-controlled registry.
    Returns JSON with {success, data, error}.
    """
    with contextlib.redirect_stdout(sys.stderr):
        res = _registry.retrieve_economic_data(indicator=indicator, year=year)
    return json.dumps(res, ensure_ascii=False)


@mcp.resource("pes://catalog/indicators")
def get_indicators_catalog() -> str:
    """Read-only catalog of verified macroeconomic indicators."""
    return json.dumps(VERIFIED_ECONOMIC_INDICATORS, indent=2, ensure_ascii=False)


@mcp.resource("pes://2023-24/pages/{page_num}")
def get_survey_page(page_num: str) -> str:
    """Read-only official chunks from a specific page of Pakistan Economic Survey (2023-24)."""
    chunks_file = Path("backend/data/processed/chunks.json")
    if not chunks_file.exists():
        return json.dumps({"error": "Processed chunks file not found."})

    with open(chunks_file, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    matched = [
        {
            "chunk_id": c["id"],
            "source": c["metadata"]["source"],
            "page_number": c["metadata"]["page_number"],
            "content": c["content"],
        }
        for c in chunks
        if str(c["metadata"].get("page_number")) == str(page_num)
    ]
    return json.dumps({"page": page_num, "count": len(matched), "chunks": matched}, indent=2, ensure_ascii=False)


@mcp.prompt()
def policy_briefing_template(topic: str) -> str:
    """Reusable enterprise prompt template for MoF/SBP grounded policy briefings."""
    return (
        f"Prepare an executive macroeconomic policy briefing on: {topic}.\n"
        "Requirements:\n"
        "1. Cite every statistic inline as [Pakistan Economic Survey (2023-24), Page X].\n"
        "2. Verify numeric comparisons using quant-analytics-mcp tools.\n"
        "3. Explicitly flag any missing data without extrapolating."
    )


if __name__ == "__main__":
    transport = "streamable-http" if "--http" in sys.argv else "stdio"
    mcp.run(transport=transport)
