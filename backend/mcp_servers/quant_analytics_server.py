import contextlib
import json
import sys
from typing import List
from mcp.server.fastmcp import FastMCP

with contextlib.redirect_stdout(sys.stderr):
    from backend.src.tools import BackendToolRegistry

mcp = FastMCP("quant-analytics-mcp")
_registry = BackendToolRegistry.__new__(BackendToolRegistry)
_registry.retriever = None
_registry.simulate_db_unavailable = False
_registry.simulate_search_error = False
_registry.simulate_empty_retrieval = False


@mcp.tool()
def calculate_statistics(operation: str, values: List[float]) -> str:
    """
    Compute deterministic statistics on numeric economic series.
    Supported operations: mean, min, max, delta, pct_change.
    Returns JSON with {success, data, error}.
    """
    res = _registry.calculate_statistics(operation=operation, values=values)
    return json.dumps(res, ensure_ascii=False)


@mcp.tool()
def compute_real_rate(nominal_rate: float, cpi_inflation: float) -> str:
    """
    Compute the real interest/policy rate using both the simple spread
    (nominal - inflation) and exact Fisher equation ((1+i)/(1+pi) - 1) * 100.
    """
    simple_real = round(nominal_rate - cpi_inflation, 4)
    fisher_real = round((((1.0 + nominal_rate / 100.0) / (1.0 + cpi_inflation / 100.0)) - 1.0) * 100.0, 4)
    return json.dumps({
        "success": True,
        "data": {
            "nominal_rate_pct": nominal_rate,
            "cpi_inflation_pct": cpi_inflation,
            "simple_real_rate_pct": simple_real,
            "fisher_real_rate_pct": fisher_real,
        },
        "error": None,
    })


@mcp.tool()
def compare_historical_datasets(indicator: str, year_a: int, year_b: int) -> str:
    """Compare an economic indicator between two historical years (2020-2025)."""
    res = _registry.compare_historical_datasets(indicator=indicator, year_a=year_a, year_b=year_b)
    return json.dumps(res, ensure_ascii=False)


if __name__ == "__main__":
    transport = "streamable-http" if "--http" in sys.argv else "stdio"
    mcp.run(transport=transport)
