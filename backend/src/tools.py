import math
import time
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, ValidationError
from langsmith import traceable

from backend.src.retriever import PolicyRetriever

# Curated, verified macroeconomic indicators from Pakistan Economic Survey (2023-24) & SBP Reports.
# Backend-controlled lookup only — the LLM never executes arbitrary database queries.
VERIFIED_ECONOMIC_INDICATORS: Dict[str, Dict[str, Any]] = {
    "inflation_cpi_may_2024": {
        "indicator": "Headline CPI Inflation (YoY)",
        "period": "May 2024",
        "fiscal_year": "2023-24",
        "value": 11.8,
        "unit": "percent",
        "context": "30-month low, down from 38.0% peak in May 2023",
        "source": "Pakistan Economic Survey (2023-24), Page 1",
    },
    "inflation_cpi_apr_2024": {
        "indicator": "Headline CPI Inflation (YoY)",
        "period": "April 2024",
        "fiscal_year": "2023-24",
        "value": 17.3,
        "unit": "percent",
        "context": "Moderated through tight monetary and fiscal policies",
        "source": "Pakistan Economic Survey (2023-24), Page 11",
    },
    "inflation_cpi_peak_may_2023": {
        "indicator": "Headline CPI Inflation Peak (YoY)",
        "period": "May 2023",
        "fiscal_year": "2022-23",
        "value": 38.0,
        "unit": "percent",
        "context": "Historic peak prior to FY24 disinflation",
        "source": "Pakistan Economic Survey (2023-24), Page 1",
    },
    "gdp_growth_fy24": {
        "indicator": "Real GDP Growth Rate",
        "period": "FY 2024",
        "fiscal_year": "2023-24",
        "value": 2.38,
        "unit": "percent",
        "context": "Recovery driven by agriculture and stabilization",
        "source": "Pakistan Economic Survey (2023-24), Page 1",
    },
    "sbp_policy_rate_fy24": {
        "indicator": "SBP Benchmark Policy Rate",
        "period": "Jul 2023 - Apr 2024",
        "fiscal_year": "2023-24",
        "value": 22.0,
        "unit": "percent",
        "context": "Maintained at 22.0% to anchor inflation expectations",
        "source": "Pakistan Economic Survey (2023-24), Page 2, 9",
    },
    "mpc_inflation_target_2025": {
        "indicator": "Medium-Term Inflation Target Band",
        "period": "September 2025",
        "fiscal_year": "2025-26",
        "value": "5.0-7.0",
        "unit": "percent",
        "context": "Projected MPC medium-term target range",
        "source": "Pakistan Economic Survey (2023-24), Page 1, 11",
    },
}


class SearchDocumentsInput(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(default=5, ge=1, le=15)
    fiscal_year: Optional[str] = Field(default=None, max_length=20)


class RetrieveEconomicDataInput(BaseModel):
    indicator: str = Field(..., min_length=2, max_length=120)
    year: Optional[str] = Field(default=None, max_length=20)


class CalculateStatisticsInput(BaseModel):
    operation: str = Field(..., pattern="^(mean|min|max|delta|pct_change)$")
    values: List[float] = Field(..., min_length=1, max_length=100)


def _ok(data: Any) -> Dict[str, Any]:
    return {"success": True, "data": data, "error": None}


def _err(code: str, message: str) -> Dict[str, Any]:
    return {"success": False, "data": None, "error": {"code": code, "message": message}}


class BackendToolRegistry:
    """
    Backend-controlled tool execution layer with Pydantic validation,
    structured responses, and fault-injection hooks for reliability testing.
    """

    def __init__(self, retriever: Optional[PolicyRetriever] = None):
        self.retriever = retriever or PolicyRetriever()
        # Optional fault-injection flags for testing error-handling scenarios
        self.simulate_db_unavailable: bool = False
        self.simulate_search_error: bool = False
        self.simulate_empty_retrieval: bool = False

    @traceable(name="tool.search_documents", run_type="tool")
    def search_documents(
        self, query: str, top_k: int = 5, fiscal_year: Optional[str] = None
    ) -> Dict[str, Any]:
        """Validates inputs and runs hybrid document retrieval."""
        try:
            validated = SearchDocumentsInput(
                query=query.strip() if isinstance(query, str) else "",
                top_k=top_k,
                fiscal_year=fiscal_year,
            )
        except ValidationError as ve:
            return _err("INVALID_INPUT", f"Invalid search parameters: {ve.errors()[0]['msg']}")

        if self.simulate_search_error:
            return _err("SEARCH_TOOL_ERROR", "Simulated vector/document search backend failure.")

        if self.simulate_empty_retrieval:
            return _err("NO_RESULTS", f"No official document chunks matched query: '{validated.query}'")

        last_err = None
        for attempt in range(2):
            try:
                hits = self.retriever.search(
                    query=validated.query,
                    top_k=validated.top_k,
                    fiscal_year=validated.fiscal_year,
                )
                if not hits:
                    return _err("NO_RESULTS", f"No official document chunks matched query: '{validated.query}'")
                return _ok({"query": validated.query, "count": len(hits), "documents": hits})
            except Exception as e:
                last_err = e
                if attempt == 0:
                    time.sleep(0.3)

        return _err("RETRIEVAL_ERROR", f"Document retrieval failed after retries: {last_err}")

    @traceable(name="tool.retrieve_economic_data", run_type="tool")
    def retrieve_economic_data(
        self, indicator: str, year: Optional[str] = None
    ) -> Dict[str, Any]:
        """Backend-controlled structured lookup for verified macroeconomic indicators."""
        try:
            validated = RetrieveEconomicDataInput(
                indicator=indicator.strip() if isinstance(indicator, str) else "",
                year=year.strip() if isinstance(year, str) and year.strip() else None,
            )
        except ValidationError as ve:
            return _err("INVALID_INPUT", f"Invalid indicator parameters: {ve.errors()[0]['msg']}")

        if self.simulate_db_unavailable:
            return _err("DATABASE_UNAVAILABLE", "Economic database is unavailable")

        q_tokens = set(validated.indicator.lower().replace("-", " ").split())
        matches = []
        for key, record in VERIFIED_ECONOMIC_INDICATORS.items():
            haystack = (
                f"{key} {record['indicator']} {record['period']} "
                f"{record['fiscal_year']} {record['context']}"
            ).lower()
            if any(tok in haystack for tok in q_tokens if len(tok) >= 2):
                if validated.year and validated.year not in haystack:
                    continue
                matches.append(record)

        if not matches:
            return _err(
                "NO_DATA_FOUND",
                f"No structured economic indicator found for '{validated.indicator}'"
                + (f" in year '{validated.year}'" if validated.year else ""),
            )

        return _ok({"indicator_query": validated.indicator, "records": matches})

    @traceable(name="tool.calculate_statistics", run_type="tool")
    def calculate_statistics(self, operation: str, values: List[float]) -> Dict[str, Any]:
        """Safe backend statistical computation on numeric series."""
        try:
            validated = CalculateStatisticsInput(operation=operation, values=values)
        except ValidationError as ve:
            return _err("INVALID_INPUT", f"Invalid statistics input: {ve.errors()[0]['msg']}")

        nums = validated.values
        op = validated.operation

        if any(math.isnan(v) or math.isinf(v) for v in nums):
            return _err("INVALID_NUMERIC", "Values must be finite numbers.")

        if op == "mean":
            result = round(sum(nums) / len(nums), 4)
        elif op == "min":
            result = min(nums)
        elif op == "max":
            result = max(nums)
        elif op == "delta":
            if len(nums) < 2:
                return _err("INSUFFICIENT_VALUES", "Delta requires at least 2 values.")
            result = round(nums[-1] - nums[0], 4)
        elif op == "pct_change":
            if len(nums) < 2:
                return _err("INSUFFICIENT_VALUES", "Percentage change requires at least 2 values.")
            if nums[0] == 0:
                return _err("DIVISION_BY_ZERO", "Cannot compute percentage change from 0.")
            result = round(((nums[-1] - nums[0]) / abs(nums[0])) * 100.0, 4)
        else:
            return _err("INVALID_OPERATION", f"Unsupported operation: {op}")

        return _ok({"operation": op, "values": nums, "result": result})

    def execute(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatches a validated tool call strictly through backend methods."""
        if tool_name == "search_documents":
            return self.search_documents(
                query=args.get("query", ""),
                top_k=args.get("top_k", 5),
                fiscal_year=args.get("fiscal_year"),
            )
        if tool_name == "retrieve_economic_data":
            return self.retrieve_economic_data(
                indicator=args.get("indicator", ""),
                year=args.get("year"),
            )
        if tool_name == "calculate_statistics":
            return self.calculate_statistics(
                operation=args.get("operation", ""),
                values=args.get("values", []),
            )
        return _err("UNKNOWN_TOOL", f"Tool '{tool_name}' is not registered on the backend.")
