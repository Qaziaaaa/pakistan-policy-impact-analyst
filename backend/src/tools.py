import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, ValidationError
from langsmith import traceable

from backend.src.retriever import PolicyRetriever
from backend.src.memory import LongTermMemory
from backend.src.security import authorize_tool_call, sanitize_external_content

# Historical & FY24-25 Macroeconomic Dataset (Pakistan Economic Survey, SBP, PBS, IMF)
# Includes multi-source records so the Verification Agent can detect conflicting/provisional vs revised figures.
VERIFIED_ECONOMIC_INDICATORS: Dict[str, Dict[str, Any]] = {
    "inflation_cpi_fy20": {"indicator": "Headline CPI Inflation", "year": 2020, "fiscal_year": "2019-20", "value": 10.7, "unit": "percent", "source": "Pakistan Economic Survey / PBS", "status": "verified"},
    "inflation_cpi_fy21": {"indicator": "Headline CPI Inflation", "year": 2021, "fiscal_year": "2020-21", "value": 8.9, "unit": "percent", "source": "Pakistan Economic Survey / PBS", "status": "verified"},
    "inflation_cpi_fy22": {"indicator": "Headline CPI Inflation", "year": 2022, "fiscal_year": "2021-22", "value": 12.2, "unit": "percent", "source": "Pakistan Economic Survey / PBS", "status": "verified"},
    "inflation_cpi_peak_may_2023": {"indicator": "Headline CPI Inflation Peak (YoY)", "year": 2023, "period": "May 2023", "fiscal_year": "2022-23", "value": 38.0, "unit": "percent", "source": "Pakistan Economic Survey (2023-24), Page 1", "status": "verified"},
    "inflation_cpi_fy23_avg": {"indicator": "Headline CPI Inflation (FY23 Avg)", "year": 2023, "fiscal_year": "2022-23", "value": 29.2, "unit": "percent", "source": "Pakistan Economic Survey (2023-24)", "status": "verified"},
    "inflation_cpi_apr_2024": {"indicator": "Headline CPI Inflation (YoY)", "year": 2024, "period": "April 2024", "fiscal_year": "2023-24", "value": 17.3, "unit": "percent", "source": "Pakistan Economic Survey (2023-24), Page 11", "status": "verified"},
    "inflation_cpi_may_2024": {"indicator": "Headline CPI Inflation (YoY)", "year": 2024, "period": "May 2024", "fiscal_year": "2023-24", "value": 11.8, "unit": "percent", "source": "Pakistan Economic Survey (2023-24), Page 1", "status": "verified"},
    "inflation_cpi_fy24_jul_may": {"indicator": "Headline CPI Inflation (Jul-May FY24 Avg)", "year": 2024, "fiscal_year": "2023-24", "value": 24.5, "unit": "percent", "source": "Pakistan Economic Survey (2023-24)", "status": "provisional"},
    "inflation_cpi_fy24_sbp_conflicting": {"indicator": "Headline CPI Inflation (FY24 Full-Year)", "year": 2024, "fiscal_year": "2023-24", "value": 23.4, "unit": "percent", "source": "SBP Annual Report FY24", "status": "revised_conflicting_with_jul_may_24.5"},
    "mpc_inflation_target_2025": {"indicator": "Medium-Term Inflation Target Band", "year": 2025, "period": "September 2025", "fiscal_year": "2025-26", "value": 6.0, "range": "5.0-7.0", "unit": "percent", "source": "Pakistan Economic Survey (2023-24), Page 1, 11", "status": "projected"},

    "gdp_growth_fy20": {"indicator": "Real GDP Growth Rate", "year": 2020, "fiscal_year": "2019-20", "value": -0.94, "unit": "percent", "source": "Pakistan Economic Survey / NAC", "status": "verified"},
    "gdp_growth_fy21": {"indicator": "Real GDP Growth Rate", "year": 2021, "fiscal_year": "2020-21", "value": 5.77, "unit": "percent", "source": "Pakistan Economic Survey / NAC", "status": "verified"},
    "gdp_growth_fy22": {"indicator": "Real GDP Growth Rate", "year": 2022, "fiscal_year": "2021-22", "value": 6.17, "unit": "percent", "source": "Pakistan Economic Survey / NAC", "status": "verified"},
    "gdp_growth_fy23": {"indicator": "Real GDP Growth Rate", "year": 2023, "fiscal_year": "2022-23", "value": -0.21, "unit": "percent", "source": "Pakistan Economic Survey (2023-24)", "status": "verified"},
    "gdp_growth_fy24": {"indicator": "Real GDP Growth Rate", "year": 2024, "fiscal_year": "2023-24", "value": 2.38, "unit": "percent", "source": "Pakistan Economic Survey (2023-24), Page 1", "status": "provisional"},
    "gdp_growth_fy24_revised_conflict": {"indicator": "Real GDP Growth Rate (Revised NAC)", "year": 2024, "fiscal_year": "2023-24", "value": 2.52, "unit": "percent", "source": "National Accounts Committee Revised Estimate", "status": "revised_conflicting_with_2.38"},
    "gdp_growth_fy25_target": {"indicator": "Real GDP Growth Target", "year": 2025, "fiscal_year": "2024-25", "value": 3.6, "unit": "percent", "source": "Annual Plan / Federal Budget FY25", "status": "projected"},

    "unemployment_fy20": {"indicator": "Unemployment Rate", "year": 2020, "fiscal_year": "2019-20", "value": 6.5, "unit": "percent", "source": "PBS Labour Force Survey", "status": "verified"},
    "unemployment_fy21": {"indicator": "Unemployment Rate", "year": 2021, "fiscal_year": "2020-21", "value": 6.3, "unit": "percent", "source": "PBS Labour Force Survey 2020-21", "status": "verified"},
    "unemployment_fy23": {"indicator": "Unemployment Rate", "year": 2023, "fiscal_year": "2022-23", "value": 8.5, "unit": "percent", "source": "IMF WEO / PES Estimates", "status": "estimate"},
    "unemployment_fy24": {"indicator": "Unemployment Rate", "year": 2024, "fiscal_year": "2023-24", "value": 8.0, "unit": "percent", "source": "IMF WEO Estimate", "status": "estimate"},

    "debt_gdp_fy20": {"indicator": "Public Debt (% of GDP)", "year": 2020, "fiscal_year": "2019-20", "value": 76.6, "unit": "percent_of_gdp", "source": "Ministry of Finance Fiscal Policy Statement", "status": "verified"},
    "debt_gdp_fy22": {"indicator": "Public Debt (% of GDP)", "year": 2022, "fiscal_year": "2021-22", "value": 73.9, "unit": "percent_of_gdp", "source": "Ministry of Finance", "status": "verified"},
    "debt_gdp_fy23": {"indicator": "Public Debt (% of GDP)", "year": 2023, "fiscal_year": "2022-23", "value": 74.8, "unit": "percent_of_gdp", "source": "Ministry of Finance", "status": "verified"},
    "debt_gdp_fy24": {"indicator": "Public Debt (% of GDP)", "year": 2024, "fiscal_year": "2023-24", "value": 67.2, "unit": "percent_of_gdp", "source": "Pakistan Economic Survey / MoF Debt Bulletin", "status": "provisional"},
    "debt_gdp_fy25_proj": {"indicator": "Public Debt (% of GDP)", "year": 2025, "fiscal_year": "2024-25", "value": 66.0, "unit": "percent_of_gdp", "source": "IMF EFF Projection", "status": "projected"},

    "sbp_policy_rate_fy24": {"indicator": "SBP Benchmark Policy Rate", "year": 2024, "period": "Jul 2023 - Apr 2024", "fiscal_year": "2023-24", "value": 22.0, "unit": "percent", "source": "Pakistan Economic Survey (2023-24), Page 2, 9", "status": "verified"},
}


class SearchDocumentsInput(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(default=5, ge=1, le=15)
    fiscal_year: Optional[str] = Field(default=None, max_length=20)
    source: Optional[str] = Field(default=None, max_length=100)


class RetrievePdfInput(BaseModel):
    page_number: int = Field(..., ge=1, le=500)
    source: Optional[str] = Field(default=None, max_length=120)


class ExtractTablesInput(BaseModel):
    page_number: int = Field(..., ge=1, le=500)
    topic: Optional[str] = Field(default=None, max_length=120)


class SearchIndicatorsInput(BaseModel):
    indicator: str = Field(..., min_length=2, max_length=120)
    start_year: Optional[int] = Field(default=None, ge=2000, le=2030)
    end_year: Optional[int] = Field(default=None, ge=2000, le=2030)


class CalculateStatisticsInput(BaseModel):
    operation: str = Field(..., pattern="^(mean|min|max|delta|pct_change|cagr)$")
    values: List[float] = Field(..., min_length=1, max_length=100)


class CompareDatasetsInput(BaseModel):
    indicator: str = Field(..., min_length=2, max_length=120)
    year_a: int = Field(..., ge=2000, le=2030)
    year_b: int = Field(..., ge=2000, le=2030)


class VerifyCitationsInput(BaseModel):
    report_text: str = Field(..., min_length=10)
    documents: List[Dict[str, Any]] = Field(default_factory=list)


def _ok(data: Any) -> Dict[str, Any]:
    return {"success": True, "data": data, "error": None}


def _err(code: str, message: str) -> Dict[str, Any]:
    return {"success": False, "data": None, "error": {"code": code, "message": message}}


class BackendToolRegistry:
    """
    Enterprise backend-controlled tool execution layer:
    - Pydantic input validation & structured {success, data, error} output
    - RBAC & Agent-level permission enforcement
    - External document sanitization against prompt injection
    - Idempotency cache & fault-injection hooks for reliability tests
    """

    def __init__(self, retriever: Optional[PolicyRetriever] = None, memory: Optional[LongTermMemory] = None):
        self.retriever = retriever or PolicyRetriever()
        self.memory = memory or LongTermMemory()
        self._idempotency_cache: Dict[str, Dict[str, Any]] = {}
        self.simulate_db_unavailable: bool = False
        self.simulate_search_error: bool = False
        self.simulate_empty_retrieval: bool = False

    def _load_chunks(self) -> List[Dict[str, Any]]:
        chunks_file = Path("backend/data/processed/chunks.json")
        if not chunks_file.exists():
            return []
        with open(chunks_file, "r", encoding="utf-8") as f:
            return json.load(f)

    @traceable(name="tool.search_documents", run_type="tool")
    def search_documents(
        self, query: str, top_k: int = 5, fiscal_year: Optional[str] = None, source: Optional[str] = None
    ) -> Dict[str, Any]:
        try:
            validated = SearchDocumentsInput(
                query=query.strip() if isinstance(query, str) else "",
                top_k=top_k,
                fiscal_year=fiscal_year,
                source=source,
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
                    source=validated.source,
                )
                if not hits:
                    return _err("NO_RESULTS", f"No official document chunks matched query: '{validated.query}'")
                for h in hits:
                    h["content"] = sanitize_external_content(h.get("content", ""))
                return _ok({"query": validated.query, "count": len(hits), "documents": hits})
            except Exception as e:
                last_err = e
                if attempt == 0:
                    time.sleep(0.3)

        return _err("RETRIEVAL_ERROR", f"Document retrieval failed after retries: {last_err}")

    @traceable(name="tool.retrieve_pdf_document", run_type="tool")
    def retrieve_pdf_document(self, page_number: int, source: Optional[str] = None) -> Dict[str, Any]:
        try:
            validated = RetrievePdfInput(page_number=page_number, source=source)
        except ValidationError as ve:
            return _err("INVALID_INPUT", f"Invalid PDF request: {ve.errors()[0]['msg']}")

        chunks = self._load_chunks()
        matched = []
        for c in chunks:
            meta = c.get("metadata", {})
            if str(meta.get("page_number")) == str(validated.page_number):
                if validated.source and validated.source.lower() not in meta.get("source", "").lower():
                    continue
                matched.append({
                    "chunk_id": c["id"],
                    "source": meta.get("source"),
                    "fiscal_year": meta.get("fiscal_year"),
                    "page_number": meta.get("page_number"),
                    "content": sanitize_external_content(c.get("content", "")),
                })

        if not matched:
            return _err("NO_RESULTS", f"No PDF chunks found for page {validated.page_number}.")
        return _ok({"page_number": validated.page_number, "count": len(matched), "chunks": matched})

    @traceable(name="tool.extract_tables_from_document", run_type="tool")
    def extract_tables_from_document(self, page_number: int, topic: Optional[str] = None) -> Dict[str, Any]:
        try:
            validated = ExtractTablesInput(page_number=page_number, topic=topic)
        except ValidationError as ve:
            return _err("INVALID_INPUT", f"Invalid table extraction input: {ve.errors()[0]['msg']}")

        pdf_res = self.retrieve_pdf_document(page_number=validated.page_number)
        if not pdf_res["success"]:
            return pdf_res

        extracted_rows = []
        num_pattern = re.compile(r"([A-Za-z][A-Za-z0-9\s/\-\(\)]{2,40})[:\s]+(-?\d+(?:\.\d+)?)\s*(%|percent)?")
        for chunk in pdf_res["data"]["chunks"]:
            for line in chunk["content"].splitlines():
                for m in num_pattern.finditer(line):
                    label = m.group(1).strip()
                    if validated.topic and validated.topic.lower() not in line.lower():
                        continue
                    extracted_rows.append({
                        "label": label,
                        "value": float(m.group(2)),
                        "unit": "percent" if m.group(3) else "numeric",
                        "page_number": chunk["page_number"],
                        "source": chunk["source"],
                    })

        return _ok({"page_number": validated.page_number, "rows_extracted": len(extracted_rows), "rows": extracted_rows[:25]})

    @traceable(name="tool.search_economic_indicators", run_type="tool")
    def search_economic_indicators(
        self, indicator: str, start_year: Optional[int] = None, end_year: Optional[int] = None
    ) -> Dict[str, Any]:
        try:
            validated = SearchIndicatorsInput(indicator=indicator.strip() if isinstance(indicator, str) else "", start_year=start_year, end_year=end_year)
        except ValidationError as ve:
            return _err("INVALID_INPUT", f"Invalid indicator query: {ve.errors()[0]['msg']}")

        if self.simulate_db_unavailable:
            return _err("DATABASE_UNAVAILABLE", "Economic database is unavailable")

        q_tokens = set(validated.indicator.lower().replace("-", " ").split())
        matches = []
        for key, rec in VERIFIED_ECONOMIC_INDICATORS.items():
            haystack = f"{key} {rec['indicator']} {rec.get('period', '')} {rec['fiscal_year']}".lower()
            if any(tok in haystack for tok in q_tokens if len(tok) >= 2):
                yr = rec.get("year")
                if validated.start_year and yr and yr < validated.start_year:
                    continue
                if validated.end_year and yr and yr > validated.end_year:
                    continue
                matches.append(rec)

        if not matches:
            return _err("NO_DATA_FOUND", f"No indicator data found for '{validated.indicator}'.")

        matches.sort(key=lambda r: r.get("year", 0))
        conflicts = [m for m in matches if "conflict" in str(m.get("status", "")).lower()]
        return _ok({
            "indicator_query": validated.indicator,
            "count": len(matches),
            "has_conflicts": len(conflicts) > 0,
            "records": matches,
        })

    def retrieve_economic_data(self, indicator: str, year: Optional[str] = None) -> Dict[str, Any]:
        yr_int = int(year) if year and year.isdigit() else None
        return self.search_economic_indicators(indicator=indicator, start_year=yr_int, end_year=yr_int)

    @traceable(name="tool.calculate_economic_changes", run_type="tool")
    def calculate_statistics(self, operation: str, values: List[float]) -> Dict[str, Any]:
        try:
            validated = CalculateStatisticsInput(operation=operation, values=values)
        except ValidationError as ve:
            return _err("INVALID_INPUT", f"Invalid calculation input: {ve.errors()[0]['msg']}")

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
        elif op == "cagr":
            if len(nums) < 2 or nums[0] <= 0 or nums[-1] <= 0:
                return _err("INVALID_CAGR_INPUT", "CAGR requires >=2 positive values.")
            periods = len(nums) - 1
            result = round(((nums[-1] / nums[0]) ** (1.0 / periods) - 1.0) * 100.0, 4)
        else:
            return _err("INVALID_OPERATION", f"Unsupported operation: {op}")

        return _ok({"operation": op, "values": nums, "result": result})

    @traceable(name="tool.compare_historical_datasets", run_type="tool")
    def compare_historical_datasets(self, indicator: str, year_a: int, year_b: int) -> Dict[str, Any]:
        try:
            validated = CompareDatasetsInput(indicator=indicator, year_a=year_a, year_b=year_b)
        except ValidationError as ve:
            return _err("INVALID_INPUT", f"Invalid comparison input: {ve.errors()[0]['msg']}")

        res = self.search_economic_indicators(indicator=validated.indicator, start_year=min(year_a, year_b), end_year=max(year_a, year_b))
        if not res["success"]:
            return res

        recs = res["data"]["records"]
        rec_a = next((r for r in recs if r.get("year") == year_a), None)
        rec_b = next((r for r in recs if r.get("year") == year_b), None)
        if not rec_a or not rec_b:
            return _err("MISSING_YEAR", f"Could not find both {year_a} and {year_b} for '{validated.indicator}'.")

        val_a, val_b = float(rec_a["value"]), float(rec_b["value"])
        delta = round(val_b - val_a, 4)
        pct = round(((val_b - val_a) / abs(val_a)) * 100.0, 2) if val_a != 0 else None
        return _ok({
            "indicator": rec_a["indicator"],
            "year_a": {"year": year_a, "value": val_a, "source": rec_a["source"]},
            "year_b": {"year": year_b, "value": val_b, "source": rec_b["source"]},
            "delta": delta,
            "pct_change": pct,
        })

    @traceable(name="tool.verify_citations", run_type="tool")
    def verify_citations(self, report_text: str, documents: List[Dict[str, Any]]) -> Dict[str, Any]:
        try:
            validated = VerifyCitationsInput(report_text=report_text, documents=documents)
        except ValidationError as ve:
            return _err("INVALID_INPUT", f"Invalid citation verification input: {ve.errors()[0]['msg']}")

        valid_pages = {str(d.get("page_number")) for d in validated.documents if d.get("page_number") is not None}
        cited_pages = re.findall(r"(?:Page|p\.)\s*(\d+)", validated.report_text, flags=re.IGNORECASE)
        invalid_citations = [p for p in cited_pages if valid_pages and p not in valid_pages]

        return _ok({
            "total_citations_found": len(cited_pages),
            "valid_source_pages": sorted(valid_pages),
            "invalid_citations": sorted(set(invalid_citations)),
            "citations_verified": len(invalid_citations) == 0,
        })

    @traceable(name="tool.search_previous_research", run_type="tool")
    def search_previous_research(self, user_id: str, keyword: str = "") -> Dict[str, Any]:
        if self.simulate_db_unavailable:
            return _err("DATABASE_UNAVAILABLE", "PostgreSQL memory database is unavailable.")
        rows = self.memory.search_previous_research(user_id=user_id, keyword=keyword, limit=5)
        return _ok({"user_id": user_id, "count": len(rows), "findings": rows})

    def execute(
        self,
        tool_name: str,
        args: Dict[str, Any],
        agent_name: str = "admin",
        user_role: str = "analyst",
        idempotency_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Backend-enforced permission check, idempotency, and dispatch."""
        allowed, reason = authorize_tool_call(agent_name=agent_name, tool_name=tool_name, user_role=user_role)
        if not allowed:
            return _err("UNAUTHORIZED_TOOL_ACCESS", reason or "Permission denied.")

        if idempotency_key and idempotency_key in self._idempotency_cache:
            return self._idempotency_cache[idempotency_key]

        dispatch = {
            "search_documents": lambda a: self.search_documents(a.get("query", ""), a.get("top_k", 5), a.get("fiscal_year"), a.get("source")),
            "search_government_reports": lambda a: self.search_documents(a.get("query", ""), a.get("top_k", 5), a.get("fiscal_year"), a.get("source")),
            "retrieve_pdf_document": lambda a: self.retrieve_pdf_document(a.get("page_number", 1), a.get("source")),
            "extract_tables_from_document": lambda a: self.extract_tables_from_document(a.get("page_number", 1), a.get("topic")),
            "search_economic_indicators": lambda a: self.search_economic_indicators(a.get("indicator", ""), a.get("start_year"), a.get("end_year")),
            "retrieve_economic_data": lambda a: self.retrieve_economic_data(a.get("indicator", ""), a.get("year")),
            "calculate_statistics": lambda a: self.calculate_statistics(a.get("operation", ""), a.get("values", [])),
            "calculate_economic_changes": lambda a: self.calculate_statistics(a.get("operation", ""), a.get("values", [])),
            "compare_historical_datasets": lambda a: self.compare_historical_datasets(a.get("indicator", ""), a.get("year_a", 2020), a.get("year_b", 2024)),
            "verify_citations": lambda a: self.verify_citations(a.get("report_text", ""), a.get("documents", [])),
            "search_previous_research": lambda a: self.search_previous_research(a.get("user_id", "analyst_qazi_01"), a.get("keyword", "")),
        }

        fn = dispatch.get(tool_name)
        if not fn:
            return _err("UNKNOWN_TOOL", f"Tool '{tool_name}' is not registered on the backend.")

        res = fn(args)
        if idempotency_key and res.get("success"):
            self._idempotency_cache[idempotency_key] = res
        return res
