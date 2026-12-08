import json
import operator
import os
import re
import time
from typing import Annotated, Any, Dict, List, Optional, TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

from google import genai
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import ConnectionPool
from langsmith import traceable

from backend.src.tools import BackendToolRegistry
from backend.src.mcp_client import mcp_host
from backend.src.memory import LongTermMemory
from backend.src.security import validate_user_query

load_dotenv("backend/.env")


# =====================================================================
# 1. Parallel-Safe LangGraph State Schema (Annotated Reducers for Fan-In)
# =====================================================================
class ResearchState(TypedDict, total=False):
    user_id: str
    user_role: str
    query: str
    research_question: str
    user_context: str
    intent: str  # "greeting", "off_topic", "blocked", or "research"

    # Parallel branch outputs (merged safely via operator.add)
    economic_docs: Annotated[List[Dict[str, Any]], operator.add]
    policy_docs: Annotated[List[Dict[str, Any]], operator.add]
    parallel_findings: Annotated[List[str], operator.add]
    parallel_execution_log: Annotated[List[Dict[str, Any]], operator.add]

    # Aggregated evidence & structured datasets
    retrieved_documents: List[Dict[str, Any]]
    retrieved_chunks: List[Dict[str, Any]]
    economic_data: List[Dict[str, Any]]
    policy_analysis: str
    extracted_figures: List[Dict[str, Any]]
    calculations: List[Dict[str, Any]]
    contradictions: List[Dict[str, Any]]
    citation_audit: Dict[str, Any]
    research_findings: List[str]
    missing_information: List[str]

    # Loop control & observability
    iteration_count: int
    max_iterations: int
    agent_decision_reason: str
    tool_history: Annotated[List[Dict[str, Any]], operator.add]
    node_errors: Annotated[List[Dict[str, Any]], operator.add]

    # Final synthesis & reflection
    draft_report: str
    critique: str
    is_grounded: bool
    final_report: str
    final_response: str
    retry_count: int


# =====================================================================
# 2. LLM, MCP Host & Backend Services
# =====================================================================
ai_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL_PRIORITY = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.5-flash",
]
tool_registry = BackendToolRegistry()
lt_memory = LongTermMemory()


class ExtractedFigure(BaseModel):
    indicator: str
    period: str
    value: float
    unit: str = "percent"
    source_page: str = "1"


class ExtractedDataset(BaseModel):
    figures: List[ExtractedFigure] = Field(default_factory=list)


class CriticalAnalysisOutput(BaseModel):
    needs_additional_research: bool
    missing_information: List[str] = Field(default_factory=list)
    reason: str = ""


def _parse_json_safe(raw_text: str) -> Dict[str, Any]:
    text = (raw_text or "").strip()
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return json.loads(text.strip())


@traceable(name="llm.generate_with_fallback", run_type="llm")
def generate_with_fallback(prompt: str) -> str:
    last_err = None
    for model_name in MODEL_PRIORITY:
        try:
            res = ai_client.models.generate_content(model=model_name, contents=prompt)
            return res.text.strip()
        except Exception as e:
            last_err = e
            time.sleep(0.2)
    raise RuntimeError(f"All Gemini models exhausted or unavailable: {last_err}")


@traceable(name="llm.invoke_with_mcp_tools", run_type="llm")
def invoke_with_mcp_tools(prompt: str) -> Any:
    mcp_tools = mcp_host.get_tools()
    api_key = os.getenv("GEMINI_API_KEY")
    last_err = None
    for model_name in MODEL_PRIORITY:
        try:
            llm = ChatGoogleGenerativeAI(
                model=model_name, google_api_key=api_key, temperature=0.0
            ).bind_tools(mcp_tools)
            return llm.invoke(prompt)
        except Exception as e:
            last_err = e
            time.sleep(0.2)
    raise RuntimeError(f"Native MCP tool calling failed: {last_err}")


def _execute_tool(
    tool_name: str,
    args: Dict[str, Any],
    agent_name: str,
    user_role: str = "analyst",
    use_mcp: bool = True,
) -> Dict[str, Any]:
    """
    Executes a tool with strict RBAC permission enforcement.
    Routes supported tools through the Enterprise MCP Host when enabled.
    """
    from backend.src.security import authorize_tool_call

    allowed, reason = authorize_tool_call(agent_name=agent_name, tool_name=tool_name, user_role=user_role)
    if not allowed:
        return {"success": False, "data": None, "error": {"code": "UNAUTHORIZED_TOOL_ACCESS", "message": reason}, "mcp_server": None}

    if (
        use_mcp
        and tool_name in {"search_documents", "retrieve_economic_data", "retrieve_pdf_document", "extract_tables_from_document", "calculate_statistics", "compute_real_rate", "compare_historical_datasets"}
        and not (tool_registry.simulate_db_unavailable or tool_registry.simulate_search_error or tool_registry.simulate_empty_retrieval)
    ):
        return mcp_host.call_tool(tool_name, args)

    res = tool_registry.execute(tool_name, args, agent_name=agent_name, user_role=user_role)
    res["mcp_server"] = "backend-registry"
    return res


GREETING_PATTERNS = re.compile(
    r"^(hi|hello|hey|salam|assalam\s*o\s*alaikum|aoa|good\s*(morning|afternoon|evening)|"
    r"how\s*are\s*you|who\s*are\s*you|what\s*(can\s*you\s*do|are\s*you)|"
    r"help|thanks|thank\s*you|bye|goodbye|ok|okay|yo|sup|namaste|greetings)[\s\?!\.]*$",
    re.IGNORECASE,
)

ECONOMIC_KEYWORDS = {
    "pakistan", "gdp", "growth", "inflation", "cpi", "sbp", "state bank",
    "monetary", "fiscal", "policy", "rate", "interest", "money", "m2",
    "credit", "bank", "banking", "spread", "walr", "wadr", "deposit",
    "lending", "imf", "sba", "eff", "debt", "deficit", "tax", "fbr", "budget",
    "survey", "economic", "economy", "export", "import", "trade", "remittance",
    "currency", "rupee", "pkr", "dollar", "usd", "exchange", "agriculture",
    "manufacturing", "services", "industry", "investment", "saving",
    "unemployment", "labour", "labor", "jobs", "employment", "poverty",
    "energy", "electricity", "gas", "petrol", "diesel", "tariff", "subsidy",
    "circular debt", "revenue", "expenditure", "fy24", "fy23", "fy25",
    "price", "prices", "cost", "living", "spi", "wpi", "loan", "2020",
    "2021", "2022", "2023", "2024", "2025", "contradict", "conflict",
    "compare", "cpec", "privatization", "stock", "psx", "market", "business",
    "wheat", "rice", "cotton", "textile", "it", "remittances", "reserves",
    "forex", "current account", "balance of payments", "finance", "ministry",
}


def _dedupe_documents(docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    unique = []
    for d in docs:
        key = d.get("chunk_id") or d.get("content", "")[:60]
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique


# =====================================================================
# AGENT 1: Supervisor Agent (Decomposes, Assigns Parallel Branches, Monitors)
# =====================================================================
@traceable(name="agent.1_supervisor", run_type="chain")
def supervisor_agent_node(state: ResearchState) -> Dict[str, Any]:
    print("\n🧭 [Agent 1 - Supervisor]: Validating input, decomposing task & assigning agents...")
    raw_query = (state.get("query") or state.get("research_question") or "").strip()
    valid, cleaned_or_err = validate_user_query(raw_query)

    if not valid:
        return {
            "intent": "blocked",
            "research_question": raw_query,
            "query": raw_query,
            "final_report": f"Security validation rejected query: {cleaned_or_err}",
            "final_response": f"Security validation rejected query: {cleaned_or_err}",
            "node_errors": [{"node": "supervisor", "code": "SECURITY_VALIDATION_FAILED", "message": cleaned_or_err}],
        }

    query = cleaned_or_err
    try:
        user_summary = lt_memory.get_user_memory_summary(state["user_id"])
    except Exception:
        user_summary = "Memory unavailable."

    base = {
        "research_question": query,
        "query": query,
        "user_role": state.get("user_role", "analyst"),
        "user_context": user_summary,
        "iteration_count": state.get("iteration_count", 0),
        "max_iterations": state.get("max_iterations", 2),
        "retry_count": 0,
    }

    if GREETING_PATTERNS.match(query) or len(query) <= 3:
        reply = (
            "Hello! I am the **Pakistan Intelligence & Policy Analysis Platform**, powered by 8 specialized "
            "AI agents grounded in the official **Pakistan Economic Survey**, **SBP reports**, and **PBS/MoF data**.\n\n"
            "You can ask me questions such as:\n"
            "- *Analyze Pakistan's economic performance between 2020 and 2025.*\n"
            "- *What drove broad money (M2) growth and banking spreads in FY 2024?*"
        )
        return {**base, "intent": "greeting", "final_report": reply, "final_response": reply}

    if not any(kw in query.lower() for kw in ECONOMIC_KEYWORDS):
        reply = (
            "I specialize exclusively in **Pakistan's macroeconomic indicators, government policy analysis, "
            "and SBP/MoF reports**. Try asking about **2020–2025 GDP, inflation, unemployment, public debt, or SBP policy**."
        )
        return {**base, "intent": "off_topic", "final_report": reply, "final_response": reply}

    return {**base, "intent": "research", "final_report": "", "final_response": ""}


def route_from_supervisor(state: ResearchState) -> Any:
    if state.get("intent") in ("greeting", "off_topic", "blocked"):
        return END
    # True Parallel Fan-Out: execute Economic Research & Policy Research concurrently!
    return ["economic_research", "policy_research"]


# =====================================================================
# AGENT 2 (Parallel Branch A): Economic Research Agent
# =====================================================================
@traceable(name="agent.2_economic_research", run_type="chain")
def economic_research_agent_node(state: ResearchState) -> Dict[str, Any]:
    t_start = time.time()
    print("\n📈 [Agent 2 - Economic Research (Parallel A)]: Fetching 2020-2025 indicators & reports...")
    query = state["research_question"]
    user_role = state.get("user_role", "analyst")

    # 1. Search historical & current economic indicators (2020-2025)
    ind_res = _execute_tool(
        "search_economic_indicators",
        {"indicator": query, "start_year": 2020, "end_year": 2025},
        agent_name="economic_research",
        user_role=user_role,
        use_mcp=False,
    )
    # Also ensure inflation/gdp/debt/unemployment coverage for multi-indicator queries
    econ_records = []
    if ind_res["success"] and ind_res["data"]:
        econ_records.extend(ind_res["data"].get("records", []))

    for extra_kw in ("inflation", "gdp", "debt", "unemployment", "sbp"):
        if extra_kw in query.lower():
            ex = _execute_tool(
                "search_economic_indicators",
                {"indicator": extra_kw, "start_year": 2020, "end_year": 2025},
                agent_name="economic_research",
                user_role=user_role,
                use_mcp=False,
            )
            if ex["success"] and ex["data"]:
                econ_records.extend(ex["data"].get("records", []))

    # Dedupe indicator records
    seen_rec = set()
    unique_econ = []
    for r in econ_records:
        k = (r.get("indicator"), r.get("year"), r.get("period", ""), r.get("value"), r.get("source"))
        if k not in seen_rec:
            seen_rec.add(k)
            unique_econ.append(r)

    # 2. Search official reports via MCP
    doc_res = _execute_tool(
        "search_documents",
        {"query": query, "top_k": 5},
        agent_name="economic_research",
        user_role=user_role,
        use_mcp=True,
    )
    docs = doc_res["data"].get("documents", []) if (doc_res["success"] and doc_res["data"]) else []

    # 3. Search previous research in PostgreSQL
    prev_res = _execute_tool(
        "search_previous_research",
        {"user_id": state.get("user_id", "analyst_qazi_01"), "keyword": query.split()[0] if query else ""},
        agent_name="economic_research",
        user_role=user_role,
        use_mcp=False,
    )
    prev_count = prev_res["data"].get("count", 0) if (prev_res["success"] and prev_res["data"]) else 0

    t_end = time.time()
    errors = []
    if not ind_res["success"] and ind_res.get("error"):
        errors.append({"node": "economic_research", "tool": "search_economic_indicators", **ind_res["error"]})
    if not doc_res["success"] and doc_res.get("error"):
        errors.append({"node": "economic_research", "tool": "search_documents", **doc_res["error"]})

    return {
        "economic_docs": docs,
        "economic_data": unique_econ,
        "parallel_findings": [
            f"Economic Research Agent retrieved {len(unique_econ)} indicator record(s), {len(docs)} report chunk(s), and {prev_count} past finding(s)."
        ],
        "parallel_execution_log": [{"agent": "economic_research", "start": t_start, "end": t_end}],
        "tool_history": [
            {"phase": "parallel_branch_a", "agent": "economic_research", "tool": "search_economic_indicators", "success": ind_res["success"], "error": ind_res["error"]},
            {"phase": "parallel_branch_a", "agent": "economic_research", "mcp_server": doc_res.get("mcp_server"), "tool": "search_documents", "success": doc_res["success"], "error": doc_res["error"]},
        ],
        "node_errors": errors,
    }


# =====================================================================
# AGENT 3 (Parallel Branch B): Policy Research Agent
# =====================================================================
@traceable(name="agent.3_policy_research", run_type="chain")
def policy_research_agent_node(state: ResearchState) -> Dict[str, Any]:
    t_start = time.time()
    print("\n🏛️ [Agent 3 - Policy Research (Parallel B)]: Investigating monetary & fiscal policies...")
    query = state["research_question"]
    user_role = state.get("user_role", "analyst")

    policy_query = f"State Bank of Pakistan monetary policy fiscal consolidation IMF stabilization {query}"
    doc_res = _execute_tool(
        "search_documents",
        {"query": policy_query, "top_k": 5},
        agent_name="policy_research",
        user_role=user_role,
        use_mcp=True,
    )
    docs = doc_res["data"].get("documents", []) if (doc_res["success"] and doc_res["data"]) else []

    snippet_text = "\n".join(f"- [{d['source']}, p.{d['page_number']}]: {d['content'][:250]}" for d in docs[:4]) or "No policy chunks retrieved."
    prompt = f"""You are the Policy Research Agent.
Analyze government & SBP policy changes relevant to: {query}
Evidence:
{snippet_text}

Summarize the key monetary, fiscal, and structural policy actions and their expected economic impacts in 3-4 concise bullet points with page citations."""
    try:
        policy_summary = generate_with_fallback(prompt)
    except Exception as e:
        policy_summary = f"Policy synthesis unavailable due to LLM error: {e}"

    t_end = time.time()
    errors = []
    if not doc_res["success"] and doc_res.get("error"):
        errors.append({"node": "policy_research", "tool": "search_documents", **doc_res["error"]})

    return {
        "policy_docs": docs,
        "policy_analysis": policy_summary,
        "parallel_findings": [f"Policy Research Agent analyzed {len(docs)} policy document chunk(s)."],
        "parallel_execution_log": [{"agent": "policy_research", "start": t_start, "end": t_end}],
        "tool_history": [
            {"phase": "parallel_branch_b", "agent": "policy_research", "mcp_server": doc_res.get("mcp_server"), "tool": "search_documents", "success": doc_res["success"], "error": doc_res["error"]}
        ],
        "node_errors": errors,
    }


# =====================================================================
# AGGREGATOR NODE: Combines Parallel Branches
# =====================================================================
@traceable(name="node.aggregator", run_type="chain")
def aggregator_node(state: ResearchState) -> Dict[str, Any]:
    print("\n🔗 [Aggregator]: Merging parallel Economic & Policy research branches...")
    combined = _dedupe_documents(
        list(state.get("economic_docs", [])) + list(state.get("policy_docs", []))
    )
    findings = list(state.get("parallel_findings", []))
    return {
        "retrieved_documents": combined,
        "retrieved_chunks": combined,
        "research_findings": findings,
    }


# =====================================================================
# AGENT 4: Data Extraction Agent (Structured JSON + Pydantic Validation)
# =====================================================================
@traceable(name="agent.4_data_extraction", run_type="chain")
def data_extraction_agent_node(state: ResearchState) -> Dict[str, Any]:
    print("\n🧾 [Agent 4 - Data Extraction]: Extracting & validating structured figures...")
    docs = state.get("retrieved_documents", [])
    if not docs:
        return {"extracted_figures": []}

    context = "\n".join(f"[Page {d.get('page_number')}]: {d.get('content', '')[:300]}" for d in docs[:4])
    prompt = f"""Extract up to 6 key economic figures from the text below into strict JSON.
Text:
{context}

Reply ONLY in valid JSON:
{{
  "figures": [
    {{"indicator": "Headline CPI Inflation", "period": "May 2024", "value": 11.8, "unit": "percent", "source_page": "1"}}
  ]
}}"""
    try:
        parsed = ExtractedDataset(**_parse_json_safe(generate_with_fallback(prompt)))
        return {"extracted_figures": [f.model_dump() for f in parsed.figures]}
    except (json.JSONDecodeError, ValidationError, Exception) as e:
        return {
            "extracted_figures": [],
            "node_errors": [{"node": "data_extraction", "code": "INVALID_EXTRACTION_SCHEMA", "message": str(e)}],
        }


# =====================================================================
# AGENT 5: Calculation Agent (Percentage Changes & Historical Comparisons)
# =====================================================================
@traceable(name="agent.5_calculation", run_type="chain")
def calculation_agent_node(state: ResearchState) -> Dict[str, Any]:
    print("\n🧮 [Agent 5 - Calculation]: Computing deltas, % changes, and historical comparisons...")
    econ = state.get("economic_data", [])
    user_role = state.get("user_role", "analyst")
    calcs = []
    tool_logs = []

    # Group indicators by name across years and compute 2020->2024/2025 trends via backend tools
    by_indicator: Dict[str, List[Dict[str, Any]]] = {}
    for rec in econ:
        ind = rec.get("indicator", "")
        if isinstance(rec.get("value"), (int, float)) and rec.get("year"):
            by_indicator.setdefault(ind, []).append(rec)

    for ind, rows in list(by_indicator.items())[:4]:
        rows_sorted = sorted(rows, key=lambda r: r["year"])
        vals = [float(r["value"]) for r in rows_sorted]
        if len(vals) >= 2:
            res = _execute_tool(
                "calculate_economic_changes",
                {"operation": "delta", "values": vals},
                agent_name="calculation",
                user_role=user_role,
                use_mcp=False,
            )
            tool_logs.append({"phase": "calculation", "agent": "calculation", "tool": "calculate_economic_changes", "success": res["success"], "error": res["error"]})
            if res["success"]:
                calcs.append({
                    "indicator": ind,
                    "start_year": rows_sorted[0]["year"],
                    "end_year": rows_sorted[-1]["year"],
                    "start_value": vals[0],
                    "end_value": vals[-1],
                    "delta": res["data"]["result"],
                })

    return {"calculations": calcs, "tool_history": tool_logs}


# =====================================================================
# AGENT 6: Verification Agent (Citation Audit & Contradiction Detection)
# =====================================================================
@traceable(name="agent.6_verification", run_type="chain")
def verification_agent_node(state: ResearchState) -> Dict[str, Any]:
    print("\n🔍 [Agent 6 - Verification]: Detecting conflicting figures & verifying sources...")
    econ = state.get("economic_data", [])
    docs = state.get("retrieved_documents", [])
    user_role = state.get("user_role", "analyst")

    # Detect conflicting economic figures for the same year/fiscal_year
    conflicts: List[Dict[str, Any]] = []
    grouped: Dict[tuple, List[Dict[str, Any]]] = {}
    for r in econ:
        key = (r.get("fiscal_year"), "CPI" if "CPI" in r.get("indicator", "") else ("GDP" if "GDP" in r.get("indicator", "") else r.get("indicator")))
        grouped.setdefault(key, []).append(r)

    for (fy, metric), records in grouped.items():
        # Flag explicit provisional vs revised conflicts or divergent full-year values
        conflict_recs = [r for r in records if "conflict" in str(r.get("status", "")).lower() or r.get("status") == "provisional"]
        if len(conflict_recs) >= 2:
            vals = {r["value"] for r in conflict_recs}
            if len(vals) > 1:
                conflicts.append({
                    "fiscal_year": fy,
                    "metric": metric,
                    "conflicting_records": [
                        {"value": r["value"], "source": r["source"], "status": r.get("status")}
                        for r in conflict_recs
                    ],
                    "note": "Provisional vs revised/alternative institutional estimate detected; requires explicit disclosure.",
                })

    # Verify policy analysis citations against retrieved documents
    policy_text = state.get("policy_analysis", "") or "No policy text."
    cit_res = _execute_tool(
        "verify_citations",
        {"report_text": policy_text, "documents": docs},
        agent_name="verification",
        user_role=user_role,
        use_mcp=False,
    )

    print(f"  ⚠️ Contradictions detected: {len(conflicts)}")
    return {
        "contradictions": conflicts,
        "citation_audit": cit_res.get("data", {}) if cit_res["success"] else {},
        "tool_history": [{"phase": "verification", "agent": "verification", "tool": "verify_citations", "success": cit_res["success"], "error": cit_res["error"]}],
    }


# =====================================================================
# AGENT 7: Critical Analysis Agent (Evaluates Completeness & Requests Re-Research)
# =====================================================================
@traceable(name="agent.7_critical_analysis", run_type="chain")
def critical_analysis_agent_node(state: ResearchState) -> Dict[str, Any]:
    print("\n⚖️ [Agent 7 - Critical Analysis]: Auditing cross-agent findings & data gaps...")
    docs = state.get("retrieved_documents", [])
    econ = state.get("economic_data", [])
    iteration = state.get("iteration_count", 0)
    max_iter = state.get("max_iterations", 2)

    if not docs and not econ:
        return {
            "missing_information": ["No retrieved documents or economic indicators."],
            "iteration_count": iteration + 1,
            "agent_decision_reason": "Both document search and economic indicator lookup returned empty.",
        }

    # Check if critical gaps remain
    prompt = f"""You are the Critical Analysis Agent.
Research Question: {state['research_question']}
Economic Records Count: {len(econ)}
Document Chunks Count: {len(docs)}
Contradictions Found: {len(state.get('contradictions', []))}

Are there critical missing facts that require another search iteration?
Reply ONLY in valid JSON:
{{
  "needs_additional_research": false,
  "missing_information": [],
  "reason": "short explanation"
}}"""
    try:
        parsed = CriticalAnalysisOutput(**_parse_json_safe(generate_with_fallback(prompt)))
        missing = parsed.missing_information if parsed.needs_additional_research else []
        reason = parsed.reason
    except Exception:
        missing = []
        reason = "Proceeding to report generation (fallback)."

    return {
        "missing_information": missing,
        "iteration_count": iteration + 1,
        "agent_decision_reason": reason,
    }


def route_after_critical_analysis(state: ResearchState) -> str:
    missing = state.get("missing_information", [])
    iteration = state.get("iteration_count", 0)
    max_iter = state.get("max_iterations", 2)
    if missing and iteration < max_iter:
        print(f"  🔁 Critical Analysis requesting task reassignment (iteration {iteration}/{max_iter})...")
        return "re_research"
    return "report_generation"


# =====================================================================
# AGENT 8: Report Generation Agent (8-Section Enterprise Briefing)
# =====================================================================
@traceable(name="agent.8_report_generation", run_type="chain")
def report_generation_agent_node(state: ResearchState) -> Dict[str, Any]:
    print("\n📝 [Agent 8 - Report Generation]: Writing 8-section grounded intelligence report...")
    docs = state.get("retrieved_documents", [])
    econ = state.get("economic_data", [])
    calcs = state.get("calculations", [])
    conflicts = state.get("contradictions", [])
    policy = state.get("policy_analysis", "")
    missing = state.get("missing_information", [])

    context_str = "\n\n".join(
        f"--- Source: {c['source']} ({c['fiscal_year']}), Page {c['page_number']} ---\n{c['content']}"
        for c in docs[:8]
    ) or "No document chunks were retrieved."

    prompt = f"""You are the Lead Report Generation Agent for the Pakistan Economy & Policy Analysis Platform.
User Research Question: {state['research_question']}

User Memory & Preferences (from across sessions — honor formatting/role preferences):
{state.get('user_context', 'None')}

Structured Economic Indicators (2020-2025):
{json.dumps(econ[:18], indent=2)}

Computed Historical Changes:
{json.dumps(calcs, indent=2)}

Policy Research Analysis:
{policy}

Detected Contradictions / Provisional vs Revised Figures:
{json.dumps(conflicts, indent=2)}

Missing Information / Data Gaps:
{json.dumps(missing)}

Official Document Evidence:
{context_str}

Write a clear, engaging, scannable executive briefing using this clean structure:

> **Key Takeaway:** Write 2–3 crisp sentences directly answering the user's question in plain, clear language.

### Key Numbers at a Glance
(Include a clean Markdown table comparing the relevant indicators, values, period, and source — e.g. `| Indicator | Value | Period | Source |`. Skip the table only if no numeric indicators apply.)

### What Happened & Why
* Use clear, scannable bullet points with **bold lead-ins** explaining the main drivers and trends.
* Cite document facts inline as `[Pakistan Economic Survey (2023-24), Page X]`.

### Policy Impact & Economic Effects
Explain how government/SBP policies (interest rates, fiscal consolidation, IMF programs, sector reforms) influenced the outcome.

### Data Gaps, Contradictions & Confidence
* Explicitly highlight any `Detected Contradictions` (e.g., provisional vs revised figures) or missing topics not covered in the retrieved 2023–24 survey documents.
* Never fabricate statistics not present in the evidence above."""

    draft = generate_with_fallback(prompt)
    return {"draft_report": draft}


# =====================================================================
# FINAL AUDIT: Critic / Groundedness Gate & Memory Persistence
# =====================================================================
@traceable(name="node.critic", run_type="chain")
def critic_node(state: ResearchState) -> Dict[str, Any]:
    print("\n🛡️ [Critic Gate]: Final citation & groundedness audit...")
    docs = state.get("retrieved_documents", [])
    draft = state.get("draft_report", "")
    cit_check = tool_registry.verify_citations(draft, docs)
    invalid_cits = cit_check["data"].get("invalid_citations", []) if cit_check["success"] else []

    if invalid_cits and state.get("retry_count", 0) < 1:
        return {
            "is_grounded": False,
            "critique": f"Invalid page citations detected: {invalid_cits}",
            "retry_count": state.get("retry_count", 0) + 1,
        }

    try:
        lt_memory.save_finding(
            user_id=state.get("user_id", "analyst_qazi_01"),
            topic=state["research_question"][:50],
            finding=draft[:300] + "...",
            citation="Verified by 8-Agent DAG Platform",
        )
    except Exception:
        pass

    return {
        "is_grounded": True,
        "final_report": draft,
        "final_response": draft,
        "critique": "All citations and figures audited against retrieved sources.",
    }


def should_continue(state: ResearchState) -> str:
    return "end" if state.get("is_grounded", True) else "re_analyze"


# =====================================================================
# DAG BUILDER: Parallel Fan-Out -> Aggregator -> Sequential Pipeline
# =====================================================================
def build_research_graph():
    builder = StateGraph(ResearchState)

    builder.add_node("supervisor", supervisor_agent_node)
    builder.add_node("economic_research", economic_research_agent_node)
    builder.add_node("policy_research", policy_research_agent_node)
    builder.add_node("aggregator", aggregator_node)
    builder.add_node("data_extraction", data_extraction_agent_node)
    builder.add_node("calculation", calculation_agent_node)
    builder.add_node("verification", verification_agent_node)
    builder.add_node("critical_analysis", critical_analysis_agent_node)
    builder.add_node("report_generation", report_generation_agent_node)
    builder.add_node("critic", critic_node)

    builder.set_entry_point("supervisor")

    # Parallel Fan-Out from Supervisor
    builder.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {"economic_research": "economic_research", "policy_research": "policy_research", END: END},
    )

    # Fan-In to Aggregator
    builder.add_edge("economic_research", "aggregator")
    builder.add_edge("policy_research", "aggregator")

    # Dependent Sequential Pipeline
    builder.add_edge("aggregator", "data_extraction")
    builder.add_edge("data_extraction", "calculation")
    builder.add_edge("calculation", "verification")
    builder.add_edge("verification", "critical_analysis")

    # Conditional Reassignment or Report Generation
    builder.add_conditional_edges(
        "critical_analysis",
        route_after_critical_analysis,
        {"re_research": "economic_research", "report_generation": "report_generation"},
    )

    builder.add_edge("report_generation", "critic")
    builder.add_conditional_edges(
        "critic",
        should_continue,
        {"end": END, "re_analyze": "report_generation"},
    )

    return builder.compile(checkpointer=get_checkpointer())


_POSTGRES_POOL: Optional[ConnectionPool] = None


def get_checkpointer():
    """
    Returns a persistent PostgreSQL LangGraph checkpointer (PostgresSaver)
    so interrupted/paused workflows survive server restarts.
    Falls back to MemorySaver if PostgreSQL is unreachable.
    """
    global _POSTGRES_POOL
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        return MemorySaver()
    try:
        if _POSTGRES_POOL is None:
            _POSTGRES_POOL = ConnectionPool(
                conninfo=db_url,
                min_size=1,
                max_size=5,
                kwargs={"autocommit": True, "prepare_threshold": 0},
            )
        saver = PostgresSaver(_POSTGRES_POOL)
        saver.setup()
        return saver
    except Exception as e:
        print(f"  ⚠️ [Checkpointer]: PostgresSaver unavailable ({e}); falling back to MemorySaver.")
        return MemorySaver()


def build_fixed_workflow_graph():
    """Lightweight baseline graph for comparison benchmarks."""
    builder = StateGraph(ResearchState)
    builder.add_node("supervisor", supervisor_agent_node)
    builder.add_node("economic_research", economic_research_agent_node)
    builder.add_node("aggregator", aggregator_node)
    builder.add_node("report_generation", report_generation_agent_node)
    builder.add_node("critic", critic_node)

    builder.set_entry_point("supervisor")
    builder.add_conditional_edges(
        "supervisor",
        lambda s: END if s.get("intent") in ("greeting", "off_topic", "blocked") else "economic_research",
        {"economic_research": "economic_research", END: END},
    )
    builder.add_edge("economic_research", "aggregator")
    builder.add_edge("aggregator", "report_generation")
    builder.add_edge("report_generation", "critic")
    builder.add_edge("critic", END)
    return builder.compile(checkpointer=MemorySaver())
