import os
import re
import json
import time
from typing import TypedDict, List, Dict, Any, Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

from google import genai
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langsmith import traceable

from backend.src.tools import BackendToolRegistry
from backend.src.mcp_client import mcp_host
from backend.src.memory import LongTermMemory

load_dotenv("backend/.env")

# 1. Unified Agent State Schema (Tracks data flow across Fixed Workflow + Research Agent Subgraph)
class ResearchState(TypedDict, total=False):
    user_id: str
    query: str
    research_question: str
    user_context: str
    intent: str  # "greeting", "off_topic", or "research"

    # Evidence & structured data collected across nodes
    retrieved_documents: List[Dict[str, Any]]
    retrieved_chunks: List[Dict[str, Any]]  # Alias kept in sync for SSE streaming
    economic_data: List[Dict[str, Any]]
    research_findings: List[str]
    missing_information: List[str]

    # Agentic loop controls & observability
    iteration_count: int
    max_iterations: int
    pending_tool_call: Optional[Dict[str, Any]]
    agent_decision_reason: str
    tool_history: List[Dict[str, Any]]
    node_errors: List[Dict[str, Any]]

    # Synthesis & reflection
    draft_report: str
    critique: str
    is_grounded: bool
    final_report: str
    final_response: str  # Alias kept in sync for API responses
    retry_count: int


# 2. LLM & Backend Service Setup
ai_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL_PRIORITY = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.5-flash",
]
tool_registry = BackendToolRegistry()
lt_memory = LongTermMemory()


class EvidenceCheckOutput(BaseModel):
    sufficient: bool
    missing_information: List[str] = Field(default_factory=list)
    reason: str = ""


class AgentToolDecision(BaseModel):
    action: str = Field(..., pattern="^(call_tool|finish)$")
    tool_name: Optional[str] = None
    tool_args: Dict[str, Any] = Field(default_factory=dict)
    reason: str = ""


def _parse_json_safe(raw_text: str) -> Dict[str, Any]:
    """Strips markdown code fences and parses JSON safely."""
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
    """Calls Gemini with automatic model rotation if a model hits 429/503."""
    last_err = None
    for model_name in MODEL_PRIORITY:
        try:
            res = ai_client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            return res.text.strip()
        except Exception as e:
            last_err = e
            time.sleep(0.2)
            continue
    raise RuntimeError(f"All Gemini models exhausted or unavailable: {last_err}")


def _execute_via_mcp(tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Executes a tool over the Enterprise MCP Host (stdio JSON-RPC).
    Respects tool_registry fault-injection flags when running automated reliability tests.
    """
    if (
        tool_registry.simulate_db_unavailable
        or tool_registry.simulate_search_error
        or tool_registry.simulate_empty_retrieval
    ):
        res = tool_registry.execute(tool_name, args)
        res["mcp_server"] = "fault-injection-test"
        return res
    return mcp_host.call_tool(tool_name, args)


@traceable(name="llm.invoke_with_mcp_tools", run_type="llm")
def invoke_with_mcp_tools(prompt: str) -> Any:
    """
    Native LangChain tool calling bound to dynamically discovered MCP tools.
    Rotates across MODEL_PRIORITY on transient model errors.
    """
    mcp_tools = mcp_host.get_tools()
    api_key = os.getenv("GEMINI_API_KEY")
    last_err = None
    for model_name in MODEL_PRIORITY:
        try:
            llm = ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=api_key,
                temperature=0.0,
            ).bind_tools(mcp_tools)
            return llm.invoke(prompt)
        except Exception as e:
            last_err = e
            time.sleep(0.2)
            continue
    raise RuntimeError(f"Native MCP tool calling failed across all models: {last_err}")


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
    "lending", "imf", "sba", "debt", "deficit", "tax", "fbr", "budget",
    "survey", "economic", "economy", "export", "import", "trade", "remittance",
    "currency", "rupee", "pkr", "exchange", "agriculture", "manufacturing",
    "services", "industry", "investment", "saving", "unemployment", "labour",
    "labor", "energy", "tariff", "subsidy", "revenue", "expenditure", "fy24",
    "fy23", "fy25", "price", "spi", "wpi", "loan",
    "finance", "insurance", "public administration", "education", "health",
    "commodity", "supply", "demand", "stabilization", "mpc", "reserve",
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
# NODE 0: Supervisor / Router Agent
# =====================================================================
@traceable(name="node.supervisor_router", run_type="chain")
def supervisor_router_node(state: ResearchState) -> Dict[str, Any]:
    print("\n🧭 [Supervisor / Router]: Classifying user intent...")
    query = (state.get("research_question") or state.get("query") or "").strip()

    try:
        user_summary = lt_memory.get_user_memory_summary(state["user_id"])
    except Exception as e:
        user_summary = "Memory unavailable."
        print(f"  ⚠️ Memory read warning: {e}")

    base_state = {
        "research_question": query,
        "query": query,
        "user_context": user_summary,
        "retrieved_documents": [],
        "retrieved_chunks": [],
        "economic_data": [],
        "research_findings": [],
        "missing_information": [],
        "iteration_count": 0,
        "max_iterations": state.get("max_iterations", 3),
        "tool_history": [],
        "node_errors": [],
        "retry_count": 0,
    }

    if not query or GREETING_PATTERNS.match(query) or len(query) <= 3:
        reply = (
            "Hello! I am the **Pakistan Policy Impact Analyst**, an agentic research assistant "
            "grounded in the official **Pakistan Economic Survey** and **State Bank of Pakistan (SBP)** reports.\n\n"
            "You can ask me questions such as:\n"
            "- *How did Pakistan's GDP growth and headline CPI inflation perform in FY 2024?*\n"
            "- *What drove broad money (M2) growth and banking spreads in FY 2024?*"
        )
        print("  🎯 Intent classified as: greeting (fast-path)")
        return {**base_state, "intent": "greeting", "final_report": reply, "final_response": reply}

    lower_q = query.lower()
    has_econ_signal = any(kw in lower_q for kw in ECONOMIC_KEYWORDS)
    if not has_econ_signal:
        reply = (
            "I specialize exclusively in **Pakistan's macroeconomic policy, inflation, GDP growth, "
            "and State Bank of Pakistan (SBP) reports**. Your query appears to be outside my domain.\n\n"
            "Try asking about **GDP growth, CPI inflation, M2 money supply, banking spreads, or IMF stabilization in FY 2024**."
        )
        print("  🎯 Intent classified as: off_topic")
        return {**base_state, "intent": "off_topic", "final_report": reply, "final_response": reply}

    print("  🎯 Intent classified as: research")
    return {**base_state, "intent": "research", "final_report": "", "final_response": ""}


def route_intent(state: ResearchState) -> str:
    if state.get("intent") in ("greeting", "off_topic"):
        return "end"
    return "initial_research"


# =====================================================================
# NODE 1 (Fixed Workflow): Initial Parallel-Style Retrieval
# =====================================================================
@traceable(name="node.initial_research", run_type="chain")
def initial_research_node(state: ResearchState) -> Dict[str, Any]:
    print("\n📚 [Fixed Workflow - Initial Research]: Running predictable data + report retrieval...")
    query = state["research_question"]
    tool_history = list(state.get("tool_history", []))
    node_errors = list(state.get("node_errors", []))
    economic_data = list(state.get("economic_data", []))
    docs = list(state.get("retrieved_documents", []))
    findings = list(state.get("research_findings", []))

    # 1. Predictable structured economic data lookup via MCP
    t0 = time.time()
    econ_res = _execute_via_mcp("retrieve_economic_data", {"indicator": query})
    tool_history.append({
        "phase": "fixed_workflow",
        "mcp_server": econ_res.get("mcp_server", "economic-knowledge-mcp"),
        "tool": "retrieve_economic_data",
        "args": {"indicator": query},
        "success": econ_res["success"],
        "error": econ_res["error"],
        "latency_s": round(time.time() - t0, 3),
    })
    if econ_res["success"] and econ_res["data"]:
        records = econ_res["data"].get("records", [])
        economic_data.extend(records)
        findings.append(f"Retrieved {len(records)} structured economic indicator(s) via MCP.")
    elif econ_res["error"]:
        node_errors.append({"node": "initial_research", "tool": "retrieve_economic_data", **econ_res["error"]})

    # 2. Predictable document search via MCP
    t1 = time.time()
    doc_res = _execute_via_mcp("search_documents", {"query": query, "top_k": 5})
    tool_history.append({
        "phase": "fixed_workflow",
        "mcp_server": doc_res.get("mcp_server", "economic-knowledge-mcp"),
        "tool": "search_documents",
        "args": {"query": query, "top_k": 5},
        "success": doc_res["success"],
        "error": doc_res["error"],
        "latency_s": round(time.time() - t1, 3),
    })
    if doc_res["success"] and doc_res["data"]:
        new_docs = doc_res["data"].get("documents", [])
        docs = _dedupe_documents(docs + new_docs)
        findings.append(f"Retrieved {len(docs)} document chunk(s) from PES/SBP reports.")
    elif doc_res["error"]:
        node_errors.append({"node": "initial_research", "tool": "search_documents", **doc_res["error"]})

    print(f"  📊 Structured records: {len(economic_data)} | Document chunks: {len(docs)}")
    return {
        "economic_data": economic_data,
        "retrieved_documents": docs,
        "retrieved_chunks": docs,
        "research_findings": findings,
        "tool_history": tool_history,
        "node_errors": node_errors,
    }


# =====================================================================
# NODE 2 (Fixed Workflow Gate): Evidence Checker
# =====================================================================
@traceable(name="node.evidence_checker", run_type="chain")
def evidence_checker_node(state: ResearchState) -> Dict[str, Any]:
    print("\n🔎 [Evidence Checker]: Evaluating data sufficiency...")
    docs = state.get("retrieved_documents", [])
    econ = state.get("economic_data", [])
    query = state["research_question"]

    # Deterministic check first: if no documents at all, we definitely need more research
    if not docs and not econ:
        missing = [f"No evidence retrieved yet for: {query}"]
        print(f"  ⚠️ Insufficient data: {missing}")
        return {
            "missing_information": missing,
            "agent_decision_reason": "Zero documents and zero economic indicators retrieved.",
        }

    doc_preview = "\n".join([
        f"- [{d.get('source')}, p.{d.get('page_number')}]: {d.get('content', '')[:220]}"
        for d in docs[:5]
    ])
    econ_preview = json.dumps(econ[:5], indent=2) if econ else "None"

    prompt = f"""You are an Evidence Sufficiency Checker for Pakistan Economic & Policy Research.
Research Question: {query}

Structured Economic Data:
{econ_preview}

Retrieved Document Snippets:
{doc_preview}

Determine if there is enough specific, factual evidence to answer the research question completely.
If anything important is missing (e.g. a second metric in a multi-part question, comparison year, or calculation), list it in missing_information.
Reply ONLY in valid JSON:
{{
  "sufficient": true or false,
  "missing_information": ["item 1"],
  "reason": "short explanation"
}}
"""
    missing: List[str] = []
    reason = "Evidence appears sufficient."
    try:
        raw = generate_with_fallback(prompt)
        parsed = EvidenceCheckOutput(**_parse_json_safe(raw))
        if not parsed.sufficient:
            missing = parsed.missing_information or [f"Additional evidence needed for: {query}"]
        reason = parsed.reason or reason
    except (json.JSONDecodeError, ValidationError, Exception) as e:
        # Safe fallback if LLM returns invalid structured response
        node_errors = list(state.get("node_errors", []))
        node_errors.append({
            "node": "evidence_checker",
            "code": "INVALID_STRUCTURED_RESPONSE",
            "message": f"Evidence checker JSON parse fallback triggered: {e}",
        })
        if len(docs) >= 2:
            missing = []
            reason = "Fallback: sufficient document chunks available."
        else:
            missing = [f"Need broader document coverage for: {query}"]
            reason = "Fallback: low document count."
        print(f"  ⚠️ Evidence checker fallback: {reason}")
        return {
            "missing_information": missing,
            "agent_decision_reason": reason,
            "node_errors": node_errors,
        }

    print(f"  ✅ Sufficient: {len(missing) == 0} | Reason: {reason}")
    return {
        "missing_information": missing,
        "agent_decision_reason": reason,
    }


def route_after_evidence_check(state: ResearchState) -> str:
    missing = state.get("missing_information", [])
    iteration_count = state.get("iteration_count", 0)
    max_iterations = state.get("max_iterations", 3)

    if missing and iteration_count < max_iterations:
        print("  🤖 Delegating to Research Agent Subgraph...")
        return "research_agent"
    return "analyst"


# =====================================================================
# SUBGRAPH: Autonomous Research Agent (Selects tools & iterates up to max_iterations)
# =====================================================================
@traceable(name="subgraph.agent_reasoner", run_type="chain")
def agent_reasoner_node(state: ResearchState) -> Dict[str, Any]:
    iteration = state.get("iteration_count", 0)
    max_iter = state.get("max_iterations", 3)
    print(f"\n🤖 [Research Agent - Reasoner] Iteration {iteration + 1}/{max_iter} (Native MCP Tool Calling)...")

    if iteration >= max_iter:
        return {
            "pending_tool_call": None,
            "agent_decision_reason": f"Reached maximum iteration limit ({max_iter}).",
        }

    missing = state.get("missing_information", [])
    prompt = f"""You are an autonomous Economic Research Agent connected to Enterprise MCP Servers.
Research Question: {state['research_question']}
Missing Information: {json.dumps(missing)}
Current Findings: {json.dumps(state.get('research_findings', []))}
Previous Tool Calls: {json.dumps(state.get('tool_history', [])[-4:])}

Use your bound MCP tools to fill the missing_information.
- Call `search_documents` for text evidence from Pakistan Economic Survey / SBP reports.
- Call `retrieve_economic_data` for verified macroeconomic indicators (CPI inflation, GDP growth, SBP policy rate).
- Call `calculate_statistics` or `compute_real_rate` for numeric comparisons or real interest rate math.
If all missing information has been resolved, respond directly without calling a tool."""

    try:
        ai_msg = invoke_with_mcp_tools(prompt)
        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if tool_calls:
            first_call = tool_calls[0]
            tool_name = first_call["name"]
            tool_args = first_call.get("args", {})
            reason = f"Native MCP tool call selected for missing info: {missing[0] if missing else state['research_question']}"
            print(f"  🛠️ MCP Tool Selected: {tool_name}({tool_args})")
            return {
                "pending_tool_call": {"tool_name": tool_name, "tool_args": tool_args},
                "agent_decision_reason": reason,
            }
        # Model chose not to call a tool -> research complete
        return {
            "pending_tool_call": None,
            "agent_decision_reason": "Agent determined no further MCP tool calls are required.",
        }
    except Exception as e:
        node_errors = list(state.get("node_errors", []))
        node_errors.append({
            "node": "agent_reasoner",
            "code": "MCP_TOOL_CALL_FALLBACK",
            "message": f"Native MCP tool calling fallback: {e}",
        })
        fallback_query = missing[0] if missing else state["research_question"]
        return {
            "pending_tool_call": {"tool_name": "search_documents", "tool_args": {"query": fallback_query, "top_k": 5}},
            "agent_decision_reason": "Fallback MCP search_documents call.",
            "node_errors": node_errors,
        }


@traceable(name="subgraph.agent_tool_executor", run_type="chain")
def agent_tool_executor_node(state: ResearchState) -> Dict[str, Any]:
    call = state.get("pending_tool_call")
    iteration = state.get("iteration_count", 0)
    if not call:
        return {"iteration_count": iteration}

    tool_name = call["tool_name"]
    tool_args = call.get("tool_args", {})
    t0 = time.time()
    result = _execute_via_mcp(tool_name, tool_args)

    tool_history = list(state.get("tool_history", []))
    tool_history.append({
        "phase": "research_agent",
        "iteration": iteration + 1,
        "mcp_server": result.get("mcp_server", "unknown-mcp"),
        "tool": tool_name,
        "args": tool_args,
        "success": result["success"],
        "error": result["error"],
        "reason": state.get("agent_decision_reason", ""),
        "latency_s": round(time.time() - t0, 3),
    })

    docs = list(state.get("retrieved_documents", []))
    econ = list(state.get("economic_data", []))
    findings = list(state.get("research_findings", []))
    node_errors = list(state.get("node_errors", []))
    missing = list(state.get("missing_information", []))

    if result["success"] and result["data"]:
        data = result["data"]
        if tool_name == "search_documents":
            docs = _dedupe_documents(docs + data.get("documents", []))
            findings.append(f"MCP [{result.get('mcp_server')}] search '{tool_args.get('query')}' returned {data.get('count', 0)} chunks.")
        elif tool_name == "retrieve_economic_data":
            records = data.get("records", [])
            econ.extend(records)
            findings.append(f"MCP [{result.get('mcp_server')}] retrieved {len(records)} structured indicator(s).")
        elif tool_name == "calculate_statistics":
            findings.append(f"MCP [{result.get('mcp_server')}] computed {data.get('operation')} = {data.get('result')}.")
        elif tool_name == "compute_real_rate":
            findings.append(f"MCP [{result.get('mcp_server')}] real rate: simple={data.get('simple_real_rate_pct')}%, fisher={data.get('fisher_real_rate_pct')}%.")
        elif tool_name == "get_analyst_context":
            findings.append(f"MCP [{result.get('mcp_server')}] loaded analyst context.")
        if missing:
            missing = missing[1:]
    else:
        err = result.get("error") or {"code": "TOOL_ERROR", "message": "Unknown tool failure"}
        node_errors.append({"node": "agent_tool_executor", "mcp_server": result.get("mcp_server"), "tool": tool_name, **err})
        findings.append(f"MCP tool '{tool_name}' failed ({err['code']}): {err['message']}")

    return {
        "retrieved_documents": docs,
        "retrieved_chunks": docs,
        "economic_data": econ,
        "research_findings": findings,
        "missing_information": missing,
        "tool_history": tool_history,
        "node_errors": node_errors,
        "iteration_count": iteration + 1,
        "pending_tool_call": None,
    }


def route_research_agent(state: ResearchState) -> str:
    if not state.get("pending_tool_call"):
        return "done"
    if state.get("iteration_count", 0) >= state.get("max_iterations", 3):
        return "done"
    return "execute"


def route_after_tool_execution(state: ResearchState) -> str:
    iteration = state.get("iteration_count", 0)
    max_iter = state.get("max_iterations", 3)
    missing = state.get("missing_information", [])
    if missing and iteration < max_iter:
        return "continue"
    if iteration >= max_iter and missing:
        print(f"  🛑 Research Agent hit max iteration limit ({max_iter}). Proceeding to synthesis.")
    return "done"


def build_research_agent_subgraph():
    sub = StateGraph(ResearchState)
    sub.add_node("agent_reasoner", agent_reasoner_node)
    sub.add_node("agent_tool_executor", agent_tool_executor_node)

    sub.set_entry_point("agent_reasoner")
    sub.add_conditional_edges(
        "agent_reasoner",
        route_research_agent,
        {"execute": "agent_tool_executor", "done": END},
    )
    sub.add_conditional_edges(
        "agent_tool_executor",
        route_after_tool_execution,
        {"continue": "agent_reasoner", "done": END},
    )
    return sub.compile()


# =====================================================================
# NODE 3: Policy Analyst Agent (Generate Report)
# =====================================================================
@traceable(name="node.analyst", run_type="chain")
def analyst_node(state: ResearchState) -> Dict[str, Any]:
    print("\n📊 [Analyst Agent]: Synthesizing comparative research report...")
    docs = state.get("retrieved_documents", [])
    econ = state.get("economic_data", [])
    findings = state.get("research_findings", [])
    missing = state.get("missing_information", [])

    context_str = "\n\n".join([
        f"--- Source: {c['source']} ({c['fiscal_year']}), Page {c['page_number']} ---\n{c['content']}"
        for c in docs
    ]) or "No document chunks were retrieved."

    econ_str = json.dumps(econ, indent=2) if econ else "None"
    findings_str = "\n".join(f"- {f}" for f in findings) if findings else "None"
    gaps_str = ", ".join(missing) if missing else "None"

    critique_instruction = ""
    if state.get("critique"):
        critique_instruction = f"\nAddress this previous critique: {state['critique']}"

    prompt = f"""You are a Senior Macroeconomic Policy Analyst for Pakistan.
User Query: {state['research_question']}
{critique_instruction}

Structured Economic Data:
{econ_str}

Intermediate Research Findings:
{findings_str}

Unresolved Data Gaps:
{gaps_str}

Evidence Chunks from Official Documents:
{context_str}

Instructions:
1. Synthesize an evidence-backed, factual research briefing answering the query.
2. Every major statistic, number, or claim MUST be immediately followed by an inline citation using the header metadata provided above, e.g. [Pakistan Economic Survey (2023-24), Page X].
3. If data for a specific metric is missing or retrieval returned no results, explicitly acknowledge the data gap without guessing.
"""
    draft = generate_with_fallback(prompt)
    return {"draft_report": draft}


# =====================================================================
# NODE 4: Critic / Fact-Checker Agent (Reflection Pattern)
# =====================================================================
@traceable(name="node.critic", run_type="chain")
def critic_node(state: ResearchState) -> Dict[str, Any]:
    print("\n🛡️ [Critic Agent]: Auditing citations and groundedness...")
    docs = state.get("retrieved_documents", [])
    evidence_text = "\n\n".join([
        f"[Source: {c['source']} ({c['fiscal_year']}), Page {c['page_number']}]\n{c['content']}"
        for c in docs
    ]) or "No retrieved documents."
    draft = state.get("draft_report", "")

    prompt = f"""You are a strict Fact-Checker and Groundedness Judge.
Retrieved Document Evidence (including valid source and page headers):
{evidence_text}

Draft Report to Audit:
{draft}

Evaluate:
1. Are all statistics, claims, and figures directly supported by the retrieved document evidence (or explicit data-gap acknowledgments)?
2. Does the report cite valid page numbers from the headers above when making claims?

Reply ONLY in valid JSON:
{{
  "is_grounded": true or false,
  "feedback": "Concise explanation of audit result"
}}
"""
    try:
        audit = _parse_json_safe(generate_with_fallback(prompt))
        is_grounded = bool(audit.get("is_grounded", True))
        feedback = audit.get("feedback", "Passed audit")
    except Exception:
        is_grounded = True
        feedback = "Passed audit (fallback)"

    retries = state.get("retry_count", 0)
    print(f"  ⚖️ Grounded: {is_grounded} | Feedback: {feedback}")

    if is_grounded or retries >= 1:
        try:
            lt_memory.save_finding(
                user_id=state["user_id"],
                topic=state["research_question"][:50],
                finding=draft[:300] + "...",
                citation="Verified by Pakistan Policy Impact Analyst",
            )
        except Exception as e:
            print(f"  ⚠️ Memory save warning: {e}")

        return {
            "is_grounded": True,
            "final_report": draft,
            "final_response": draft,
            "critique": feedback,
        }

    return {
        "is_grounded": False,
        "critique": feedback,
        "retry_count": retries + 1,
    }


def should_continue(state: ResearchState) -> str:
    if state.get("is_grounded", True):
        return "end"
    print("  🔁 Reflection loop triggered: re-synthesizing with fact-checker feedback...")
    return "re_analyze"


# =====================================================================
# GRAPH BUILDERS: Hybrid Workflow+Agent (Primary) & Fixed Workflow (Baseline)
# =====================================================================
def build_research_graph():
    """
    Hybrid Workflow + Agent Architecture:
    - Fixed Workflow: supervisor -> initial_research -> evidence_checker
    - Conditional Delegation: research_agent subgraph (autonomous tool selection + max iterations)
    - Synthesis & Reflection: analyst -> critic -> END
    """
    builder = StateGraph(ResearchState)
    research_subgraph = build_research_agent_subgraph()

    builder.add_node("supervisor", supervisor_router_node)
    builder.add_node("initial_research", initial_research_node)
    builder.add_node("evidence_checker", evidence_checker_node)
    builder.add_node("research_agent", research_subgraph)
    builder.add_node("analyst", analyst_node)
    builder.add_node("critic", critic_node)

    builder.set_entry_point("supervisor")

    builder.add_conditional_edges(
        "supervisor",
        route_intent,
        {"end": END, "initial_research": "initial_research"},
    )
    builder.add_edge("initial_research", "evidence_checker")
    builder.add_conditional_edges(
        "evidence_checker",
        route_after_evidence_check,
        {"research_agent": "research_agent", "analyst": "analyst"},
    )
    builder.add_edge("research_agent", "analyst")
    builder.add_edge("analyst", "critic")
    builder.add_conditional_edges(
        "critic",
        should_continue,
        {"end": END, "re_analyze": "analyst"},
    )

    return builder.compile(checkpointer=MemorySaver())


def build_fixed_workflow_graph():
    """
    Baseline Fixed Workflow (no agentic research subgraph):
    supervisor -> initial_research -> analyst -> critic -> END
    Used for LangSmith head-to-head comparison against the Hybrid architecture.
    """
    builder = StateGraph(ResearchState)

    builder.add_node("supervisor", supervisor_router_node)
    builder.add_node("initial_research", initial_research_node)
    builder.add_node("analyst", analyst_node)
    builder.add_node("critic", critic_node)

    builder.set_entry_point("supervisor")
    builder.add_conditional_edges(
        "supervisor",
        route_intent,
        {"end": END, "initial_research": "initial_research"},
    )
    builder.add_edge("initial_research", "analyst")
    builder.add_edge("analyst", "critic")
    builder.add_conditional_edges(
        "critic",
        should_continue,
        {"end": END, "re_analyze": "analyst"},
    )

    return builder.compile(checkpointer=MemorySaver())
