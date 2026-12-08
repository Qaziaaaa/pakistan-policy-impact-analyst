import os
import json
import asyncio
import uuid
from typing import AsyncGenerator, Optional
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse
from sse_starlette.sse import EventSourceResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from backend.src.agents import build_research_graph
from backend.src.mcp_client import mcp_host
from backend.src.memory import LongTermMemory
from backend.src.evaluation import LLMJudge
from backend.src.observability import ObservabilityTracker
from backend.src.security import (
    create_access_token,
    verify_access_token,
    authorize_user_action,
)

load_dotenv("backend/.env")

app = FastAPI(title="Pakistan Policy Impact Analyst API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

graph = build_research_graph()
memory = LongTermMemory()
judge = LLMJudge()
tracker = ObservabilityTracker()

class ResearchRequest(BaseModel):
    user_id: str = "analyst_qazi_01"
    query: str
    session_id: Optional[str] = None


class SessionCreateRequest(BaseModel):
    user_id: str = "analyst_qazi_01"
    title: str = "New Research"

@app.get("/api/memory/{user_id}")
async def get_user_memory(user_id: str):
    user = memory.get_or_create_user(user_id)
    summary = memory.get_user_memory_summary(user_id)
    return {
        "user_id": user.user_id,
        "role": user.role,
        "preferred_topics": user.preferred_topics,
        "summary": summary
    }


@app.get("/api/mcp/status")
async def get_mcp_status():
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, mcp_host.get_status)


class TokenRequest(BaseModel):
    user_id: str = "analyst_qazi_01"
    role: str = "analyst"


class ReviewRequest(BaseModel):
    user_id: str = "analyst_qazi_01"
    role: str = "analyst"
    topic: str
    status: str = "approved"
    reviewer_notes: str = ""


class CompactRequest(BaseModel):
    messages: list[dict]
    max_messages: int = 6


@app.post("/api/auth/token")
async def issue_token(req: TokenRequest):
    token = create_access_token(user_id=req.user_id, role=req.role)
    return {"access_token": token, "token_type": "bearer", "user_id": req.user_id, "role": req.role}


@app.post("/api/reviews")
async def create_human_review(req: ReviewRequest):
    allowed, err = authorize_user_action(req.role, "submit_review")
    if not allowed:
        return {"success": False, "error": err}
    saved = memory.submit_human_review(
        user_id=req.user_id, topic=req.topic, status=req.status, reviewer_notes=req.reviewer_notes
    )
    return {"success": True, "review": saved}


@app.get("/api/reviews/{user_id}")
async def get_human_reviews(user_id: str):
    return {"user_id": user_id, "reviews": memory.list_human_reviews(user_id)}


@app.post("/api/compact")
async def compact_history(req: CompactRequest):
    return memory.compact_conversation_history(req.messages, max_messages=req.max_messages)


@app.get("/api/sessions/{user_id}")
async def list_sessions(user_id: str):
    return {"user_id": user_id, "sessions": memory.list_chat_sessions(user_id)}


@app.post("/api/sessions")
async def create_session(req: SessionCreateRequest):
    return memory.create_chat_session(user_id=req.user_id, title=req.title)


@app.get("/api/sessions/{session_id}/messages")
async def get_session_messages(session_id: str):
    return {"session_id": session_id, "messages": memory.get_chat_messages(session_id)}


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str):
    deleted = memory.delete_chat_session(session_id)
    return {"session_id": session_id, "deleted": deleted}


@app.get("/api/checkpoints/{thread_id}")
async def inspect_checkpoint(thread_id: str):
    state = graph.get_state({"configurable": {"thread_id": thread_id}})
    if not state or not state.values:
        return {"thread_id": thread_id, "found": False}
    return {
        "thread_id": thread_id,
        "found": True,
        "intent": state.values.get("intent"),
        "research_question": state.values.get("research_question"),
        "iteration_count": state.values.get("iteration_count", 0),
        "contradictions_count": len(state.values.get("contradictions", [])),
        "has_final_report": bool(state.values.get("final_report")),
        "next_nodes": list(state.next) if state.next else [],
    }

class MemoryCreateRequest(BaseModel):
    user_id: str = "analyst_qazi_01"
    content: str
    memory_type: str = "preference"


@app.get("/api/memories/{user_id}")
async def list_memories(user_id: str):
    return {"user_id": user_id, "memories": memory.list_semantic_memories(user_id)}


@app.post("/api/memories")
async def add_memory(req: MemoryCreateRequest):
    return memory.save_semantic_memory(user_id=req.user_id, content=req.content, memory_type=req.memory_type)


@app.delete("/api/memories/{memory_id}")
async def remove_memory(memory_id: int):
    return {"memory_id": memory_id, "deleted": memory.delete_semantic_memory(memory_id)}


@app.post("/api/research/stream")
async def stream_research(request: ResearchRequest):
    async def event_generator() -> AsyncGenerator[str, None]:
        tracker.reset()
        session_id = request.session_id
        if not session_id:
            created = memory.create_chat_session(
                user_id=request.user_id, title=request.query.strip()[:80] or "New Research"
            )
            session_id = created["session_id"]

        # Persist user message in PostgreSQL chat history
        memory.add_chat_message(session_id=session_id, role="user", content=request.query, user_id=request.user_id)

        # Load and compact prior session messages + retrieve cross-session semantic memories
        prior_msgs = memory.get_chat_messages(session_id=session_id)
        compacted = memory.compact_conversation_history(prior_msgs[:-1], max_messages=4)
        session_context = compacted.get("summary") or "\n".join(
            f"[{m['role']}]: {m['content'][:160]}" for m in compacted.get("recent_messages", [])
        )
        cross_memories = memory.retrieve_relevant_memories(request.user_id, request.query, top_k=4)
        mem_lines = "\n".join(f"- ({m['memory_type']}): {m['content']}" for m in cross_memories)
        combined_context = (
            f"Cross-Session User Memories:\n{mem_lines}\n\nCurrent Session Context:\n{session_context}".strip()
            if mem_lines else session_context
        )

        test_input = {
            "user_id": request.user_id,
            "query": request.query,
            "research_question": request.query,
            "user_context": combined_context,
            "retry_count": 0
        }
        config = {"configurable": {"thread_id": f"{session_id}_{uuid.uuid4().hex[:6]}"}}

        # Initial Status: Router evaluating intent
        yield json.dumps({
            "type": "status",
            "node": "router",
            "message": "🧭 Router Agent: Classifying intent & domain scope..."
        })

        queue = asyncio.Queue()
        loop = asyncio.get_event_loop()

        import threading
        def run_graph_stream():
            try:
                for step_dict in graph.stream(test_input, config=config, stream_mode="updates"):
                    loop.call_soon_threadsafe(queue.put_nowait, step_dict)
            except Exception as e:
                loop.call_soon_threadsafe(queue.put_nowait, {"__error__": str(e)})
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=run_graph_stream, daemon=True).start()

        node_transitions = {
            "supervisor": ("planner", "🧭 Supervisor Agent: Dispatching parallel Economic & Policy Research..."),
            "economic_research": ("researcher", "📈 Economic Research Agent: Fetching 2020–2025 indicators & reports..."),
            "policy_research": ("researcher", "🏛️ Policy Research Agent: Analyzing monetary & fiscal policy impacts..."),
            "aggregator": ("researcher", "🔗 Aggregator: Merging parallel research branches..."),
            "data_extraction": ("analyst", "🧾 Data Extraction Agent: Validating structured economic figures..."),
            "calculation": ("analyst", "🧮 Calculation Agent: Computing deltas & historical trends..."),
            "verification": ("critic", "🔍 Verification Agent: Auditing citations & detecting contradictions..."),
            "critical_analysis": ("analyst", "⚖️ Critical Analysis Agent: Reviewing completeness & evidence gaps..."),
            "report_generation": ("critic", "📝 Report Generation Agent: Synthesizing 8-section policy briefing..."),
            "critic": ("critic", "✅ Groundedness audit complete. Formatting briefing...")
        }

        final_state = {}
        while True:
            step_dict = await queue.get()
            if step_dict is None:
                break
            if "__error__" in step_dict:
                raise RuntimeError(step_dict["__error__"])

            for node_name, state_update in step_dict.items():
                if not isinstance(state_update, dict):
                    continue
                final_state.update(state_update)

                # Stream evidence chunks immediately whenever aggregator completes
                if node_name == "aggregator" and "retrieved_chunks" in state_update:
                    chunks = state_update["retrieved_chunks"]
                    yield json.dumps({
                        "type": "evidence",
                        "chunks": [
                            {
                                "source": c["source"],
                                "fiscal_year": c.get("fiscal_year", "2023-24"),
                                "page_number": c.get("page_number", 1),
                                "snippet": c["content"][:200] + "..."
                            }
                            for c in chunks
                        ]
                    })

                next_node, msg = node_transitions.get(node_name, (node_name, f"{node_name} completed."))

                yield json.dumps({
                    "type": "status",
                    "node": next_node,
                    "message": msg
                })

        is_non_research = final_state.get("intent") in ("greeting", "off_topic", "blocked")
        retrieved_chunks = final_state.get("retrieved_chunks", [])
        final_report = final_state.get("final_response", "")

        # Compute telemetry metrics
        tracker.end_step("supervisor", input_text=request.query, output_text=final_report)
        metrics = tracker.get_metrics()

        # Persist assistant response & auto-extract cross-session memories
        if final_report:
            memory.add_chat_message(session_id=session_id, role="assistant", content=final_report, user_id=request.user_id)
            if not is_non_research:
                loop.run_in_executor(
                    None,
                    lambda: memory.extract_and_store_memories(request.user_id, request.query, final_report),
                )

        # If it was a greeting or off-topic query, skip RAG evaluation and evidence rendering
        if is_non_research:
            yield json.dumps({
                "type": "final",
                "session_id": session_id,
                "report": final_report,
                "is_greeting": True,
                "telemetry": metrics
            })
            return

        # Final Report with Telemetry
        yield json.dumps({
            "type": "final",
            "session_id": session_id,
            "report": final_report,
            "is_greeting": False,
            "critique": final_state.get("critique", ""),
            "telemetry": metrics,
            "agent_telemetry": {
                "iteration_count": final_state.get("iteration_count", 0),
                "tools_used": [t.get("tool") for t in final_state.get("tool_history", [])],
                "mcp_tools_used": [
                    f"{t.get('mcp_server', 'mcp')}:{t.get('tool')}"
                    for t in final_state.get("tool_history", [])
                ],
                "node_errors": final_state.get("node_errors", []),
            }
        })

        # Real-time Evaluation
        context_str = "\n".join([c["content"] for c in retrieved_chunks])
        eval_scores = await loop.run_in_executor(
            None,
            lambda: judge.evaluate(request.query, context_str, final_report)
        )

        yield json.dumps({
            "type": "evaluation",
            "scores": eval_scores
        })

    return EventSourceResponse(event_generator())

@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    with open("frontend/index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/logo.png")
async def serve_logo():
    if os.path.exists("frontend/logo.png"):
        return FileResponse("frontend/logo.png", media_type="image/png")
    return HTMLResponse(status_code=404)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=5005, reload=False)
