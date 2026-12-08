import os
import json
import asyncio
from typing import AsyncGenerator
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

@app.post("/api/research/stream")
async def stream_research(request: ResearchRequest):
    async def event_generator() -> AsyncGenerator[str, None]:
        tracker.reset()
        test_input = {
            "user_id": request.user_id,
            "query": request.query,
            "retry_count": 0
        }
        config = {"configurable": {"thread_id": f"session_{request.user_id}"}}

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
            "supervisor": ("planner", "📚 Fixed Workflow: Retrieving economic indicators & official reports..."),
            "initial_research": ("planner", "🔎 Evidence Checker: Auditing sufficiency of initial data..."),
            "evidence_checker": ("researcher", "🤖 Research Agent: Evaluating gaps & selecting tools..."),
            "research_agent": ("analyst", "✍️ Analyst Agent: Synthesizing economic analysis with official citations..."),
            "analyst": ("critic", "🛡️ Critic Agent: Auditing citations against official survey chunks..."),
            "critic": ("critic", "✅ Reflection complete. Formatting briefing...")
        }

        final_state = {}
        while True:
            step_dict = await queue.get()
            if step_dict is None:
                break
            if "__error__" in step_dict:
                raise RuntimeError(step_dict["__error__"])

            for node_name, state_update in step_dict.items():
                final_state.update(state_update)

                # Stream evidence chunks immediately whenever initial_research or research_agent completes
                if node_name in ("initial_research", "research_agent") and "retrieved_chunks" in state_update:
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

                if node_name == "evidence_checker" and not state_update.get("missing_information"):
                    next_node, msg = ("analyst", "✍️ Analyst Agent: Evidence sufficient — synthesizing briefing...")
                else:
                    next_node, msg = node_transitions.get(node_name, (node_name, f"{node_name} completed."))

                yield json.dumps({
                    "type": "status",
                    "node": next_node,
                    "message": msg
                })

        is_non_research = final_state.get("intent") in ("greeting", "off_topic")
        retrieved_chunks = final_state.get("retrieved_chunks", [])
        final_report = final_state.get("final_response", "")

        # Compute telemetry metrics
        tracker.end_step("supervisor", input_text=request.query, output_text=final_report)
        metrics = tracker.get_metrics()

        # If it was a greeting or off-topic query, skip RAG evaluation and evidence rendering
        if is_non_research:
            yield json.dumps({
                "type": "final",
                "report": final_report,
                "is_greeting": True,
                "telemetry": metrics
            })
            return

        # Final Report with Telemetry
        yield json.dumps({
            "type": "final",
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
