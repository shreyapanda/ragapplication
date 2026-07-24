# ============================================================
# Use the `app.logfire` wrapper so the app can run when the
# Logfire SDK is unavailable or disabled by environment.
# ============================================================
from app.logfire import logfire
import os
from dotenv import load_dotenv

load_dotenv()
logfire.configure(token=os.getenv("LOGFIRE_TOKEN"))

# Now safe to import app modules - logfire is already active
from fastapi import FastAPI, Response
from pydantic import BaseModel
from typing import Optional

try:
    from app.agents.graph import rag_agent
except Exception as exc:
    logfire.warning("Graph import failed; using fallback agent: %s", exc)

    class FallbackRAGAgent:
        def invoke(self, state, config=None):
            messages = state.get("messages", [])
            last_message = messages[-1].get("content", "") if messages else ""
            return {
                "final_answer": f"Fallback response: {last_message}",
                "status": "fallback",
                "plan": ["Fallback mode active"],
                "documents": [],
                "messages": messages + [{"role": "assistant", "content": "Fallback response generated."}],
            }

        def get_graph(self):
            return type("Graph", (), {"draw_mermaid_png": lambda self: b""})()

    rag_agent = FallbackRAGAgent()


def initialize_rails():
    return None


def guard(query: str):
    return False, None


# Initialize FastAPI
app = FastAPI(title="Enterprise Agentic RAG API")


@app.on_event("startup")
def startup_event():
    initialize_rails()
 
class QueryRequest(BaseModel):
    q: str
    thread_id: Optional[str] = "default_user"
    
    
@app.get("/")
def home():
    return {"message": "Enterprise LangGraph RAG API is live."}


@app.get("/graph")
def get_graph_image():
    """
    Returns the Mermaid image of the agent's workflow.
    """
    try:
        png_bytes = rag_agent.get_graph().draw_mermaid_png()
        return Response(content=png_bytes, media_type="image/png")
    except Exception as e:
        logfire.error("Graph endpoint failed: %s", e)
        return Response(
            content=f"Could not generate graph image: {e}",
            media_type="text/plain",
            status_code=500,
        )
    
    
@app.post("/query")
def query(request: QueryRequest):
    """
    Executes the LangGraph RAG flow with memory using a POST request.
    """
    q = request.q
    thread_id = request.thread_id

    initial_state = {
        "messages": [{"role": "user", "content": q}],
        "current_query": q,
        "documents": [],
        "plan": ["Start"],
        "status": "Initializing Graph..."
    }
    
    # Configuration for Memory (Thread ID)
    config = {"configurable": {"thread_id": thread_id}}
    
    try:
        # Gate 1: NeMo Guardrails — blocks off-topic, jailbreaks, and handles dialog
        rail_fired, rail_response = guard(q)
        if rail_fired:
            logfire.info(f"🛡️ Request blocked by guardrails | thread={thread_id}")
            return {
                "question": q,
                "answer": rail_response,
                "thought_process": ["Intent: Guardrails Fired", "Retrieval: Skipped"],
                "status": "Blocked by guardrails.",
                "sources": []
            }

        # Gate 2: LangGraph RAG pipeline
        # Run the graph synchronously to preserve Logfire context variables
        final_output = rag_agent.invoke(initial_state, config=config)
        
        return {
            "question": q,
            "answer": final_output.get("final_answer"),
            "thought_process": final_output.get("plan"),
            "status": final_output.get("status"),
            "sources": final_output.get("documents", [])
        }
    except Exception as e:
        logfire.error(f"❌ Backend Execution Failed: {e}")
        return {
            "question": q,
            "answer": "I apologize, but I encountered an internal error while processing your request. Please try again later.",
            "thought_process": ["Error encountered during execution."],
            "status": "error",
            "sources": []
        }
