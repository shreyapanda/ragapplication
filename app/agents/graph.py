from types import SimpleNamespace

from app.logfire import logfire
from app.agents.state import AgentState
from app.agents.nodes.planner import planner_node
from app.agents.nodes.retriever import retrieve_node
from app.agents.nodes.responder import generate_node

try:
    from langgraph.graph import StateGraph, END
    from langgraph.checkpoint.memory import MemorySaver
    _LANGGRAPH_AVAILABLE = True
except Exception as exc:
    logfire.warning("LangGraph is unavailable; using fallback graph implementation: %s", exc)
    _LANGGRAPH_AVAILABLE = False

    class StateGraph:
        def __init__(self, schema):
            self.schema = schema

        def add_node(self, *args, **kwargs):
            return None

        def add_edge(self, *args, **kwargs):
            return None

        def add_conditional_edges(self, *args, **kwargs):
            return None

        def set_entry_point(self, *args, **kwargs):
            return None

        def compile(self, **kwargs):
            return FallbackRAGAgent()

    END = "END"

    class MemorySaver:
        pass


class FallbackRAGAgent:
    def invoke(self, state, config=None):
        messages = state.get("messages", [])
        last_message = messages[-1].get("content", "") if messages else ""
        return {
            "final_answer": f"Fallback response: I can help with your request. You asked: {last_message}",
            "status": "fallback",
            "plan": ["Fallback mode active"],
            "documents": state.get("documents", []),
            "messages": messages + [{"role": "assistant", "content": "Fallback response generated."}],
        }

    def get_graph(self):
        return SimpleNamespace(draw_mermaid_png=lambda: b"")


# 1. Initialize the State Graph
workflow = StateGraph(AgentState)


# 2. Define the Nodes
workflow.add_node("planner", planner_node)
workflow.add_node("retriever", retrieve_node)
workflow.add_node("responder", generate_node)

# 3. Define the Edges & Routing Logic
def route_planner(state: AgentState):
    """
    Routes the workflow based on the planner's decision.
    """
    if state["current_query"] == "CONVERSATIONAL":
        return "responder"
    return "retriever"

workflow.set_entry_point("planner")


# Conditional Edge: Planner -> Router -> (Retriever OR Responder)
workflow.add_conditional_edges(
    "planner",
    route_planner,
    {
        "retriever": "retriever",
        "responder": "responder"
    }
)


workflow.add_edge("retriever", "responder")
workflow.add_edge("responder", END)


# MemorySaver allows the agent to remember conversations based on 'thread_id'
checkpointer = MemorySaver()


# 4. Compile the Graph with Memory
rag_agent = workflow.compile(checkpointer=checkpointer)


