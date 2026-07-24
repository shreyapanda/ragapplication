from app.agents.state import AgentState
from app.config import Settings
from app.logfire import logfire

try:
    from langchain_groq import ChatGroq
except Exception as exc:
    logfire.warning("langchain_groq is unavailable; planner will use a fallback path: %s", exc)
    ChatGroq = None


# Portkey-backed LLM: fallback + cache + retry — same .invoke() interface as ChatGroq
llm = None
if ChatGroq is not None and Settings.GROQ_API_KEY:
    llm = ChatGroq(api_key=Settings.GROQ_API_KEY, model=Settings.GROQ_MODEL)
    logfire.warning("Planner LLM is unavailable; using a deterministic fallback path.")

def planner_node(state: AgentState):
    """
    The Planner determines if a search is needed based on the ENTIRE conversation.
    """
    # Get the conversation history (excluding the latest message)
    history = ""
    for msg in state["messages"][:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history += f"{role}: {msg['content']}\n"
    
    user_message = state["messages"][-1]["content"] if state["messages"] else ""
    
    prompt = f"""
    You are an intelligent Assistant Planner. 
    Analyze the conversation history and the latest user message.
    
    CONVERSATION HISTORY:
    {history}
    
    LATEST MESSAGE:
    "{user_message}"
    
    Task:
    1. If the latest message is a greeting (hi, hello) or a question that can be answered using ONLY the conversation history above (e.g., "what is my name"), respond with 'CONVERSATIONAL'.
    2. If it is a technical question about Kubernetes, Intel, or Networking that requires fresh documentation, output a refined search query.
    
    Output ONLY 'CONVERSATIONAL' or the search query.
    """
    
    with logfire.span("🧠 Planner Decision"):
        if llm is None:
            decision = "CONVERSATIONAL" if any(term in user_message.lower() for term in ["hi", "hello", "hey"]) else user_message.strip() or "CONVERSATIONAL"
            logfire.info("Using deterministic planner fallback: %s", decision)
        else:
            decision = llm.invoke(prompt).content.strip()
            logfire.info(f"Intent identified: {decision}")
    
    if decision == "CONVERSATIONAL":
        return {
            "current_query": "CONVERSATIONAL",
            "status": "Handling conversationally (using memory)...",
            "plan": ["Intent: Conversational/Memory", "Retrieval: Skipped"]
        }
    
    return {
        "current_query": decision,
        "status": f"Technical research needed. Searching for: {decision}",
        "plan": ["Intent: Technical", f"Search Term: {decision}"]
    }
