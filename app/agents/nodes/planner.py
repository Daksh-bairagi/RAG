import logfire
import time

from app.agents.state import AgentState
from app.gateway import get_langchain_llm
from app.services.tracing import elapsed_ms


llm = get_langchain_llm(feature="planner")


def planner_node(state: AgentState):
    """
    The Planner determines if a search is needed based on the entire conversation.
    """
    history = ""
    for msg in state["messages"][:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history += f"{role}: {msg['content']}\n"

    user_message = state["messages"][-1]["content"] if state["messages"] else ""
    trace_id = state.get("trace_id", "unknown")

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

    start_time = time.perf_counter()
    with logfire.span(
        "Planner Decision",
        trace_id=trace_id,
        messages_count=len(state.get("messages", [])),
        history_chars=len(history),
        user_message_chars=len(user_message),
    ):
        decision = llm.invoke(prompt).content.strip()
        logfire.info(f"Intent identified: {decision}", trace_id=trace_id, planner_latency_ms=elapsed_ms(start_time))

    if decision == "CONVERSATIONAL":
        return {
            "current_query": "CONVERSATIONAL",
            "status": "Handling conversationally (using memory)...",
            "plan": ["Intent: Conversational/Memory", "Retrieval: Skipped"],
        }

    return {
        "current_query": decision,
        "status": f"Technical research needed. Searching for: {decision}",
        "plan": ["Intent: Technical", f"Search Term: {decision}"],
    }
