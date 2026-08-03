import logfire
import time

from app.agents.state import AgentState
from app.gateway import get_langchain_llm
from app.services.tracing import elapsed_ms, extract_llm_usage


llm = get_langchain_llm(feature="responder", temperature=0.1)


def generate_node(state: AgentState):
    """
    Synthesizes a response using both documentation context and conversation history.
    """
    query = state["current_query"]
    trace_id = state.get("trace_id", "unknown")

    history_str = ""
    for msg in state["messages"][:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_str += f"{role}: {msg['content']}\n"

    user_msg = state["messages"][-1]["content"] if state["messages"] else ""
    prompt = ""

    if query == "CONVERSATIONAL":
        logfire.info("Generating conversational response using memory.", trace_id=trace_id)
        prompt = f"""
        You are a friendly and helpful Enterprise AI Assistant.
        Answer the user's latest message using the CONVERSATION HISTORY below.

        CONVERSATION HISTORY:
        {history_str}

        LATEST MESSAGE:
        "{user_msg}"
        """
    else:
        logfire.info("Generating technical RAG response.", trace_id=trace_id)
        max_context_chars = 25000
        full_context = ""

        for doc in state["documents"]:
            if len(full_context) + len(doc) < max_context_chars:
                full_context += doc + "\n\n"
            else:
                logfire.warning("Context truncated to fit Groq TPM limits.")
                break

        prompt = f"""
        You are a Senior Technical Architect.
        Answer the question using the TECHNICAL CONTEXT provided.

        TECHNICAL CONTEXT:
        {full_context}

        CONVERSATION HISTORY:
        {history_str}

        USER QUESTION:
        "{user_msg}"
        """

    start_time = time.perf_counter()
    with logfire.span(
        "LLM Synthesis",
        trace_id=trace_id,
        query_type="conversational" if query == "CONVERSATIONAL" else "technical",
        messages_count=len(state.get("messages", [])),
        documents_count=len(state.get("documents", [])),
        prompt_chars=len(prompt),
    ):
        try:
            response = llm.invoke(prompt)
            content = response.content
            usage = extract_llm_usage(response)
            logfire.info(
                "Response synthesised via LLM.",
                trace_id=trace_id,
                llm_latency_ms=elapsed_ms(start_time),
                response_chars=len(content),
                model_name=getattr(llm, "model_name", None),
                **usage,
            )

            return {
                "final_answer": content,
                "status": "Response generated.",
                "plan": state["plan"],
                "messages": [{"role": "assistant", "content": content}],
            }

        except Exception as e:
            logfire.error(f"LLM Generation failed: {e}", trace_id=trace_id)
            raise e
