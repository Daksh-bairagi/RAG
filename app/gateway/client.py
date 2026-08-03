from app.config import settings
from langchain_groq import ChatGroq


def get_langchain_llm(feature: str = "rag", temperature: float = 0) -> ChatGroq:
    """
    Return the direct Groq-backed chat model used by LangGraph nodes.

    The feature argument is kept so callers can identify their model purpose
    without caring about the concrete LLM provider.
    """
    if not settings.GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is missing. Set it in the environment before starting the app.")

    return ChatGroq(
        api_key=settings.GROQ_API_KEY,
        model=settings.GROQ_MODEL,
        temperature=temperature,
        tags=["enterprise-rag", feature, settings.GROQ_MODEL],
        metadata={
            "feature": feature,
            "model": settings.GROQ_MODEL,
            "temperature": temperature,
            "_user": "rag-system",
            "environment": "production",
        },
    )
