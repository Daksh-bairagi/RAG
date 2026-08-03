import os
from dotenv import load_dotenv
from urllib.parse import urlparse, urlunparse

# Load environment variables
load_dotenv()

class Settings:
    # --- VECTOR DB (QDRANT) ---
    QDRANT_URL = os.getenv("QDRANT_CLUSTER_ENDPOINT")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
    QDRANT_COLLECTION = "enterprise_rag"

    # --- REASONING ENGINE (GROQ) ---
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_MODEL = "llama-3.3-70b-versatile"
    
    # --- OBSERVABILITY ---
    LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "true")
    LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
    LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "rag_scale_test")
    LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
    # --- JINA Embeddings (placeholder) ---
    # Optional: endpoint or API key for a Jina embeddings provider connector
    JINA_EMBEDDING_ENDPOINT = os.getenv("JINA_EMBEDDING_ENDPOINT", "https://api.jina.ai/v1/embeddings")
    JINA_API_KEY = os.getenv("JINA_API_KEY")
    JINA_EMBEDDING_MODEL = os.getenv("JINA_EMBEDDING_MODEL", "jina-embeddings-v5-text-small")


def _normalize_qdrant_url(url: str | None) -> str | None:
    """
    Qdrant Cloud works reliably for this project when the REST endpoint is
    pinned to port 443. The SDK otherwise falls back to 6333 and times out.
    """
    if not url:
        return None

    parsed = urlparse(url)
    if parsed.port is not None:
        return url

    if not parsed.netloc:
        return url

    return urlunparse(parsed._replace(netloc=f"{parsed.netloc}:443"))

# Apply LangChain environment variables for automatic tracing
os.environ["LANGCHAIN_TRACING_V2"] = os.getenv("LANGSMITH_TRACING", "true")
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGSMITH_API_KEY", "")
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGSMITH_PROJECT", "rag_scale_test")
os.environ["LANGCHAIN_ENDPOINT"] = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

settings = Settings()
settings.QDRANT_URL = _normalize_qdrant_url(settings.QDRANT_URL)
