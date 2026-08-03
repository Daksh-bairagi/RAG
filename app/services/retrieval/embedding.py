import os
import logfire
import requests
from typing import Optional
from app.config import settings

BATCH_SIZE = 50
_MODEL_DIMS = {
    "jina-embeddings-v5-text-nano": 768,
    "jina-embeddings-v5-text-small": 1024,
    "jina-embeddings-v4": 2048,
    "jina-embeddings-v3": 1024,
    "jina-clip-v2": 1024,
}
_FALLBACK_DIM = 768  # all-mpnet-base-v2

_active_model = None
_model_type: str | None = None  # "gemini" or "fallback"


# ── Model initialisation ───────────────────────────────────────────────────────

def _probe_embedding_provider():
    """Probe for an embeddings provider. Preference order:
    1. Jina provider when configured via `JINA_EMBEDDING_ENDPOINT` / `JINA_API_KEY`
    2. sentence-transformers fallback
    Returns a model-like object with `embed_query` and `embed_documents`, or None to use fallback.
    """

    # 1) Jina provider via HTTP API
    jina_endpoint = getattr(settings, "JINA_EMBEDDING_ENDPOINT", None)
    jina_key = getattr(settings, "JINA_API_KEY", None)
    jina_model = getattr(settings, "JINA_EMBEDDING_MODEL", "jina-embeddings-v5-text-nano")
    if jina_endpoint:
        logfire.info(f"Using Jina embeddings connector at {jina_endpoint}")

        class JinaEmbeddingsClient:
            def __init__(self, endpoint: str, model: str, api_key: Optional[str] = None):
                self.endpoint = endpoint.rstrip("/")
                self.model = model
                self.api_key = api_key
                self.session = requests.Session()
                self.session.headers.update({"Accept": "application/json", "Content-Type": "application/json"})
                if api_key:
                    self.session.headers.update({"Authorization": f"Bearer {api_key}"})

            def _post(self, path: str, payload: dict):
                url = f"{self.endpoint}{path}"
                try:
                    resp = self.session.post(url, json=payload, timeout=30)
                    if not resp.ok:
                        raise RuntimeError(f"status={resp.status_code} body={resp.text[:1000]}")
                    return resp.json()
                except Exception as e:
                    raise RuntimeError(f"Jina embeddings request failed: {e}")

            def embed_query(self, query: str):
                j = self._post("", self._payload([query], task="retrieval.query"))
                emb = self._extract_embeddings(j)
                if emb:
                    return emb[0]
                raise RuntimeError(f"Jina embedding endpoint did not return embeddings for query: {j}")

            def embed_documents(self, docs: list[str]):
                j = self._post("", self._payload(docs, task="retrieval.passage"))
                emb = self._extract_embeddings(j)
                if emb and len(emb) == len(docs):
                    return emb
                raise RuntimeError(f"Jina embedding endpoint did not return embeddings for documents: {j}")

            def _payload(self, texts: list[str], task: str):
                payload = {"model": self.model, "input": texts}
                payload["task"] = task
                return payload

            def _extract_embeddings(self, obj: dict):
                # Accept a few common response shapes
                if not obj:
                    return None
                # Direct key
                if isinstance(obj.get("embeddings"), list):
                    return obj.get("embeddings")
                # Some services return {'data': [{'embedding': [...]}, ...]}
                data = obj.get("data") or obj.get("results")
                if isinstance(data, list):
                    embs = []
                    for item in data:
                        if isinstance(item, dict) and item.get("embedding"):
                            embs.append(item.get("embedding"))
                    if embs:
                        return embs
                # OpenAI-like shape: {'data': [{'embedding': [...]}, ...]}
                if isinstance(obj.get("data"), list) and obj["data"] and obj["data"][0].get("embedding"):
                    return [d.get("embedding") for d in obj.get("data")]
                return None

        return JinaEmbeddingsClient(endpoint=jina_endpoint, model=jina_model, api_key=jina_key)

    logfire.warning("No Jina connector available — will use sentence-transformers fallback.")
    return None


def _load_fallback():
    from sentence_transformers import SentenceTransformer
    logfire.info("Loading sentence-transformers fallback (all-mpnet-base-v2, 768-dim).")
    return SentenceTransformer("all-mpnet-base-v2")


def _init():
    """Initialise embedding model once per process. Called lazily on first use."""
    global _active_model, _model_type
    if _active_model is not None:
        return

    provider = _probe_embedding_provider()
    if provider:
        _active_model = provider
        _model_type = "jina"
    else:
        _active_model = _load_fallback()
        _model_type = "fallback"


# ── Public helpers ─────────────────────────────────────────────────────────────

def get_embedding_dim() -> int:
    """Return the vector dimension for the active model. Call after _init()."""
    _init()
    if _model_type == "jina":
        model_name = getattr(settings, "JINA_EMBEDDING_MODEL", "jina-embeddings-v5-text-nano")
        return _MODEL_DIMS.get(model_name, _FALLBACK_DIM)
    return _FALLBACK_DIM


# ── Batch embedding with retry ─────────────────────────────────────────────────

def _embed_batch(batch: list[str]) -> list[list[float]]:
    if _model_type == "jina":
        return _active_model.embed_documents(batch)
    return _active_model.encode(batch, show_progress_bar=False).tolist()


# ── Public API (same signatures as before) ─────────────────────────────────────

def embed_query(query: str) -> list[float]:
    _init()
    if _model_type == "jina":
        return _active_model.embed_query(query)
    return _active_model.encode([query])[0].tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    _init()
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        with logfire.span("Embed batch", model=_model_type, start=i, size=len(batch)):
            all_embeddings.extend(_embed_batch(batch))
    return all_embeddings
