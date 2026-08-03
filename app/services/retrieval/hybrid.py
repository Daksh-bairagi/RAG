import logfire
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.http import models


DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
SPARSE_MODEL_NAME = "Qdrant/bm25"

_sparse_model: SparseTextEmbedding | None = None


def _get_sparse_model() -> SparseTextEmbedding:
    global _sparse_model
    if _sparse_model is None:
        logfire.info("Initializing sparse BM25 embedding model", model=SPARSE_MODEL_NAME)
        _sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)
    return _sparse_model


def _to_qdrant_sparse_vector(sparse_embedding) -> models.SparseVector:
    return models.SparseVector(
        indices=[int(i) for i in sparse_embedding.indices],
        values=[float(v) for v in sparse_embedding.values],
    )


def embed_sparse_query(query: str) -> models.SparseVector:
    model = _get_sparse_model()
    return _to_qdrant_sparse_vector(next(model.query_embed(query)))


def embed_sparse_texts(texts: list[str]) -> list[models.SparseVector]:
    model = _get_sparse_model()
    return [_to_qdrant_sparse_vector(item) for item in model.embed(texts)]


def collection_supports_hybrid(client: QdrantClient, collection_name: str) -> bool:
    try:
        info = client.get_collection(collection_name)
        params = info.config.params
        vectors = params.vectors
        sparse_vectors = params.sparse_vectors
        return (
            isinstance(vectors, dict)
            and DENSE_VECTOR_NAME in vectors
            and isinstance(sparse_vectors, dict)
            and SPARSE_VECTOR_NAME in sparse_vectors
        )
    except Exception as e:
        logfire.warning(
            "Could not inspect Qdrant collection schema",
            collection_name=collection_name,
            error_type=type(e).__name__,
            error=str(e),
        )
        return False
