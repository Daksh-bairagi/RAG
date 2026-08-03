import logfire
import time

from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.config import settings
from app.services.retrieval.embedding import embed_query
from app.services.retrieval.hybrid import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    collection_supports_hybrid,
    embed_sparse_query,
)


client = QdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY,
    check_compatibility=False,
)

_supports_hybrid: bool | None = None


def _collection_supports_hybrid() -> bool:
    global _supports_hybrid
    if _supports_hybrid is None:
        _supports_hybrid = collection_supports_hybrid(client, settings.QDRANT_COLLECTION)
    return _supports_hybrid


def _format_results(points) -> list[dict]:
    results = []
    for res in points:
        results.append(
            {
                "content": res.payload.get("text", ""),
                "source": res.payload.get("source", "Unknown"),
                "score": res.score,
            }
        )
    return results


def search_enterprise_knowledge(query: str, limit: int = 8):
    """
    Search the enterprise knowledge base with separate timing for embedding
    and the Qdrant network call.
    """
    total_start = time.perf_counter()

    try:
        embed_start = time.perf_counter()
        query_vector = embed_query(query)
        embed_latency_ms = round((time.perf_counter() - embed_start) * 1000, 2)
        logfire.info(
            "Query embedding complete",
            query_chars=len(query),
            embedding_dim=len(query_vector),
            embedding_latency_ms=embed_latency_ms,
        )
    except Exception as e:
        logfire.error(
            f"Embedding failed before Qdrant search: {e}",
            query_chars=len(query),
            error_type=type(e).__name__,
        )
        return []

    try:
        search_start = time.perf_counter()
        supports_hybrid = _collection_supports_hybrid()

        if supports_hybrid:
            sparse_query = embed_sparse_query(query)
            response = client.query_points(
                collection_name=settings.QDRANT_COLLECTION,
                prefetch=[
                    models.Prefetch(
                        query=query_vector,
                        using=DENSE_VECTOR_NAME,
                        limit=limit,
                    ),
                    models.Prefetch(
                        query=sparse_query,
                        using=SPARSE_VECTOR_NAME,
                        limit=limit,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                with_payload=True,
            )
            search_mode = "hybrid_rrf"
        else:
            response = client.query_points(
                collection_name=settings.QDRANT_COLLECTION,
                query=query_vector,
                limit=limit,
                with_payload=True,
            )
            search_mode = "dense"

        qdrant_latency_ms = round((time.perf_counter() - search_start) * 1000, 2)

        results = _format_results(response.points)

        top_score = results[0]["score"] if results else None
        logfire.info(
            "Qdrant search complete",
            search_mode=search_mode,
            query_chars=len(query),
            retrieved_count=len(results),
            top_score=top_score,
            qdrant_latency_ms=qdrant_latency_ms,
            total_latency_ms=round((time.perf_counter() - total_start) * 1000, 2),
        )
        return results
    except Exception as e:
        if _collection_supports_hybrid():
            logfire.warning(
                "Hybrid search failed, falling back to named dense search",
                query_chars=len(query),
                error_type=type(e).__name__,
                error=str(e),
            )
            try:
                search_start = time.perf_counter()
                response = client.query_points(
                    collection_name=settings.QDRANT_COLLECTION,
                    query=query_vector,
                    using=DENSE_VECTOR_NAME,
                    limit=limit,
                    with_payload=True,
                )
                results = _format_results(response.points)
                logfire.info(
                    "Dense fallback search complete",
                    search_mode="dense_named_fallback",
                    query_chars=len(query),
                    retrieved_count=len(results),
                    qdrant_latency_ms=round((time.perf_counter() - search_start) * 1000, 2),
                    total_latency_ms=round((time.perf_counter() - total_start) * 1000, 2),
                )
                return results
            except Exception as fallback_error:
                e = fallback_error

        logfire.error(
            f"Qdrant search failed: {e}",
            query_chars=len(query),
            error_type=type(e).__name__,
            total_latency_ms=round((time.perf_counter() - total_start) * 1000, 2),
        )
        return []
