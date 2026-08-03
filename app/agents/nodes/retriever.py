import logfire
import time
from app.agents.state import AgentState
from app.services.retrieval.qdrant_service import search_enterprise_knowledge
from app.services.retrieval.ranking_service import rerank_documents

def retrieve_node(state: AgentState):
    """
    Performs vector search and semantic reranking for technical queries.
    """
    query = state["current_query"]
    trace_id = state.get("trace_id", "unknown")
    
    
    # Standard Retrieval Logic
    retrieval_start = time.perf_counter()
    with logfire.span("🔍 Knowledge Retrieval", trace_id=trace_id, query_chars=len(query)):
        logfire.info(f"Searching Qdrant for: {query}", trace_id=trace_id)
        raw_results = search_enterprise_knowledge(query, limit=15)
        logfire.info(
            f"Retrieved {len(raw_results)} candidates from Vector DB",
            trace_id=trace_id,
            retrieved_candidates=len(raw_results),
        )
        
        doc_contents = [doc['content'] for doc in raw_results]
        
        rerank_start = time.perf_counter()
        with logfire.span("⚖️ Semantic Reranking", trace_id=trace_id, candidates=len(doc_contents)):
            reranked_contents = rerank_documents(query, doc_contents, top_n=5)
            logfire.info(
                "Reranking complete. Kept top 5 most relevant chunks.",
                trace_id=trace_id,
                rerank_latency_ms=round((time.perf_counter() - rerank_start) * 1000, 2),
                reranked_count=len(reranked_contents),
            )
            
        formatted_docs = [f"CONTENT: {doc}" for doc in reranked_contents]
        logfire.info(
            "Retrieval node complete",
            trace_id=trace_id,
            total_latency_ms=round((time.perf_counter() - retrieval_start) * 1000, 2),
            final_doc_count=len(formatted_docs),
        )
    
    return {
        "documents": formatted_docs,
        "status": f"Found technical context.",
        "plan": state["plan"] + ["Context Retrieved"]
    }
