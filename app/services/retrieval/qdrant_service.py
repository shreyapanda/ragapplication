# app/services/retrieval/qdrant_service.py
from qdrant_client import QdrantClient
from app.config import settings
from app.services.retrieval.embeddings import embed_query
from app.logfire import logfire

_client = QdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY,
)


def search_enterprise_knowledge(query: str, limit: int = 15):
    """
    Embeds `query` and searches the configured Qdrant collection.
    Returns a list of dicts with 'content' plus any other payload fields,
    matching what retriever.py expects (doc['content'] for each result).
    """
    query_vector = embed_query(query)

    try:
        results = _client.query_points(
            collection_name=settings.QDRANT_COLLECTION,
            query=query_vector,
            limit=limit,
        ).points
    except Exception as e:
        logfire.error(f"Qdrant search failed: {e}")
        raise

    return [
        {"content": hit.payload.get("content", ""), "score": hit.score, **hit.payload}
        for hit in results
    ]