import logging

import pinecone

from app.config import settings

logger = logging.getLogger(__name__)

_pinecone_initialized = False
_index = None


def _init_pinecone() -> None:
    global _pinecone_initialized, _index

    if _pinecone_initialized:
        return

    if not settings.PINECONE_API_KEY:
        raise RuntimeError("PINECONE_API_KEY is not set in environment/.env")
    if not settings.PINECONE_ENVIRONMENT:
        raise RuntimeError("PINECONE_ENVIRONMENT is not set in environment/.env")

    pinecone.init(
        api_key=settings.PINECONE_API_KEY,
        environment=settings.PINECONE_ENVIRONMENT,
    )

    existing_names: list[str] = []
    try:
        indexes = pinecone.list_indexes()
        existing_names = [idx.name for idx in indexes]
    except Exception:
        existing_names = pinecone.list_indexes()

    if settings.PINECONE_INDEX_NAME not in existing_names:
        pinecone.create_index(
            name=settings.PINECONE_INDEX_NAME,
            dimension=384,
            metric="cosine",
        )

    _index = pinecone.Index(settings.PINECONE_INDEX_NAME)
    _pinecone_initialized = True
    logger.info("Pinecone initialized with index %s", settings.PINECONE_INDEX_NAME)


def get_index():
    global _index
    if not _pinecone_initialized or _index is None:
        _init_pinecone()
    return _index


def upsert_vector(id: str, vector: list[float], metadata: dict, namespace: str) -> None:
    index = get_index()
    index.upsert(vectors=[(id, vector, metadata)], namespace=namespace)


def search_similar(vector: list[float], namespace: str, top_k: int = 5):
    index = get_index()
    results = index.query(
        vector=vector,
        top_k=top_k,
        include_metadata=True,
        namespace=namespace,
    )
    return results.matches
