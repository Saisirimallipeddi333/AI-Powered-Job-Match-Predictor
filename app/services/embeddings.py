from functools import lru_cache
from typing import List, Tuple

from langchain.embeddings import HuggingFaceEmbeddings

from app.config import settings


@lru_cache(maxsize=1)
def get_embedding_model() -> HuggingFaceEmbeddings:
    """Load and cache the Hugging Face sentence transformer model."""
    return HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL_NAME)


def embed_text(text: str) -> List[float]:
    """Embed a single text string into a dense vector."""
    model = get_embedding_model()
    return model.embed_query(text)


def embed_pair(text1: str, text2: str) -> Tuple[list[float], list[float]]:
    """Embed two documents at once for efficiency."""
    model = get_embedding_model()
    vectors = model.embed_documents([text1, text2])
    return vectors[0], vectors[1]
