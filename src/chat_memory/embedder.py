from __future__ import annotations

import numpy as np

from .config import config

_model = None


def get_model():
    """Load model as singleton (first call downloads ~1.2GB)."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(config.model_name)
    return _model


def embed_document(text: str) -> list[float]:
    """Embed a document text with Ruri v3 document prefix."""
    model = get_model()
    prefixed = f"検索文書: {text[:config.embed_max_length]}"
    embedding = model.encode([prefixed], normalize_embeddings=True)
    return embedding[0].astype(np.float32).tolist()


def embed_query(text: str) -> list[float]:
    """Embed a query text with Ruri v3 query prefix."""
    model = get_model()
    prefixed = f"検索クエリ: {text[:config.embed_max_length]}"
    embedding = model.encode([prefixed], normalize_embeddings=True)
    return embedding[0].astype(np.float32).tolist()


def embed_documents_batch(texts: list[str]) -> list[list[float]]:
    """Embed multiple documents in batch."""
    model = get_model()
    prefixed = [f"検索文書: {t[:config.embed_max_length]}" for t in texts]
    embeddings = model.encode(prefixed, normalize_embeddings=True, batch_size=32)
    return embeddings.astype(np.float32).tolist()


def chunk_to_embed_text(role_user: str, role_assistant: str) -> str:
    """Create embedding text from a Q&A pair."""
    half = config.embed_max_length // 2
    user_part = role_user[:half]
    asst_part = role_assistant[:half]
    return f"{user_part}\n{asst_part}"
