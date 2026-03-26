from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    # Database
    db_path: Path = field(
        default_factory=lambda: Path.home() / "chat-memory" / "data" / "memory.db"
    )

    # Embedding model
    model_name: str = "cl-nagoya/ruri-v3-310m"
    embedding_dim: int = 1024

    # Search parameters
    rrf_k: int = 60
    half_life_days: float = 30.0
    default_search_limit: int = 10
    fts_candidate_limit: int = 50
    vec_candidate_limit: int = 50

    # Adaptive retrieval (proposal 1)
    adaptive_max_results: int = 5
    adaptive_min_results: int = 1
    adaptive_score_threshold_ratio: float = 0.4  # drop results below top_score * ratio

    # Cross-project relevance (proposal 5)
    same_project_boost: float = 1.5

    # Retrieval boosting (proposal 3)
    retrieval_boost_enabled: bool = True

    # Deduplication (proposal 4)
    dedup_similarity_threshold: float = 0.92  # cosine similarity threshold
    mmr_lambda: float = 0.7  # MMR diversity-relevance tradeoff (1.0=pure relevance)

    # Chunking
    max_user_text_length: int = 2000
    max_assistant_text_length: int = 4000
    min_chunk_length: int = 20
    embed_max_length: int = 512

    # Quality filtering (proposal 2)
    quality_min_user_length: int = 30
    quality_min_assistant_length: int = 50

    # Claude Code transcript search path
    claude_projects_dir: Path = field(
        default_factory=lambda: Path.home() / ".claude" / "projects"
    )


config = Config()
