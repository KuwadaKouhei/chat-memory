from __future__ import annotations

import math
import sqlite3
import struct
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta

from .config import config
from .db import get_memories_by_ids, get_memory_dates, get_retrieval_counts
from .embedder import embed_query


@dataclass
class SearchResult:
    memory_id: int
    session_id: str
    project: str | None
    role_user: str
    role_assistant: str
    created_at: str
    score: float
    fts_rank: int | None = None
    vec_rank: int | None = None


def _serialize_f32(vec: list[float]) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec)


def search_fts(
    conn: sqlite3.Connection, query: str, limit: int | None = None
) -> list[tuple[int, float]]:
    """FTS5 trigram keyword search.

    Returns: [(memory_id, bm25_score), ...] ordered by relevance.
    """
    limit = limit or config.fts_candidate_limit
    # Escape double quotes in query for FTS5
    escaped = query.replace('"', '""')
    try:
        rows = conn.execute(
            """SELECT m.id, memories_fts.rank
               FROM memories_fts
               JOIN memories m ON m.id = memories_fts.rowid
               WHERE memories_fts MATCH ?
               ORDER BY memories_fts.rank
               LIMIT ?""",
            (f'"{escaped}"', limit),
        ).fetchall()
        return [(row[0], row[1]) for row in rows]
    except sqlite3.OperationalError:
        return []


def search_vector(
    conn: sqlite3.Connection, query: str, limit: int | None = None
) -> list[tuple[int, float]]:
    """sqlite-vec vector similarity search (cosine distance).

    Returns: [(memory_id, distance), ...] ordered by similarity.
    """
    limit = limit or config.vec_candidate_limit
    query_vec = embed_query(query)
    rows = conn.execute(
        """SELECT memory_id, distance
           FROM memories_vec
           WHERE embedding MATCH ?
             AND k = ?
           ORDER BY distance""",
        (_serialize_f32(query_vec), limit),
    ).fetchall()
    return [(row[0], row[1]) for row in rows]


def reciprocal_rank_fusion(
    fts_results: list[tuple[int, float]],
    vec_results: list[tuple[int, float]],
    k: int | None = None,
) -> dict[int, float]:
    """Combine two ranked lists using RRF.

    RRF score = sum(1 / (k + rank_i)) for each ranking.
    """
    k = k or config.rrf_k
    scores: dict[int, float] = {}
    for rank, (mid, _) in enumerate(fts_results, start=1):
        scores[mid] = scores.get(mid, 0.0) + 1.0 / (k + rank)
    for rank, (mid, _) in enumerate(vec_results, start=1):
        scores[mid] = scores.get(mid, 0.0) + 1.0 / (k + rank)
    return scores


def apply_time_decay(
    scores: dict[int, float],
    memory_dates: dict[int, str],
    half_life_days: float | None = None,
) -> dict[int, float]:
    """Apply time decay: older memories get lower scores.

    decay = 0.5 ^ (age_days / half_life_days)
    """
    half_life = half_life_days or config.half_life_days
    jst = timezone(timedelta(hours=9))
    now = datetime.now(jst)
    decayed = {}
    for mid, score in scores.items():
        date_str = memory_dates.get(mid)
        if date_str:
            try:
                created = datetime.fromisoformat(date_str).replace(tzinfo=jst)
            except ValueError:
                created = now
        else:
            created = now
        age_days = max((now - created).total_seconds() / 86400, 0)
        decay = 0.5 ** (age_days / half_life)
        decayed[mid] = score * decay
    return decayed


def apply_retrieval_boost(
    scores: dict[int, float],
    retrieval_counts: dict[int, int],
) -> dict[int, float]:
    """Boost scores for frequently retrieved memories.

    boost = 1 + log(1 + retrieval_count) * 0.1
    """
    boosted = {}
    for mid, score in scores.items():
        count = retrieval_counts.get(mid, 0)
        boost = 1.0 + math.log(1 + count) * 0.1
        boosted[mid] = score * boost
    return boosted


def apply_project_boost(
    scores: dict[int, float],
    memories: dict[int, dict],
    current_project: str | None,
    boost_factor: float | None = None,
) -> dict[int, float]:
    """Boost scores for memories from the same project."""
    if not current_project:
        return scores
    factor = boost_factor or config.same_project_boost
    boosted = {}
    for mid, score in scores.items():
        mem = memories.get(mid)
        if mem and mem.get("project") == current_project:
            boosted[mid] = score * factor
        else:
            boosted[mid] = score
    return boosted


def apply_mmr(
    sorted_ids: list[int],
    vec_results: list[tuple[int, float]],
    scores: dict[int, float],
    limit: int,
    lambda_param: float | None = None,
) -> list[int]:
    """Apply Maximal Marginal Relevance for result diversity.

    MMR selects results that are both relevant and diverse.
    Uses vector search distances as a proxy for inter-document similarity.
    """
    lam = lambda_param if lambda_param is not None else config.mmr_lambda
    if lam >= 1.0 or len(sorted_ids) <= limit:
        return sorted_ids[:limit]

    # Build distance lookup: memory_id -> rank in vec_results (as similarity proxy)
    vec_rank_map = {mid: rank for rank, (mid, _) in enumerate(vec_results, 1)}

    selected: list[int] = []
    candidates = list(sorted_ids)

    while candidates and len(selected) < limit:
        best_id = None
        best_mmr_score = -float("inf")

        for cid in candidates:
            relevance = scores.get(cid, 0.0)

            # Max similarity to already-selected items (based on rank proximity)
            max_sim = 0.0
            if selected:
                c_rank = vec_rank_map.get(cid, len(vec_results))
                for sid in selected:
                    s_rank = vec_rank_map.get(sid, len(vec_results))
                    # Rank-based similarity: closer ranks = more similar
                    rank_diff = abs(c_rank - s_rank)
                    sim = 1.0 / (1.0 + rank_diff)
                    max_sim = max(max_sim, sim)

            mmr_score = lam * relevance - (1 - lam) * max_sim
            if mmr_score > best_mmr_score:
                best_mmr_score = mmr_score
                best_id = cid

        if best_id is not None:
            selected.append(best_id)
            candidates.remove(best_id)

    return selected


def hybrid_search(
    conn: sqlite3.Connection,
    query: str,
    limit: int | None = None,
    project_filter: str | None = None,
    current_project: str | None = None,
) -> list[SearchResult]:
    """Main hybrid search: FTS5 + vector + RRF + time decay + project boost + retrieval boost + MMR."""
    limit = limit or config.default_search_limit

    fts_results = search_fts(conn, query)
    vec_results = search_vector(conn, query)

    rrf_scores = reciprocal_rank_fusion(fts_results, vec_results)

    if not rrf_scores:
        return []

    all_ids = list(rrf_scores.keys())
    memory_dates = get_memory_dates(conn, all_ids)
    final_scores = apply_time_decay(rrf_scores, memory_dates)

    # Proposal 3: Retrieval boosting
    if config.retrieval_boost_enabled:
        retrieval_counts = get_retrieval_counts(conn, all_ids)
        final_scores = apply_retrieval_boost(final_scores, retrieval_counts)

    # Fetch memories early for project boost
    memories = get_memories_by_ids(conn, all_ids)

    # Proposal 5: Cross-project relevance boost
    final_scores = apply_project_boost(final_scores, memories, current_project)

    # Build rank lookup for diagnostics
    fts_rank_map = {mid: rank for rank, (mid, _) in enumerate(fts_results, 1)}
    vec_rank_map = {mid: rank for rank, (mid, _) in enumerate(vec_results, 1)}

    # Sort by final score descending
    sorted_ids = sorted(final_scores, key=lambda mid: final_scores[mid], reverse=True)

    # Apply project filter if specified
    if project_filter:
        sorted_ids = [mid for mid in sorted_ids if memories.get(mid, {}).get("project") == project_filter]

    # Proposal 4: MMR for diversity
    sorted_ids = apply_mmr(sorted_ids, vec_results, final_scores, limit)

    results = []
    for mid in sorted_ids:
        mem = memories.get(mid)
        if not mem:
            continue
        results.append(
            SearchResult(
                memory_id=mid,
                session_id=mem["session_id"],
                project=mem["project"],
                role_user=mem["role_user"],
                role_assistant=mem["role_assistant"],
                created_at=mem["created_at"],
                score=final_scores[mid],
                fts_rank=fts_rank_map.get(mid),
                vec_rank=vec_rank_map.get(mid),
            )
        )

    return results
