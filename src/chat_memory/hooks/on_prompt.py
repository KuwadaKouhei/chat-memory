"""UserPromptSubmit hook: Search relevant memories and inject as systemMessage."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ..config import config
from ..db import get_connection, increment_retrieval_count, init_db
from ..search import SearchResult, hybrid_search


def _relevance_label(score: float, top_score: float) -> str:
    """Map score to relevance label."""
    ratio = score / top_score if top_score > 0 else 0
    if ratio >= 0.7:
        return "high"
    if ratio >= 0.4:
        return "medium"
    return "low"


def _age_label(created_at: str) -> str:
    """Convert created_at to human-readable age."""
    try:
        jst = timezone(timedelta(hours=9))
        created = datetime.fromisoformat(created_at).replace(tzinfo=jst)
        now = datetime.now(jst)
        days = max(int((now - created).total_seconds() / 86400), 0)
        if days == 0:
            return "today"
        if days == 1:
            return "1d"
        return f"{days}d"
    except (ValueError, TypeError):
        return "unknown"


def _project_name(project: str | None) -> str:
    """Extract short project name from full path."""
    if not project:
        return "unknown"
    return Path(project).name


def _dynamic_text_limit(score: float, top_score: float, base: int) -> int:
    """Higher-scoring memories get more text displayed."""
    ratio = score / top_score if top_score > 0 else 0.5
    # Scale from 0.5x to 1.5x of base limit
    multiplier = 0.5 + ratio
    return int(base * multiplier)


def _format_memories(results: list[SearchResult]) -> str:
    """Format search results as structured XML for LLM consumption."""
    if not results:
        return ""
    top_score = results[0].score
    lines = []
    for r in results:
        relevance = _relevance_label(r.score, top_score)
        age = _age_label(r.created_at)
        proj = _project_name(r.project)
        user_limit = _dynamic_text_limit(r.score, top_score, 300)
        asst_limit = _dynamic_text_limit(r.score, top_score, 500)
        lines.append(f'<past_memory relevance="{relevance}" project="{proj}" age="{age}">')
        lines.append(f"<context>{r.role_user[:user_limit]}</context>")
        lines.append(f"<resolution>{r.role_assistant[:asst_limit]}</resolution>")
        lines.append("</past_memory>")
        lines.append("")
    return "\n".join(lines)


def _adaptive_filter(results: list[SearchResult]) -> list[SearchResult]:
    """Filter results based on adaptive score threshold."""
    if not results:
        return []
    top_score = results[0].score
    threshold = top_score * config.adaptive_score_threshold_ratio
    filtered = [r for r in results if r.score >= threshold]
    # Ensure min/max bounds
    min_r = config.adaptive_min_results
    max_r = config.adaptive_max_results
    if len(filtered) < min_r:
        filtered = results[:min_r]
    if len(filtered) > max_r:
        filtered = filtered[:max_r]
    return filtered


def main() -> None:
    try:
        hook_input = json.loads(sys.stdin.read())
    except (json.JSONDecodeError, EOFError):
        return

    user_prompt = hook_input.get("user_prompt", "")
    cwd = hook_input.get("cwd")

    # Skip short prompts (greetings, single words, etc.)
    if len(user_prompt.strip()) < 10:
        return

    conn = get_connection()
    init_db(conn)

    # Proposal 5: pass current_project for cross-project relevance boost
    results = hybrid_search(
        conn, user_prompt,
        limit=config.adaptive_max_results,
        project_filter=None,
        current_project=cwd,
    )

    # Proposal 1: Adaptive retrieval - dynamic result count
    results = _adaptive_filter(results)

    # Proposal 3: Record retrieval for boosting
    if results:
        memory_ids = [r.memory_id for r in results]
        increment_retrieval_count(conn, memory_ids)

    conn.close()

    if not results:
        return

    # Proposal 6: Structured injection format
    memory_text = _format_memories(results)
    output = {
        "systemMessage": f"【過去の関連記憶（参考情報）】\n{memory_text}"
    }
    print(json.dumps(output, ensure_ascii=False))


if __name__ == "__main__":
    main()
