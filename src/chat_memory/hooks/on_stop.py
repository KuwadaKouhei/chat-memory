"""Stop hook: Save conversation transcript to memory on session end."""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from ..config import config
from ..db import find_similar_memories, get_connection, init_db, is_session_saved, save_chunks
from ..embedder import chunk_to_embed_text, embed_documents_batch
from ..parser import QAChunk, parse_transcript

# Debug logging
_LOG_PATH = Path.home() / "chat-memory" / "data" / "hook_stop.log"
logging.basicConfig(
    filename=str(_LOG_PATH),
    level=logging.DEBUG,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger(__name__)


def _find_transcript(session_id: str) -> Path | None:
    """Search for a transcript JSONL file by session ID."""
    for project_dir in config.claude_projects_dir.iterdir():
        if not project_dir.is_dir():
            continue
        candidate = project_dir / f"{session_id}.jsonl"
        if candidate.exists():
            return candidate
    return None


def main() -> None:
    log.info("=== Stop hook started ===")
    try:
        raw = sys.stdin.read()
        log.debug("stdin raw length: %d", len(raw))
        hook_input = json.loads(raw)
    except (json.JSONDecodeError, EOFError) as e:
        log.error("Failed to parse stdin: %s", e)
        return

    session_id = hook_input.get("session_id", "")
    log.info("session_id=%s, keys=%s", session_id, list(hook_input.keys()))
    if not session_id:
        log.warning("No session_id, aborting")
        return

    transcript_path = hook_input.get("transcript_path")
    cwd = hook_input.get("cwd")
    log.info("transcript_path=%s, cwd=%s", transcript_path, cwd)

    conn = get_connection()
    init_db(conn)

    if is_session_saved(conn, session_id):
        log.info("Session already saved, skipping")
        conn.close()
        return

    # Find transcript file
    jsonl_path = None
    if transcript_path:
        p = Path(transcript_path)
        if p.exists():
            jsonl_path = p
            log.info("Using transcript_path: %s", p)
        else:
            log.warning("transcript_path does not exist: %s", p)
    if not jsonl_path:
        jsonl_path = _find_transcript(session_id)
        if jsonl_path:
            log.info("Found transcript via search: %s", jsonl_path)
        else:
            log.error("Transcript NOT FOUND for session %s", session_id)
    if not jsonl_path:
        conn.close()
        return

    # Parse transcript into Q&A chunks
    chunks = parse_transcript(
        jsonl_path,
        session_id=session_id,
        project=cwd,
        max_user_len=config.max_user_text_length,
        max_asst_len=config.max_assistant_text_length,
        min_chunk_len=config.min_chunk_length,
    )
    log.info("Parsed %d chunks from transcript", len(chunks))
    if not chunks:
        log.warning("No chunks after parsing, aborting")
        conn.close()
        return

    # Generate embeddings in batch
    texts = [chunk_to_embed_text(c.role_user, c.role_assistant) for c in chunks]
    embeddings = embed_documents_batch(texts)
    log.info("Generated %d embeddings", len(embeddings))

    # Proposal 4: Semantic deduplication - skip chunks too similar to existing memories
    dedup_chunks: list[QAChunk] = []
    dedup_embeddings: list[list[float]] = []
    threshold = config.dedup_similarity_threshold
    for chunk, emb in zip(chunks, embeddings):
        similar = find_similar_memories(conn, emb, threshold=threshold, limit=1)
        if not similar:
            dedup_chunks.append(chunk)
            dedup_embeddings.append(emb)
        else:
            log.debug("Chunk %d deduped (similar to existing memory)", chunk.chunk_index)

    log.info("After dedup: %d/%d chunks remaining", len(dedup_chunks), len(chunks))

    # Save to database
    saved = save_chunks(conn, dedup_chunks, dedup_embeddings, session_id=session_id, project=cwd)
    log.info("Saved %d chunks for session %s", saved, session_id)
    conn.close()


if __name__ == "__main__":
    main()
