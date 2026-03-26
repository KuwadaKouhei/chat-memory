from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path


# Low-quality patterns to filter out
_GREETING_PATTERNS = re.compile(
    r"^(?:こんにちは|こんばんは|おはよう|ありがとう|thank(?:s| you)|hi|hello|hey|yes|no|ok|はい|いいえ|うん|了解|承知)"
    r"[\s!！。.]*$",
    re.IGNORECASE,
)

_ERROR_ONLY_PATTERNS = re.compile(
    r"^(?:error|エラー|exception|traceback|failed|失敗)",
    re.IGNORECASE,
)


def is_low_quality_chunk(
    user_text: str,
    assistant_text: str,
    min_user_len: int = 30,
    min_assistant_len: int = 50,
) -> bool:
    """Check if a Q&A chunk is too low quality to store."""
    user_stripped = user_text.strip()
    asst_stripped = assistant_text.strip()

    if len(user_stripped) < min_user_len or len(asst_stripped) < min_assistant_len:
        return True

    if _GREETING_PATTERNS.match(user_stripped):
        return True

    if _ERROR_ONLY_PATTERNS.match(asst_stripped) and len(asst_stripped) < 100:
        return True

    return False


@dataclass
class QAChunk:
    session_id: str
    project: str | None
    chunk_index: int
    role_user: str
    role_assistant: str
    timestamp: str | None = None


def _extract_text(content: list | str) -> str:
    """Extract text from assistant message content (array or string)."""
    if isinstance(content, str):
        return content.strip()
    texts = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            t = block.get("text", "").strip()
            if t:
                texts.append(t)
        elif isinstance(block, str):
            s = block.strip()
            if s:
                texts.append(s)
    return "\n".join(texts)


def _has_text_content(content: list | str) -> bool:
    """Check if content contains any text blocks (not just tool_result)."""
    if isinstance(content, str):
        return bool(content.strip())
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            if block.get("text", "").strip():
                return True
        elif isinstance(block, str) and block.strip():
            return True
    return False


def _extract_user_text(content: list | str) -> str:
    """Extract text from user message content."""
    if isinstance(content, str):
        return content.strip()
    texts = []
    for block in content:
        if isinstance(block, dict):
            if block.get("type") == "text":
                t = block.get("text", "").strip()
                if t:
                    texts.append(t)
        elif isinstance(block, str):
            s = block.strip()
            if s:
                texts.append(s)
    return "\n".join(texts)


def parse_transcript(
    jsonl_path: str | Path,
    session_id: str = "",
    project: str | None = None,
    max_user_len: int = 2000,
    max_asst_len: int = 4000,
    min_chunk_len: int = 20,
) -> list[QAChunk]:
    """Parse a JSONL transcript file into Q&A chunks.

    Algorithm:
    1. Read JSONL line by line
    2. Accumulate user text on type="user"
    3. Accumulate assistant text on type="assistant"
    4. When next user message arrives, finalize previous Q&A pair as a chunk
    5. Only extract text content (skip tool_use, tool_result, etc.)
    """
    path = Path(jsonl_path)
    if not path.exists():
        return []

    chunks: list[QAChunk] = []
    current_user: list[str] = []
    current_assistant: list[str] = []
    current_timestamp: str | None = None
    chunk_index = 0

    def finalize_chunk() -> None:
        nonlocal chunk_index, current_user, current_assistant, current_timestamp
        user_text = "\n".join(current_user).strip()[:max_user_len]
        asst_text = "\n".join(current_assistant).strip()[:max_asst_len]

        if len(user_text) >= min_chunk_len and len(asst_text) >= min_chunk_len:
            if not is_low_quality_chunk(user_text, asst_text):
                chunks.append(
                    QAChunk(
                        session_id=session_id,
                        project=project,
                        chunk_index=chunk_index,
                        role_user=user_text,
                        role_assistant=asst_text,
                        timestamp=current_timestamp,
                    )
                )
                chunk_index += 1

        current_user = []
        current_assistant = []
        current_timestamp = None

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue

        msg_type = entry.get("type", "")

        if msg_type == "user":
            message = entry.get("message", {})
            content = message.get("content", "")

            # Skip tool_result-only messages (they are sent as type="user"
            # but are not actual user input)
            if not _has_text_content(content):
                continue

            # New user message: finalize previous Q&A pair if we have both parts
            if current_user and current_assistant:
                finalize_chunk()
            elif current_assistant:
                # Assistant without user (shouldn't happen normally), reset
                current_assistant = []

            text = _extract_user_text(content)
            if text:
                current_user.append(text)
            if current_timestamp is None:
                current_timestamp = entry.get("timestamp")

        elif msg_type == "assistant":
            message = entry.get("message", {})
            content = message.get("content", [])
            text = _extract_text(content)
            if text:
                current_assistant.append(text)

    # Finalize last Q&A pair
    if current_user and current_assistant:
        finalize_chunk()

    return chunks
