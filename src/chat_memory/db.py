from __future__ import annotations

import sqlite3
import struct
from pathlib import Path

import sqlite_vec

from .config import config
from .parser import QAChunk

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS memories (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT NOT NULL,
    project         TEXT,
    chunk_index     INTEGER NOT NULL,
    role_user       TEXT NOT NULL,
    role_assistant  TEXT NOT NULL,
    created_at      TEXT NOT NULL DEFAULT (datetime('now', '+9 hours')),
    retrieval_count INTEGER NOT NULL DEFAULT 0,
    last_retrieved_at TEXT
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id  TEXT PRIMARY KEY,
    project     TEXT,
    ended_at    TEXT DEFAULT (datetime('now', '+9 hours')),
    chunk_count INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_memories_session ON memories(session_id);
CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(created_at);
CREATE INDEX IF NOT EXISTS idx_memories_project ON memories(project);
"""

_FTS_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    role_user,
    role_assistant,
    content='memories',
    content_rowid='id',
    tokenize='trigram'
);
"""

_FTS_TRIGGERS_SQL = """
CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, role_user, role_assistant)
    VALUES (new.id, new.role_user, new.role_assistant);
END;

CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, role_user, role_assistant)
    VALUES('delete', old.id, old.role_user, old.role_assistant);
END;

CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, role_user, role_assistant)
    VALUES('delete', old.id, old.role_user, old.role_assistant);
    INSERT INTO memories_fts(rowid, role_user, role_assistant)
    VALUES (new.id, new.role_user, new.role_assistant);
END;
"""

_VEC_SQL = f"""
CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec USING vec0(
    memory_id INTEGER PRIMARY KEY,
    embedding float[{config.embedding_dim}]
);
"""


def _serialize_f32(vec: list[float]) -> bytes:
    """Serialize a float list into bytes for sqlite-vec."""
    return struct.pack(f"{len(vec)}f", *vec)


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Get a SQLite connection with sqlite-vec loaded."""
    path = db_path or config.db_path
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(path))
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)

    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA cache_size=-65536")  # 64MB cache

    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    """Apply schema migrations for new columns."""
    cursor = conn.execute("PRAGMA table_info(memories)")
    columns = {row[1] for row in cursor.fetchall()}
    if "retrieval_count" not in columns:
        conn.execute("ALTER TABLE memories ADD COLUMN retrieval_count INTEGER NOT NULL DEFAULT 0")
    if "last_retrieved_at" not in columns:
        conn.execute("ALTER TABLE memories ADD COLUMN last_retrieved_at TEXT")

    # Migrate existing UTC timestamps to JST (+9 hours)
    # Check if migration is needed by looking for a marker in sessions table
    marker = conn.execute(
        "SELECT 1 FROM sessions WHERE session_id = '__jst_migrated__'"
    ).fetchone()
    if marker is None:
        conn.execute(
            "UPDATE memories SET created_at = datetime(created_at, '+9 hours') WHERE created_at IS NOT NULL"
        )
        conn.execute(
            "UPDATE memories SET last_retrieved_at = datetime(last_retrieved_at, '+9 hours') WHERE last_retrieved_at IS NOT NULL"
        )
        conn.execute(
            "UPDATE sessions SET ended_at = datetime(ended_at, '+9 hours') WHERE ended_at IS NOT NULL"
        )
        conn.execute(
            "INSERT INTO sessions (session_id, project, chunk_count) VALUES ('__jst_migrated__', NULL, 0)"
        )
        conn.commit()


def init_db(conn: sqlite3.Connection) -> None:
    """Initialize database schema."""
    conn.executescript(_SCHEMA_SQL)
    conn.executescript(_FTS_SQL)
    conn.executescript(_FTS_TRIGGERS_SQL)
    conn.execute(_VEC_SQL)
    _migrate(conn)
    conn.commit()


def is_session_saved(conn: sqlite3.Connection, session_id: str) -> bool:
    """Check if a session has already been saved (idempotency)."""
    row = conn.execute(
        "SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)
    ).fetchone()
    return row is not None


def save_chunks(
    conn: sqlite3.Connection,
    chunks: list[QAChunk],
    embeddings: list[list[float]],
    session_id: str,
    project: str | None = None,
) -> int:
    """Save Q&A chunks with their embeddings to the database.

    Returns the number of chunks saved.
    """
    if not chunks:
        return 0

    cursor = conn.cursor()
    try:
        for chunk, emb in zip(chunks, embeddings):
            cursor.execute(
                """INSERT INTO memories (session_id, project, chunk_index, role_user, role_assistant, created_at)
                   VALUES (?, ?, ?, ?, ?, datetime('now', '+9 hours'))""",
                (session_id, project, chunk.chunk_index, chunk.role_user, chunk.role_assistant),
            )
            memory_id = cursor.lastrowid
            cursor.execute(
                "INSERT INTO memories_vec (memory_id, embedding) VALUES (?, ?)",
                (memory_id, _serialize_f32(emb)),
            )

        cursor.execute(
            """INSERT OR REPLACE INTO sessions (session_id, project, chunk_count)
               VALUES (?, ?, ?)""",
            (session_id, project, len(chunks)),
        )
        conn.commit()
        return len(chunks)
    except Exception:
        conn.rollback()
        raise


def get_memory_dates(conn: sqlite3.Connection, memory_ids: list[int]) -> dict[int, str]:
    """Get created_at dates for given memory IDs."""
    if not memory_ids:
        return {}
    placeholders = ",".join("?" * len(memory_ids))
    rows = conn.execute(
        f"SELECT id, created_at FROM memories WHERE id IN ({placeholders})",
        memory_ids,
    ).fetchall()
    return {row[0]: row[1] for row in rows}


def get_memories_by_ids(conn: sqlite3.Connection, memory_ids: list[int]) -> dict[int, dict]:
    """Get full memory records by IDs."""
    if not memory_ids:
        return {}
    placeholders = ",".join("?" * len(memory_ids))
    rows = conn.execute(
        f"""SELECT id, session_id, project, role_user, role_assistant, created_at
            FROM memories WHERE id IN ({placeholders})""",
        memory_ids,
    ).fetchall()
    return {
        row[0]: {
            "id": row[0],
            "session_id": row[1],
            "project": row[2],
            "role_user": row[3],
            "role_assistant": row[4],
            "created_at": row[5],
        }
        for row in rows
    }


def get_stats(conn: sqlite3.Connection) -> dict:
    """Get database statistics."""
    memory_count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    session_count = conn.execute("SELECT COUNT(*) FROM sessions WHERE session_id != '__jst_migrated__'").fetchone()[0]
    oldest = conn.execute("SELECT MIN(created_at) FROM memories").fetchone()[0]
    newest = conn.execute("SELECT MAX(created_at) FROM memories").fetchone()[0]
    return {
        "memory_count": memory_count,
        "session_count": session_count,
        "oldest": oldest,
        "newest": newest,
    }


def increment_retrieval_count(conn: sqlite3.Connection, memory_ids: list[int]) -> None:
    """Increment retrieval_count and update last_retrieved_at for given memory IDs."""
    if not memory_ids:
        return
    placeholders = ",".join("?" * len(memory_ids))
    conn.execute(
        f"""UPDATE memories
            SET retrieval_count = retrieval_count + 1,
                last_retrieved_at = datetime('now', '+9 hours')
            WHERE id IN ({placeholders})""",
        memory_ids,
    )
    conn.commit()


def get_retrieval_counts(conn: sqlite3.Connection, memory_ids: list[int]) -> dict[int, int]:
    """Get retrieval_count for given memory IDs."""
    if not memory_ids:
        return {}
    placeholders = ",".join("?" * len(memory_ids))
    rows = conn.execute(
        f"SELECT id, retrieval_count FROM memories WHERE id IN ({placeholders})",
        memory_ids,
    ).fetchall()
    return {row[0]: row[1] for row in rows}


def find_similar_memories(
    conn: sqlite3.Connection,
    embedding: list[float],
    threshold: float = 0.92,
    limit: int = 1,
) -> list[tuple[int, float]]:
    """Find memories with cosine similarity above threshold.

    Returns [(memory_id, distance), ...].
    sqlite-vec uses cosine distance: similarity = 1 - distance.
    """
    k = limit + 10  # fetch extra to filter
    rows = conn.execute(
        """SELECT memory_id, distance
           FROM memories_vec
           WHERE embedding MATCH ?
             AND k = ?
           ORDER BY distance""",
        (_serialize_f32(embedding), k),
    ).fetchall()
    # cosine distance: 0 = identical; threshold in similarity = 1 - distance
    max_distance = 1.0 - threshold
    return [(row[0], row[1]) for row in rows if row[1] <= max_distance][:limit]


def purge_old(conn: sqlite3.Connection, older_than_days: int, dry_run: bool = False) -> int:
    """Delete memories older than specified days. Returns count of affected rows."""
    count = conn.execute(
        "SELECT COUNT(*) FROM memories WHERE created_at < datetime('now', '+9 hours', ?)",
        (f"-{older_than_days} days",),
    ).fetchone()[0]

    if dry_run or count == 0:
        return count

    # Get IDs to delete from vec table too
    ids = [
        row[0]
        for row in conn.execute(
            "SELECT id FROM memories WHERE created_at < datetime('now', '+9 hours', ?)",
            (f"-{older_than_days} days",),
        ).fetchall()
    ]
    if ids:
        placeholders = ",".join("?" * len(ids))
        conn.execute(f"DELETE FROM memories_vec WHERE memory_id IN ({placeholders})", ids)
        conn.execute(f"DELETE FROM memories WHERE id IN ({placeholders})", ids)
        # Clean up sessions with no remaining memories
        conn.execute(
            """DELETE FROM sessions WHERE session_id NOT IN
               (SELECT DISTINCT session_id FROM memories)"""
        )
        conn.commit()
    return count
