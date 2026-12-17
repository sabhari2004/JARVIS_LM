"""
memory_manager.py
Strict Context and Memory Isolation Manager for JARVIS Multi-Persona Platform.
Provides private SQLite-backed conversation histories and facts per persona.
"""

import os
import time
import datetime
import sqlite3
import threading
from typing import List, Dict, Any, Optional

def get_db_path() -> str:
    env_dir = os.environ.get("JARVIS_DATA_DIR")
    if env_dir:
        os.makedirs(env_dir, exist_ok=True)
        return os.path.join(env_dir, "memory.db")
    local_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".jarvis")
    if os.path.exists(local_dir) and os.access(local_dir, os.W_OK):
        return os.path.join(local_dir, "memory.db")
    home_dir = os.path.expanduser("~/.jarvis")
    try:
        os.makedirs(home_dir, exist_ok=True)
        test_file = os.path.join(home_dir, ".test_write")
        with open(test_file, "w") as f:
            f.write("1")
        os.remove(test_file)
        return os.path.join(home_dir, "memory.db")
    except OSError:
        os.makedirs(local_dir, exist_ok=True)
        return os.path.join(local_dir, "memory.db")

DB_PATH = get_db_path()
DB_DIR = os.path.dirname(DB_PATH)

_db: Optional[sqlite3.Connection] = None
_db_lock = threading.RLock()


def init_db(db_path: str = DB_PATH) -> None:
    """Initialize database and migrate schema to support strict persona isolation."""
    global _db
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    with _db_lock:
        _db = sqlite3.connect(db_path, check_same_thread=False)
        _db.row_factory = sqlite3.Row

        # Create base tables if they don't exist
        _db.executescript(
            """
            CREATE TABLE IF NOT EXISTS turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL,
                role TEXT,
                content TEXT,
                persona_id TEXT DEFAULT 'jarvis',
                session_id TEXT DEFAULT 'default'
            );

            CREATE TABLE IF NOT EXISTS actions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL,
                command TEXT,
                result TEXT,
                persona_id TEXT DEFAULT 'jarvis'
            );

            CREATE TABLE IF NOT EXISTS facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL,
                text TEXT,
                persona_id TEXT DEFAULT 'jarvis'
            );

            CREATE TABLE IF NOT EXISTS shared_memory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL,
                category TEXT,
                key TEXT UNIQUE,
                value TEXT
            );

            CREATE TABLE IF NOT EXISTS chat_sessions (
                id TEXT PRIMARY KEY,
                persona_id TEXT DEFAULT 'jarvis',
                day_key TEXT NOT NULL,
                title TEXT NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                summary TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT
            );
            """
        )
        _db.commit()

        # Schema migration check: ensure persona_id exists in turns/actions/facts if table was pre-existing
        _ensure_column("turns", "persona_id", "TEXT DEFAULT 'jarvis'")
        _ensure_column("turns", "session_id", "TEXT DEFAULT 'default'")
        _ensure_column("actions", "persona_id", "TEXT DEFAULT 'jarvis'")
        _ensure_column("facts", "persona_id", "TEXT DEFAULT 'jarvis'")


def _ensure_column(table: str, column: str, col_type: str) -> None:
    """Safely add column to existing SQLite table if not already present."""
    if _db is None:
        return
    cur = _db.execute(f"PRAGMA table_info({table})")
    cols = [r[1] for r in cur.fetchall()]
    if column not in cols:
        try:
            _db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_type}")
            _db.commit()
            print(f"[MemoryManager] Migrated {table}: added {column}")
        except Exception as e:
            print(f"[MemoryManager] Column migration note: {e}")


def _query(sql: str, args: tuple = (), fetch: bool = False) -> List[Any]:
    if _db is None:
        init_db()
    with _db_lock:
        assert _db is not None
        cur = _db.execute(sql, args)
        rows = cur.fetchall() if fetch else []
        _db.commit()
    return rows


# ---------------------------------------------------------------- Turns (Private) ----
def add_turn(persona_id: str, role: str, content: str, session_id: str = "default") -> None:
    """Record a conversational turn strictly tagged with the owning persona_id."""
    pid = persona_id.lower().strip()
    _query(
        "INSERT INTO turns (ts, role, content, persona_id, session_id) VALUES (?, ?, ?, ?, ?)",
        (time.time(), role, content, pid, session_id)
    )


def get_recent_turns(persona_id: str, limit: int = 15, session_id: Optional[str] = None) -> List[Dict[str, str]]:
    """Retrieve isolated conversation history for a specific persona ONLY."""
    pid = persona_id.lower().strip()
    if session_id:
        rows = _query(
            "SELECT role, content FROM turns WHERE persona_id=? AND session_id=? ORDER BY id DESC LIMIT ?",
            (pid, session_id, limit),
            fetch=True
        )
    else:
        rows = _query(
            "SELECT role, content FROM turns WHERE persona_id=? ORDER BY id DESC LIMIT ?",
            (pid, limit),
            fetch=True
        )
    # Return chronological order (oldest to newest)
    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


def clear_persona_turns(persona_id: str) -> int:
    """Clear conversation history for one persona without affecting others."""
    pid = persona_id.lower().strip()
    with _db_lock:
        assert _db is not None
        cur = _db.execute("DELETE FROM turns WHERE persona_id=?", (pid,))
        _db.execute("DELETE FROM chat_sessions WHERE persona_id=?", (pid,))
        count = cur.rowcount
        _db.commit()
    return count


def create_session(persona_id: str, day_key: Optional[str] = None, title: Optional[str] = None) -> Dict[str, Any]:
    """Create a fresh daily chat session for a persona."""
    pid = persona_id.lower().strip()
    now = time.time()
    dkey = day_key or datetime.date.today().strftime("%Y-%m-%d")
    rows = _query("SELECT id FROM chat_sessions WHERE persona_id=? AND day_key=?", (pid, dkey), fetch=True)
    existing_ids = {r["id"] for r in rows}
    base_id = f"{pid}:{dkey}"
    if base_id not in existing_ids:
        sid = base_id
        default_title = f"Chat — {datetime.date.fromisoformat(dkey):%a %d %b %Y}"
    else:
        idx = 2
        while f"{base_id}_{idx}" in existing_ids:
            idx += 1
        sid = f"{base_id}_{idx}"
        default_title = f"New Chat #{idx} — {datetime.date.fromisoformat(dkey):%d %b}"
    final_title = (title or default_title).strip()
    _query(
        "INSERT INTO chat_sessions (id, persona_id, day_key, title, created_at, updated_at, summary) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (sid, pid, dkey, final_title, now, now, ""),
    )
    return {"id": sid, "persona_id": pid, "day_key": dkey, "title": final_title, "created_at": now, "updated_at": now}


def get_or_create_daily_session(persona_id: str, day_key: Optional[str] = None) -> Dict[str, Any]:
    """Continue today's latest chat session if present, otherwise create a new one for today."""
    pid = persona_id.lower().strip()
    dkey = day_key or datetime.date.today().strftime("%Y-%m-%d")
    rows = _query(
        "SELECT id, persona_id, day_key, title, created_at, updated_at FROM chat_sessions "
        "WHERE persona_id=? AND day_key=? ORDER BY updated_at DESC, created_at DESC LIMIT 1",
        (pid, dkey),
        fetch=True,
    )
    if rows:
        return dict(rows[0])
    return create_session(pid, day_key=dkey)


def list_sessions(persona_id: str, limit: int = 40) -> List[Dict[str, Any]]:
    """List daily chat sessions newest-first."""
    pid = persona_id.lower().strip()
    rows = _query(
        "SELECT id, persona_id, day_key, title, created_at, updated_at FROM chat_sessions "
        "WHERE persona_id=? ORDER BY day_key DESC, updated_at DESC LIMIT ?",
        (pid, limit),
        fetch=True,
    )
    return [dict(r) for r in rows]


# ---------------------------------------------------------------- Facts (Private) ----
def add_fact(persona_id: str, text: str) -> None:
    """Store private fact remembered specifically by this persona."""
    pid = persona_id.lower().strip()
    _query(
        "INSERT INTO facts (ts, text, persona_id) VALUES (?, ?, ?)",
        (time.time(), text, pid)
    )


def get_facts(persona_id: str) -> List[str]:
    """Retrieve private facts for this persona."""
    pid = persona_id.lower().strip()
    rows = _query("SELECT text FROM facts WHERE persona_id=? ORDER BY id", (pid,), fetch=True)
    return [r["text"] for r in rows]


def clear_persona_facts(persona_id: str) -> int:
    """Clear private facts for one persona."""
    pid = persona_id.lower().strip()
    with _db_lock:
        assert _db is not None
        cur = _db.execute("DELETE FROM facts WHERE persona_id=?", (pid,))
        count = cur.rowcount
        _db.commit()
    return count


# ---------------------------------------------------------------- Actions (Private) ----
def log_action(persona_id: str, command: str, result: str) -> None:
    """Log an executed action under the persona's private namespace."""
    pid = persona_id.lower().strip()
    _query(
        "INSERT INTO actions (ts, command, result, persona_id) VALUES (?, ?, ?, ?)",
        (time.time(), command, result, pid)
    )


def get_recent_actions(persona_id: str, limit: int = 10) -> List[Dict[str, Any]]:
    """Retrieve recent executed actions for a persona."""
    pid = persona_id.lower().strip()
    rows = _query(
        "SELECT ts, command, result FROM actions WHERE persona_id=? ORDER BY id DESC LIMIT ?",
        (pid, limit),
        fetch=True
    )
    return [dict(r) for r in rows]


# ---------------------------------------------------------------- Shared User Memory ----
def get_shared_facts() -> List[Dict[str, str]]:
    """Retrieve globally shared user preferences/facts accessible to authorized personas."""
    rows = _query("SELECT category, key, value FROM shared_memory ORDER BY id", fetch=True)
    return [dict(r) for r in rows]


def set_shared_fact(category: str, key: str, value: str) -> None:
    """Store or update a shared fact explicitly designated as shared."""
    _query(
        "INSERT INTO shared_memory (ts, category, key, value) VALUES (?, ?, ?, ?) "
        "ON CONFLICT(key) DO UPDATE SET ts=excluded.ts, category=excluded.category, value=excluded.value",
        (time.time(), category, key, value)
    )


def delete_shared_fact(key: str) -> bool:
    """Delete a shared user preference."""
    with _db_lock:
        assert _db is not None
        cur = _db.execute("DELETE FROM shared_memory WHERE key=?", (key,))
        _db.commit()
        return cur.rowcount > 0


# ---------------------------------------------------------------- Metadata / Summaries ----
def get_meta(key: str, default: str = "") -> str:
    rows = _query("SELECT value FROM meta WHERE key=?", (key,), fetch=True)
    return rows[0]["value"] if rows else default


def set_meta(key: str, value: str) -> None:
    _query(
        "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, value)
    )


# ---------------------------------------------------------------- Data Export / Audit ----
def export_persona_data(persona_id: str) -> Dict[str, Any]:
    """Export complete private dataset for an individual persona."""
    pid = persona_id.lower().strip()
    return {
        "persona_id": pid,
        "turns": get_recent_turns(pid, limit=100),
        "facts": get_facts(pid),
        "actions": get_recent_actions(pid, limit=50)
    }


# Auto-initialize
init_db()
