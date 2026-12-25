from __future__ import annotations

import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

from .config import get_settings


def build_fts5_query(raw_query: str) -> str:
    """Safely quote alphanumeric tokens for SQLite FTS5 MATCH queries (prevents punctuation crashes)."""
    tokens = re.findall(r"[A-Za-z0-9_]+", (raw_query or "").strip())
    if not tokens:
        return ""
    return " ".join(f'"{t}"' for t in tokens)

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS goals (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    horizon     TEXT NOT NULL DEFAULT 'skill' CHECK (horizon IN ('monthly', 'quarterly', 'skill')),
    status      TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'completed', 'paused', 'archived')),
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS resources (
    id                 TEXT PRIMARY KEY,
    resource_kind      TEXT NOT NULL CHECK (resource_kind IN ('pdf', 'arxiv', 'web_doc')),
    url                TEXT,
    arxiv_id           TEXT,
    local_path         TEXT,
    title              TEXT NOT NULL,
    source_site        TEXT NOT NULL DEFAULT '',
    summary            TEXT NOT NULL DEFAULT '',
    sections_json      TEXT NOT NULL DEFAULT '[]',
    reading_guide_json TEXT NOT NULL DEFAULT '{}',
    created_at         TEXT NOT NULL,
    updated_at         TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS nodes (
    id                TEXT PRIMARY KEY,
    goal_id           TEXT REFERENCES goals(id) ON DELETE SET NULL,
    title             TEXT NOT NULL,
    description       TEXT NOT NULL DEFAULT '',
    node_type         TEXT NOT NULL DEFAULT 'reading' CHECK (node_type IN ('milestone', 'reading', 'lecture', 'coding', 'experiment', 'synthesis')),
    status            TEXT NOT NULL DEFAULT 'planned' CHECK (status IN ('planned', 'today', 'active', 'completed', 'deferred', 'archived')),
    allocated_minutes INTEGER NOT NULL DEFAULT 30,
    actual_seconds    INTEGER NOT NULL DEFAULT 0,
    active_started_at TEXT,
    scheduled_date    TEXT,
    resource_url      TEXT,
    resource_id       TEXT REFERENCES resources(id) ON DELETE SET NULL,
    position_x        REAL,
    position_y        REAL,
    completed_at      TEXT,
    completion_source TEXT NOT NULL DEFAULT 'manual' CHECK (completion_source IN ('manual', 'screen_agent')),
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS edges (
    id             TEXT PRIMARY KEY,
    source_node_id TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    target_node_id TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    edge_type      TEXT NOT NULL CHECK (edge_type IN ('parent_of', 'precedes', 'depends_on', 'sparked_by')),
    created_at     TEXT NOT NULL,
    UNIQUE (source_node_id, target_node_id, edge_type)
);

CREATE TABLE IF NOT EXISTS daily_sessions (
    date                   TEXT PRIMARY KEY,
    daily_goals_text       TEXT NOT NULL,
    time_budget_minutes    INTEGER NOT NULL,
    planned_block_minutes  INTEGER NOT NULL DEFAULT 90,
    reflection_minutes     INTEGER NOT NULL DEFAULT 10,
    draft_subgraph_json    TEXT NOT NULL DEFAULT '{}',
    approved_subgraph_json TEXT NOT NULL DEFAULT '{}',
    status                 TEXT NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'active', 'completed')),
    created_at             TEXT NOT NULL,
    updated_at             TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS focus_blocks (
    id                    TEXT PRIMARY KEY,
    session_date          TEXT NOT NULL REFERENCES daily_sessions(date) ON DELETE CASCADE,
    block_index           INTEGER NOT NULL,
    planned_duration_sec  INTEGER NOT NULL DEFAULT 5400,
    started_at            TEXT,
    paused_at             TEXT,
    accumulated_pause_sec INTEGER NOT NULL DEFAULT 0,
    ended_at              TEXT,
    unlocked_early        INTEGER NOT NULL DEFAULT 0,
    status                TEXT NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'running', 'paused', 'reflection_open', 'completed')),
    reflection_summary    TEXT NOT NULL DEFAULT '',
    created_at            TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS captures (
    id                        TEXT PRIMARY KEY,
    focus_block_id            TEXT REFERENCES focus_blocks(id) ON DELETE SET NULL,
    active_node_id            TEXT REFERENCES nodes(id) ON DELETE SET NULL,
    traversed_chain_json      TEXT NOT NULL DEFAULT '[]',
    captured_at               TEXT NOT NULL,
    block_offset_sec          INTEGER NOT NULL DEFAULT 0,
    capture_kind              TEXT NOT NULL CHECK (capture_kind IN ('aha', 'citation', 'idea', 'question', 'resource')),
    raw_text                  TEXT NOT NULL,
    selected_quote            TEXT,
    source_url                TEXT,
    source_title              TEXT,
    user_importance           INTEGER NOT NULL CHECK (user_importance BETWEEN 1 AND 5),
    question_resolved         INTEGER NOT NULL DEFAULT 0,
    enrichment_status         TEXT NOT NULL DEFAULT 'pending' CHECK (enrichment_status IN ('pending', 'enriched', 'failed')),
    resource_id               TEXT REFERENCES resources(id) ON DELETE SET NULL,
    llm_context_summary       TEXT,
    llm_relevance_score       REAL,
    reading_guide_json        TEXT NOT NULL DEFAULT '{}',
    llm_recommended_action    TEXT CHECK (llm_recommended_action IN ('today_subnode', 'future_branch', 'do_it_later', 'note_only')),
    llm_recommended_parent_id TEXT REFERENCES nodes(id) ON DELETE SET NULL,
    user_allocated_minutes    INTEGER,
    triage_decision           TEXT,
    triaged_at                TEXT,
    markdown_path             TEXT
);

CREATE TABLE IF NOT EXISTS do_it_later (
    id                TEXT PRIMARY KEY,
    capture_id        TEXT REFERENCES captures(id) ON DELETE SET NULL,
    resource_id       TEXT REFERENCES resources(id) ON DELETE SET NULL,
    goal_id           TEXT REFERENCES goals(id) ON DELETE SET NULL,
    title             TEXT NOT NULL,
    priority          INTEGER NOT NULL CHECK (priority BETWEEN 1 AND 5),
    urgency           TEXT NOT NULL DEFAULT 'medium' CHECK (urgency IN ('low', 'medium', 'high')),
    allocated_minutes INTEGER,
    reason            TEXT NOT NULL DEFAULT '',
    status            TEXT NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'promoted', 'dismissed')),
    created_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sync_events (
    seq          INTEGER PRIMARY KEY AUTOINCREMENT,
    event_uuid   TEXT UNIQUE NOT NULL,
    origin       TEXT NOT NULL CHECK (origin IN ('mac', 'hpc')),
    event_type   TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sync_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS captures_fts USING fts5(
    capture_id UNINDEXED,
    raw_text,
    selected_quote,
    llm_context_summary
);
"""


def ensure_dirs(data_dir: Optional[Path] = None) -> Path:
    base = data_dir or get_settings().data_dir
    base.mkdir(parents=True, exist_ok=True)
    for sub in ("data", "data/daily", "data/notes", "data/resources", "data/pdfs"):
        (base / sub).mkdir(parents=True, exist_ok=True)
    return base


def init_db(data_dir: Optional[Path] = None) -> Path:
    base = ensure_dirs(data_dir)
    db_path = base / "planner.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()
    return db_path


@contextmanager
def get_conn(data_dir: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    base = ensure_dirs(data_dir)
    db_path = base / "planner.db"
    if not db_path.exists():
        init_db(base)
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
