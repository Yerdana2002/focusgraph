from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from backend.app.db import build_fts5_query, get_conn, init_db
from backend.app.state_machine import (
    apply_reflection_decisions,
    create_capture,
    create_edge,
    create_goal,
    create_node,
    enrich_capture,
    unlock_reflection_early,
)


@pytest.fixture()
def isolated_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    data_dir = tmp_path / "focusgraph_storage"
    monkeypatch.setenv("FOCUSGRAPH_DATA_DIR", str(data_dir))
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    init_db(data_dir)
    return data_dir


def test_sqlite_wal_foreign_keys_and_no_ai_time_estimation_columns(isolated_data_dir: Path) -> None:
    expected_tables = {
        "goals",
        "resources",
        "nodes",
        "edges",
        "daily_sessions",
        "focus_blocks",
        "captures",
        "do_it_later",
        "sync_events",
        "sync_meta",
        "captures_fts",
    }
    forbidden_columns = {"estimated_minutes", "estimated_read_minutes", "llm_effort_minutes"}

    with get_conn(isolated_data_dir) as conn:
        journal = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(journal).lower() == "wal"

        fk_enabled = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert fk_enabled == 1

        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')").fetchall()
        }
        assert expected_tables.issubset(tables)

        for tbl in expected_tables - {"captures_fts"}:
            cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
            assert forbidden_columns.isdisjoint(cols), f"Forbidden AI time-estimation column in {tbl}: {cols & forbidden_columns}"

        node_cols = {r["name"] for r in conn.execute("PRAGMA table_info(nodes)").fetchall()}
        assert {"allocated_minutes", "actual_seconds", "active_started_at", "completion_source"}.issubset(node_cols)


def test_sqlite_check_and_unique_constraints(isolated_data_dir: Path) -> None:
    with get_conn(isolated_data_dir) as conn:
        g = create_goal(conn, "Master Vision Transformers")
        n1 = create_node(conn, title="Read ViT §3.1", allocated_minutes=40, goal_id=g["id"], data_dir=isolated_data_dir)
        n2 = create_node(conn, title="Code PatchEmbed", allocated_minutes=50, goal_id=g["id"], data_dir=isolated_data_dir)

        # Importance CHECK(1..5) enforced by SQLite
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """INSERT INTO captures
                   (id, captured_at, capture_kind, raw_text, user_importance)
                   VALUES ('bad_imp_0', '2026-12-21T00:00:00Z', 'aha', 'invalid low', 0)"""
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """INSERT INTO captures
                   (id, captured_at, capture_kind, raw_text, user_importance)
                   VALUES ('bad_imp_6', '2026-12-21T00:00:00Z', 'aha', 'invalid high', 6)"""
            )

        # completion_source CHECK('manual' | 'screen_agent') enforced by SQLite
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE nodes SET completion_source = 'invalid_source' WHERE id = ?", (n1["id"],))

        # Duplicate edge safely ignored via UNIQUE(source, target, edge_type)
        e1 = create_edge(conn, n1["id"], n2["id"], edge_type="precedes")
        e2 = create_edge(conn, n1["id"], n2["id"], edge_type="precedes")
        assert e1["id"] == e2["id"]
        edge_count = conn.execute(
            "SELECT COUNT(*) FROM edges WHERE source_node_id = ? AND target_node_id = ? AND edge_type = 'precedes'",
            (n1["id"], n2["id"]),
        ).fetchone()[0]
        assert edge_count == 1


@pytest.mark.asyncio
async def test_fts5_sanitized_search_and_markdown_json_mirror(isolated_data_dir: Path) -> None:
    with get_conn(isolated_data_dir) as conn:
        g = create_goal(conn, "Vision Transformers & MONAI")
        n1 = create_node(
            conn,
            title="Implement ViT-Tiny with torch.nn.MultiheadAttention",
            allocated_minutes=60,
            node_type="coding",
            status="active",
            goal_id=g["id"],
            data_dir=isolated_data_dir,
        )
        c1 = create_capture(
            conn,
            raw_text="In ViT-Tiny, does torch.nn.MultiheadAttention require ref [14] scaling when spatial_dims=3?",
            user_importance=5,
            capture_kind="question",
            selected_quote="attn_mask shape (N * num_heads, L, S)",
            source_url="https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html",
            source_title="MultiheadAttention — PyTorch Docs",
            data_dir=isolated_data_dir,
        )
        await enrich_capture(conn, c1["id"], data_dir=isolated_data_dir)

        # Verify FTS5 queries containing hyphens, dots, brackets, equals, and empty string never crash
        for q, should_match in [
            ("ViT-Tiny", True),
            ("torch.nn.MultiheadAttention", True),
            ("ref [14]", True),
            ("spatial_dims=3", True),
            ("", False),
            ("   ---...[]  ", False),
        ]:
            fts_q = build_fts5_query(q)
            if not fts_q:
                assert should_match is False
                continue
            rows = conn.execute(
                "SELECT capture_id FROM captures_fts WHERE captures_fts MATCH ?",
                (fts_q,),
            ).fetchall()
            matched_ids = [r["capture_id"] for r in rows]
            assert (c1["id"] in matched_ids) is should_match, f"FTS5 query '{q}' -> '{fts_q}' failed"

        # Unlock reflection & file capture to Do It Later so every mirror artifact is populated
        unlock_reflection_early(conn, reason="Mirror verification", data_dir=isolated_data_dir)
        apply_reflection_decisions(
            conn,
            [{"capture_id": c1["id"], "action": "do_it_later", "priority": 5, "urgency": "high", "allocated_minutes": 35}],
            reflection_note="Verified dual SQLite + Markdown mirror.",
            data_dir=isolated_data_dir,
        )

    # Verify all human-readable plain files on disk (no Obsidian required)
    master_json = isolated_data_dir / "data" / "master_graph.json"
    assert master_json.exists()
    mg = json.loads(master_json.read_text(encoding="utf-8"))
    assert len(mg["goals"]) == 1
    assert any(n["id"] == n1["id"] for n in mg["nodes"])

    note_md = Path(c1["markdown_path"])
    assert note_md.exists()
    note_txt = note_md.read_text(encoding="utf-8")
    assert "user_importance: 5" in note_txt
    assert f"active_node: {n1['id']}" in note_txt
    assert "traversed_chain:" in note_txt
    assert "attn_mask shape (N * num_heads, L, S)" in note_txt
    assert "triage_decision: do_it_later" in note_txt

    later_md = isolated_data_dir / "data" / "do_it_later.md"
    assert later_md.exists()
    later_txt = later_md.read_text(encoding="utf-8")
    assert "5/5" in later_txt
    assert "35m" in later_txt

    daily_files = list((isolated_data_dir / "data" / "daily").glob("*.md"))
    assert len(daily_files) == 1
    daily_txt = daily_files[0].read_text(encoding="utf-8")
    assert "Devoted: 60m" in daily_txt
    assert "```mermaid" in daily_txt
    assert "flowchart TD" in daily_txt
