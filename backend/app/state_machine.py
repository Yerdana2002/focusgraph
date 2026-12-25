from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import get_settings
from .graph_service import (
    compute_auto_layout,
    format_minutes,
    get_active_and_next_nodes,
    get_traversed_chain,
    live_actual_seconds,
    new_id,
    now_utc,
    now_utc_iso,
    parse_iso,
    render_ascii_tree,
    render_mermaid_graph,
    today_date_str,
)
from .llm_openrouter import contextualize_capture, propose_morning_subgraph
from .markdown_mirror import mirror_all, write_capture_markdown, write_daily_markdown
from .skimmer import analyze_resource, resolve_citation_metadata


def compute_block_clock(block: Dict[str, Any]) -> Dict[str, Any]:
    planned = int(block.get("planned_duration_sec") or 5400)
    status = block.get("status", "queued")
    started = parse_iso(block.get("started_at"))
    paused_total = int(block.get("accumulated_pause_sec") or 0)

    if not started or status == "queued":
        return {"elapsed_sec": 0, "remaining_sec": planned, "progress_pct": 0.0}

    if status == "paused":
        end_ref = parse_iso(block.get("paused_at")) or now_utc()
    elif status in ("reflection_open", "completed"):
        end_ref = parse_iso(block.get("ended_at")) or now_utc()
    else:
        end_ref = now_utc()

    elapsed = max(0, int((end_ref - started).total_seconds()) - paused_total)
    remaining = max(0, planned - elapsed)
    pct = min(100.0, round((elapsed / max(1, planned)) * 100.0, 1))
    return {"elapsed_sec": elapsed, "remaining_sec": remaining, "progress_pct": pct}


def _pause_active_node_timer(conn: sqlite3.Connection) -> None:
    now = now_utc()
    now_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = conn.execute(
        "SELECT id, actual_seconds, active_started_at FROM nodes WHERE status = 'active' AND active_started_at IS NOT NULL"
    ).fetchall()
    for r in rows:
        started = parse_iso(r["active_started_at"])
        delta = int(max(0, (now - started).total_seconds())) if started else 0
        conn.execute(
            "UPDATE nodes SET actual_seconds = ?, active_started_at = NULL, updated_at = ? WHERE id = ?",
            (int(r["actual_seconds"] or 0) + delta, now_iso, r["id"]),
        )


def _resume_active_node_timer(conn: sqlite3.Connection) -> None:
    now_iso = now_utc_iso()
    conn.execute(
        "UPDATE nodes SET active_started_at = ?, updated_at = ? WHERE status = 'active' AND active_started_at IS NULL",
        (now_iso, now_iso),
    )


def refresh_active_block(conn: sqlite3.Connection) -> Optional[Dict[str, Any]]:
    row = conn.execute(
        "SELECT * FROM focus_blocks WHERE status IN ('running', 'paused', 'reflection_open', 'queued') "
        "ORDER BY created_at DESC LIMIT 1"
    ).fetchone()
    if not row:
        return None
    block = dict(row)
    clock = compute_block_clock(block)
    if block["status"] == "running" and clock["elapsed_sec"] >= int(block["planned_duration_sec"]):
        now_iso = now_utc_iso()
        conn.execute(
            "UPDATE focus_blocks SET status = 'reflection_open', ended_at = ? WHERE id = ?",
            (now_iso, block["id"]),
        )
        _pause_active_node_timer(conn)
        block["status"] = "reflection_open"
        block["ended_at"] = now_iso
        clock = compute_block_clock(block)
    block.update(clock)
    return block


def ensure_default_goal(conn: sqlite3.Connection, title: str = "Continuous Mastery Graph") -> str:
    row = conn.execute("SELECT id FROM goals WHERE status = 'active' ORDER BY created_at ASC LIMIT 1").fetchone()
    if row:
        return row["id"]
    gid = new_id("goal")
    conn.execute(
        "INSERT INTO goals (id, title, description, horizon, status, created_at) VALUES (?, ?, '', 'skill', 'active', ?)",
        (gid, title, now_utc_iso()),
    )
    return gid


def create_goal(conn: sqlite3.Connection, title: str, description: str = "", horizon: str = "skill") -> Dict[str, Any]:
    gid = new_id("goal")
    now = now_utc_iso()
    conn.execute(
        "INSERT INTO goals (id, title, description, horizon, status, created_at) VALUES (?, ?, ?, ?, 'active', ?)",
        (gid, title, description, horizon, now),
    )
    return dict(conn.execute("SELECT * FROM goals WHERE id = ?", (gid,)).fetchone())


def create_node(
    conn: sqlite3.Connection,
    *,
    title: str,
    allocated_minutes: int,
    node_type: str = "reading",
    status: str = "today",
    description: str = "",
    goal_id: Optional[str] = None,
    resource_url: Optional[str] = None,
    resource_id: Optional[str] = None,
    parent_node_id: Optional[str] = None,
    edge_type: str = "parent_of",
    scheduled_date: Optional[str] = None,
    data_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    gid = goal_id or ensure_default_goal(conn)
    nid = new_id("node")
    now = now_utc_iso()
    sched = scheduled_date or (today_date_str() if status in ("today", "active") else None)
    conn.execute(
        """INSERT INTO nodes
           (id, goal_id, title, description, node_type, status, allocated_minutes, actual_seconds,
            active_started_at, scheduled_date, resource_url, resource_id, completed_at, completion_source, created_at, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, NULL, 'manual', ?, ?)""",
        (
            nid,
            gid,
            title,
            description,
            node_type,
            status,
            max(1, int(allocated_minutes)),
            now if status == "active" else None,
            sched,
            resource_url,
            resource_id,
            now,
            now,
        ),
    )
    if parent_node_id:
        create_edge(conn, parent_node_id, nid, edge_type=edge_type)
    mirror_all(conn, data_dir)
    return dict(conn.execute("SELECT * FROM nodes WHERE id = ?", (nid,)).fetchone())


def create_edge(conn: sqlite3.Connection, source_node_id: str, target_node_id: str, edge_type: str = "precedes") -> Dict[str, Any]:
    eid = new_id("edge")
    now = now_utc_iso()
    conn.execute(
        "INSERT OR IGNORE INTO edges (id, source_node_id, target_node_id, edge_type, created_at) VALUES (?, ?, ?, ?, ?)",
        (eid, source_node_id, target_node_id, edge_type, now),
    )
    row = conn.execute(
        "SELECT * FROM edges WHERE source_node_id = ? AND target_node_id = ? AND edge_type = ?",
        (source_node_id, target_node_id, edge_type),
    ).fetchone()
    return dict(row)


def set_node_status(
    conn: sqlite3.Connection,
    node_id: str,
    new_status: str,
    *,
    actual_minutes_override: Optional[int] = None,
    actual_seconds_override: Optional[int] = None,
    completion_source: str = "manual",
    data_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    row = conn.execute("SELECT * FROM nodes WHERE id = ?", (node_id,)).fetchone()
    if not row:
        raise ValueError(f"Node not found: {node_id}")
    node = dict(row)
    now = now_utc()
    now_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")

    if new_status == "active":
        # Pause/stop any other currently active node and accumulate its actual_seconds
        others = conn.execute(
            "SELECT id, actual_seconds, active_started_at FROM nodes WHERE status = 'active' AND id != ?",
            (node_id,),
        ).fetchall()
        for o in others:
            started = parse_iso(o["active_started_at"])
            delta = int(max(0, (now - started).total_seconds())) if started else 0
            conn.execute(
                "UPDATE nodes SET status = 'today', actual_seconds = ?, active_started_at = NULL, updated_at = ? WHERE id = ?",
                (int(o["actual_seconds"] or 0) + delta, now_iso, o["id"]),
            )
        conn.execute(
            "UPDATE nodes SET status = 'active', active_started_at = ?, scheduled_date = COALESCE(scheduled_date, ?), updated_at = ? WHERE id = ?",
            (now_iso, today_date_str(), now_iso, node_id),
        )
    else:
        accumulated = int(node.get("actual_seconds") or 0)
        started = parse_iso(node.get("active_started_at"))
        if started is not None:
            accumulated += int(max(0, (now - started).total_seconds()))
        if actual_minutes_override is not None:
            accumulated = max(0, int(actual_minutes_override) * 60)
        elif actual_seconds_override is not None:
            accumulated = max(accumulated, int(actual_seconds_override))

        completed_at = now_iso if new_status == "completed" else node.get("completed_at")
        if new_status != "completed":
            completed_at = None
        conn.execute(
            """UPDATE nodes
               SET status = ?, actual_seconds = ?, active_started_at = NULL,
                   completed_at = ?, completion_source = ?, updated_at = ?
               WHERE id = ?""",
            (new_status, accumulated, completed_at, completion_source, now_iso, node_id),
        )

    mirror_all(conn, data_dir)
    updated = dict(conn.execute("SELECT * FROM nodes WHERE id = ?", (node_id,)).fetchone())
    updated["live_actual_seconds"] = live_actual_seconds(updated)
    return updated


def start_focus_block(
    conn: sqlite3.Connection,
    duration_minutes: Optional[int] = None,
    session_date: Optional[str] = None,
    data_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    settings = get_settings()
    date_str = session_date or today_date_str()
    now_iso = now_utc_iso()
    dur_min = duration_minutes or settings.default_block_minutes

    # Ensure daily_session exists
    if not conn.execute("SELECT 1 FROM daily_sessions WHERE date = ?", (date_str,)).fetchone():
        conn.execute(
            """INSERT INTO daily_sessions
               (date, daily_goals_text, time_budget_minutes, planned_block_minutes, reflection_minutes, status, created_at, updated_at)
               VALUES (?, 'Focused Session', ?, ?, ?, 'active', ?, ?)""",
            (date_str, dur_min, dur_min, settings.default_reflection_minutes, now_iso, now_iso),
        )

    # Close any older running/paused/reflection block cleanly
    conn.execute(
        "UPDATE focus_blocks SET status = 'completed', ended_at = COALESCE(ended_at, ?) WHERE status IN ('running', 'paused', 'reflection_open')",
        (now_iso,),
    )

    last_idx_row = conn.execute(
        "SELECT COALESCE(MAX(block_index), 0) AS mx FROM focus_blocks WHERE session_date = ?",
        (date_str,),
    ).fetchone()
    next_idx = int(last_idx_row["mx"]) + 1
    bid = new_id("blk")
    conn.execute(
        """INSERT INTO focus_blocks
           (id, session_date, block_index, planned_duration_sec, started_at, paused_at, accumulated_pause_sec,
            ended_at, unlocked_early, status, reflection_summary, created_at)
           VALUES (?, ?, ?, ?, ?, NULL, 0, NULL, 0, 'running', '', ?)""",
        (bid, date_str, next_idx, dur_min * 60, now_iso, now_iso),
    )

    # Auto-activate first 'today' node if none is currently active
    active_exists = conn.execute("SELECT id FROM nodes WHERE status = 'active' LIMIT 1").fetchone()
    if not active_exists:
        first_today = conn.execute(
            "SELECT id FROM nodes WHERE status = 'today' ORDER BY created_at ASC LIMIT 1"
        ).fetchone()
        if first_today:
            set_node_status(conn, first_today["id"], "active", data_dir=data_dir)
    else:
        _resume_active_node_timer(conn)

    write_daily_markdown(conn, date_str, data_dir)
    return refresh_active_block(conn)


def pause_focus_block(conn: sqlite3.Connection) -> Optional[Dict[str, Any]]:
    block = refresh_active_block(conn)
    if not block or block["status"] != "running":
        return block
    now_iso = now_utc_iso()
    conn.execute("UPDATE focus_blocks SET status = 'paused', paused_at = ? WHERE id = ?", (now_iso, block["id"]))
    _pause_active_node_timer(conn)
    return refresh_active_block(conn)


def resume_focus_block(conn: sqlite3.Connection) -> Optional[Dict[str, Any]]:
    block = refresh_active_block(conn)
    if not block or block["status"] != "paused":
        return block
    paused_at = parse_iso(block.get("paused_at"))
    extra = int(max(0, (now_utc() - paused_at).total_seconds())) if paused_at else 0
    total_paused = int(block.get("accumulated_pause_sec") or 0) + extra
    conn.execute(
        "UPDATE focus_blocks SET status = 'running', paused_at = NULL, accumulated_pause_sec = ? WHERE id = ?",
        (total_paused, block["id"]),
    )
    _resume_active_node_timer(conn)
    return refresh_active_block(conn)


def unlock_reflection_early(
    conn: sqlite3.Connection,
    reason: str = "",
    data_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    block = refresh_active_block(conn)
    now_iso = now_utc_iso()
    if not block:
        # Open an ad-hoc reflection block so user can still triage buffered notes
        date_str = today_date_str()
        if not conn.execute("SELECT 1 FROM daily_sessions WHERE date = ?", (date_str,)).fetchone():
            conn.execute(
                """INSERT INTO daily_sessions
                   (date, daily_goals_text, time_budget_minutes, planned_block_minutes, reflection_minutes, status, created_at, updated_at)
                   VALUES (?, 'Ad-hoc Session', 90, 90, 10, 'active', ?, ?)""",
                (date_str, now_iso, now_iso),
            )
        bid = new_id("blk")
        conn.execute(
            """INSERT INTO focus_blocks
               (id, session_date, block_index, planned_duration_sec, started_at, ended_at, unlocked_early, status, reflection_summary, created_at)
               VALUES (?, ?, 1, 5400, ?, ?, 1, 'reflection_open', ?, ?)""",
            (bid, date_str, now_iso, now_iso, reason, now_iso),
        )
        return refresh_active_block(conn)

    if block["status"] in ("running", "paused"):
        conn.execute(
            "UPDATE focus_blocks SET status = 'reflection_open', ended_at = ?, unlocked_early = 1 WHERE id = ?",
            (now_iso, block["id"]),
        )
        _pause_active_node_timer(conn)
        write_daily_markdown(conn, block["session_date"], data_dir)
    return refresh_active_block(conn)


async def propose_checkin(
    conn: sqlite3.Connection,
    *,
    daily_goals: str,
    time_budget_minutes: int,
    tasks_and_allocations: str,
    goal_id: Optional[str] = None,
    feedback: Optional[str] = None,
) -> Dict[str, Any]:
    date_str = today_date_str()
    now_iso = now_utc_iso()
    settings = get_settings()

    if goal_id is None:
        ensure_default_goal(conn, title=daily_goals[:80])

    existing_session = conn.execute("SELECT * FROM daily_sessions WHERE date = ?", (date_str,)).fetchone()
    prev_draft = json.loads(existing_session["draft_subgraph_json"]) if (existing_session and existing_session["draft_subgraph_json"]) else None

    frontier_nodes = [
        dict(r)
        for r in conn.execute(
            "SELECT id, title, node_type, status, allocated_minutes FROM nodes WHERE status IN ('planned', 'today', 'active', 'completed') ORDER BY updated_at DESC LIMIT 12"
        ).fetchall()
    ]
    open_questions = [
        dict(r)
        for r in conn.execute(
            "SELECT id, raw_text, user_importance FROM captures WHERE capture_kind = 'question' AND question_resolved = 0 ORDER BY user_importance DESC LIMIT 6"
        ).fetchall()
    ]
    do_it_later = [
        dict(r)
        for r in conn.execute(
            "SELECT id, title, priority, urgency, allocated_minutes FROM do_it_later WHERE status = 'queued' ORDER BY priority DESC LIMIT 6"
        ).fetchall()
    ]

    draft = await propose_morning_subgraph(
        daily_goals=daily_goals,
        time_budget_minutes=time_budget_minutes,
        tasks_and_allocations=tasks_and_allocations,
        master_context={
            "frontier_nodes": frontier_nodes,
            "open_questions": open_questions,
            "do_it_later": do_it_later,
        },
        feedback=feedback,
        previous_draft=prev_draft,
    )
    draft["goal_id"] = goal_id or ensure_default_goal(conn)
    draft["daily_goals"] = daily_goals
    draft["time_budget_minutes"] = time_budget_minutes
    draft["tasks_and_allocations"] = tasks_and_allocations

    if existing_session:
        conn.execute(
            """UPDATE daily_sessions
               SET daily_goals_text = ?, time_budget_minutes = ?, draft_subgraph_json = ?, updated_at = ?
               WHERE date = ?""",
            (daily_goals, time_budget_minutes, json.dumps(draft), now_iso, date_str),
        )
    else:
        conn.execute(
            """INSERT INTO daily_sessions
               (date, daily_goals_text, time_budget_minutes, planned_block_minutes, reflection_minutes,
                draft_subgraph_json, approved_subgraph_json, status, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, '{}', 'draft', ?, ?)""",
            (
                date_str,
                daily_goals,
                time_budget_minutes,
                settings.default_block_minutes,
                settings.default_reflection_minutes,
                json.dumps(draft),
                now_iso,
                now_iso,
            ),
        )
    return draft


async def review_checkin(
    conn: sqlite3.Connection,
    *,
    action: str,
    feedback: Optional[str] = None,
    node_allocations: Optional[Dict[str, int]] = None,
    start_block_now: bool = True,
    data_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    date_str = today_date_str()
    session = conn.execute("SELECT * FROM daily_sessions WHERE date = ?", (date_str,)).fetchone()
    if not session:
        raise ValueError("No draft morning check-in found for today. Call propose first.")
    draft = json.loads(session["draft_subgraph_json"] or "{}")

    if action == "decline":
        conn.execute("UPDATE daily_sessions SET draft_subgraph_json = '{}', updated_at = ? WHERE date = ?", (now_utc_iso(), date_str))
        return {"status": "declined", "message": "Draft subgraph cleared."}

    if action == "comment":
        revised = await propose_checkin(
            conn,
            daily_goals=draft.get("daily_goals") or session["daily_goals_text"],
            time_budget_minutes=int(draft.get("time_budget_minutes") or session["time_budget_minutes"]),
            tasks_and_allocations=draft.get("tasks_and_allocations") or "",
            goal_id=draft.get("goal_id"),
            feedback=feedback or "",
        )
        return {"status": "revised", "draft": revised}

    if action != "agree":
        raise ValueError("action must be 'agree', 'decline', or 'comment'")

    # Commit proposed nodes & edges onto the Continuous Master Graph
    gid = draft.get("goal_id") or ensure_default_goal(conn)
    temp_to_real: Dict[str, str] = {}
    created_nodes: List[Dict[str, Any]] = []
    alloc_overrides = node_allocations or {}

    for dn in draft.get("nodes", []):
        tid = dn["temp_id"]
        alloc = int(alloc_overrides.get(tid, dn.get("allocated_minutes") or 30))
        node = create_node(
            conn,
            title=dn["title"],
            allocated_minutes=alloc,
            node_type=dn.get("node_type", "reading"),
            status="today",
            description=dn.get("description", ""),
            goal_id=gid,
            resource_url=dn.get("resource_url"),
            parent_node_id=dn.get("attach_to_existing_node_id"),
            edge_type="precedes",
            scheduled_date=date_str,
            data_dir=data_dir,
        )
        temp_to_real[tid] = node["id"]
        created_nodes.append(node)

    for de in draft.get("edges", []):
        src = temp_to_real.get(de.get("source_temp_id", ""))
        dst = temp_to_real.get(de.get("target_temp_id", ""))
        if src and dst:
            create_edge(conn, src, dst, edge_type=de.get("edge_type", "precedes"))

    now_iso = now_utc_iso()
    conn.execute(
        "UPDATE daily_sessions SET approved_subgraph_json = ?, status = 'active', updated_at = ? WHERE date = ?",
        (json.dumps({"node_ids": list(temp_to_real.values())}), now_iso, date_str),
    )

    block = start_focus_block(conn, data_dir=data_dir) if start_block_now else refresh_active_block(conn)
    mirror_all(conn, data_dir)
    return {
        "status": "approved",
        "created_nodes": created_nodes,
        "active_block": block,
    }


def create_capture(
    conn: sqlite3.Connection,
    *,
    raw_text: str,
    user_importance: int = 3,
    capture_kind: str = "aha",
    selected_quote: Optional[str] = None,
    source_url: Optional[str] = None,
    source_title: Optional[str] = None,
    data_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Buffer a mid-block capture with episodic provenance. NEVER mutates active graph nodes/edges."""
    imp = max(1, min(5, int(user_importance)))
    if capture_kind not in ("aha", "citation", "idea", "question", "resource"):
        capture_kind = "aha"

    block = refresh_active_block(conn)
    active_row = conn.execute("SELECT id FROM nodes WHERE status = 'active' LIMIT 1").fetchone()
    active_node_id = active_row["id"] if active_row else None
    chain = get_traversed_chain(conn, active_node_id)

    cap_id = new_id("cap")
    now_iso = now_utc_iso()
    offset_sec = int(block.get("elapsed_sec") or 0) if block else 0
    block_id = block["id"] if block else None

    conn.execute(
        """INSERT INTO captures
           (id, focus_block_id, active_node_id, traversed_chain_json, captured_at, block_offset_sec,
            capture_kind, raw_text, selected_quote, source_url, source_title, user_importance,
            question_resolved, enrichment_status, reading_guide_json)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 'pending', '{}')""",
        (
            cap_id,
            block_id,
            active_node_id,
            json.dumps(chain),
            now_iso,
            offset_sec,
            capture_kind,
            raw_text.strip(),
            selected_quote,
            source_url,
            source_title,
            imp,
        ),
    )
    conn.execute(
        "INSERT INTO captures_fts (capture_id, raw_text, selected_quote, llm_context_summary) VALUES (?, ?, ?, '')",
        (cap_id, raw_text.strip(), selected_quote or ""),
    )
    md_path = write_capture_markdown(conn, cap_id, data_dir=data_dir)
    cap = dict(conn.execute("SELECT * FROM captures WHERE id = ?", (cap_id,)).fetchone())
    cap["traversed_chain"] = chain
    cap["markdown_path"] = str(md_path) if md_path else cap.get("markdown_path")
    return cap


def resolve_question(conn: sqlite3.Connection, capture_id: str, data_dir: Optional[Path] = None) -> Dict[str, Any]:
    row = conn.execute("SELECT * FROM captures WHERE id = ?", (capture_id,)).fetchone()
    if not row:
        raise ValueError(f"Capture not found: {capture_id}")
    conn.execute("UPDATE captures SET question_resolved = 1 WHERE id = ?", (capture_id,))
    write_capture_markdown(conn, capture_id, data_dir=data_dir)
    return dict(conn.execute("SELECT * FROM captures WHERE id = ?", (capture_id,)).fetchone())


async def enrich_capture(conn: sqlite3.Connection, capture_id: str, data_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Silent background enrichment (contextualization + citation/web-doc section skimming). Never mutates graph."""
    row = conn.execute("SELECT * FROM captures WHERE id = ?", (capture_id,)).fetchone()
    if not row:
        return None
    cap = dict(row)
    cap["traversed_chain"] = json.loads(cap.get("traversed_chain_json") or "[]")

    open_questions = [
        dict(r)
        for r in conn.execute(
            "SELECT * FROM captures WHERE capture_kind = 'question' AND question_resolved = 0 ORDER BY user_importance DESC LIMIT 10"
        ).fetchall()
    ]
    active_and_next = get_active_and_next_nodes(conn)

    res_id = cap.get("resource_id")
    reading_guide: Dict[str, Any] = {}
    resolved_citation_note = ""

    try:
        # Silently resolve citations or skim linked PDF/docs if present
        if cap["capture_kind"] == "citation":
            resolved = await resolve_citation_metadata(cap["raw_text"], cap.get("source_url"), data_dir=data_dir)
            if resolved:
                resolved_citation_note = f"Resolved citation: {resolved.get('title', '')}. "
                fetched_ok = False
                if resolved.get("url") and str(resolved["url"]).startswith(("http://", "https://")):
                    try:
                        analyzed = await analyze_resource(conn, url=resolved["url"], title=resolved.get("title"), data_dir=data_dir)
                        res_id = analyzed["resource_id"]
                        reading_guide = analyzed.get("reading_guide") or {}
                        fetched_ok = True
                    except Exception:
                        fetched_ok = False
                if not fetched_ok:
                    res_id = new_id("res")
                    now_iso = now_utc_iso()
                    conn.execute(
                        """INSERT INTO resources
                           (id, resource_kind, url, arxiv_id, local_path, title, source_site, summary, sections_json, reading_guide_json, created_at, updated_at)
                           VALUES (?, ?, ?, ?, NULL, ?, ?, ?, '[]', '{}', ?, ?)""",
                        (
                            res_id,
                            resolved.get("resource_kind", "pdf"),
                            resolved.get("url"),
                            resolved.get("arxiv_id"),
                            resolved.get("title") or cap["raw_text"][:140],
                            resolved.get("source_site", "pdf_references"),
                            resolved.get("summary") or "",
                            now_iso,
                            now_iso,
                        ),
                    )
        elif cap.get("source_url") and cap["capture_kind"] in ("resource", "question"):
            try:
                analyzed = await analyze_resource(conn, url=cap["source_url"], title=cap.get("source_title"), data_dir=data_dir)
                res_id = analyzed["resource_id"]
                reading_guide = analyzed.get("reading_guide") or {}
            except Exception:
                pass

        ctx = await contextualize_capture(
            cap,
            {"active_and_next_nodes": active_and_next},
            open_questions,
        )
        summary_text = (resolved_citation_note + (ctx["context_summary"] or "")).strip()
        conn.execute(
            """UPDATE captures
               SET enrichment_status = 'enriched',
                   resource_id = ?,
                   llm_context_summary = ?,
                   llm_relevance_score = ?,
                   reading_guide_json = ?,
                   llm_recommended_action = ?,
                   llm_recommended_parent_id = ?
               WHERE id = ?""",
            (
                res_id,
                summary_text,
                ctx["relevance_score"],
                json.dumps(reading_guide),
                ctx["recommended_action"],
                ctx.get("recommended_parent_id"),
                capture_id,
            ),
        )
        conn.execute("DELETE FROM captures_fts WHERE capture_id = ?", (capture_id,))
        conn.execute(
            "INSERT INTO captures_fts (capture_id, raw_text, selected_quote, llm_context_summary) VALUES (?, ?, ?, ?)",
            (capture_id, cap["raw_text"], cap.get("selected_quote") or "", summary_text),
        )
        write_capture_markdown(conn, capture_id, data_dir=data_dir)
    except Exception:
        conn.execute("UPDATE captures SET enrichment_status = 'failed' WHERE id = ?", (capture_id,))

    return dict(conn.execute("SELECT * FROM captures WHERE id = ?", (capture_id,)).fetchone())


def get_reflection_briefing(conn: sqlite3.Connection) -> Dict[str, Any]:
    block = refresh_active_block(conn)
    locked = bool(block and block["status"] in ("running", "paused"))

    today = today_date_str()
    today_nodes = [
        dict(r)
        for r in conn.execute(
            "SELECT * FROM nodes WHERE scheduled_date = ? OR status IN ('active', 'today') ORDER BY created_at ASC",
            (today,),
        ).fetchall()
    ]
    for n in today_nodes:
        n["live_actual_seconds"] = live_actual_seconds(n)

    completed_today = [n for n in today_nodes if n["status"] == "completed"]
    total_devoted_min = sum(int(n["allocated_minutes"] or 0) for n in today_nodes)
    total_actual_sec = sum(int(n["live_actual_seconds"] or 0) for n in today_nodes)

    buffered_rows = conn.execute(
        """SELECT * FROM captures
           WHERE triage_decision IS NULL
           ORDER BY user_importance DESC, COALESCE(llm_relevance_score, 0) DESC, captured_at ASC"""
    ).fetchall()
    captures = []
    for r in buffered_rows:
        c = dict(r)
        c["traversed_chain"] = json.loads(c.get("traversed_chain_json") or "[]")
        c["reading_guide"] = json.loads(c.get("reading_guide_json") or "{}")
        captures.append(c)

    return {
        "locked": locked,
        "active_block": block,
        "progress_recap": {
            "completed_count": len(completed_today),
            "total_today_count": len(today_nodes),
            "total_devoted_minutes": total_devoted_min,
            "total_actual_seconds": total_actual_sec,
            "total_actual_formatted": format_minutes(total_actual_sec),
            "completed_nodes": [
                {
                    "id": n["id"],
                    "title": n["title"],
                    "allocated_minutes": n["allocated_minutes"],
                    "actual_seconds": n["live_actual_seconds"],
                    "actual_formatted": format_minutes(n["live_actual_seconds"]),
                }
                for n in completed_today
            ],
        },
        "captures": captures,
    }


def apply_reflection_decisions(
    conn: sqlite3.Connection,
    decisions: List[Dict[str, Any]],
    *,
    reflection_note: str = "",
    start_next_block: bool = False,
    data_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    block = refresh_active_block(conn)
    if block and block["status"] in ("running", "paused"):
        raise ValueError("Focus block is still running. Unlock reflection early before mutating today's graph.")

    now_iso = now_utc_iso()
    created_nodes: List[Dict[str, Any]] = []
    queued_later: List[Dict[str, Any]] = []
    gid = ensure_default_goal(conn)

    for d in decisions:
        cap_id = d["capture_id"]
        action = d["action"]  # today_subnode | future_branch | do_it_later | note_only
        row = conn.execute("SELECT * FROM captures WHERE id = ?", (cap_id,)).fetchone()
        if not row:
            continue
        cap = dict(row)
        title = (d.get("title") or cap["raw_text"])[:120]
        user_alloc = d.get("allocated_minutes")

        if action in ("today_subnode", "future_branch"):
            if user_alloc is None:
                user_alloc = 30
            parent_id = d.get("parent_node_id") or cap.get("llm_recommended_parent_id") or cap.get("active_node_id")
            node_status = "today" if action == "today_subnode" else "planned"
            ntype = "reading" if cap["capture_kind"] in ("citation", "resource") else ("coding" if "code" in title.lower() or "implement" in title.lower() else "synthesis")
            node = create_node(
                conn,
                title=title,
                allocated_minutes=int(user_alloc),
                node_type=ntype,
                status=node_status,
                description=cap.get("llm_context_summary") or cap["raw_text"],
                goal_id=gid,
                resource_url=cap.get("source_url"),
                resource_id=cap.get("resource_id"),
                parent_node_id=parent_id,
                edge_type="parent_of",
                data_dir=data_dir,
            )
            if cap.get("active_node_id") and cap["active_node_id"] != parent_id:
                create_edge(conn, cap["active_node_id"], node["id"], edge_type="sparked_by")
            created_nodes.append(node)
        elif action == "do_it_later":
            lid = new_id("later")
            prio = max(1, min(5, int(d.get("priority") or cap["user_importance"])))
            urg = d.get("urgency") if d.get("urgency") in ("low", "medium", "high") else ("high" if prio >= 4 else "medium")
            conn.execute(
                """INSERT INTO do_it_later
                   (id, capture_id, resource_id, goal_id, title, priority, urgency, allocated_minutes, reason, status, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?)""",
                (lid, cap_id, cap.get("resource_id"), gid, title, prio, urg, int(user_alloc) if user_alloc else None, cap.get("llm_context_summary") or "", now_iso),
            )
            queued_later.append({"id": lid, "title": title, "priority": prio, "urgency": urg})

        conn.execute(
            "UPDATE captures SET triage_decision = ?, user_allocated_minutes = ?, triaged_at = ? WHERE id = ?",
            (action, int(user_alloc) if user_alloc is not None else None, now_iso, cap_id),
        )
        write_capture_markdown(conn, cap_id, data_dir=data_dir)

    if block:
        conn.execute(
            "UPDATE focus_blocks SET status = 'completed', reflection_summary = ?, ended_at = COALESCE(ended_at, ?) WHERE id = ?",
            (reflection_note, now_iso, block["id"]),
        )

    next_block = start_focus_block(conn, data_dir=data_dir) if start_next_block else None
    mirror_all(conn, data_dir)
    return {
        "created_nodes": created_nodes,
        "queued_do_it_later": queued_later,
        "next_block": next_block,
    }


def get_full_state(conn: sqlite3.Connection, view_mode: str = "today") -> Dict[str, Any]:
    active_block = refresh_active_block(conn)
    goals = [dict(r) for r in conn.execute("SELECT * FROM goals ORDER BY created_at ASC").fetchall()]
    nodes = [dict(r) for r in conn.execute("SELECT * FROM nodes ORDER BY created_at ASC").fetchall()]
    edges = [dict(r) for r in conn.execute("SELECT * FROM edges ORDER BY created_at ASC").fetchall()]

    for n in nodes:
        n["live_actual_seconds"] = live_actual_seconds(n)
    compute_auto_layout(nodes, edges)

    captures = []
    for r in conn.execute("SELECT * FROM captures ORDER BY captured_at DESC LIMIT 50").fetchall():
        c = dict(r)
        c["traversed_chain"] = json.loads(c.get("traversed_chain_json") or "[]")
        c["reading_guide"] = json.loads(c.get("reading_guide_json") or "{}")
        captures.append(c)

    open_questions = [c for c in captures if c["capture_kind"] == "question" and not c["question_resolved"]]
    do_it_later = [
        dict(r)
        for r in conn.execute("SELECT * FROM do_it_later WHERE status = 'queued' ORDER BY priority DESC, created_at DESC").fetchall()
    ]
    resources = []
    for r in conn.execute("SELECT id, resource_kind, url, local_path, title, source_site, summary, reading_guide_json, updated_at FROM resources ORDER BY updated_at DESC LIMIT 25").fetchall():
        item = dict(r)
        item["reading_guide"] = json.loads(item.pop("reading_guide_json") or "{}")
        resources.append(item)

    session_row = conn.execute("SELECT * FROM daily_sessions WHERE date = ?", (today_date_str(),)).fetchone()
    daily_session = dict(session_row) if session_row else None
    if daily_session:
        daily_session["draft_subgraph"] = json.loads(daily_session.get("draft_subgraph_json") or "{}")

    meta = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM sync_meta").fetchall()}
    settings = get_settings()
    hpc_sync = {
        "hpc_host": meta.get("hpc_host") or settings.hpc_ssh_host,
        "last_synced_at": meta.get("last_synced_at"),
        "last_sync_summary": meta.get("last_sync_summary"),
    }

    state: Dict[str, Any] = {
        "today": today_date_str(),
        "goals": goals,
        "nodes": nodes,
        "edges": edges,
        "active_block": active_block,
        "daily_session": daily_session,
        "captures": captures,
        "open_questions": open_questions,
        "do_it_later": do_it_later,
        "resources": resources,
        "hpc_sync": hpc_sync,
    }
    state["ascii_tree"] = render_ascii_tree(state, view_mode=view_mode)
    state["mermaid_graph"] = render_mermaid_graph(state, view_mode=view_mode)
    return state
