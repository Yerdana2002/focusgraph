#!/usr/bin/env python3
"""FocusGraph Local MCP Server for Antigravity, Claude Code, Codex, and Cursor on macOS."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore

from backend.app.db import build_fts5_query, get_conn, init_db
from backend.app.hpc_sync import bootstrap_hpc as _bootstrap_hpc, sync_with_hpc as _sync_with_hpc
from backend.app.skimmer import analyze_resource
from backend.app.state_machine import (
    apply_reflection_decisions as _apply_reflection_decisions,
    create_capture,
    create_node,
    enrich_capture,
    get_full_state,
    get_reflection_briefing as _get_reflection_briefing,
    propose_checkin,
    review_checkin,
    set_node_status as _set_node_status,
    unlock_reflection_early,
)

init_db()
mcp = MCPServer("focusgraph")


@mcp.tool()
def get_status_and_tree(view_mode: str = "today", format: str = "ascii+mermaid") -> str:
    """Get active 90m focus block status, Devoted vs Actual task times, and the Continuous Master Graph."""
    with get_conn() as conn:
        state = get_full_state(conn, view_mode=view_mode)
    if format == "json":
        return json.dumps(state, indent=2)
    return f"{state['ascii_tree']}\n\n```mermaid\n{state['mermaid_graph']}\n```"


@mcp.tool()
async def start_morning_checkin(
    daily_goals: str,
    time_budget_minutes: int,
    tasks_and_allocations: str,
    goal_id: Optional[str] = None,
) -> str:
    """Propose today's subgraph on the Continuous Master Graph using the user's devoted time allocations (never guesses task times)."""
    with get_conn() as conn:
        draft = await propose_checkin(
            conn,
            daily_goals=daily_goals,
            time_budget_minutes=time_budget_minutes,
            tasks_and_allocations=tasks_and_allocations,
            goal_id=goal_id,
        )
    return json.dumps(draft, indent=2)


@mcp.tool()
async def review_proposed_subgraph(
    action: str,
    feedback: Optional[str] = None,
    node_allocations: Optional[Dict[str, int]] = None,
    start_block_now: bool = True,
) -> str:
    """Approve ('agree'), reject ('decline'), or revise ('comment') today's proposed subgraph."""
    with get_conn() as conn:
        res = await review_checkin(
            conn,
            action=action,
            feedback=feedback,
            node_allocations=node_allocations,
            start_block_now=start_block_now,
        )
    return json.dumps(res, indent=2)


@mcp.tool()
def add_task_node(
    title: str,
    allocated_minutes: int,
    node_type: str = "reading",
    status: str = "today",
    parent_node_id: Optional[str] = None,
    edge_type: str = "precedes",
    resource_url: Optional[str] = None,
) -> str:
    """Add a node to the Continuous Master Graph with user-specified devoted minutes."""
    with get_conn() as conn:
        node = create_node(
            conn,
            title=title,
            allocated_minutes=allocated_minutes,
            node_type=node_type,
            status=status,
            parent_node_id=parent_node_id,
            edge_type=edge_type,
            resource_url=resource_url,
        )
    return json.dumps(node, indent=2)


@mcp.tool()
def set_node_status(
    node_id: str,
    status: str,
    actual_minutes_override: Optional[int] = None,
) -> str:
    """Transition a node to 'active', 'completed' (records actual elapsed time), 'today', or 'deferred'."""
    with get_conn() as conn:
        updated = _set_node_status(
            conn,
            node_id,
            status,
            actual_minutes_override=actual_minutes_override,
            completion_source="manual",
        )
    return json.dumps(updated, indent=2)


@mcp.tool()
async def capture_note(
    text: str,
    importance: int = 3,
    kind: str = "aha",
    source_url: Optional[str] = None,
    quote: Optional[str] = None,
) -> str:
    """Buffer an aha moment, open question, or cited paper (importance 1-5) with temporal provenance. Never mutates active graph mid-block."""
    with get_conn() as conn:
        cap = create_capture(
            conn,
            raw_text=text,
            user_importance=importance,
            capture_kind=kind,
            source_url=source_url,
            selected_quote=quote,
        )
        await enrich_capture(conn, cap["id"])
    return json.dumps(
        {
            "capture_id": cap["id"],
            "importance": cap["user_importance"],
            "markdown_path": cap["markdown_path"],
            "message": "Buffered silently for your 10m Reflection Window (active graph untouched).",
        },
        indent=2,
    )


@mcp.tool()
async def skim_resource(
    url: Optional[str] = None,
    local_pdf_path: Optional[str] = None,
    title: Optional[str] = None,
) -> str:
    """Skim a PDF (local or arXiv) or technical web doc (PyTorch, NumPy, MONAI, tutorials) and return Must-Read sections answering past questions or needed for next tree steps vs Safe-to-Skip."""
    with get_conn() as conn:
        res = await analyze_resource(conn, url=url, local_pdf_path=local_pdf_path, title=title)
    return json.dumps(res, indent=2)


@mcp.tool()
def unlock_reflection_window(reason: str = "") -> str:
    """Override the 90-minute focus timer early to open the 10-minute Reflection Briefing window."""
    with get_conn() as conn:
        blk = unlock_reflection_early(conn, reason=reason)
    return json.dumps(blk, indent=2)


@mcp.tool()
def get_reflection_briefing() -> str:
    """Read progress recap (Devoted vs Actual time) and enriched buffered captures ordered by importance 5->1."""
    with get_conn() as conn:
        briefing = _get_reflection_briefing(conn)
    return json.dumps(briefing, indent=2)


@mcp.tool()
def apply_reflection_decisions(
    decisions: List[Dict[str, Any]],
    reflection_note: str = "",
    start_next_block: bool = False,
) -> str:
    """Commit batch reflection triage decisions (each with capture_id, action, and user-chosen allocated_minutes if adding a node)."""
    with get_conn() as conn:
        res = _apply_reflection_decisions(
            conn,
            decisions,
            reflection_note=reflection_note,
            start_next_block=start_next_block,
        )
    return json.dumps(res, indent=2)


@mcp.tool()
def sync_with_hpc(ssh_host: Optional[str] = None, remote_dir: Optional[str] = None) -> str:
    """Manual on-demand sync between MacBook and SLURM HPC cluster (1 SSH stream, <=3 files in-place, Duo 2FA + ControlMaster safe)."""
    with get_conn() as conn:
        res = _sync_with_hpc(conn, ssh_host=ssh_host, remote_dir=remote_dir)
    return json.dumps(res, indent=2)


@mcp.tool()
def bootstrap_hpc(ssh_host: str, remote_dir: Optional[str] = None) -> str:
    """One-time bootstrap installing strictly 3 fixed files (planner_remote.py, state.json, outbox.jsonl) on the SLURM HPC cluster."""
    with get_conn() as conn:
        res = _bootstrap_hpc(conn, ssh_host=ssh_host, remote_dir=remote_dir)
    return json.dumps(res, indent=2)


@mcp.tool()
def search_notes_and_graph(query: str, limit: int = 10) -> str:
    """Full-text search across past aha notes, open questions, quotes, and Master Graph nodes."""
    fts_q = build_fts5_query(query)
    with get_conn() as conn:
        if fts_q:
            caps = [
                dict(r)
                for r in conn.execute(
                    """SELECT c.id, c.capture_kind, c.user_importance, c.raw_text, c.source_url, c.captured_at
                       FROM captures_fts f JOIN captures c ON c.id = f.capture_id
                       WHERE captures_fts MATCH ? LIMIT ?""",
                    (fts_q, limit),
                ).fetchall()
            ]
        else:
            caps = []
        nodes = [
            dict(r)
            for r in conn.execute(
                "SELECT id, title, status, allocated_minutes, actual_seconds FROM nodes WHERE title LIKE ? OR description LIKE ? LIMIT ?",
                (f"%{query}%", f"%{query}%", limit),
            ).fetchall()
        ] if query.strip() else []
    return json.dumps({"captures": caps, "nodes": nodes}, indent=2)


if __name__ == "__main__":
    mcp.run()
