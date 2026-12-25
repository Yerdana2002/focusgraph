from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from .db import ensure_dirs
from .graph_service import format_minutes, live_actual_seconds, render_mermaid_graph, today_date_str


def _slugify(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", (text or "item").lower()).strip("-")
    return (slug[:max_len] or "item").strip("-")


def sync_master_graph_json(conn: sqlite3.Connection, data_dir: Optional[Path] = None) -> Path:
    base = ensure_dirs(data_dir)
    goals = [dict(r) for r in conn.execute("SELECT * FROM goals ORDER BY created_at ASC").fetchall()]
    nodes = [dict(r) for r in conn.execute("SELECT * FROM nodes ORDER BY created_at ASC").fetchall()]
    edges = [dict(r) for r in conn.execute("SELECT * FROM edges ORDER BY created_at ASC").fetchall()]
    out_path = base / "data" / "master_graph.json"
    out_path.write_text(
        json.dumps({"goals": goals, "nodes": nodes, "edges": edges}, indent=2),
        encoding="utf-8",
    )
    return out_path


def write_capture_markdown(
    conn: sqlite3.Connection,
    capture_id: str,
    data_dir: Optional[Path] = None,
) -> Optional[Path]:
    base = ensure_dirs(data_dir)
    row = conn.execute("SELECT * FROM captures WHERE id = ?", (capture_id,)).fetchone()
    if not row:
        return None
    cap = dict(row)
    date_prefix = (cap["captured_at"] or today_date_str())[:10]
    slug = _slugify(cap["raw_text"])
    existing = cap.get("markdown_path")
    out_path = Path(existing) if existing else (base / "data" / "notes" / f"{date_prefix}_{cap['id']}_{slug}.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    chain = json.loads(cap.get("traversed_chain_json") or "[]")
    chain_lines = "\n".join(f"  - {item.get('id')} ({item.get('title')})" for item in chain) or "  - none"
    offset_m = int(cap.get("block_offset_sec") or 0) // 60
    offset_s = int(cap.get("block_offset_sec") or 0) % 60

    guide = json.loads(cap.get("reading_guide_json") or "{}")
    guide_md = ""
    if guide.get("must_read_sections"):
        parts = ["\n## Targeted Section Guide (What to Read / Skip)"]
        for sec in guide["must_read_sections"]:
            parts.append(
                f"- **READ**: `{sec.get('heading')}` ({sec.get('location', '')}) — *{sec.get('relevance_tag')}* "
                f"({sec.get('matched_item', '')}): {sec.get('why_read', '')}"
            )
        if guide.get("safe_to_skip"):
            skips = ", ".join(s.get("heading", "") for s in guide["safe_to_skip"][:5])
            parts.append(f"- **Safe to Skip**: {skips}")
        guide_md = "\n".join(parts) + "\n"

    quote_md = f"\n## Highlighted Quote\n> {cap['selected_quote']}\n" if cap.get("selected_quote") else ""
    llm_md = ""
    if cap.get("llm_context_summary"):
        llm_md = (
            "\n## Background Contextualization\n"
            f"- **Summary**: {cap['llm_context_summary']}\n"
            f"- **Relevance Score**: {cap.get('llm_relevance_score')}\n"
            f"- **Recommended Action**: `{cap.get('llm_recommended_action')}`\n"
        )

    content = (
        "---\n"
        f"id: {cap['id']}\n"
        f"kind: {cap['capture_kind']}\n"
        f"captured_at: {cap['captured_at']}\n"
        f"focus_block: {cap.get('focus_block_id') or 'none'} (+{offset_m}m {offset_s:02d}s)\n"
        f"user_importance: {cap['user_importance']}\n"
        f"active_node: {cap.get('active_node_id') or 'none'}\n"
        f"traversed_chain:\n{chain_lines}\n"
        f"source_url: {cap.get('source_url') or ''}\n"
        f"source_title: {json.dumps(cap.get('source_title') or '')}\n"
        f"triage_decision: {cap.get('triage_decision') or 'buffered'}\n"
        "---\n\n"
        f"# [{cap['capture_kind'].upper()}] {cap['raw_text'][:80]}\n\n"
        f"## Captured Note\n{cap['raw_text']}\n"
        f"{quote_md}"
        f"{llm_md}"
        f"{guide_md}"
    )
    out_path.write_text(content, encoding="utf-8")
    if not existing:
        conn.execute("UPDATE captures SET markdown_path = ? WHERE id = ?", (str(out_path), capture_id))
    return out_path


def write_resource_markdown(
    conn: sqlite3.Connection,
    resource_id: str,
    data_dir: Optional[Path] = None,
) -> Optional[Path]:
    base = ensure_dirs(data_dir)
    row = conn.execute("SELECT * FROM resources WHERE id = ?", (resource_id,)).fetchone()
    if not row:
        return None
    res = dict(row)
    slug = _slugify(res["title"])
    out_path = base / "data" / "resources" / f"{res['id']}_{slug}.md"
    guide = json.loads(res.get("reading_guide_json") or "{}")

    lines = [
        "---",
        f"id: {res['id']}",
        f"kind: {res['resource_kind']}",
        f"url: {res.get('url') or ''}",
        f"local_path: {res.get('local_path') or ''}",
        f"source_site: {res.get('source_site') or ''}",
        f"updated_at: {res['updated_at']}",
        "---",
        "",
        f"# {res['title']}",
        "",
    ]
    if res.get("summary"):
        lines.extend(["## Overview", res["summary"], ""])

    lines.append("## Must-Read Sections (Matched to Your Questions & Next Tree Steps)")
    must_read = guide.get("must_read_sections") or []
    if not must_read:
        lines.append("- No targeted sections extracted yet.")
    for sec in must_read:
        loc = f" ({sec.get('location')})" if sec.get("location") else ""
        lines.append(f"### {sec.get('heading')}{loc}")
        lines.append(f"- **Why Read**: `{sec.get('relevance_tag')}` — {sec.get('matched_item')}")
        lines.append(f"- **Details**: {sec.get('why_read')}")
        if sec.get("url"):
            lines.append(f"- **Link**: {sec.get('url')}")
        if sec.get("excerpt"):
            lines.append(f"> {sec.get('excerpt')}")
        lines.append("")

    skips = guide.get("safe_to_skip") or []
    if skips:
        lines.append("## Safe to Skip for Now")
        for sk in skips:
            lines.append(f"- **{sk.get('heading')}** ({sk.get('location', '')}): {sk.get('why_skip', '')}")
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def write_do_it_later_markdown(conn: sqlite3.Connection, data_dir: Optional[Path] = None) -> Path:
    base = ensure_dirs(data_dir)
    items = [
        dict(r)
        for r in conn.execute(
            "SELECT * FROM do_it_later WHERE status = 'queued' ORDER BY priority DESC, created_at DESC"
        ).fetchall()
    ]
    lines = ["# Do It Later Backlog", ""]
    if not items:
        lines.append("_No queued items._")
    else:
        lines.append("| Priority | Urgency | Devoted Budget | Title | Reason |")
        lines.append("| :---: | :---: | :---: | :--- | :--- |")
        for it in items:
            alloc = f"{it['allocated_minutes']}m" if it.get("allocated_minutes") else "TBD by user"
            lines.append(
                f"| {it['priority']}/5 | {it['urgency']} | {alloc} | {it['title']} | {it.get('reason', '')} |"
            )
    out_path = base / "data" / "do_it_later.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def write_daily_markdown(
    conn: sqlite3.Connection,
    session_date: Optional[str] = None,
    data_dir: Optional[Path] = None,
) -> Path:
    base = ensure_dirs(data_dir)
    date_str = session_date or today_date_str()
    session = conn.execute("SELECT * FROM daily_sessions WHERE date = ?", (date_str,)).fetchone()
    blocks = [
        dict(r)
        for r in conn.execute(
            "SELECT * FROM focus_blocks WHERE session_date = ? ORDER BY block_index ASC",
            (date_str,),
        ).fetchall()
    ]
    nodes = [dict(r) for r in conn.execute("SELECT * FROM nodes ORDER BY created_at ASC").fetchall()]
    edges = [dict(r) for r in conn.execute("SELECT * FROM edges ORDER BY created_at ASC").fetchall()]
    today_nodes = [
        n for n in nodes
        if n.get("scheduled_date") == date_str or n["status"] in ("active", "today") or (n.get("completed_at") or "").startswith(date_str)
    ]

    lines = [f"# Daily Execution Log — {date_str}", ""]
    if session:
        lines.append(f"- **Daily Goals**: {session['daily_goals_text']}")
        lines.append(f"- **Time Budget Devoted**: {session['time_budget_minutes']}m")
        lines.append("")

    lines.append("## Today's Branch (Devoted vs. Actual Time)")
    if not today_nodes:
        lines.append("_No tasks scheduled today yet._")
    else:
        for n in today_nodes:
            icon = "x" if n["status"] == "completed" else " "
            actual_str = format_minutes(live_actual_seconds(n))
            lines.append(
                f"- [{icon}] **{n['title']}** (`{n['id']}`, `{n['status']}`) — "
                f"Devoted: {n['allocated_minutes']}m | Actual: {actual_str}"
            )
    lines.append("")

    if blocks:
        lines.append("## Focus Blocks & Reflections")
        for b in blocks:
            unlock_tag = " (unlocked early)" if b["unlocked_early"] else ""
            lines.append(f"- **Block #{b['block_index']}** [{b['status']}]{unlock_tag}: {b['reflection_summary'] or 'In progress / no reflection note yet'}")
        lines.append("")

    mermaid = render_mermaid_graph({"nodes": nodes, "edges": edges}, view_mode="today")
    lines.extend(["## Graph Snapshot", "```mermaid", mermaid, "```", ""])

    out_path = base / "data" / "daily" / f"{date_str}.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def mirror_all(conn: sqlite3.Connection, data_dir: Optional[Path] = None) -> None:
    sync_master_graph_json(conn, data_dir)
    write_do_it_later_markdown(conn, data_dir)
    write_daily_markdown(conn, today_date_str(), data_dir)
