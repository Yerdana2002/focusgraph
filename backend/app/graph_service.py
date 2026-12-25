from __future__ import annotations

import json
import sqlite3
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def now_utc_iso() -> str:
    return now_utc().strftime("%Y-%m-%dT%H:%M:%SZ")


def today_date_str() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def parse_iso(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    s = ts.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    return datetime.fromisoformat(s)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def live_actual_seconds(node: Dict[str, Any], reference_time: Optional[datetime] = None) -> int:
    base = int(node.get("actual_seconds") or 0)
    started = parse_iso(node.get("active_started_at"))
    if node.get("status") == "active" and started is not None:
        now = reference_time or now_utc()
        delta = int(max(0, (now - started).total_seconds()))
        return base + delta
    return base


def format_minutes(seconds: int) -> str:
    if seconds <= 0:
        return "0m"
    mins = seconds // 60
    rem = seconds % 60
    if mins == 0:
        return f"{rem}s"
    if rem == 0 or mins >= 10:
        return f"{mins}m"
    return f"{mins}m {rem}s"


def compute_auto_layout(nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not nodes:
        return nodes
    node_ids = {n["id"] for n in nodes}
    indeg: Dict[str, int] = {n["id"]: 0 for n in nodes}
    children: Dict[str, List[str]] = defaultdict(list)

    for e in edges:
        src, dst = e["source_node_id"], e["target_node_id"]
        if src in node_ids and dst in node_ids and e["edge_type"] in ("parent_of", "precedes", "depends_on"):
            children[src].append(dst)
            indeg[dst] += 1

    queue = deque([nid for nid, deg in indeg.items() if deg == 0])
    depth: Dict[str, int] = {nid: 0 for nid in queue}
    while queue:
        cur = queue.popleft()
        for nxt in children[cur]:
            depth[nxt] = max(depth.get(nxt, 0), depth[cur] + 1)
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)

    for n in nodes:
        depth.setdefault(n["id"], 0)

    layers: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for n in nodes:
        layers[depth[n["id"]]].append(n)

    for layer_idx, layer_nodes in layers.items():
        for idx, n in enumerate(layer_nodes):
            if n.get("position_x") is None or n.get("position_y") is None:
                n["position_x"] = float(idx * 290)
                n["position_y"] = float(layer_idx * 150)
    return nodes


def get_traversed_chain(conn: sqlite3.Connection, active_node_id: Optional[str]) -> List[Dict[str, Any]]:
    """Build ordered temporal/causal chain leading to the active node."""
    nodes_by_id = {
        r["id"]: dict(r)
        for r in conn.execute("SELECT id, title, status, completed_at FROM nodes").fetchall()
    }
    edges = [dict(r) for r in conn.execute("SELECT source_node_id, target_node_id, edge_type FROM edges").fetchall()]

    parents: Dict[str, List[str]] = defaultdict(list)
    for e in edges:
        if e["edge_type"] in ("parent_of", "precedes", "depends_on"):
            parents[e["target_node_id"]].append(e["source_node_id"])

    chain_ids: List[str] = []
    if active_node_id and active_node_id in nodes_by_id:
        visited = set()

        def dfs(nid: str) -> None:
            if nid in visited:
                return
            visited.add(nid)
            for p in parents.get(nid, []):
                if p in nodes_by_id and nodes_by_id[p]["status"] in ("completed", "active"):
                    dfs(p)
            chain_ids.append(nid)

        dfs(active_node_id)

    # Also include recently completed nodes not already in ancestor chain
    recent_completed = conn.execute(
        "SELECT id, title, completed_at FROM nodes WHERE status = 'completed' ORDER BY completed_at ASC LIMIT 8"
    ).fetchall()
    result: List[Dict[str, Any]] = []
    seen = set()
    for r in recent_completed:
        if r["id"] not in seen and r["id"] not in chain_ids:
            seen.add(r["id"])
            result.append({"id": r["id"], "title": r["title"], "completed_at": r["completed_at"]})
    for nid in chain_ids:
        if nid not in seen and nid in nodes_by_id:
            seen.add(nid)
            n = nodes_by_id[nid]
            result.append({"id": n["id"], "title": n["title"], "completed_at": n.get("completed_at")})
    return result[-10:]


def get_active_and_next_nodes(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Return active node, next planned/today successor nodes, and active goal for section skimming."""
    nodes = [dict(r) for r in conn.execute("SELECT * FROM nodes ORDER BY created_at ASC").fetchall()]
    edges = [dict(r) for r in conn.execute("SELECT * FROM edges").fetchall()]
    goals = [dict(r) for r in conn.execute("SELECT * FROM goals WHERE status = 'active' ORDER BY created_at DESC").fetchall()]

    nodes_by_id = {n["id"]: n for n in nodes}
    active_nodes = [n for n in nodes if n["status"] == "active"]
    active = active_nodes[0] if active_nodes else None

    next_nodes: List[Dict[str, Any]] = []
    seen = set()
    if active:
        seen.add(active["id"])
        for e in edges:
            if e["source_node_id"] == active["id"] and e["edge_type"] in ("precedes", "depends_on", "parent_of"):
                tgt = nodes_by_id.get(e["target_node_id"])
                if tgt and tgt["status"] in ("today", "planned") and tgt["id"] not in seen:
                    seen.add(tgt["id"])
                    next_nodes.append(tgt)

    for n in nodes:
        if n["status"] == "today" and n["id"] not in seen:
            seen.add(n["id"])
            next_nodes.append(n)
        if len(next_nodes) >= 5:
            break

    return {
        "active_goal": goals[0] if goals else None,
        "active_node": active,
        "next_nodes": next_nodes,
    }


def _status_icon(status: str) -> str:
    return {
        "completed": "[✓]",
        "active": "[▶]",
        "today": "[ ]",
        "planned": "[◌]",
        "deferred": "[~]",
        "archived": "[x]",
    }.get(status, "[ ]")


def render_ascii_tree(state: Dict[str, Any], view_mode: str = "today") -> str:
    goals = state.get("goals", [])
    goal_title = goals[0]["title"] if goals else "Continuous Master Graph"
    block = state.get("active_block")
    if block:
        rem = int(block.get("remaining_sec") or 0)
        rem_str = f"{rem // 60}m {rem % 60:02d}s left" if block.get("status") == "running" else block.get("status", "").upper()
        block_line = f"Focus Block #{block.get('block_index', 1)} [{block.get('status', '').upper()}: {rem_str}]"
    else:
        block_line = "No Active Focus Block (Start via Morning Check-In)"

    sync_info = state.get("hpc_sync", {})
    last_sync = sync_info.get("last_synced_at") or "Never synced"
    lines = [
        f"Master Goal: {goal_title} | {block_line}",
        f"View: {view_mode.upper()} | Last HPC Sync: {last_sync}",
        "",
    ]

    all_nodes: List[Dict[str, Any]] = state.get("nodes", [])
    all_edges: List[Dict[str, Any]] = state.get("edges", [])
    today = today_date_str()

    if view_mode == "today":
        visible_nodes = [
            n for n in all_nodes
            if n["status"] in ("active", "today") or (n["status"] == "completed" and (n.get("scheduled_date") == today or (n.get("completed_at") or "").startswith(today)))
        ]
        if not visible_nodes:
            visible_nodes = all_nodes[:20]
    else:
        visible_nodes = [n for n in all_nodes if n["status"] != "archived"]

    if not visible_nodes:
        lines.append("(No tasks in graph yet — run Morning Check-In or add a task node.)")
        return "\n".join(lines)

    visible_ids = {n["id"] for n in visible_nodes}
    nodes_by_id = {n["id"]: n for n in visible_nodes}
    children: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    has_parent = set()

    for e in all_edges:
        src, dst, etype = e["source_node_id"], e["target_node_id"], e["edge_type"]
        if src in visible_ids and dst in visible_ids and etype in ("parent_of", "precedes", "depends_on"):
            children[src].append((dst, etype))
            has_parent.add(dst)

    roots = [n["id"] for n in visible_nodes if n["id"] not in has_parent]
    if not roots:
        roots = [visible_nodes[0]["id"]]

    captures = state.get("captures", [])
    cap_counts: Dict[str, int] = defaultdict(int)
    for c in captures:
        if c.get("active_node_id") and not c.get("triage_decision"):
            cap_counts[c["active_node_id"]] += 1

    visited = set()

    def walk(nid: str, prefix: str, is_last: bool, edge_label: str = "") -> None:
        if nid in visited:
            return
        visited.add(nid)
        n = nodes_by_id[nid]
        icon = _status_icon(n["status"])
        devoted = f"Devoted: {n.get('allocated_minutes', 0)}m"
        actual_sec = live_actual_seconds(n)
        actual = f"Actual: {format_minutes(actual_sec)}"
        suffix = f" ({n['node_type']}, {devoted} | {actual})"
        if n["status"] == "active":
            suffix += "  <-- ACTIVE"
        if cap_counts.get(nid, 0) > 0:
            suffix += f" [{cap_counts[nid]} buffered]"
        if edge_label and edge_label != "parent_of":
            suffix += f" [{edge_label}]"

        connector = "" if prefix == "" else ("└──▶ " if is_last else "├──▶ ")
        lines.append(f"{prefix}{connector}{icon} {n['title']} ({n['id']}){suffix}")
        child_prefix = prefix + ("     " if is_last else "│    ") if prefix != "" else " "
        kids = children.get(nid, [])
        for idx, (cid, etype) in enumerate(kids):
            walk(cid, child_prefix, idx == len(kids) - 1, etype)

    for idx, r in enumerate(roots):
        walk(r, "", idx == len(roots) - 1)

    for n in visible_nodes:
        if n["id"] not in visited:
            walk(n["id"], "", True)

    buffered = [c for c in captures if not c.get("triage_decision")]
    if buffered:
        lines.append("")
        if block and block.get("status") == "running":
            lines.append(f"Buffered Captures ({len(buffered)} — locked until 10m Reflection Window or Early Unlock):")
        else:
            lines.append(f"Buffered Captures ({len(buffered)} — ready for Reflection Briefing):")
        for c in buffered[:8]:
            lines.append(f"  • (Imp {c['user_importance']}/5) [{c['capture_kind'].upper()}] {c['raw_text'][:90]}")

    return "\n".join(lines)


def _clean_mermaid_label(text: str) -> str:
    return text.replace('"', "'").replace("\n", " ").strip()


def render_mermaid_graph(state: Dict[str, Any], view_mode: str = "today") -> str:
    all_nodes: List[Dict[str, Any]] = state.get("nodes", [])
    all_edges: List[Dict[str, Any]] = state.get("edges", [])
    today = today_date_str()

    if view_mode == "today":
        visible_nodes = [
            n for n in all_nodes
            if n["status"] in ("active", "today") or (n["status"] == "completed" and (n.get("scheduled_date") == today or (n.get("completed_at") or "").startswith(today)))
        ]
        if not visible_nodes:
            visible_nodes = all_nodes[:20]
    else:
        visible_nodes = [n for n in all_nodes if n["status"] != "archived"]

    lines = ["flowchart TD"]
    if not visible_nodes:
        lines.append('    empty["No tasks yet — run Morning Check-In"]')
        return "\n".join(lines)

    visible_ids = {n["id"] for n in visible_nodes}
    for n in visible_nodes:
        prefix = {
            "completed": "Done: ",
            "active": "ACTIVE: ",
            "today": "Today: ",
            "planned": "Future: ",
            "deferred": "Deferred: ",
        }.get(n["status"], "")
        actual_str = format_minutes(live_actual_seconds(n))
        label = _clean_mermaid_label(f"{prefix}{n['title']} ({n.get('allocated_minutes', 0)}m / {actual_str})")
        safe_id = n["id"].replace("-", "_")
        lines.append(f'    {safe_id}["{label}"]:::{n["status"]}')

    for e in all_edges:
        src, dst, etype = e["source_node_id"], e["target_node_id"], e["edge_type"]
        if src in visible_ids and dst in visible_ids:
            s_id = src.replace("-", "_")
            d_id = dst.replace("-", "_")
            if etype == "sparked_by":
                lines.append(f"    {s_id} -.->|sparked_by| {d_id}")
            elif etype in ("precedes", "depends_on"):
                lines.append(f"    {s_id} -->|{etype}| {d_id}")
            else:
                lines.append(f"    {s_id} --> {d_id}")

    lines.extend([
        "    classDef completed fill:#065f46,stroke:#10b981,color:#ecfdf5",
        "    classDef active fill:#3730a3,stroke:#818cf8,color:#eef2ff,stroke-width:3px",
        "    classDef today fill:#1e293b,stroke:#64748b,color:#f8fafc",
        "    classDef planned fill:#0f172a,stroke:#334155,color:#94a3b8,stroke-dasharray: 4 4",
        "    classDef deferred fill:#451a03,stroke:#d97706,color:#fef3c7",
    ])
    return "\n".join(lines)
