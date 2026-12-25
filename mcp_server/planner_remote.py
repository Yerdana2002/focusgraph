#!/usr/bin/env python3
"""FocusGraph Remote HPC CLI & Stdio MCP Server (Zero-Dependency Python 3.8+ Stdlib).

Designed for shared SLURM HPC clusters with strict file-count (inode) quotas:
- Uses strictly <= 3 fixed files inside $HOME/.adhd-planner/:
    1. planner_remote.py
    2. state.json    (overwritten in-place; zero .tmp swap files)
    3. outbox.jsonl  (appended in-place, truncated in-place on manual sync)
- Zero third-party Python packages; works on airgapped SLURM GPU compute nodes.
- Speaks standard MCP JSON-RPC 2.0 over stdio (--mcp) for Antigravity / Claude Code / Codex.
"""

import argparse
import datetime
import json
import os
import sys
import uuid
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple


def hpc_dir() -> str:
    d = os.environ.get("FOCUSGRAPH_HPC_DIR") or os.path.dirname(os.path.abspath(__file__))
    os.makedirs(d, exist_ok=True)
    return d


def state_path() -> str:
    return os.path.join(hpc_dir(), "state.json")


def outbox_path() -> str:
    return os.path.join(hpc_dir(), "outbox.jsonl")


def now_utc() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def now_utc_iso() -> str:
    return now_utc().strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(ts: Optional[str]) -> Optional[datetime.datetime]:
    if not ts:
        return None
    s = ts.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        return datetime.datetime.fromisoformat(s)
    except Exception:
        return None


def load_state() -> Dict[str, Any]:
    p = state_path()
    if not os.path.exists(p):
        return {
            "synced_at": None,
            "today": datetime.datetime.now().strftime("%Y-%m-%d"),
            "goals": [],
            "nodes": [],
            "edges": [],
            "active_block": None,
            "captures": [],
            "open_questions": [],
            "do_it_later": [],
            "resources": [],
        }
    with open(p, "r", encoding="utf-8") as f:
        raw = f.read().strip()
        return json.loads(raw) if raw else {}


def save_state_inplace(state: Dict[str, Any]) -> None:
    """In-place write without temporary swap files to respect strict HPC inode limits."""
    with open(state_path(), "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def append_outbox_inplace(event_type: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    event = {
        "event_uuid": "hpc_" + uuid.uuid4().hex[:12],
        "event_type": event_type,
        "payload": payload,
        "created_at": now_utc_iso(),
    }
    with open(outbox_path(), "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")
    return event


def read_outbox() -> List[Dict[str, Any]]:
    p = outbox_path()
    if not os.path.exists(p):
        return []
    events: List[Dict[str, Any]] = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except Exception:
                continue
    return events


def truncate_outbox_inplace() -> None:
    with open(outbox_path(), "w", encoding="utf-8") as f:
        f.write("")


def live_actual_seconds(node: Dict[str, Any]) -> int:
    base = int(node.get("actual_seconds") or 0)
    started = parse_iso(node.get("active_started_at"))
    if node.get("status") == "active" and started is not None:
        delta = int(max(0.0, (now_utc() - started).total_seconds()))
        return base + delta
    return base


def fmt_minutes(seconds: int) -> str:
    if seconds <= 0:
        return "0m"
    m = seconds // 60
    s = seconds % 60
    if m == 0:
        return "%ds" % s
    if s == 0 or m >= 10:
        return "%dm" % m
    return "%dm %ds" % (m, s)


def compute_remaining_sec(block: Optional[Dict[str, Any]]) -> int:
    if not block:
        return 0
    planned = int(block.get("planned_duration_sec") or 5400)
    started = parse_iso(block.get("started_at"))
    paused_acc = int(block.get("accumulated_pause_sec") or 0)
    status = block.get("status") or ""
    if not started or status == "queued":
        return planned
    if status == "paused":
        end_ref = parse_iso(block.get("paused_at")) or now_utc()
    elif status in ("reflection_open", "completed"):
        end_ref = parse_iso(block.get("ended_at")) or now_utc()
    else:
        end_ref = now_utc()
    elapsed = max(0, int((end_ref - started).total_seconds()) - paused_acc)
    return max(0, planned - elapsed)


def render_tree_and_mermaid(view_mode: str = "today") -> Tuple[str, str]:
    state = load_state()
    goals = state.get("goals") or []
    goal_title = goals[0]["title"] if goals else "Continuous Master Graph"
    block = state.get("active_block")
    if block:
        rem = compute_remaining_sec(block)
        st = str(block.get("status") or "").upper()
        rem_str = ("%dm %02ds left" % (rem // 60, rem % 60)) if st == "RUNNING" else st
        block_line = "Focus Block #%s [%s: %s]" % (block.get("block_index", 1), st, rem_str)
    else:
        block_line = "No Active Focus Block"

    pending_outbox = len(read_outbox())
    lines = [
        "Master Goal: %s | %s" % (goal_title, block_line),
        "Synced from Mac: %s | Pending HPC outbox events: %d" % (state.get("synced_at") or "Never", pending_outbox),
        "",
    ]

    all_nodes = state.get("nodes") or []
    all_edges = state.get("edges") or []
    today = state.get("today") or datetime.datetime.now().strftime("%Y-%m-%d")

    if view_mode == "today":
        visible = [
            n for n in all_nodes
            if n.get("status") in ("active", "today")
            or (n.get("status") == "completed" and (n.get("scheduled_date") == today or str(n.get("completed_at") or "").startswith(today)))
        ]
        if not visible:
            visible = all_nodes[:20]
    else:
        visible = [n for n in all_nodes if n.get("status") != "archived"]

    if not visible:
        lines.append("(No tasks synced yet — run manual 'sync' on your MacBook.)")
        return "\n".join(lines), 'flowchart TD\n    empty["No tasks synced yet"]'

    vis_ids = {n["id"] for n in visible}
    by_id = {n["id"]: n for n in visible}
    children: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    has_parent = set()

    for e in all_edges:
        s, t, et = e["source_node_id"], e["target_node_id"], e["edge_type"]
        if s in vis_ids and t in vis_ids and et in ("parent_of", "precedes", "depends_on"):
            children[s].append((t, et))
            has_parent.add(t)

    roots = [n["id"] for n in visible if n["id"] not in has_parent] or [visible[0]["id"]]
    icons = {"completed": "[✓]", "active": "[▶]", "today": "[ ]", "planned": "[◌]", "deferred": "[~]"}
    visited = set()

    def walk(nid: str, prefix: str, is_last: bool, elabel: str = "") -> None:
        if nid in visited:
            return
        visited.add(nid)
        n = by_id[nid]
        icon = icons.get(n.get("status", ""), "[ ]")
        devoted = "Devoted: %sm" % n.get("allocated_minutes", 0)
        actual = "Actual: %s" % fmt_minutes(live_actual_seconds(n))
        suffix = " (%s, %s | %s)" % (n.get("node_type", "task"), devoted, actual)
        if n.get("status") == "active":
            suffix += "  <-- ACTIVE"
        if elabel and elabel != "parent_of":
            suffix += " [%s]" % elabel
        conn_str = "" if prefix == "" else ("└──▶ " if is_last else "├──▶ ")
        lines.append("%s%s%s %s (%s)%s" % (prefix, conn_str, icon, n["title"], n["id"], suffix))
        cp = (prefix + ("     " if is_last else "│    ")) if prefix != "" else " "
        kids = children.get(nid, [])
        for i, (cid, et) in enumerate(kids):
            walk(cid, cp, i == len(kids) - 1, et)

    for i, r in enumerate(roots):
        walk(r, "", i == len(roots) - 1)
    for n in visible:
        if n["id"] not in visited:
            walk(n["id"], "", True)

    # Mermaid flowchart
    mlines = ["flowchart TD"]
    for n in visible:
        st = n.get("status", "today")
        pfx = {"completed": "Done: ", "active": "ACTIVE: ", "today": "Today: ", "planned": "Future: "}.get(st, "")
        lbl = ("%s%s (%sm / %s)" % (pfx, n["title"], n.get("allocated_minutes", 0), fmt_minutes(live_actual_seconds(n)))).replace('"', "'")
        mlines.append('    %s["%s"]' % (n["id"].replace("-", "_"), lbl))
    for e in all_edges:
        s, t = e["source_node_id"], e["target_node_id"]
        if s in vis_ids and t in vis_ids:
            mlines.append("    %s --> %s" % (s.replace("-", "_"), t.replace("-", "_")))

    return "\n".join(lines), "\n".join(mlines)


def mutate_node_status(node_id: str, new_status: str) -> Dict[str, Any]:
    state = load_state()
    now = now_utc()
    now_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    found = None
    for n in state.get("nodes") or []:
        if new_status == "active" and n.get("status") == "active" and n["id"] != node_id:
            st_dt = parse_iso(n.get("active_started_at"))
            if st_dt:
                n["actual_seconds"] = int(n.get("actual_seconds") or 0) + int(max(0.0, (now - st_dt).total_seconds()))
            n["status"] = "today"
            n["active_started_at"] = None
        if n["id"] == node_id:
            found = n

    if found is not None:
        if new_status == "active":
            found["status"] = "active"
            found["active_started_at"] = now_iso
        else:
            st_dt = parse_iso(found.get("active_started_at"))
            if st_dt:
                found["actual_seconds"] = int(found.get("actual_seconds") or 0) + int(max(0.0, (now - st_dt).total_seconds()))
            found["status"] = new_status
            found["active_started_at"] = None
            if new_status == "completed":
                found["completed_at"] = now_iso
        save_state_inplace(state)

    payload: Dict[str, Any] = {
        "node_id": node_id,
        "status": new_status,
        "completion_source": "manual",
    }
    if found is not None and found.get("actual_seconds") is not None:
        payload["actual_seconds"] = int(found.get("actual_seconds") or 0)
    ev = append_outbox_inplace("node.status", payload)
    return {"ok": True, "node_id": node_id, "status": new_status, "actual_seconds": payload.get("actual_seconds"), "queued_event": ev["event_uuid"]}


def record_capture(raw_text: str, importance: int = 3, kind: str = "aha", source_url: Optional[str] = None, quote: Optional[str] = None) -> Dict[str, Any]:
    imp = max(1, min(5, int(importance)))
    ev = append_outbox_inplace(
        "capture.create",
        {
            "raw_text": raw_text,
            "user_importance": imp,
            "capture_kind": kind,
            "source_url": source_url,
            "selected_quote": quote,
        },
    )
    return {
        "ok": True,
        "queued_event": ev["event_uuid"],
        "message": "Captured to HPC outbox (Importance %d/5). Run manual 'sync' on your MacBook to merge into your Reflection Window." % imp,
    }


def render_guides(query: str = "") -> str:
    state = load_state()
    resources = state.get("resources") or []
    q_low = (query or "").lower().strip()
    if q_low:
        resources = [r for r in resources if q_low in str(r.get("title", "")).lower() or q_low in str(r.get("id", "")).lower()]
    if not resources:
        return "No synced PDF/web-doc reading guides found. Skim a PDF or doc page on your Mac and run manual sync."
    out: List[str] = []
    for r in resources[:5]:
        guide = r.get("reading_guide") or {}
        out.append("=== %s (%s) ===" % (r.get("title"), r.get("resource_kind")))
        if r.get("url"):
            out.append("URL: %s" % r["url"])
        for sec in guide.get("must_read_sections") or []:
            out.append("  [READ] %s (%s) — %s: %s" % (sec.get("heading"), sec.get("location", ""), sec.get("relevance_tag", ""), sec.get("why_read", "")))
        skips = guide.get("safe_to_skip") or []
        if skips:
            out.append("  [SKIP] " + ", ".join(str(s.get("heading", "")) for s in skips[:5]))
        out.append("")
    return "\n".join(out)


def run_sync_stdio() -> None:
    """Single-stream bidirectional manual sync handler invoked over 1 SSH command from Mac."""
    outbox = read_outbox()
    sys.stdout.write(json.dumps({"outbox": outbox}) + "\n")
    sys.stdout.flush()

    line = sys.stdin.readline()
    if not line:
        sys.exit(1)
    incoming = json.loads(line)
    new_state = incoming.get("state")
    if isinstance(new_state, dict):
        save_state_inplace(new_state)
        truncate_outbox_inplace()

    d = hpc_dir()
    file_count = len([name for name in os.listdir(d) if os.path.isfile(os.path.join(d, name))])
    sys.stdout.write(json.dumps({"ok": True, "remote_file_count": file_count}) + "\n")
    sys.stdout.flush()


# ---------- Zero-Dependency MCP JSON-RPC 2.0 Stdio Server ----------

MCP_TOOLS = [
    {
        "name": "get_status_and_tree",
        "description": "Return synced ASCII tree (with Devoted vs Actual time) and Mermaid flowchart on the SLURM HPC cluster.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "view_mode": {"type": "string", "enum": ["today", "master"], "default": "today"},
            },
        },
    },
    {
        "name": "set_node_status",
        "description": "Mark a task node active, completed (records actual elapsed time), today, or deferred on HPC (queued in outbox.jsonl for manual Mac sync).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string"},
                "status": {"type": "string", "enum": ["active", "completed", "today", "deferred"]},
            },
            "required": ["node_id", "status"],
        },
    },
    {
        "name": "capture_note",
        "description": "Buffer an aha moment, question, or citation with 1-5 importance into HPC outbox.jsonl (never mutates active graph mid-block).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "importance": {"type": "integer", "minimum": 1, "maximum": 5, "default": 3},
                "kind": {"type": "string", "enum": ["aha", "question", "citation", "idea", "resource"], "default": "aha"},
                "source_url": {"type": "string"},
                "quote": {"type": "string"},
            },
            "required": ["text"],
        },
    },
    {
        "name": "get_reading_guide",
        "description": "Display synced Must-Read vs Safe-to-Skip section guides for PDFs and technical docs (PyTorch, MONAI, NumPy) while working on airgapped HPC nodes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "default": ""},
            },
        },
    },
    {
        "name": "unlock_reflection_window",
        "description": "Request early unlock of the 10-minute Reflection Briefing window.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "reason": {"type": "string", "default": ""},
            },
        },
    },
]


def _mcp_write(obj: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def run_mcp_stdio() -> None:
    for raw_line in sys.stdin:
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        try:
            req = json.loads(raw_line)
        except Exception:
            continue
        req_id = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}

        if method == "initialize":
            _mcp_write({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "focusgraph-hpc-remote", "version": "0.1.0"},
                },
            })
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            _mcp_write({"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}})
        elif method == "tools/call":
            name = params.get("name")
            args = params.get("arguments") or {}
            text_out = ""
            if name == "get_status_and_tree":
                ascii_tree, mermaid = render_tree_and_mermaid(args.get("view_mode", "today"))
                text_out = ascii_tree + "\n\n```mermaid\n" + mermaid + "\n```"
            elif name == "set_node_status":
                text_out = json.dumps(mutate_node_status(args["node_id"], args["status"]), indent=2)
            elif name == "capture_note":
                text_out = json.dumps(
                    record_capture(
                        args["text"],
                        importance=int(args.get("importance", 3)),
                        kind=str(args.get("kind", "aha")),
                        source_url=args.get("source_url"),
                        quote=args.get("quote"),
                    ),
                    indent=2,
                )
            elif name == "get_reading_guide":
                text_out = render_guides(str(args.get("query", "")))
            elif name == "unlock_reflection_window":
                ev = append_outbox_inplace("block.unlock_early", {"reason": str(args.get("reason", ""))})
                text_out = json.dumps({"ok": True, "queued_event": ev["event_uuid"]}, indent=2)
            else:
                _mcp_write({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "Unknown tool: %s" % name}})
                continue
            _mcp_write({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": text_out}]},
            })
        elif req_id is not None:
            _mcp_write({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "Method not found"}})


def main() -> None:
    parser = argparse.ArgumentParser(description="FocusGraph SLURM HPC Remote CLI & MCP (<=3 files, stdlib-only)")
    parser.add_argument("--sync-stdio", action="store_true", help="Internal single-stream manual sync protocol")
    parser.add_argument("--mcp", action="store_true", help="Run zero-dependency MCP stdio server")
    sub = parser.add_subparsers(dest="cmd")

    p_tree = sub.add_parser("tree", help="Print ASCII tree and Mermaid graph")
    p_tree.add_argument("--master", action="store_true", help="Show full continuous Master Graph")

    p_act = sub.add_parser("active", help="Mark node active")
    p_act.add_argument("node_id")

    p_done = sub.add_parser("done", help="Mark node completed")
    p_done.add_argument("node_id")

    p_cap = sub.add_parser("capture", help="Buffer an aha/question/citation capture")
    p_cap.add_argument("text")
    p_cap.add_argument("--importance", "-i", type=int, default=3)
    p_cap.add_argument("--kind", "-k", default="aha")
    p_cap.add_argument("--url", default=None)
    p_cap.add_argument("--quote", default=None)

    p_guide = sub.add_parser("guide", help="Show synced PDF/doc Must-Read section guides")
    p_guide.add_argument("query", nargs="?", default="")

    p_unlock = sub.add_parser("unlock", help="Request early reflection unlock")
    p_unlock.add_argument("--reason", default="")

    args = parser.parse_args()
    if args.sync_stdio:
        run_sync_stdio()
        return
    if args.mcp:
        run_mcp_stdio()
        return

    if args.cmd == "tree" or args.cmd is None:
        ascii_tree, mermaid = render_tree_and_mermaid("master" if getattr(args, "master", False) else "today")
        print(ascii_tree)
        print("\n```mermaid\n" + mermaid + "\n```")
    elif args.cmd == "active":
        print(json.dumps(mutate_node_status(args.node_id, "active"), indent=2))
    elif args.cmd == "done":
        print(json.dumps(mutate_node_status(args.node_id, "completed"), indent=2))
    elif args.cmd == "capture":
        print(json.dumps(record_capture(args.text, args.importance, args.kind, args.url, args.quote), indent=2))
    elif args.cmd == "guide":
        print(render_guides(args.query))
    elif args.cmd == "unlock":
        ev = append_outbox_inplace("block.unlock_early", {"reason": args.reason})
        print(json.dumps({"ok": True, "queued_event": ev["event_uuid"]}, indent=2))


if __name__ == "__main__":
    main()
