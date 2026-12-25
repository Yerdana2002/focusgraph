#!/usr/bin/env python3
"""FocusGraph Mac CLI wrapper."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import uvicorn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.config import get_settings
from backend.app.db import get_conn, init_db
from backend.app.hpc_sync import bootstrap_hpc, sync_with_hpc
from backend.app.skimmer import analyze_resource
from backend.app.state_machine import (
    create_capture,
    create_node,
    enrich_capture,
    get_full_state,
    get_reflection_briefing,
    propose_checkin,
    review_checkin,
    set_node_status,
    start_focus_block,
    unlock_reflection_early,
)


def main() -> None:
    init_db()
    parser = argparse.ArgumentParser(prog="planner", description="FocusGraph Mac Local CLI")
    sub = parser.add_subparsers(dest="cmd")

    p_srv = sub.add_parser("serve", help="Run the local FastAPI + Web Dashboard daemon")
    p_srv.add_argument("--host", default=None)
    p_srv.add_argument("--port", type=int, default=None)

    p_tree = sub.add_parser("tree", help="Display Unicode tree and Mermaid flowchart")
    p_tree.add_argument("--master", action="store_true", help="Show full continuous Master Graph")

    p_add = sub.add_parser("add", help="Add a task node with your devoted time in minutes")
    p_add.add_argument("title")
    p_add.add_argument("--devote", "-m", type=int, required=True, help="Minutes you want to devote")
    p_add.add_argument("--type", default="reading", choices=["milestone", "reading", "lecture", "coding", "experiment", "synthesis"])
    p_add.add_argument("--parent", default=None)
    p_add.add_argument("--url", default=None)

    p_act = sub.add_parser("active", help="Start working on a node (tracks actual time)")
    p_act.add_argument("node_id")

    p_done = sub.add_parser("done", help="Mark a node completed (records actual elapsed time)")
    p_done.add_argument("node_id")
    p_done.add_argument("--actual-minutes", type=int, default=None)

    p_cap = sub.add_parser("capture", help="Quick-capture an aha/question/citation (buffered until reflection)")
    p_cap.add_argument("text")
    p_cap.add_argument("--importance", "-i", type=int, default=3)
    p_cap.add_argument("--kind", "-k", default="aha", choices=["aha", "question", "citation", "idea", "resource"])
    p_cap.add_argument("--url", default=None)
    p_cap.add_argument("--quote", default=None)

    p_skim = sub.add_parser("skim", help="Skim a PDF or technical doc URL (PyTorch/MONAI/NumPy) for Must-Read vs Skip sections")
    p_skim.add_argument("target", help="URL (arXiv/web doc) or local PDF path")
    p_skim.add_argument("--title", default=None)

    p_chk = sub.add_parser("checkin", help="Run Morning Check-In and propose today's subgraph")
    p_chk.add_argument("--goals", required=True)
    p_chk.add_argument("--budget", type=int, required=True, help="Total minutes you want to devote today")
    p_chk.add_argument("--tasks", required=True, help="Comma-separated tasks with devoted mins, e.g. 'Read ViT 3.1 (45m), Code PatchEmbed (60m)'")
    p_chk.add_argument("--agree", action="store_true", help="Immediately commit proposed subgraph and start Block #1")

    p_blk = sub.add_parser("block-start", help="Start a focus block (default 90m)")
    p_blk.add_argument("--minutes", type=int, default=None)

    p_unl = sub.add_parser("unlock", help="Unlock the 10m Reflection Briefing window early")
    p_unl.add_argument("--reason", default="")

    sub.add_parser("briefing", help="Show the Reflection Briefing & buffered captures")

    p_boot = sub.add_parser("hpc-bootstrap", help="One-time install of 3 fixed files on SLURM HPC cluster")
    p_boot.add_argument("ssh_host", help="SSH host alias from ~/.ssh/config")
    p_boot.add_argument("--remote-dir", default=None)

    p_sync = sub.add_parser("sync", help="Manual on-demand bidirectional sync with SLURM HPC cluster")
    p_sync.add_argument("ssh_host", nargs="?", default=None, help="SSH host alias (defaults to HPC_SSH_HOST in .env)")
    p_sync.add_argument("--remote-dir", default=None)

    args = parser.parse_args()
    settings = get_settings()

    if args.cmd == "serve":
        uvicorn.run(
            "backend.app.main:app",
            host=args.host or settings.host,
            port=args.port or settings.port,
            reload=False,
        )
        return

    if args.cmd == "tree" or args.cmd is None:
        with get_conn() as conn:
            st = get_full_state(conn, view_mode="master" if getattr(args, "master", False) else "today")
        print(st["ascii_tree"])
        print("\n```mermaid\n" + st["mermaid_graph"] + "\n```")
    elif args.cmd == "add":
        with get_conn() as conn:
            n = create_node(
                conn,
                title=args.title,
                allocated_minutes=args.devote,
                node_type=args.type,
                parent_node_id=args.parent,
                resource_url=args.url,
            )
        print(json.dumps(n, indent=2))
    elif args.cmd == "active":
        with get_conn() as conn:
            print(json.dumps(set_node_status(conn, args.node_id, "active"), indent=2))
    elif args.cmd == "done":
        with get_conn() as conn:
            print(json.dumps(set_node_status(conn, args.node_id, "completed", actual_minutes_override=args.actual_minutes), indent=2))
    elif args.cmd == "capture":
        async def _do_cap() -> None:
            with get_conn() as conn:
                cap = create_capture(
                    conn,
                    raw_text=args.text,
                    user_importance=args.importance,
                    capture_kind=args.kind,
                    source_url=args.url,
                    selected_quote=args.quote,
                )
                await enrich_capture(conn, cap["id"])
            print(json.dumps({"capture_id": cap["id"], "markdown_path": cap["markdown_path"], "buffered": True}, indent=2))
        asyncio.run(_do_cap())
    elif args.cmd == "skim":
        async def _do_skim() -> None:
            is_url = args.target.startswith("http://") or args.target.startswith("https://")
            with get_conn() as conn:
                res = await analyze_resource(
                    conn,
                    url=args.target if is_url else None,
                    local_pdf_path=None if is_url else args.target,
                    title=args.title,
                )
            print(json.dumps(res, indent=2))
        asyncio.run(_do_skim())
    elif args.cmd == "checkin":
        async def _do_chk() -> None:
            with get_conn() as conn:
                draft = await propose_checkin(
                    conn,
                    daily_goals=args.goals,
                    time_budget_minutes=args.budget,
                    tasks_and_allocations=args.tasks,
                )
                if args.agree:
                    res = await review_checkin(conn, action="agree")
                    print(json.dumps(res, indent=2))
                else:
                    print(json.dumps(draft, indent=2))
        asyncio.run(_do_chk())
    elif args.cmd == "block-start":
        with get_conn() as conn:
            print(json.dumps(start_focus_block(conn, duration_minutes=args.minutes), indent=2))
    elif args.cmd == "unlock":
        with get_conn() as conn:
            print(json.dumps(unlock_reflection_early(conn, reason=args.reason), indent=2))
    elif args.cmd == "briefing":
        with get_conn() as conn:
            print(json.dumps(get_reflection_briefing(conn), indent=2))
    elif args.cmd == "hpc-bootstrap":
        with get_conn() as conn:
            print(json.dumps(bootstrap_hpc(conn, ssh_host=args.ssh_host, remote_dir=args.remote_dir), indent=2))
    elif args.cmd == "sync":
        with get_conn() as conn:
            print(json.dumps(sync_with_hpc(conn, ssh_host=args.ssh_host, remote_dir=args.remote_dir), indent=2))


if __name__ == "__main__":
    main()
