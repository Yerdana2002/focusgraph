from __future__ import annotations

import json
import os
import shlex
import sqlite3
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import REPO_ROOT, get_settings
from .graph_service import now_utc_iso, parse_iso
from .markdown_mirror import mirror_all
from .state_machine import create_capture, get_full_state, set_node_status, unlock_reflection_early


REMOTE_SCRIPT_PATH = REPO_ROOT / "mcp_server" / "planner_remote.py"


def build_hpc_snapshot(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Build compact JSON snapshot written in-place to $HOME/.adhd-planner/state.json on HPC."""
    state = get_full_state(conn, view_mode="master")
    return {
        "synced_at": now_utc_iso(),
        "today": state["today"],
        "goals": state["goals"],
        "nodes": state["nodes"],
        "edges": state["edges"],
        "active_block": state["active_block"],
        "captures": state["captures"][:30],
        "open_questions": state["open_questions"][:15],
        "do_it_later": state["do_it_later"][:20],
        "resources": [
            {
                "id": r["id"],
                "title": r["title"],
                "resource_kind": r["resource_kind"],
                "url": r.get("url"),
                "reading_guide": r.get("reading_guide", {}),
            }
            for r in state["resources"][:12]
        ],
    }


def apply_remote_outbox_events(
    conn: sqlite3.Connection,
    events: List[Dict[str, Any]],
    data_dir: Optional[Path] = None,
) -> int:
    """Apply remote HPC outbox events idempotently into Mac SQLite & Markdown mirror."""
    applied = 0
    active_ts_by_node: Dict[str, Any] = {}
    for ev in events:
        ev_uuid = str(ev.get("event_uuid") or "")
        ev_type = str(ev.get("event_type") or "")
        payload = ev.get("payload") or {}
        if not ev_uuid or not ev_type:
            continue
        exists = conn.execute("SELECT 1 FROM sync_events WHERE event_uuid = ?", (ev_uuid,)).fetchone()
        if exists:
            continue

        if ev_type == "node.status":
            nid = payload.get("node_id")
            st = payload.get("status")
            ev_dt = parse_iso(ev.get("created_at"))
            if nid and st in ("active", "completed", "today", "deferred"):
                actual_sec_override = payload.get("actual_seconds")
                if st == "active" and ev_dt is not None:
                    active_ts_by_node[nid] = ev_dt
                elif st != "active" and actual_sec_override is None and nid in active_ts_by_node and ev_dt is not None:
                    actual_sec_override = int(max(0.0, (ev_dt - active_ts_by_node[nid]).total_seconds()))
                try:
                    set_node_status(
                        conn,
                        nid,
                        st,
                        actual_minutes_override=payload.get("actual_minutes_override"),
                        actual_seconds_override=actual_sec_override,
                        completion_source=payload.get("completion_source") or "manual",
                        data_dir=data_dir,
                    )
                except ValueError:
                    pass
        elif ev_type == "capture.create":
            raw_text = str(payload.get("raw_text") or "").strip()
            if raw_text:
                create_capture(
                    conn,
                    raw_text=raw_text,
                    user_importance=int(payload.get("user_importance") or 3),
                    capture_kind=str(payload.get("capture_kind") or "aha"),
                    selected_quote=payload.get("selected_quote"),
                    source_url=payload.get("source_url"),
                    source_title=payload.get("source_title"),
                    data_dir=data_dir,
                )
        elif ev_type == "block.unlock_early":
            unlock_reflection_early(conn, reason=str(payload.get("reason") or "Unlocked from HPC"), data_dir=data_dir)

        conn.execute(
            "INSERT INTO sync_events (event_uuid, origin, event_type, payload_json, created_at) VALUES (?, 'hpc', ?, ?, ?)",
            (ev_uuid, ev_type, json.dumps(payload), str(ev.get("created_at") or now_utc_iso())),
        )
        applied += 1

    if applied:
        mirror_all(conn, data_dir)
    return applied


def _record_sync_meta(conn: sqlite3.Connection, hpc_host: str, summary: str) -> None:
    now = now_utc_iso()
    for k, v in (
        ("hpc_host", hpc_host),
        ("last_synced_at", now),
        ("last_sync_summary", summary),
    ):
        conn.execute(
            "INSERT INTO sync_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (k, v),
        )


def _ssh_base_cmd(ssh_host: str) -> List[str]:
    """Single SSH invocation reusing ControlMaster so Duo 2FA doesn't re-prompt while VS Code SSH is open."""
    ssh_bin = os.environ.get("FOCUSGRAPH_SSH_BIN", "ssh")
    cm_path = os.path.expanduser("~/.ssh/cm-%r@%h:%p")
    return [
        ssh_bin,
        "-o", "ControlMaster=auto",
        "-o", f"ControlPath={cm_path}",
        "-o", "ControlPersist=8h",
        "-o", "ConnectTimeout=45",
        ssh_host,
    ]


def bootstrap_hpc(
    conn: sqlite3.Connection,
    ssh_host: Optional[str] = None,
    remote_dir: Optional[str] = None,
    *,
    local_test_dir: Optional[Path] = None,
    data_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """One-time install of strictly 3 files on HPC (planner_remote.py, state.json, outbox.jsonl) in 1 SSH stream."""
    settings = get_settings()
    host = (ssh_host or settings.hpc_ssh_host or "").strip()
    rdir = remote_dir or settings.hpc_remote_dir
    script_src = REMOTE_SCRIPT_PATH.read_text(encoding="utf-8")
    snapshot = build_hpc_snapshot(conn)

    if local_test_dir is not None:
        local_test_dir.mkdir(parents=True, exist_ok=True)
        (local_test_dir / "planner_remote.py").write_text(script_src, encoding="utf-8")
        os.chmod(local_test_dir / "planner_remote.py", 0o755)
        (local_test_dir / "state.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
        (local_test_dir / "outbox.jsonl").write_text("", encoding="utf-8")
        files = sorted(p.name for p in local_test_dir.iterdir())
        summary = f"Bootstrapped local HPC dir ({len(files)} files: {', '.join(files)})"
        _record_sync_meta(conn, str(local_test_dir), summary)
        return {"ok": True, "remote_file_count": len(files), "files": files, "summary": summary}

    if not host:
        raise ValueError("No HPC SSH host provided. Set HPC_SSH_HOST in .env or pass ssh_host.")

    # Single SSH command receives payload via stdin and writes strictly 3 fixed files in-place (zero temp files)
    remote_one_liner = (
        "python3 -c \""
        "import json, os, sys; "
        "p = json.loads(sys.stdin.read()); "
        "d = os.path.expanduser(p['dir']); "
        "os.makedirs(d, mode=0o700, exist_ok=True); "
        "open(os.path.join(d, 'planner_remote.py'), 'w', encoding='utf-8').write(p['script']); "
        "os.chmod(os.path.join(d, 'planner_remote.py'), 0o755); "
        "open(os.path.join(d, 'state.json'), 'w', encoding='utf-8').write(json.dumps(p['state'], indent=2)); "
        "open(os.path.join(d, 'outbox.jsonl'), 'a', encoding='utf-8').close(); "
        "print(json.dumps({'ok': True, 'remote_file_count': len(os.listdir(d)), 'files': sorted(os.listdir(d))}))"
        "\""
    )
    payload = json.dumps({"dir": rdir, "script": script_src, "state": snapshot})
    cmd = _ssh_base_cmd(host) + [remote_one_liner]
    proc = subprocess.run(cmd, input=payload, text=True, capture_output=True, timeout=60)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "SSH bootstrap failed").strip()
        raise RuntimeError(
            f"SSH bootstrap to '{host}' failed: {err}. "
            "Tip: If Duo 2FA requires interactive approval, connect once in VS Code Remote SSH or terminal first so ControlMaster caches the session."
        )
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    summary = f"Bootstrapped {host}:{rdir} ({res['remote_file_count']} files)"
    _record_sync_meta(conn, host, summary)
    return {**res, "host": host, "summary": summary}


def sync_with_hpc(
    conn: sqlite3.Connection,
    ssh_host: Optional[str] = None,
    remote_dir: Optional[str] = None,
    *,
    local_test_dir: Optional[Path] = None,
    local_test_python: Optional[str] = None,
    data_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Manual on-demand bidirectional sync over 1 single process/SSH stream. Zero auto-polling, <=3 files in-place."""
    settings = get_settings()
    host = (ssh_host or settings.hpc_ssh_host or "").strip()
    rdir = remote_dir or settings.hpc_remote_dir

    if local_test_dir is not None:
        py_bin = local_test_python or "python3"
        script_path = local_test_dir / "planner_remote.py"
        if not script_path.exists():
            bootstrap_hpc(conn, local_test_dir=local_test_dir, data_dir=data_dir)
        env = dict(os.environ)
        env["FOCUSGRAPH_HPC_DIR"] = str(local_test_dir)
        cmd = [py_bin, "-u", str(script_path), "--sync-stdio"]
        target_label = str(local_test_dir)
    else:
        if not host:
            raise ValueError("No HPC SSH host provided. Set HPC_SSH_HOST in .env or pass ssh_host.")
        env = dict(os.environ)
        remote_sync_cmd = (
            "python3 -u -c "
            "\"import os, subprocess, sys; "
            "p = os.path.join(os.path.expanduser(sys.argv[1]), 'planner_remote.py'); "
            "sys.exit(subprocess.call([sys.executable, '-u', p, '--sync-stdio']))\" "
            + shlex.quote(rdir)
        )
        cmd = _ssh_base_cmd(host) + [remote_sync_cmd]
        target_label = host

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert proc.stdout is not None and proc.stdin is not None
        first_line = proc.stdout.readline()
        if not first_line:
            stderr_txt = proc.stderr.read().strip() if proc.stderr else ""
            proc.wait(timeout=5)
            raise RuntimeError(
                f"Sync stream from '{target_label}' closed before handshake: {stderr_txt}. "
                "If your cluster requires Duo 2FA, ensure VS Code Remote SSH is connected (with ControlMaster enabled) or run './bin/planner sync' in a terminal."
            )
        remote_msg = json.loads(first_line)
        outbox_events = remote_msg.get("outbox") or []
        applied_count = apply_remote_outbox_events(conn, outbox_events, data_dir=data_dir)
        snapshot = build_hpc_snapshot(conn)

        proc.stdin.write(json.dumps({"state": snapshot}) + "\n")
        proc.stdin.flush()
        proc.stdin.close()

        ack_line = proc.stdout.readline()
        stderr_txt = proc.stderr.read().strip() if proc.stderr else ""
        rc = proc.wait(timeout=30)
        if rc != 0 or not ack_line:
            raise RuntimeError(f"HPC sync ack failed (rc={rc}): {stderr_txt}")
        ack = json.loads(ack_line)
    except Exception:
        proc.kill()
        raise

    summary = f"Synced with {target_label}: pulled {applied_count} event(s), pushed {len(snapshot['nodes'])} node(s) ({ack.get('remote_file_count')} HPC files)."
    _record_sync_meta(conn, target_label, summary)
    return {
        "ok": True,
        "host": target_label,
        "applied_from_hpc": applied_count,
        "pushed_nodes": len(snapshot["nodes"]),
        "remote_file_count": ack.get("remote_file_count"),
        "synced_at": now_utc_iso(),
        "summary": summary,
    }
