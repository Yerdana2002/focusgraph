from __future__ import annotations

import json
import os
import stat
import subprocess
import time
from pathlib import Path

import pymupdf as fitz
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from backend.app.config import REPO_ROOT
from backend.app.db import get_conn, init_db
from backend.app.hpc_sync import bootstrap_hpc, sync_with_hpc
from backend.app.skimmer import analyze_resource
from backend.app.state_machine import create_goal, create_node, start_focus_block


PY38_BIN = os.environ.get("FOCUSGRAPH_TEST_PY38") or os.path.expanduser("~/.pyenv/shims/python3")
VENV_PY = str(REPO_ROOT / ".venv" / "bin" / "python")


def _all_entries_under(root: Path) -> tuple[list[Path], list[Path]]:
    files: list[Path] = []
    dirs: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        for dn in dirnames:
            dirs.append(Path(dirpath) / dn)
        for fn in filenames:
            files.append(Path(dirpath) / fn)
    return files, dirs


def _create_real_ssh_transport(tmp_path: Path, slurm_home: Path, audit_log: Path) -> Path:
    """Create a real POSIX executable ssh binary that verifies SSH Duo/ControlMaster flags and runs the exact remote command under Python 3.8."""
    bin_dir = tmp_path / "ssh_transport_bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    py38 = PY38_BIN if Path(PY38_BIN).exists() else "python3"
    py38_dir = str(Path(py38).parent)

    ssh_exec = bin_dir / "ssh"
    ssh_exec.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
printf '%s\\n' "$*" >> "{audit_log}"
# Parse standard OpenSSH flags (-o opt) until host and remote_cmd
while [ "$#" -gt 0 ]; do
  case "$1" in
    -o) shift 2 ;;
    -*) shift ;;
    *) break ;;
  esac
done
HOST="$1"
shift
REMOTE_CMD="$*"
export HOME="{slurm_home}"
export PATH="{py38_dir}:$PATH"
exec /bin/sh -c "$REMOTE_CMD"
""",
        encoding="utf-8",
    )
    ssh_exec.chmod(0o755)
    return ssh_exec


@pytest.mark.asyncio
async def test_local_mcp_server_all_13_tools_via_real_stdio_client(tmp_path: Path) -> None:
    data_dir = tmp_path / "mcp_local_data"
    slurm_home = tmp_path / "mcp_slurm_home"
    slurm_home.mkdir()
    audit_log = tmp_path / "mcp_ssh_audit.log"
    ssh_exec = _create_real_ssh_transport(tmp_path, slurm_home, audit_log)

    # Create a real local PDF for skim_resource MCP tool
    pdf_path = tmp_path / "mcp_vit.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (50, 70),
        "1 Introduction\nOverview.\n\n2 Patchify Conv2d Layer\nUse Conv2d kernel_size=16 stride=16 for ViT patches.",
    )
    doc.save(str(pdf_path))
    doc.close()

    env = dict(
        os.environ,
        FOCUSGRAPH_DATA_DIR=str(data_dir),
        OPENROUTER_API_KEY="",
        FOCUSGRAPH_SSH_BIN=str(ssh_exec),
    )
    params = StdioServerParameters(command=VENV_PY, args=[str(REPO_ROOT / "mcp_server" / "local_mcp.py")], env=env)

    expected_tool_names = {
        "get_status_and_tree",
        "start_morning_checkin",
        "review_proposed_subgraph",
        "add_task_node",
        "set_node_status",
        "capture_note",
        "skim_resource",
        "unlock_reflection_window",
        "get_reflection_briefing",
        "apply_reflection_decisions",
        "sync_with_hpc",
        "bootstrap_hpc",
        "search_notes_and_graph",
    }

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            names = {t.name for t in listed.tools}
            assert expected_tool_names == names

            # 1-2. start_morning_checkin + review_proposed_subgraph
            r1 = await session.call_tool(
                "start_morning_checkin",
                {
                    "daily_goals": "Master ViT Patchify",
                    "time_budget_minutes": 120,
                    "tasks_and_allocations": "Read Patchify Conv2d (40m), Code ViT Encoder (60m)",
                },
            )
            assert len(json.loads(r1.content[0].text)["nodes"]) == 2

            r2 = await session.call_tool("review_proposed_subgraph", {"action": "agree", "start_block_now": True})
            approved = json.loads(r2.content[0].text)
            n1_id = approved["created_nodes"][0]["id"]

            # 3. add_task_node
            r3 = await session.call_tool(
                "add_task_node",
                {"title": "SLURM GPU Sanity Run", "allocated_minutes": 30, "node_type": "experiment", "parent_node_id": n1_id},
            )
            n_gpu_id = json.loads(r3.content[0].text)["id"]

            # 4. capture_note (question with punctuation)
            r4 = await session.call_tool(
                "capture_note",
                {"text": "Does ViT-Tiny Patchify Conv2d need bias=False?", "importance": 5, "kind": "question"},
            )
            cap_id = json.loads(r4.content[0].text)["capture_id"]

            # 5. skim_resource
            r5 = await session.call_tool("skim_resource", {"local_pdf_path": str(pdf_path)})
            skim = json.loads(r5.content[0].text)
            assert any("Patchify" in s["heading"] for s in skim["reading_guide"]["must_read_sections"])

            # 6. search_notes_and_graph (FTS5 with hyphen)
            r6 = await session.call_tool("search_notes_and_graph", {"query": "ViT-Tiny Patchify"})
            search_res = json.loads(r6.content[0].text)
            assert any(c["id"] == cap_id for c in search_res["captures"])

            # 7. set_node_status
            r7 = await session.call_tool("set_node_status", {"node_id": n1_id, "status": "completed"})
            assert json.loads(r7.content[0].text)["status"] == "completed"

            # 8. get_status_and_tree
            r8 = await session.call_tool("get_status_and_tree", {"view_mode": "today"})
            tree_text = r8.content[0].text
            assert "[✓]" in tree_text and "flowchart TD" in tree_text

            # 9-11. unlock_reflection_window -> get_reflection_briefing -> apply_reflection_decisions
            r9 = await session.call_tool("unlock_reflection_window", {"reason": "MCP E2E test"})
            assert json.loads(r9.content[0].text)["status"] == "reflection_open"

            r10 = await session.call_tool("get_reflection_briefing", {})
            assert json.loads(r10.content[0].text)["locked"] is False

            r11 = await session.call_tool(
                "apply_reflection_decisions",
                {"decisions": [{"capture_id": cap_id, "action": "do_it_later", "priority": 5}], "reflection_note": "Done via MCP"},
            )
            assert len(json.loads(r11.content[0].text)["queued_do_it_later"]) == 1

            # 12-13. bootstrap_hpc + sync_with_hpc via real SSH transport
            r12 = await session.call_tool("bootstrap_hpc", {"ssh_host": "login.slurm.edu", "remote_dir": "~/.adhd-planner"})
            assert json.loads(r12.content[0].text)["remote_file_count"] == 3

            r13 = await session.call_tool("sync_with_hpc", {"ssh_host": "login.slurm.edu", "remote_dir": "~/.adhd-planner"})
            sync_data = json.loads(r13.content[0].text)
            assert sync_data["ok"] is True
            assert sync_data["remote_file_count"] == 3
            assert n_gpu_id


@pytest.mark.asyncio
async def test_hpc_real_ssh_path_under_5_files_duo_single_stream_python38_and_actual_time_preserved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "mac_data"
    slurm_home = tmp_path / "slurm_cluster_home"
    slurm_home.mkdir()
    audit_log = tmp_path / "ssh_calls.log"
    ssh_exec = _create_real_ssh_transport(tmp_path, slurm_home, audit_log)

    monkeypatch.setenv("FOCUSGRAPH_DATA_DIR", str(data_dir))
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("FOCUSGRAPH_SSH_BIN", str(ssh_exec))
    init_db(data_dir)

    py38 = PY38_BIN if Path(PY38_BIN).exists() else "python3"
    custom_remote_dir = "~/.focusgraph-hpc"

    # Prepare Mac state: Goal, Task Node, Focus Block, and a Skimmed MONAI Reading Guide
    with get_conn(data_dir) as conn:
        g = create_goal(conn, "SLURM ViT Training")
        n_gpu = create_node(
            conn,
            title="Train 3D MONAI ViT on A100 Cluster",
            allocated_minutes=90,
            node_type="experiment",
            status="today",
            goal_id=g["id"],
            data_dir=data_dir,
        )
        start_focus_block(conn, duration_minutes=90, data_dir=data_dir)
        await analyze_resource(
            conn,
            url="https://docs.monai.io/en/stable/networks.html",
            raw_html="<main><section id='monai-vit'><h2>MONAI 3D ViT on A100</h2><p>Set spatial_dims=3 for volumetric training on A100 GPUs.</p></section></main>",
            data_dir=data_dir,
        )

        # 1. Production SSH bootstrap path (NOT local_test_dir!)
        boot = bootstrap_hpc(conn, ssh_host="login.slurm.edu", remote_dir=custom_remote_dir, data_dir=data_dir)
        assert boot["ok"] is True
        assert boot["remote_file_count"] == 3

    hpc_dir = slurm_home / ".focusgraph-hpc"
    assert hpc_dir.exists()
    # Verify private 0700 permissions on shared HPC $HOME
    assert stat.S_IMODE(hpc_dir.stat().st_mode) == 0o700
    # Verify strictly 3 fixed files, 0 subdirs, 0 temp files
    files_after_boot, dirs_after_boot = _all_entries_under(hpc_dir)
    assert len(dirs_after_boot) == 0
    assert sorted(f.name for f in files_after_boot) == ["outbox.jsonl", "planner_remote.py", "state.json"]

    remote_script = str(hpc_dir / "planner_remote.py")
    # Notice: NO FOCUSGRAPH_HPC_DIR env var set — tests that planner_remote.py resolves its own directory!
    remote_env = {"PATH": os.environ.get("PATH", ""), "HOME": str(slurm_home)}

    # 2. On SLURM cluster under Python 3.8.20: start GPU node -> real 1.25s elapsed work -> capture -> done -> guide
    subprocess.run([py38, remote_script, "active", n_gpu["id"]], env=remote_env, check=True, capture_output=True, text=True)
    time.sleep(1.25)
    subprocess.run(
        [py38, remote_script, "capture", "A100 bf16 autocast reduced MONAI 3D ViT VRAM by 42%", "--kind", "aha", "-i", "5"],
        env=remote_env,
        check=True,
        capture_output=True,
        text=True,
    )
    done_cli = subprocess.run([py38, remote_script, "done", n_gpu["id"]], env=remote_env, check=True, capture_output=True, text=True)
    done_payload = json.loads(done_cli.stdout)
    assert done_payload["actual_seconds"] >= 1

    # Verify reading guide is available offline on airgapped compute node
    guide_cli = subprocess.run([py38, remote_script, "guide", "MONAI"], env=remote_env, check=True, capture_output=True, text=True)
    assert "[READ]" in guide_cli.stdout and "MONAI 3D ViT" in guide_cli.stdout

    # 3. Connect official MCP stdio client to planner_remote.py --mcp running under Python 3.8.20!
    remote_mcp_params = StdioServerParameters(command=py38, args=[remote_script, "--mcp"], env=remote_env)
    async with stdio_client(remote_mcp_params) as (r_read, r_write):
        async with ClientSession(r_read, r_write) as r_sess:
            await r_sess.initialize()
            r_tools = await r_sess.list_tools()
            assert {t.name for t in r_tools.tools} == {
                "get_status_and_tree",
                "set_node_status",
                "capture_note",
                "get_reading_guide",
                "unlock_reflection_window",
            }
            r_tree = await r_sess.call_tool("get_status_and_tree", {"view_mode": "today"})
            assert "[✓]" in r_tree.content[0].text
            await r_sess.call_tool("capture_note", {"text": "Should we enable gradient checkpointing?", "importance": 4, "kind": "question"})
            await r_sess.call_tool("unlock_reflection_window", {"reason": "Finished SLURM job"})

    # Verify zero extra files created during CLI & MCP activity on HPC
    files_pre_sync, dirs_pre_sync = _all_entries_under(hpc_dir)
    assert len(dirs_pre_sync) == 0
    assert len(files_pre_sync) == 3
    assert not any(".tmp" in f.name for f in files_pre_sync)

    # 4. Manual on-demand single-stream sync back to MacBook (NOT local_test_dir!)
    with get_conn(data_dir) as conn:
        sync_res = sync_with_hpc(conn, ssh_host="login.slurm.edu", remote_dir=custom_remote_dir, data_dir=data_dir)
        assert sync_res["ok"] is True
        assert sync_res["applied_from_hpc"] == 5  # active + capture + done + mcp_capture + unlock
        assert sync_res["remote_file_count"] == 3

        # CRITICAL ASSERTION (Bug 2 fix): Real elapsed actual_seconds recorded on SLURM GPU cluster survived sync!
        mac_node = conn.execute("SELECT status, actual_seconds, completion_source FROM nodes WHERE id = ?", (n_gpu["id"],)).fetchone()
        assert mac_node["status"] == "completed"
        assert mac_node["actual_seconds"] >= 1, f"HPC actual_seconds was lost during sync: {mac_node['actual_seconds']}"
        assert mac_node["completion_source"] == "manual"

        # Remote captures & early unlock synced into Mac SQLite + Markdown
        caps = conn.execute("SELECT raw_text, user_importance, markdown_path FROM captures ORDER BY user_importance DESC").fetchall()
        assert len(caps) == 2
        assert "bf16 autocast" in caps[0]["raw_text"]
        assert Path(caps[0]["markdown_path"]).exists()
        blk_row = conn.execute("SELECT status, unlocked_early FROM focus_blocks ORDER BY created_at DESC LIMIT 1").fetchone()
        assert blk_row["status"] == "reflection_open"
        assert blk_row["unlocked_early"] == 1

        # Second manual sync is cleanly idempotent (0 duplicate events applied)
        sync_res2 = sync_with_hpc(conn, ssh_host="login.slurm.edu", remote_dir=custom_remote_dir, data_dir=data_dir)
        assert sync_res2["applied_from_hpc"] == 0

    # Verify SSH audit log: strictly 1 SSH invocation per bootstrap/sync, all carrying ControlMaster + ControlPersist (Duo 2FA safe)
    ssh_lines = [ln for ln in audit_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(ssh_lines) == 3  # 1 bootstrap + 1 sync + 1 idempotent sync
    for ln in ssh_lines:
        assert "ControlMaster=auto" in ln
        assert "ControlPersist=8h" in ln
        assert "login.slurm.edu" in ln

    # Verify strict HPC < 5 filecount quota after sync & in-place outbox truncation to 0 bytes
    files_post_sync, dirs_post_sync = _all_entries_under(hpc_dir)
    assert len(dirs_post_sync) == 0
    assert len(files_post_sync) == 3
    assert sorted(f.name for f in files_post_sync) == ["outbox.jsonl", "planner_remote.py", "state.json"]
    assert (hpc_dir / "outbox.jsonl").stat().st_size == 0
    # Verify NO stray ~/.adhd-planner directory was created when custom_remote_dir was used!
    assert not (slurm_home / ".adhd-planner").exists()
