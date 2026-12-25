from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from backend.app.db import get_conn, init_db
from backend.app.state_machine import (
    apply_reflection_decisions,
    create_capture,
    create_goal,
    create_node,
    enrich_capture,
    get_full_state,
    get_reflection_briefing,
    pause_focus_block,
    propose_checkin,
    refresh_active_block,
    resume_focus_block,
    review_checkin,
    set_node_status,
    start_focus_block,
    unlock_reflection_early,
)


@pytest.fixture()
def isolated_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    data_dir = tmp_path / "focusgraph_timers"
    monkeypatch.setenv("FOCUSGRAPH_DATA_DIR", str(data_dir))
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    init_db(data_dir)
    return data_dir


@pytest.mark.asyncio
async def test_continuous_master_graph_and_multiturn_morning_checkin(isolated_data_dir: Path) -> None:
    with get_conn(isolated_data_dir) as conn:
        goal = create_goal(conn, "Master Vision Transformers", "Multi-week mastery graph")
        # Historical completed node from earlier in the multi-week Master Graph
        hist = create_node(
            conn,
            title="Attention Is All You Need §3.2",
            allocated_minutes=40,
            node_type="reading",
            status="completed",
            goal_id=goal["id"],
            scheduled_date="2026-12-19",
            data_dir=isolated_data_dir,
        )
        future = create_node(
            conn,
            title="Swin Transformer Shifted Windows",
            allocated_minutes=50,
            node_type="reading",
            status="planned",
            goal_id=goal["id"],
            parent_node_id=hist["id"],
            edge_type="precedes",
            data_dir=isolated_data_dir,
        )

        # Morning Check-In: mix of explicit devoted mins and unspecified task (needs_user_allocation)
        draft = await propose_checkin(
            conn,
            daily_goals="ViT Patch Embeddings & PyTorch Implementation",
            time_budget_minutes=180,
            tasks_and_allocations="Read ViT Paper §3.1 (45m), Watch lecture 2 (30m), Code PyTorch PatchEmbed",
            goal_id=goal["id"],
        )
        assert len(draft["nodes"]) == 3
        assert draft["nodes"][0]["allocated_minutes"] == 45
        assert draft["nodes"][0]["needs_user_allocation"] is False
        assert draft["nodes"][2]["needs_user_allocation"] is True

        # Comment #1: drop lecture 2
        rev1 = await review_checkin(conn, action="comment", feedback="drop lecture 2", data_dir=isolated_data_dir)
        assert rev1["status"] == "revised"
        titles1 = [n["title"].lower() for n in rev1["draft"]["nodes"]]
        assert not any("lecture 2" in t for t in titles1)

        # Comment #2: add MONAI 3D ViT coding task — Comment #1's drop must NOT revert!
        rev2 = await review_checkin(
            conn,
            action="comment",
            feedback="add MONAI 3D ViT coding check (35m)",
            data_dir=isolated_data_dir,
        )
        assert rev2["status"] == "revised"
        titles2 = [n["title"].lower() for n in rev2["draft"]["nodes"]]
        assert not any("lecture 2" in t for t in titles2), "Multi-turn comment lost prior drop!"
        assert any("monai 3d vit" in t for t in titles2)

        # Decline clears draft without mutating Master Graph
        nodes_before_decline = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
        dec = await review_checkin(conn, action="decline", data_dir=isolated_data_dir)
        assert dec["status"] == "declined"
        assert conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0] == nodes_before_decline

        # Re-propose and Approve with user-specified per-node devoted minutes override
        draft2 = await propose_checkin(
            conn,
            daily_goals="ViT Patch Embeddings & PyTorch Implementation",
            time_budget_minutes=150,
            tasks_and_allocations="Read ViT Paper §3.1 (45m), Code PyTorch PatchEmbed (60m)",
            goal_id=goal["id"],
        )
        tid_code = draft2["nodes"][1]["temp_id"]
        approved = await review_checkin(
            conn,
            action="agree",
            node_allocations={tid_code: 75},
            start_block_now=True,
            data_dir=isolated_data_dir,
        )
        assert approved["status"] == "approved"
        assert approved["active_block"]["status"] == "running"
        assert approved["created_nodes"][1]["allocated_minutes"] == 75

        # Master view includes historical + future + today; Today view scopes to today's branch
        master_state = get_full_state(conn, view_mode="master")
        today_state = get_full_state(conn, view_mode="today")
        assert future["title"] in master_state["ascii_tree"]
        assert future["title"] not in today_state["ascii_tree"]
        assert "Devoted: 75m" in today_state["ascii_tree"]
        assert "flowchart TD" in master_state["mermaid_graph"]
        assert "estimated_minutes" not in json.dumps(master_state)


@pytest.mark.asyncio
async def test_real_wall_clock_actual_time_pause_isolation_and_focus_shield(isolated_data_dir: Path) -> None:
    with get_conn(isolated_data_dir) as conn:
        await propose_checkin(
            conn,
            daily_goals="Real-Time Execution & Anti-Distraction Verification",
            time_budget_minutes=120,
            tasks_and_allocations="Read ViT §3.1 (45m), Implement PatchEmbed (60m), Run Screen-Agent Hook Check (15m)",
        )
        approved = await review_checkin(conn, action="agree", start_block_now=True, data_dir=isolated_data_dir)
        n1, n2, n3 = approved["created_nodes"]

        # Node 1 was auto-activated when Block #1 started; accumulate real wall-clock work (~1.15s)
        await asyncio.sleep(1.15)

        # Pause Focus Block for ~1.15s — paused duration MUST NOT count toward Node 1's actual_seconds
        paused_blk = pause_focus_block(conn)
        assert paused_blk is not None and paused_blk["status"] == "paused"
        n1_after_pause = dict(conn.execute("SELECT * FROM nodes WHERE id = ?", (n1["id"],)).fetchone())
        assert n1_after_pause["active_started_at"] is None
        assert n1_after_pause["actual_seconds"] >= 1

        await asyncio.sleep(1.15)
        resumed_blk = resume_focus_block(conn)
        assert resumed_blk is not None and resumed_blk["status"] == "running"
        assert resumed_blk["accumulated_pause_sec"] >= 1

        # Complete Node 1 manually — elapsed should be ~1s (NOT 2.3s+)
        done_n1 = set_node_status(conn, n1["id"], "completed", completion_source="manual", data_dir=isolated_data_dir)
        assert done_n1["status"] == "completed"
        assert done_n1["completion_source"] == "manual"
        assert 1 <= done_n1["actual_seconds"] <= 2

        # Activate Node 2 -> real work -> capture 4 items mid-block across importances 1..5
        set_node_status(conn, n2["id"], "active", data_dir=isolated_data_dir)
        await asyncio.sleep(1.1)

        nodes_before = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
        edges_before = conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]

        cap_high = create_capture(
            conn,
            raw_text="Should PatchEmbed use Conv2d bias=True when followed immediately by LayerNorm?",
            user_importance=5,
            capture_kind="question",
            data_dir=isolated_data_dir,
        )
        cap_mid = create_capture(
            conn,
            raw_text="Compare RoPE 2D vs bicubic positional embedding interpolation",
            user_importance=4,
            capture_kind="idea",
            data_dir=isolated_data_dir,
        )
        cap_low = create_capture(
            conn,
            raw_text="Remember to clean up Colab plotting colors later",
            user_importance=2,
            capture_kind="aha",
            data_dir=isolated_data_dir,
        )
        cap_later = create_capture(
            conn,
            raw_text="Read DeiT distillation token trick",
            user_importance=3,
            capture_kind="citation",
            data_dir=isolated_data_dir,
        )
        for cid in (cap_high["id"], cap_mid["id"], cap_low["id"], cap_later["id"]):
            await enrich_capture(conn, cid, data_dir=isolated_data_dir)

        # Invariant: Mid-block captures & enrichment NEVER mutate active graph nodes or edges
        assert conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0] == nodes_before
        assert conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0] == edges_before

        # Temporal chain-of-events provenance includes traversed Node 1 -> active Node 2
        chain_ids = [item["id"] for item in cap_high["traversed_chain"]]
        assert n1["id"] in chain_ids and n2["id"] in chain_ids
        assert chain_ids.index(n1["id"]) < chain_ids.index(n2["id"])

        # Focus shield blocks reflection triage while running
        assert get_reflection_briefing(conn)["locked"] is True
        with pytest.raises(ValueError, match="still running"):
            apply_reflection_decisions(
                conn,
                [{"capture_id": cap_high["id"], "action": "today_subnode", "allocated_minutes": 20}],
                data_dir=isolated_data_dir,
            )

        # Mark Node 2 completed manually and Node 3 via future screen_agent completion_source hook
        done_n2 = set_node_status(conn, n2["id"], "completed", completion_source="manual", data_dir=isolated_data_dir)
        assert done_n2["actual_seconds"] >= 1
        done_n3 = set_node_status(conn, n3["id"], "completed", completion_source="screen_agent", data_dir=isolated_data_dir)
        assert done_n3["completion_source"] == "screen_agent"

        # Early-unlock override opens 10m reflection window
        unlocked = unlock_reflection_early(conn, reason="Completed reading and coding early", data_dir=isolated_data_dir)
        assert unlocked["status"] == "reflection_open"
        assert unlocked["unlocked_early"] == 1

        briefing = get_reflection_briefing(conn)
        assert briefing["locked"] is False
        assert briefing["progress_recap"]["completed_count"] == 3
        assert briefing["progress_recap"]["total_actual_seconds"] >= 2
        importances = [c["user_importance"] for c in briefing["captures"]]
        assert importances == sorted(importances, reverse=True)  # 5 -> 4 -> 3 -> 2

        # Commit all 4 triage actions with user-devoted minutes
        triage = apply_reflection_decisions(
            conn,
            [
                {"capture_id": cap_high["id"], "action": "today_subnode", "allocated_minutes": 20},
                {"capture_id": cap_mid["id"], "action": "future_branch", "allocated_minutes": 45},
                {"capture_id": cap_later["id"], "action": "do_it_later", "priority": 3, "urgency": "medium"},
                {"capture_id": cap_low["id"], "action": "note_only"},
            ],
            reflection_note="All 4 triage actions committed cleanly.",
            start_next_block=True,
            data_dir=isolated_data_dir,
        )
        assert len(triage["created_nodes"]) == 2
        assert {n["status"] for n in triage["created_nodes"]} == {"today", "planned"}
        assert {n["allocated_minutes"] for n in triage["created_nodes"]} == {20, 45}
        assert len(triage["queued_do_it_later"]) == 1
        assert triage["next_block"]["status"] == "running"
        assert triage["next_block"]["block_index"] == 2


@pytest.mark.asyncio
async def test_natural_focus_block_expiry_auto_opens_reflection(isolated_data_dir: Path) -> None:
    with get_conn(isolated_data_dir) as conn:
        n1 = create_node(conn, title="Quick Reading Check", allocated_minutes=15, status="today", data_dir=isolated_data_dir)
        blk = start_focus_block(conn, duration_minutes=1, data_dir=isolated_data_dir)
        # Set this test block's planned_duration_sec to 1 second cleanly at creation so natural wall-clock expiry fires in 1.15s
        conn.execute("UPDATE focus_blocks SET planned_duration_sec = 1 WHERE id = ?", (blk["id"],))
        assert conn.execute("SELECT status FROM nodes WHERE id = ?", (n1["id"],)).fetchone()["status"] == "active"

        await asyncio.sleep(1.15)
        refreshed = refresh_active_block(conn)
        assert refreshed is not None
        assert refreshed["status"] == "reflection_open"
        assert refreshed["unlocked_early"] == 0
        # Active node timer was cleanly paused on block expiry
        n_row = conn.execute("SELECT actual_seconds, active_started_at FROM nodes WHERE id = ?", (n1["id"],)).fetchone()
        assert n_row["active_started_at"] is None
        assert n_row["actual_seconds"] >= 1
