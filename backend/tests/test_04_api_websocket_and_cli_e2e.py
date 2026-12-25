from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pymupdf as fitz
import pytest
from fastapi.testclient import TestClient

from backend.app.config import REPO_ROOT
from backend.app.db import init_db
from backend.app.main import app


@pytest.fixture()
def isolated_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    data_dir = tmp_path / "focusgraph_e2e"
    monkeypatch.setenv("FOCUSGRAPH_DATA_DIR", str(data_dir))
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    init_db(data_dir)
    return data_dir


def test_fastapi_rest_lifecycle_websocket_broadcasts_and_static_routes(isolated_data_dir: Path) -> None:
    client = TestClient(app)

    # Static dashboard & Chrome extension bundle routes all return 200 OK (no 404 on /sidepanel.html or /popup.html)
    for route in ("/", "/sidepanel.html", "/popup.html", "/manifest.json", "/background.js", "/content.js"):
        r = client.get(route)
        assert r.status_code == 200, f"Expected 200 for {route}, got {r.status_code}"
        assert len(r.content) > 20

    assert client.get("/api/health").json()["ok"] is True

    # Open a real live WebSocket to /ws/state and assert state_update broadcasts on HTTP mutations
    with client.websocket_connect("/ws/state") as ws:
        initial = json.loads(ws.receive_text())
        assert initial["type"] == "state_update"
        assert "ascii_tree" in initial["state"]

        g = client.post("/api/goals", json={"title": "Vision Transformers", "horizon": "monthly"}).json()
        ws_after_goal = json.loads(ws.receive_text())
        assert any(goal["id"] == g["id"] for goal in ws_after_goal["state"]["goals"])

        draft = client.post(
            "/api/checkin/propose",
            json={
                "daily_goals": "ViT PatchEmbed + MONAI",
                "time_budget_minutes": 120,
                "tasks_and_allocations": "Read ViT §3.1 (45m), Code PatchEmbed (60m)",
                "goal_id": g["id"],
            },
        ).json()
        ws.receive_text()
        assert len(draft["nodes"]) == 2

        approved = client.post("/api/checkin/review", json={"action": "agree", "start_block_now": True}).json()
        ws_after_approve = json.loads(ws.receive_text())
        assert approved["status"] == "approved"
        assert ws_after_approve["state"]["active_block"]["status"] == "running"

        node_id = approved["created_nodes"][0]["id"]
        # Patch node devoted minutes
        patched = client.patch(f"/api/nodes/{node_id}", json={"allocated_minutes": 50}).json()
        ws.receive_text()
        assert patched["allocated_minutes"] == 50

        # Mid-block quick capture with punctuation + importance 5
        cap_resp = client.post(
            "/api/captures",
            json={
                "raw_text": "Does ViT-Tiny use torch.nn.MultiheadAttention batch_first=True?",
                "user_importance": 5,
                "capture_kind": "question",
                "source_url": "https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html",
            },
        )
        assert cap_resp.status_code == 200
        cap_id = cap_resp.json()["capture"]["id"]
        ws.receive_text()  # immediate capture broadcast

        # Search endpoint handles FTS5 punctuation safely without 500 error
        s_resp = client.get("/api/search", params={"q": "ViT-Tiny torch.nn.MultiheadAttention"})
        assert s_resp.status_code == 200
        assert any(c["id"] == cap_id for c in s_resp.json()["captures"])

        # Skimmer endpoint analyzes live DOM sections payload
        skim_resp = client.post(
            "/api/skimmer/analyze",
            json={
                "url": "https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html",
                "title": "MultiheadAttention — PyTorch",
                "dom_sections": [
                    {
                        "heading": "MultiheadAttention batch_first parameter",
                        "level": 2,
                        "anchor": "batch-first",
                        "text": "When batch_first=True, input and output tensors are provided as (batch, seq, feature) for ViT-Tiny.",
                    },
                    {
                        "heading": "Changelog",
                        "level": 2,
                        "anchor": "changelog",
                        "text": "Old release notes.",
                    },
                ],
            },
        )
        assert skim_resp.status_code == 200
        res_id = skim_resp.json()["resource_id"]
        assert client.get(f"/api/resources/{res_id}").status_code == 200

        # Resolve question endpoint
        r_res = client.post(f"/api/captures/{cap_id}/resolve")
        assert r_res.status_code == 200
        assert r_res.json()["question_resolved"] == 1

        # Pause -> Resume -> Unlock Early -> Apply Reflection
        assert client.post("/api/blocks/pause").json()["status"] == "paused"
        assert client.post("/api/blocks/resume").json()["status"] == "running"
        assert client.post("/api/blocks/unlock-early", json={"reason": "E2E test"}).json()["status"] == "reflection_open"
        briefing = client.get("/api/reflection/briefing").json()
        assert briefing["locked"] is False

        apply_resp = client.post(
            "/api/reflection/apply",
            json={
                "decisions": [{"capture_id": cap_id, "action": "today_subnode", "allocated_minutes": 20}],
                "reflection_note": "E2E HTTP+WS cycle passed.",
                "start_next_block": False,
            },
        )
        assert apply_resp.status_code == 200
        assert len(apply_resp.json()["created_nodes"]) == 1


def test_mac_cli_bin_planner_subprocess_e2e(isolated_data_dir: Path, tmp_path: Path) -> None:
    planner_bin = str(REPO_ROOT / "bin" / "planner")
    env = dict(os.environ, FOCUSGRAPH_DATA_DIR=str(isolated_data_dir), OPENROUTER_API_KEY="")

    # Create a real sample PDF to test `planner skim <local_pdf>`
    sample_pdf = tmp_path / "cli_paper.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (50, 70),
        "1 Introduction\nBackground.\n\n2 Patch Embedding Implementation\nConv2d with kernel_size=patch_size implements ViT patch embedding cleanly.",
    )
    doc.save(str(sample_pdf))
    doc.close()

    # 1. Morning check-in with --agree
    r_chk = subprocess.run(
        [planner_bin, "checkin", "--goals", "Master ViT", "--budget", "90", "--tasks", "Implement Patch Embedding (45m)", "--agree"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    chk_data = json.loads(r_chk.stdout)
    assert chk_data["status"] == "approved"
    nid = chk_data["created_nodes"][0]["id"]

    # 2. Add another node via CLI
    r_add = subprocess.run(
        [planner_bin, "add", "Test Patch Embedding Shapes", "--devote", "30", "--type", "coding", "--parent", nid],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    nid2 = json.loads(r_add.stdout)["id"]

    # 3. Capture question + skim PDF + tree view + done + unlock + briefing
    r_cap = subprocess.run(
        [planner_bin, "capture", "How does Conv2d implement ViT patch embedding?", "-i", "5", "-k", "question"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(r_cap.stdout)["buffered"] is True

    r_skim = subprocess.run([planner_bin, "skim", str(sample_pdf)], env=env, capture_output=True, text=True, check=True)
    skim_out = json.loads(r_skim.stdout)
    assert any("Patch Embedding" in s["heading"] for s in skim_out["reading_guide"]["must_read_sections"])

    r_tree = subprocess.run([planner_bin, "tree", "--master"], env=env, capture_output=True, text=True, check=True)
    assert "Implement Patch Embedding" in r_tree.stdout
    assert "flowchart TD" in r_tree.stdout

    r_done = subprocess.run([planner_bin, "done", nid], env=env, capture_output=True, text=True, check=True)
    assert json.loads(r_done.stdout)["status"] == "completed"

    r_act2 = subprocess.run([planner_bin, "active", nid2], env=env, capture_output=True, text=True, check=True)
    assert json.loads(r_act2.stdout)["status"] == "active"

    r_unl = subprocess.run([planner_bin, "unlock", "--reason", "CLI test"], env=env, capture_output=True, text=True, check=True)
    assert json.loads(r_unl.stdout)["status"] == "reflection_open"

    r_brf = subprocess.run([planner_bin, "briefing"], env=env, capture_output=True, text=True, check=True)
    brf = json.loads(r_brf.stdout)
    assert brf["locked"] is False
    assert len(brf["captures"]) == 1
