from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Set

from fastapi import BackgroundTasks, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import REPO_ROOT, get_settings
from .db import build_fts5_query, get_conn, init_db
from .hpc_sync import bootstrap_hpc, sync_with_hpc
from .markdown_mirror import mirror_all
from .skimmer import analyze_resource
from .state_machine import (
    apply_reflection_decisions,
    create_capture,
    create_edge,
    create_goal,
    create_node,
    enrich_capture,
    get_full_state,
    get_reflection_briefing,
    pause_focus_block,
    propose_checkin,
    resolve_question,
    resume_focus_block,
    review_checkin,
    set_node_status,
    start_focus_block,
    unlock_reflection_early,
)


class ConnectionManager:
    def __init__(self) -> None:
        self.active: Set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.active.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self.active.discard(ws)

    async def broadcast_state(self) -> None:
        if not self.active:
            return
        with get_conn() as conn:
            payload = json.dumps({"type": "state_update", "state": get_full_state(conn)})
        dead = []
        for ws in list(self.active):
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


ws_manager = ConnectionManager()


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    init_db()
    yield


app = FastAPI(title="FocusGraph Local Assistant", version="0.1.0", lifespan=_lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Request Models ----------

class GoalCreate(BaseModel):
    title: str
    description: str = ""
    horizon: str = "skill"


class NodeCreate(BaseModel):
    title: str
    allocated_minutes: int = Field(default=30, ge=1, le=600)
    node_type: str = "reading"
    status: str = "today"
    description: str = ""
    goal_id: Optional[str] = None
    resource_url: Optional[str] = None
    parent_node_id: Optional[str] = None
    edge_type: str = "parent_of"


class NodeStatusUpdate(BaseModel):
    status: str
    actual_minutes_override: Optional[int] = None
    completion_source: str = "manual"


class NodePatch(BaseModel):
    title: Optional[str] = None
    allocated_minutes: Optional[int] = Field(default=None, ge=1, le=600)
    description: Optional[str] = None
    position_x: Optional[float] = None
    position_y: Optional[float] = None


class EdgeCreate(BaseModel):
    source_node_id: str
    target_node_id: str
    edge_type: str = "precedes"


class CheckinPropose(BaseModel):
    daily_goals: str
    time_budget_minutes: int = Field(default=180, ge=15, le=960)
    tasks_and_allocations: str
    goal_id: Optional[str] = None


class CheckinReview(BaseModel):
    action: str  # agree | decline | comment
    feedback: Optional[str] = None
    node_allocations: Optional[Dict[str, int]] = None
    start_block_now: bool = True


class BlockStartReq(BaseModel):
    duration_minutes: Optional[int] = None


class UnlockReq(BaseModel):
    reason: str = ""


class CaptureCreate(BaseModel):
    raw_text: str
    user_importance: int = Field(default=3, ge=1, le=5)
    capture_kind: str = "aha"
    selected_quote: Optional[str] = None
    source_url: Optional[str] = None
    source_title: Optional[str] = None


class ReflectionDecisionItem(BaseModel):
    capture_id: str
    action: str  # today_subnode | future_branch | do_it_later | note_only
    title: Optional[str] = None
    allocated_minutes: Optional[int] = None
    parent_node_id: Optional[str] = None
    priority: Optional[int] = None
    urgency: Optional[str] = None


class ReflectionApplyReq(BaseModel):
    decisions: List[ReflectionDecisionItem]
    reflection_note: str = ""
    start_next_block: bool = False


class SkimmerAnalyzeReq(BaseModel):
    url: Optional[str] = None
    local_pdf_path: Optional[str] = None
    raw_html: Optional[str] = None
    title: Optional[str] = None
    dom_sections: Optional[List[Dict[str, Any]]] = None


class HpcSyncReq(BaseModel):
    ssh_host: Optional[str] = None
    remote_dir: Optional[str] = None


# ---------- Background helper ----------

async def _bg_enrich_capture(capture_id: str) -> None:
    with get_conn() as conn:
        await enrich_capture(conn, capture_id)
    await ws_manager.broadcast_state()


# ---------- Routes ----------

@app.get("/api/health")
def health() -> Dict[str, Any]:
    s = get_settings()
    return {
        "ok": True,
        "data_dir": str(s.data_dir),
        "openrouter_configured": bool(s.openrouter_api_key),
        "hpc_ssh_host": s.hpc_ssh_host,
    }


@app.get("/api/state")
def api_state(view_mode: str = "today") -> Dict[str, Any]:
    with get_conn() as conn:
        return get_full_state(conn, view_mode=view_mode)


@app.post("/api/goals")
async def api_create_goal(req: GoalCreate) -> Dict[str, Any]:
    with get_conn() as conn:
        g = create_goal(conn, req.title, req.description, req.horizon)
        mirror_all(conn)
    await ws_manager.broadcast_state()
    return g


@app.post("/api/nodes")
async def api_create_node(req: NodeCreate) -> Dict[str, Any]:
    with get_conn() as conn:
        n = create_node(
            conn,
            title=req.title,
            allocated_minutes=req.allocated_minutes,
            node_type=req.node_type,
            status=req.status,
            description=req.description,
            goal_id=req.goal_id,
            resource_url=req.resource_url,
            parent_node_id=req.parent_node_id,
            edge_type=req.edge_type,
        )
    await ws_manager.broadcast_state()
    return n


@app.patch("/api/nodes/{node_id}")
async def api_patch_node(node_id: str, req: NodePatch) -> Dict[str, Any]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM nodes WHERE id = ?", (node_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Node not found")
        fields = []
        vals: List[Any] = []
        for col in ("title", "allocated_minutes", "description", "position_x", "position_y"):
            val = getattr(req, col)
            if val is not None:
                fields.append(f"{col} = ?")
                vals.append(val)
        if fields:
            vals.append(node_id)
            conn.execute(f"UPDATE nodes SET {', '.join(fields)} WHERE id = ?", vals)
            mirror_all(conn)
        updated = dict(conn.execute("SELECT * FROM nodes WHERE id = ?", (node_id,)).fetchone())
    await ws_manager.broadcast_state()
    return updated


@app.post("/api/nodes/{node_id}/status")
async def api_node_status(node_id: str, req: NodeStatusUpdate) -> Dict[str, Any]:
    try:
        with get_conn() as conn:
            updated = set_node_status(
                conn,
                node_id,
                req.status,
                actual_minutes_override=req.actual_minutes_override,
                completion_source=req.completion_source,
            )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    await ws_manager.broadcast_state()
    return updated


@app.post("/api/edges")
async def api_create_edge(req: EdgeCreate) -> Dict[str, Any]:
    with get_conn() as conn:
        e = create_edge(conn, req.source_node_id, req.target_node_id, req.edge_type)
        mirror_all(conn)
    await ws_manager.broadcast_state()
    return e


@app.post("/api/checkin/propose")
async def api_checkin_propose(req: CheckinPropose) -> Dict[str, Any]:
    with get_conn() as conn:
        draft = await propose_checkin(
            conn,
            daily_goals=req.daily_goals,
            time_budget_minutes=req.time_budget_minutes,
            tasks_and_allocations=req.tasks_and_allocations,
            goal_id=req.goal_id,
        )
    await ws_manager.broadcast_state()
    return draft


@app.post("/api/checkin/review")
async def api_checkin_review(req: CheckinReview) -> Dict[str, Any]:
    try:
        with get_conn() as conn:
            res = await review_checkin(
                conn,
                action=req.action,
                feedback=req.feedback,
                node_allocations=req.node_allocations,
                start_block_now=req.start_block_now,
            )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    await ws_manager.broadcast_state()
    return res


@app.post("/api/blocks/start")
async def api_block_start(req: BlockStartReq) -> Dict[str, Any]:
    with get_conn() as conn:
        b = start_focus_block(conn, duration_minutes=req.duration_minutes)
    await ws_manager.broadcast_state()
    return b


@app.post("/api/blocks/pause")
async def api_block_pause() -> Dict[str, Any]:
    with get_conn() as conn:
        b = pause_focus_block(conn)
    await ws_manager.broadcast_state()
    return b or {"status": "none"}


@app.post("/api/blocks/resume")
async def api_block_resume() -> Dict[str, Any]:
    with get_conn() as conn:
        b = resume_focus_block(conn)
    await ws_manager.broadcast_state()
    return b or {"status": "none"}


@app.post("/api/blocks/unlock-early")
async def api_block_unlock(req: UnlockReq) -> Dict[str, Any]:
    with get_conn() as conn:
        b = unlock_reflection_early(conn, reason=req.reason)
    await ws_manager.broadcast_state()
    return b


@app.post("/api/captures")
async def api_create_capture(req: CaptureCreate, background_tasks: BackgroundTasks) -> Dict[str, Any]:
    with get_conn() as conn:
        cap = create_capture(
            conn,
            raw_text=req.raw_text,
            user_importance=req.user_importance,
            capture_kind=req.capture_kind,
            selected_quote=req.selected_quote,
            source_url=req.source_url,
            source_title=req.source_title,
        )
    # Silent background enrichment — never alters active graph mid-block
    background_tasks.add_task(_bg_enrich_capture, cap["id"])
    await ws_manager.broadcast_state()
    return {
        "capture": cap,
        "message": "Buffered silently for your 10m Reflection Window (active graph untouched).",
    }


@app.post("/api/captures/{capture_id}/resolve")
async def api_resolve_question(capture_id: str) -> Dict[str, Any]:
    try:
        with get_conn() as conn:
            updated = resolve_question(conn, capture_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    await ws_manager.broadcast_state()
    return updated


@app.get("/api/reflection/briefing")
def api_reflection_briefing() -> Dict[str, Any]:
    with get_conn() as conn:
        return get_reflection_briefing(conn)


@app.post("/api/reflection/apply")
async def api_reflection_apply(req: ReflectionApplyReq) -> Dict[str, Any]:
    try:
        with get_conn() as conn:
            res = apply_reflection_decisions(
                conn,
                [d.model_dump() for d in req.decisions],
                reflection_note=req.reflection_note,
                start_next_block=req.start_next_block,
            )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    await ws_manager.broadcast_state()
    return res


@app.post("/api/skimmer/analyze")
async def api_skimmer_analyze(req: SkimmerAnalyzeReq) -> Dict[str, Any]:
    try:
        with get_conn() as conn:
            res = await analyze_resource(
                conn,
                url=req.url,
                local_pdf_path=req.local_pdf_path,
                raw_html=req.raw_html,
                title=req.title,
                dom_sections=req.dom_sections,
            )
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Could not fetch or parse resource: {e}")
    await ws_manager.broadcast_state()
    return res


@app.get("/api/resources/{resource_id}")
def api_get_resource(resource_id: str) -> Dict[str, Any]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM resources WHERE id = ?", (resource_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Resource not found")
        item = dict(row)
        item["sections"] = json.loads(item.pop("sections_json") or "[]")
        item["reading_guide"] = json.loads(item.pop("reading_guide_json") or "{}")
        return item


@app.get("/api/search")
def api_search(q: str, limit: int = 12) -> Dict[str, Any]:
    fts_q = build_fts5_query(q)
    with get_conn() as conn:
        if fts_q:
            rows = conn.execute(
                """SELECT c.* FROM captures_fts f
                   JOIN captures c ON c.id = f.capture_id
                   WHERE captures_fts MATCH ?
                   LIMIT ?""",
                (fts_q, limit),
            ).fetchall()
        else:
            rows = []
        nodes = (
            conn.execute(
                "SELECT * FROM nodes WHERE title LIKE ? OR description LIKE ? LIMIT ?",
                (f"%{q}%", f"%{q}%", limit),
            ).fetchall()
            if q.strip()
            else []
        )
        return {
            "query": q,
            "captures": [dict(r) for r in rows],
            "nodes": [dict(r) for r in nodes],
        }


@app.post("/api/hpc/bootstrap")
async def api_hpc_bootstrap(req: HpcSyncReq) -> Dict[str, Any]:
    try:
        with get_conn() as conn:
            res = await asyncio.to_thread(bootstrap_hpc, conn, req.ssh_host, req.remote_dir)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    await ws_manager.broadcast_state()
    return res


@app.post("/api/hpc/sync")
async def api_hpc_sync(req: HpcSyncReq) -> Dict[str, Any]:
    """Manual on-demand HPC sync (zero background auto-polling)."""
    try:
        with get_conn() as conn:
            res = await asyncio.to_thread(sync_with_hpc, conn, req.ssh_host, req.remote_dir)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    await ws_manager.broadcast_state()
    return res


@app.websocket("/ws/state")
async def ws_state(websocket: WebSocket) -> None:
    await ws_manager.connect(websocket)
    try:
        with get_conn() as conn:
            await websocket.send_text(json.dumps({"type": "state_update", "state": get_full_state(conn)}))
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
    except Exception:
        ws_manager.disconnect(websocket)


# ---------- Static Web Dashboard (serves Chrome Side Panel & Popup UI at http://127.0.0.1:7420/) ----------

EXT_DIST = REPO_ROOT / "extension" / "dist"


def _serve_dist_file(rel_path: str) -> Any:
    target = (EXT_DIST / rel_path).resolve()
    if not str(target).startswith(str(EXT_DIST.resolve())) or not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail=f"Asset not found: {rel_path}")
    return FileResponse(str(target))


@app.get("/assets/{asset_path:path}")
def serve_assets(asset_path: str) -> Any:
    return _serve_dist_file(f"assets/{asset_path}")


@app.get("/sidepanel.html")
def serve_sidepanel_html() -> Any:
    return _serve_dist_file("sidepanel.html")


@app.get("/popup.html")
def serve_popup_html() -> Any:
    return _serve_dist_file("popup.html")


@app.get("/manifest.json")
def serve_manifest_json() -> Any:
    return _serve_dist_file("manifest.json")


@app.get("/background.js")
def serve_background_js() -> Any:
    return _serve_dist_file("background.js")


@app.get("/content.js")
def serve_content_js() -> Any:
    return _serve_dist_file("content.js")


@app.get("/")
def web_dashboard() -> Any:
    sp = EXT_DIST / "sidepanel.html"
    if sp.exists():
        return FileResponse(str(sp))
    return HTMLResponse(
        "<h1>FocusGraph Local Backend</h1><p>API is live at <code>/api/state</code>. "
        "Build <code>extension/</code> with <code>npm run build</code> to enable the web dashboard.</p>"
    )
