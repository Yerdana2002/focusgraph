import React, { useCallback, useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Background,
  Controls,
  Edge,
  MarkerType,
  Node,
  ReactFlow,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import {
  FullState,
  GraphNode,
  ReadingGuide,
  WS_URL,
  apiRequest,
  extractActiveTabContext,
  formatActualShort,
  formatSec,
  isChromeExtension,
} from "../api";
import { computeGraphLayout } from "../graphLayout";
import "../styles.css";

function layoutGraph(
  rawNodes: GraphNode[],
  rawEdges: FullState["edges"],
  onStart: (id: string) => void,
  onDone: (id: string) => void,
  onSelect: (n: GraphNode) => void
): { nodes: Node[]; edges: Edge[] } {
  const layout = computeGraphLayout(rawNodes, rawEdges);

  const rfNodes: Node[] = layout.nodes.map((item) => {
    const n = item.node;
    const isCompleted = n.status === "completed";
    const isActive = n.status === "active";

    return {
      id: n.id,
      position: { x: item.x, y: item.y },
      style: {
        width: 235,
        background: item.background,
        color: "#f8fafc",
        border: `${item.borderWidth}px ${item.borderStyle} ${item.borderColor}`,
        boxShadow: isActive ? "0 0 14px rgba(129,140,248,0.45)" : "none",
        padding: 8,
      },
      data: {
        label: (
          <div onClick={() => onSelect(n)} style={{ textAlign: "left", cursor: "pointer" }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 4 }}>
              <span style={{ fontSize: 10, textTransform: "uppercase", color: "#cbd5e1", fontWeight: 700 }}>
                {item.badgeText}
              </span>
              <span style={{ fontSize: 10.5, color: "#94a3b8" }}>{item.timeSummary}</span>
            </div>
            <div style={{ fontWeight: 600, fontSize: 12.5, margin: "4px 0 6px", lineHeight: 1.3 }}>
              {n.title}
            </div>
            <div style={{ display: "flex", gap: 6 }}>
              {!isCompleted && !isActive && (
                <button
                  style={{ padding: "2px 7px", fontSize: 10.5 }}
                  onClick={(e) => {
                    e.stopPropagation();
                    onStart(n.id);
                  }}
                >
                  Start
                </button>
              )}
              {!isCompleted && (
                <button
                  className="success"
                  style={{ padding: "2px 7px", fontSize: 10.5 }}
                  onClick={(e) => {
                    e.stopPropagation();
                    onDone(n.id);
                  }}
                >
                  Mark Done
                </button>
              )}
            </div>
          </div>
        ),
      },
    };
  });

  const rfEdges: Edge[] = layout.edges.map((item) => ({
    id: item.edge.id,
    source: item.edge.source_node_id,
    target: item.edge.target_node_id,
    label: item.edge.edge_type === "parent_of" ? "" : item.edge.edge_type,
    animated: item.animated,
    style: {
      stroke: item.stroke,
      strokeWidth: item.strokeWidth,
      strokeDasharray: item.strokeDasharray,
    },
    labelStyle: { fill: "#94a3b8", fontSize: 10 },
    markerEnd: { type: MarkerType.ArrowClosed, color: item.traversed ? "#10b981" : "#64748b" },
  }));

  return { nodes: rfNodes, edges: rfEdges };
}

function SidePanelApp() {
  const [state, setState] = useState<FullState | null>(null);
  const [tab, setTab] = useState<"graph" | "checkin" | "skimmer" | "reflection">("graph");
  const [viewMode, setViewMode] = useState<"today" | "master">("master");
  const [selectedNode, setSelectedNode] = useState<GraphNode | null>(null);
  const [toast, setToast] = useState<string>("");
  const [err, setErr] = useState<string>("");

  // Add node inline form
  const [newNodeTitle, setNewNodeTitle] = useState("");
  const [newNodeMinutes, setNewNodeMinutes] = useState(30);
  const [newNodeType, setNewNodeType] = useState("reading");

  // Morning check-in state
  const [dailyGoals, setDailyGoals] = useState("Master Vision Transformers & PyTorch PatchEmbed");
  const [budgetMin, setBudgetMin] = useState(180);
  const [tasksInput, setTasksInput] = useState(
    "Read ViT Paper §3.1 (45m), Skim PyTorch MultiheadAttention docs + Code PatchEmbed (60m), SLURM ViT-Tiny Sanity Run (45m)"
  );
  const [draft, setDraft] = useState<any>(null);
  const [draftAllocations, setDraftAllocations] = useState<Record<string, number>>({});
  const [checkinComment, setCheckinComment] = useState("");

  // Section Skimmer state
  const [skimInput, setSkimInput] = useState("");
  const [skimming, setSkimming] = useState(false);
  const [activeGuide, setActiveGuide] = useState<ReadingGuide | null>(null);

  // Reflection triage state
  const [briefing, setBriefing] = useState<any>(null);
  const [triageActions, setTriageActions] = useState<Record<string, { action: string; minutes: number }>>({});
  const [reflectionNote, setReflectionNote] = useState("");

  // Manual HPC sync state
  const [hpcHost, setHpcHost] = useState("");
  const [syncingHpc, setSyncingHpc] = useState(false);
  const [showHpcInput, setShowHpcInput] = useState(false);

  const showToast = (msg: string) => {
    setToast(msg);
    setTimeout(() => setToast(""), 4500);
  };

  const fetchState = useCallback(async () => {
    try {
      const s = await apiRequest<FullState>(`/api/state?view_mode=${viewMode}`);
      setState(s);
      if (s.hpc_sync?.hpc_host && !hpcHost) setHpcHost(s.hpc_sync.hpc_host);
      setErr("");
    } catch {
      setErr("Local backend offline at 127.0.0.1:7420 — start with `./bin/planner serve`");
    }
  }, [viewMode, hpcHost]);

  const fetchBriefing = useCallback(async () => {
    try {
      const b = await apiRequest<any>("/api/reflection/briefing");
      setBriefing(b);
      const defaults: Record<string, { action: string; minutes: number }> = {};
      (b.captures || []).forEach((c: any) => {
        defaults[c.id] = {
          action: c.llm_recommended_action || "do_it_later",
          minutes: 30,
        };
      });
      setTriageActions(defaults);
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    fetchState();
    const ws = new WebSocket(WS_URL);
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "state_update" && msg.state) setState(msg.state);
      } catch {
        // ignore
      }
    };
    return () => ws.close();
  }, [fetchState]);

  // Local 1-second UI tick for running focus block & active node elapsed seconds (pure client clock, zero HPC calls)
  const [, setTick] = useState(0);
  useEffect(() => {
    const id = setInterval(() => setTick((t) => t + 1), 1000);
    return () => clearInterval(id);
  }, []);

  useEffect(() => {
    if (tab === "reflection") fetchBriefing();
  }, [tab, fetchBriefing, state?.active_block?.status]);

  const visibleNodes = useMemo(() => {
    if (!state) return [];
    if (viewMode === "master") return state.nodes.filter((n) => n.status !== "archived");
    const today = state.today;
    const filtered = state.nodes.filter(
      (n) =>
        n.status === "active" ||
        n.status === "today" ||
        (n.status === "completed" && (n.scheduled_date === today || (n.completed_at || "").startsWith(today)))
    );
    return filtered.length ? filtered : state.nodes;
  }, [state, viewMode]);

  const handleNodeStatus = useCallback(async (nodeId: string, status: string) => {
    try {
      await apiRequest(`/api/nodes/${nodeId}/status`, {
        method: "POST",
        body: JSON.stringify({ status }),
      });
      await fetchState();
    } catch (e: any) {
      setErr(e.message);
    }
  }, [fetchState]);

  const { nodes: rfNodes, edges: rfEdges } = useMemo(
    () =>
      layoutGraph(
        visibleNodes,
        state?.edges || [],
        (id) => handleNodeStatus(id, "active"),
        (id) => handleNodeStatus(id, "completed"),
        (n) => setSelectedNode(n)
      ),
    [visibleNodes, state?.edges, handleNodeStatus]
  );

  async function handleAddNode(e: React.FormEvent) {
    e.preventDefault();
    if (!newNodeTitle.trim()) return;
    try {
      await apiRequest("/api/nodes", {
        method: "POST",
        body: JSON.stringify({
          title: newNodeTitle.trim(),
          allocated_minutes: Number(newNodeMinutes) || 30,
          node_type: newNodeType,
          status: "today",
          parent_node_id: selectedNode?.id || null,
          edge_type: "precedes",
        }),
      });
      setNewNodeTitle("");
      showToast("Added node with your devoted time budget.");
      fetchState();
    } catch (e: any) {
      setErr(e.message);
    }
  }

  async function handleProposeCheckin() {
    try {
      const res = await apiRequest<any>("/api/checkin/propose", {
        method: "POST",
        body: JSON.stringify({
          daily_goals: dailyGoals,
          time_budget_minutes: Number(budgetMin) || 180,
          tasks_and_allocations: tasksInput,
        }),
      });
      setDraft(res);
      const allocs: Record<string, number> = {};
      (res.nodes || []).forEach((n: any) => {
        allocs[n.temp_id] = n.allocated_minutes;
      });
      setDraftAllocations(allocs);
    } catch (e: any) {
      setErr(e.message);
    }
  }

  async function handleReviewCheckin(action: "agree" | "decline" | "comment") {
    try {
      const res = await apiRequest<any>("/api/checkin/review", {
        method: "POST",
        body: JSON.stringify({
          action,
          feedback: checkinComment || null,
          node_allocations: draftAllocations,
          start_block_now: true,
        }),
      });
      if (action === "comment" && res.draft) {
        setDraft(res.draft);
        setCheckinComment("");
        showToast("Subgraph regenerated from your comment.");
      } else if (action === "agree") {
        setDraft(null);
        setTab("graph");
        showToast("Daily branch committed & 90m Focus Block #1 started!");
      } else {
        setDraft(null);
      }
      fetchState();
    } catch (e: any) {
      setErr(e.message);
    }
  }

  async function handleSkimActiveTab() {
    setSkimming(true);
    setErr("");
    try {
      const ctx = await extractActiveTabContext();
      if (!ctx) {
        setErr("Active tab extraction works in Chrome Extension mode — paste a URL or PDF path below in Web mode.");
        return;
      }
      const isPdf = ctx.url.toLowerCase().includes(".pdf") || ctx.url.includes("arxiv.org/");
      const res = await apiRequest<any>("/api/skimmer/analyze", {
        method: "POST",
        body: JSON.stringify(
          isPdf || ctx.domSections.length === 0
            ? { url: ctx.url, title: ctx.title }
            : { url: ctx.url, title: ctx.title, dom_sections: ctx.domSections }
        ),
      });
      setActiveGuide(res.reading_guide);
      showToast(`Skimmed ${res.section_count} sections for your past questions & next tree steps.`);
      fetchState();
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setSkimming(false);
    }
  }

  async function handleSkimTarget() {
    const target = skimInput.trim();
    if (!target) return;
    setSkimming(true);
    setErr("");
    try {
      const isUrl = target.startsWith("http://") || target.startsWith("https://");
      const res = await apiRequest<any>("/api/skimmer/analyze", {
        method: "POST",
        body: JSON.stringify(isUrl ? { url: target } : { local_pdf_path: target }),
      });
      setActiveGuide(res.reading_guide);
      showToast(`Skimmed ${res.section_count} sections.`);
      fetchState();
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setSkimming(false);
    }
  }

  async function handleApplyReflection(startNext: boolean) {
    if (!briefing) return;
    try {
      const decisions = (briefing.captures || []).map((c: any) => {
        const cfg = triageActions[c.id] || { action: "do_it_later", minutes: 30 };
        return {
          capture_id: c.id,
          action: cfg.action,
          allocated_minutes: cfg.action === "today_subnode" || cfg.action === "future_branch" ? Number(cfg.minutes) || 30 : null,
        };
      });
      await apiRequest("/api/reflection/apply", {
        method: "POST",
        body: JSON.stringify({
          decisions,
          reflection_note: reflectionNote,
          start_next_block: startNext,
        }),
      });
      setReflectionNote("");
      showToast(startNext ? "Triage applied & next 90m Focus Block started!" : "Reflection triage committed.");
      await fetchState();
      await fetchBriefing();
    } catch (e: any) {
      setErr(e.message);
    }
  }

  async function handleManualHpcSync() {
    setSyncingHpc(true);
    setErr("");
    try {
      const res = await apiRequest<any>("/api/hpc/sync", {
        method: "POST",
        body: JSON.stringify({ ssh_host: hpcHost.trim() || null }),
      });
      showToast(res.summary || "Synced with HPC cluster!");
      fetchState();
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setSyncingHpc(false);
    }
  }

  const block = state?.active_block;
  const bufferedCount = (state?.captures || []).filter((c) => !c.triage_decision).length;

  return (
    <div style={{ display: "flex", flexDirection: "column", height: "100vh" }}>
      {/* Top Control Header */}
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          gap: 8,
          justifyContent: "space-between",
          alignItems: "center",
          padding: "8px 12px",
          background: "var(--panel)",
          borderBottom: "1px solid var(--border)",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <strong style={{ fontSize: 14 }}>FocusGraph</strong>
          {block ? (
            <span className={`badge ${block.status === "running" ? "indigo" : block.status === "reflection_open" ? "emerald" : "amber"}`}>
              Block #{block.block_index} ·{" "}
              {block.status === "running" ? formatSec(block.remaining_sec) : block.status.replace("_", " ").toUpperCase()}
            </span>
          ) : (
            <span className="badge">Idle</span>
          )}
          {bufferedCount > 0 && <span className="badge amber">{bufferedCount} buffered</span>}
        </div>

        <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
          {!block || block.status === "completed" ? (
            <button className="primary" onClick={() => apiRequest("/api/blocks/start", { method: "POST", body: "{}" }).then(fetchState)}>
              Start 90m Block
            </button>
          ) : block.status === "running" ? (
            <>
              <button onClick={() => apiRequest("/api/blocks/pause", { method: "POST" }).then(fetchState)}>Pause</button>
              <button
                className="warn"
                onClick={() =>
                  apiRequest("/api/blocks/unlock-early", {
                    method: "POST",
                    body: JSON.stringify({ reason: "Manual override" }),
                  }).then(() => {
                    setTab("reflection");
                    fetchState();
                  })
                }
              >
                Unlock Reflection
              </button>
            </>
          ) : block.status === "paused" ? (
            <button className="primary" onClick={() => apiRequest("/api/blocks/resume", { method: "POST" }).then(fetchState)}>
              Resume
            </button>
          ) : null}

          <button onClick={() => setShowHpcInput((v) => !v)} title="Manual SLURM HPC Sync (Duo 2FA safe, <=3 files)">
            {syncingHpc ? "Syncing..." : "Sync HPC"}
          </button>
        </div>
      </div>

      {/* Manual HPC Sync Bar */}
      {showHpcInput && (
        <div style={{ display: "flex", gap: 6, padding: "8px 12px", background: "#0f172a", borderBottom: "1px solid var(--border)", alignItems: "center" }}>
          <input
            style={{ maxWidth: 200 }}
            placeholder="SSH host alias (e.g. my-cluster)"
            value={hpcHost}
            onChange={(e) => setHpcHost(e.target.value)}
          />
          <button className="primary" disabled={syncingHpc} onClick={handleManualHpcSync}>
            {syncingHpc ? "Syncing (approve Duo if prompted)..." : "Run Manual Sync"}
          </button>
          <span style={{ fontSize: 11, color: "var(--muted)" }}>
            Last sync: {state?.hpc_sync?.last_synced_at || "Never"} (Manual only · ≤3 HPC files)
          </span>
        </div>
      )}

      {(toast || err) && (
        <div style={{ padding: "6px 12px", fontSize: 12, background: err ? "#450a0a" : "#064e3b", color: "#fff" }}>
          {err || toast}
        </div>
      )}

      {/* Navigation Tabs */}
      <div className="tabs">
        <button className={`tab-btn ${tab === "graph" ? "active" : ""}`} onClick={() => setTab("graph")}>
          Master Graph
        </button>
        <button className={`tab-btn ${tab === "checkin" ? "active" : ""}`} onClick={() => setTab("checkin")}>
          Morning Check-In
        </button>
        <button className={`tab-btn ${tab === "skimmer" ? "active" : ""}`} onClick={() => setTab("skimmer")}>
          Skim PDF / Docs
        </button>
        <button className={`tab-btn ${tab === "reflection" ? "active" : ""}`} onClick={() => setTab("reflection")}>
          Reflection ({bufferedCount})
        </button>
      </div>

      {/* TAB 1: MASTER GRAPH */}
      {tab === "graph" && (
        <div style={{ flex: 1, display: "flex", flexDirection: "column", minHeight: 0 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "6px 12px", gap: 8, flexWrap: "wrap" }}>
            <div className="pill-row">
              <button className={`pill ${viewMode === "today" ? "selected" : ""}`} onClick={() => setViewMode("today")}>
                Today Branch
              </button>
              <button className={`pill ${viewMode === "master" ? "selected" : ""}`} onClick={() => setViewMode("master")}>
                Continuous Master Graph
              </button>
            </div>
            <form onSubmit={handleAddNode} style={{ display: "flex", gap: 5, alignItems: "center" }}>
              <input
                style={{ width: 170 }}
                placeholder={selectedNode ? `Next after ${selectedNode.title.slice(0, 14)}...` : "New task node..."}
                value={newNodeTitle}
                onChange={(e) => setNewNodeTitle(e.target.value)}
              />
              <input
                type="number"
                min={5}
                max={360}
                style={{ width: 66 }}
                title="Minutes you want to devote"
                value={newNodeMinutes}
                onChange={(e) => setNewNodeMinutes(Number(e.target.value))}
              />
              <select style={{ width: 92 }} value={newNodeType} onChange={(e) => setNewNodeType(e.target.value)}>
                <option value="reading">reading</option>
                <option value="coding">coding</option>
                <option value="experiment">experiment</option>
                <option value="lecture">lecture</option>
              </select>
              <button className="primary" type="submit">+ Add</button>
            </form>
          </div>

          <div style={{ flex: 1, minHeight: 280 }}>
            <ReactFlow nodes={rfNodes} edges={rfEdges} fitView>
              <Background color="#1e293b" gap={18} />
              <Controls />
            </ReactFlow>
          </div>

          {selectedNode && (
            <div style={{ padding: "8px 12px", background: "var(--panel)", borderTop: "1px solid var(--border)", display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <div>
                <strong>{selectedNode.title}</strong>{" "}
                <span className="badge">{selectedNode.status}</span>{" "}
                <span style={{ color: "var(--muted)", fontSize: 11.5 }}>
                  Devoted: {selectedNode.allocated_minutes}m · Actual: {formatActualShort(selectedNode.live_actual_seconds ?? selectedNode.actual_seconds)}
                </span>
              </div>
              <button onClick={() => setSelectedNode(null)}>Close</button>
            </div>
          )}
        </div>
      )}

      {/* TAB 2: MORNING CHECK-IN */}
      {tab === "checkin" && (
        <div style={{ padding: 12, overflowY: "auto", display: "flex", flexDirection: "column", gap: 10 }}>
          <div className="card" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <strong>Morning Subgraph Check-In</strong>
            <label style={{ fontSize: 11.5, color: "var(--muted)" }}>Today's Goal (anchored to your Master Graph)</label>
            <input value={dailyGoals} onChange={(e) => setDailyGoals(e.target.value)} />

            <label style={{ fontSize: 11.5, color: "var(--muted)" }}>Total Time You Want to Devote Today (minutes)</label>
            <input type="number" value={budgetMin} onChange={(e) => setBudgetMin(Number(e.target.value))} />

            <label style={{ fontSize: 11.5, color: "var(--muted)" }}>
              Planned Tasks / Resources & Minutes You Want to Devote to Each
            </label>
            <textarea rows={3} value={tasksInput} onChange={(e) => setTasksInput(e.target.value)} />
            <button className="primary" onClick={handleProposeCheckin}>
              Propose Today's Subgraph
            </button>
          </div>

          {draft && (
            <div className="card" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <strong>Proposed Subgraph ({draft.source})</strong>
              <div style={{ fontSize: 12, color: "var(--muted)" }}>{draft.summary}</div>
              {(draft.nodes || []).map((n: any) => (
                <div
                  key={n.temp_id}
                  style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, padding: 8, background: "#0f172a", borderRadius: 6 }}
                >
                  <div>
                    <div style={{ fontWeight: 600 }}>{n.title}</div>
                    <div style={{ fontSize: 11, color: "var(--muted)" }}>{n.node_type}</div>
                  </div>
                  <div style={{ display: "flex", alignItems: "center", gap: 5 }}>
                    <span style={{ fontSize: 11, color: "var(--muted)" }}>Devote (m):</span>
                    <input
                      type="number"
                      style={{ width: 64 }}
                      value={draftAllocations[n.temp_id] ?? n.allocated_minutes}
                      onChange={(e) =>
                        setDraftAllocations({ ...draftAllocations, [n.temp_id]: Number(e.target.value) })
                      }
                    />
                  </div>
                </div>
              ))}
              <input
                placeholder="Comment to regenerate (e.g. 'drop SLURM run, add MONAI doc skim (30m)')..."
                value={checkinComment}
                onChange={(e) => setCheckinComment(e.target.value)}
              />
              <div style={{ display: "flex", gap: 8 }}>
                <button className="success" onClick={() => handleReviewCheckin("agree")}>
                  Agree & Start 90m Block
                </button>
                <button onClick={() => handleReviewCheckin("comment")}>Regenerate with Comment</button>
                <button onClick={() => handleReviewCheckin("decline")}>Decline</button>
              </div>
            </div>
          )}
        </div>
      )}

      {/* TAB 3: QUESTION & TREE-GUIDED SECTION SKIMMER */}
      {tab === "skimmer" && (
        <div style={{ padding: 12, overflowY: "auto", display: "flex", flexDirection: "column", gap: 10 }}>
          <div className="card" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <strong>Targeted Section Skimmer (PDFs + PyTorch / NumPy / MONAI Docs)</strong>
            <div style={{ fontSize: 11.5, color: "var(--muted)" }}>
              Matches sections against your <strong>past open questions</strong> and <strong>next tree steps</strong> so you skip irrelevant pages.
            </div>
            {isChromeExtension() && (
              <button className="primary" disabled={skimming} onClick={handleSkimActiveTab}>
                {skimming ? "Skimming active tab..." : "Skim Active Chrome Tab for My Tree & Questions"}
              </button>
            )}
            <div style={{ display: "flex", gap: 6 }}>
              <input
                placeholder="Paste arXiv URL, PyTorch/MONAI/NumPy doc URL, or local PDF path..."
                value={skimInput}
                onChange={(e) => setSkimInput(e.target.value)}
              />
              <button className="primary" disabled={skimming} onClick={handleSkimTarget}>
                Skim
              </button>
            </div>
          </div>

          {activeGuide && (
            <div className="card" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <strong>{activeGuide.resource_title || "Targeted Reading Guide"}</strong>
              <div style={{ fontSize: 12, fontWeight: 700, color: "var(--emerald)" }}>MUST-READ SECTIONS</div>
              {(activeGuide.must_read_sections || []).map((sec, idx) => (
                <div key={idx} style={{ padding: 8, background: "#0f172a", borderRadius: 6, borderLeft: "3px solid var(--emerald)" }}>
                  <div style={{ display: "flex", justifyContent: "space-between", gap: 6 }}>
                    <strong>{sec.heading}</strong>
                    <span className="badge emerald">{sec.location}</span>
                  </div>
                  <div style={{ fontSize: 11, color: "#93c5fd", marginTop: 3 }}>
                    [{sec.relevance_tag}] {sec.matched_item}
                  </div>
                  <div style={{ fontSize: 11.5, marginTop: 3 }}>{sec.why_read}</div>
                  {sec.url && (
                    <a href={sec.url} target="_blank" rel="noreferrer" style={{ fontSize: 11, color: "#818cf8" }}>
                      Jump directly to section ↗
                    </a>
                  )}
                </div>
              ))}

              {(activeGuide.safe_to_skip || []).length > 0 && (
                <>
                  <div style={{ fontSize: 12, fontWeight: 700, color: "var(--muted)", marginTop: 4 }}>SAFE TO SKIP</div>
                  {(activeGuide.safe_to_skip || []).map((sk, idx) => (
                    <div key={idx} style={{ fontSize: 11.5, color: "var(--muted)" }}>
                      • <strong>{sk.heading}</strong> ({sk.location}): {sk.why_skip}
                    </div>
                  ))}
                </>
              )}
            </div>
          )}

          {(state?.resources || []).length > 0 && (
            <div className="card" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <strong>Previously Skimmed Resources</strong>
              {(state?.resources || []).map((r) => (
                <button
                  key={r.id}
                  style={{ textAlign: "left", display: "flex", justifyContent: "space-between" }}
                  onClick={() => setActiveGuide(r.reading_guide)}
                >
                  <span>{r.title}</span>
                  <span className="badge">{r.resource_kind}</span>
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      {/* TAB 4: 10M REFLECTION BRIEFING & DO IT LATER */}
      {tab === "reflection" && (
        <div style={{ padding: 12, overflowY: "auto", display: "flex", flexDirection: "column", gap: 10 }}>
          {briefing?.locked ? (
            <div className="card" style={{ textAlign: "center", padding: 20 }}>
              <strong style={{ fontSize: 14 }}>Focus Shield Active (90m Block Running)</strong>
              <p style={{ color: "var(--muted)", fontSize: 12 }}>
                {bufferedCount} note(s) are safely buffered and silently enriching in the background. Today's graph stays distraction-free until your block completes.
              </p>
              <button
                className="warn"
                onClick={() =>
                  apiRequest("/api/blocks/unlock-early", {
                    method: "POST",
                    body: JSON.stringify({ reason: "User unlocked Reflection Briefing early" }),
                  }).then(() => {
                    fetchState();
                    fetchBriefing();
                  })
                }
              >
                Unlock Reflection Window Early
              </button>
            </div>
          ) : (
            <>
              <div className="card">
                <strong>Block Progress Recap</strong>
                <div style={{ fontSize: 12, color: "var(--muted)", marginTop: 4 }}>
                  Completed: {briefing?.progress_recap?.completed_count ?? 0} / {briefing?.progress_recap?.total_today_count ?? 0} nodes ·
                  Devoted Budget: {briefing?.progress_recap?.total_devoted_minutes ?? 0}m ·
                  Actual Tracked: {briefing?.progress_recap?.total_actual_formatted ?? "0m"}
                </div>
              </div>

              <div className="card" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                <strong>Buffered Captures to Triage (Ordered by Importance 5 → 1)</strong>
                {(briefing?.captures || []).length === 0 ? (
                  <div style={{ fontSize: 12, color: "var(--muted)" }}>No untriaged captures pending.</div>
                ) : (
                  (briefing?.captures || []).map((c: any) => {
                    const cfg = triageActions[c.id] || { action: "do_it_later", minutes: 30 };
                    return (
                      <div key={c.id} style={{ padding: 8, background: "#0f172a", borderRadius: 6, display: "flex", flexDirection: "column", gap: 6 }}>
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                          <span className="badge indigo">Imp {c.user_importance}/5 · {c.capture_kind.toUpperCase()}</span>
                          <span style={{ fontSize: 10.5, color: "var(--muted)" }}>
                            Suggested: {c.llm_recommended_action || "do_it_later"}
                          </span>
                        </div>
                        <div style={{ fontWeight: 600 }}>{c.raw_text}</div>
                        {c.llm_context_summary && (
                          <div style={{ fontSize: 11.5, color: "#cbd5e1" }}>{c.llm_context_summary}</div>
                        )}
                        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                          <select
                            value={cfg.action}
                            onChange={(e) =>
                              setTriageActions({ ...triageActions, [c.id]: { ...cfg, action: e.target.value } })
                            }
                          >
                            <option value="today_subnode">Add to Today's Branch</option>
                            <option value="future_branch">Attach to Future Master Branch</option>
                            <option value="do_it_later">Park in Do It Later</option>
                            <option value="note_only">Keep as Knowledge Note Only</option>
                          </select>
                          {(cfg.action === "today_subnode" || cfg.action === "future_branch") && (
                            <input
                              type="number"
                              style={{ width: 85 }}
                              title="Minutes you want to devote"
                              placeholder="Devote m"
                              value={cfg.minutes}
                              onChange={(e) =>
                                setTriageActions({ ...triageActions, [c.id]: { ...cfg, minutes: Number(e.target.value) } })
                              }
                            />
                          )}
                        </div>
                      </div>
                    );
                  })
                )}

                <input
                  placeholder="Optional 1-line block reflection..."
                  value={reflectionNote}
                  onChange={(e) => setReflectionNote(e.target.value)}
                />
                <div style={{ display: "flex", gap: 8 }}>
                  <button className="primary" onClick={() => handleApplyReflection(true)}>
                    Commit & Start Next 90m Block
                  </button>
                  <button onClick={() => handleApplyReflection(false)}>Commit & End Block</button>
                </div>
              </div>
            </>
          )}

          <div className="card" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <strong>Do It Later Backlog ({state?.do_it_later?.length || 0})</strong>
            {(state?.do_it_later || []).map((item) => (
              <div key={item.id} style={{ display: "flex", justifyContent: "space-between", fontSize: 12, padding: "4px 0", borderBottom: "1px solid #1e293b" }}>
                <span>{item.title}</span>
                <span className="badge">{item.priority}/5 · {item.urgency}</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

createRoot(document.getElementById("root")!).render(<SidePanelApp />);
