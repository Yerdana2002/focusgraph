import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  ActiveTabContext,
  FullState,
  apiRequest,
  extractActiveTabContext,
  formatSec,
  isChromeExtension,
} from "../api";
import "../styles.css";

const KINDS = [
  { id: "aha", label: "Aha" },
  { id: "question", label: "Question" },
  { id: "citation", label: "Citation" },
  { id: "idea", label: "Idea" },
  { id: "resource", label: "Resource" },
] as const;

function PopupApp() {
  const [state, setState] = useState<FullState | null>(null);
  const [tabCtx, setTabCtx] = useState<ActiveTabContext | null>(null);
  const [kind, setKind] = useState<(typeof KINDS)[number]["id"]>("aha");
  const [importance, setImportance] = useState<number>(3);
  const [text, setText] = useState<string>("");
  const [quote, setQuote] = useState<string>("");
  const [statusMsg, setStatusMsg] = useState<string>("");
  const [errorMsg, setErrorMsg] = useState<string>("");
  const [saving, setSaving] = useState<boolean>(false);

  useEffect(() => {
    apiRequest<FullState>("/api/state")
      .then(setState)
      .catch(() => setErrorMsg("Local daemon offline — run `./bin/planner serve`"));

    extractActiveTabContext().then((ctx) => {
      if (ctx) {
        setTabCtx(ctx);
        if (ctx.selectedText) setQuote(ctx.selectedText);
      }
    });
  }, []);

  const activeNode = state?.nodes.find((n) => n.status === "active");
  const block = state?.active_block;

  async function handleSave() {
    const content = text.trim() || quote.trim();
    if (!content) return;
    setSaving(true);
    setErrorMsg("");
    try {
      await apiRequest("/api/captures", {
        method: "POST",
        body: JSON.stringify({
          raw_text: content,
          selected_quote: quote.trim() || null,
          source_url: tabCtx?.url || null,
          source_title: tabCtx?.title || null,
          user_importance: importance,
          capture_kind: kind,
        }),
      });
      setStatusMsg("Buffered silently for your 10m Reflection Window!");
      setText("");
      setTimeout(() => {
        if (isChromeExtension()) window.close();
      }, 650);
    } catch (e: any) {
      setErrorMsg(e.message || "Failed to save capture");
    } finally {
      setSaving(false);
    }
  }

  async function openSidePanel() {
    if (!isChromeExtension()) {
      window.open("/sidepanel.html", "_blank");
      return;
    }
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (tab?.windowId !== undefined) {
      await chrome.sidePanel.open({ windowId: tab.windowId });
      window.close();
    }
  }

  async function unlockEarly() {
    try {
      await apiRequest("/api/blocks/unlock-early", {
        method: "POST",
        body: JSON.stringify({ reason: "Unlocked early from Chrome Popup" }),
      });
      await openSidePanel();
    } catch (e: any) {
      setErrorMsg(e.message);
    }
  }

  return (
    <div style={{ width: 370, padding: 12, display: "flex", flexDirection: "column", gap: 10 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div>
          <strong style={{ fontSize: 14 }}>FocusGraph Capture</strong>
          <div style={{ fontSize: 11, color: "var(--muted)" }}>
            {activeNode ? `Active: ${activeNode.title.slice(0, 34)}` : "No active node selected"}
          </div>
        </div>
        <button onClick={openSidePanel}>Graph Panel</button>
      </div>

      {block && (
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            padding: "6px 9px",
            borderRadius: 6,
            background: block.status === "running" ? "#1e1b4b" : "#064e3b",
            border: "1px solid var(--border)",
          }}
        >
          <span style={{ fontSize: 11.5 }}>
            Block #{block.block_index} •{" "}
            <strong>
              {block.status === "running"
                ? `${formatSec(block.remaining_sec)} left`
                : block.status.toUpperCase()}
            </strong>
          </span>
          {block.status === "running" && (
            <button className="warn" style={{ padding: "3px 7px", fontSize: 11 }} onClick={unlockEarly}>
              Unlock Early
            </button>
          )}
        </div>
      )}

      {tabCtx?.title && (
        <div style={{ fontSize: 11, color: "var(--muted)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
          Tab: {tabCtx.title}
        </div>
      )}

      <div className="pill-row">
        {KINDS.map((k) => (
          <button
            key={k.id}
            type="button"
            className={`pill ${kind === k.id ? "selected" : ""}`}
            onClick={() => setKind(k.id)}
          >
            {k.label}
          </button>
        ))}
      </div>

      <textarea
        rows={3}
        autoFocus
        placeholder={
          kind === "citation"
            ? "Paste citation or type 'add ref [14]'..."
            : kind === "question"
            ? "Capture your question (skimmer will hunt for answers in future docs/PDFs)..."
            : "Type your aha moment or thought (Cmd+Enter to save silently)..."
        }
        value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
            e.preventDefault();
            handleSave();
          }
        }}
      />

      {quote && (
        <div style={{ fontSize: 11, color: "#cbd5e1", background: "#0f172a", padding: 6, borderRadius: 6, borderLeft: "3px solid var(--accent)" }}>
          "{quote.slice(0, 160)}{quote.length > 160 ? "..." : ""}"
        </div>
      )}

      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
          <span style={{ fontSize: 11.5, color: "var(--muted)", marginRight: 4 }}>Importance:</span>
          {[1, 2, 3, 4, 5].map((lvl) => (
            <button
              key={lvl}
              type="button"
              className={`pill ${importance === lvl ? "selected" : ""}`}
              style={{ padding: "3px 8px" }}
              onClick={() => setImportance(lvl)}
            >
              {lvl}
            </button>
          ))}
        </div>
        <button className="primary" disabled={saving} onClick={handleSave}>
          {saving ? "Saving..." : "Save"}
        </button>
      </div>

      {statusMsg && <div style={{ fontSize: 11.5, color: "var(--emerald)" }}>{statusMsg}</div>}
      {errorMsg && <div style={{ fontSize: 11.5, color: "var(--danger)" }}>{errorMsg}</div>}
    </div>
  );
}

createRoot(document.getElementById("root")!).render(<PopupApp />);
