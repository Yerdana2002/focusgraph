export function resolveApiEndpoints(
  loc?: { protocol?: string; origin?: string; host?: string } | null
): { apiBase: string; wsUrl: string } {
  const target = loc ?? (typeof window !== "undefined" ? window.location : null);
  if (target && (target.protocol === "http:" || target.protocol === "https:") && target.origin && target.host) {
    const wsProto = target.protocol === "https:" ? "wss:" : "ws:";
    return {
      apiBase: target.origin,
      wsUrl: `${wsProto}//${target.host}/ws/state`,
    };
  }
  return {
    apiBase: "http://127.0.0.1:7420",
    wsUrl: "ws://127.0.0.1:7420/ws/state",
  };
}

const _endpoints = resolveApiEndpoints();
export const API_BASE = _endpoints.apiBase;
export const WS_URL = _endpoints.wsUrl;

export interface Goal {
  id: string;
  title: string;
  description: string;
  horizon: string;
  status: string;
}

export interface GraphNode {
  id: string;
  goal_id?: string | null;
  title: string;
  description: string;
  node_type: "milestone" | "reading" | "lecture" | "coding" | "experiment" | "synthesis";
  status: "planned" | "today" | "active" | "completed" | "deferred" | "archived";
  allocated_minutes: number;
  actual_seconds: number;
  live_actual_seconds?: number;
  active_started_at?: string | null;
  scheduled_date?: string | null;
  resource_url?: string | null;
  resource_id?: string | null;
  position_x?: number | null;
  position_y?: number | null;
  completed_at?: string | null;
  completion_source?: string;
}

export interface GraphEdge {
  id: string;
  source_node_id: string;
  target_node_id: string;
  edge_type: "parent_of" | "precedes" | "depends_on" | "sparked_by";
}

export interface FocusBlock {
  id: string;
  session_date: string;
  block_index: number;
  planned_duration_sec: number;
  started_at?: string | null;
  paused_at?: string | null;
  accumulated_pause_sec: number;
  ended_at?: string | null;
  unlocked_early: number;
  status: "queued" | "running" | "paused" | "reflection_open" | "completed";
  reflection_summary: string;
  elapsed_sec: number;
  remaining_sec: number;
  progress_pct: number;
}

export interface MustReadSection {
  heading: string;
  location: string;
  url?: string;
  relevance_tag: string;
  matched_item: string;
  why_read: string;
  excerpt?: string;
}

export interface SkipSection {
  heading: string;
  location: string;
  why_skip: string;
}

export interface ReadingGuide {
  resource_title?: string;
  resource_url?: string;
  must_read_sections?: MustReadSection[];
  safe_to_skip?: SkipSection[];
  source?: string;
}

export interface ResourceItem {
  id: string;
  resource_kind: string;
  url?: string | null;
  local_path?: string | null;
  title: string;
  source_site: string;
  summary: string;
  reading_guide: ReadingGuide;
  updated_at: string;
}

export interface CaptureItem {
  id: string;
  focus_block_id?: string | null;
  active_node_id?: string | null;
  traversed_chain: { id: string; title: string }[];
  captured_at: string;
  block_offset_sec: number;
  capture_kind: "aha" | "citation" | "idea" | "question" | "resource";
  raw_text: string;
  selected_quote?: string | null;
  source_url?: string | null;
  source_title?: string | null;
  user_importance: number;
  enrichment_status: string;
  llm_context_summary?: string | null;
  llm_relevance_score?: number | null;
  llm_recommended_action?: string | null;
  llm_recommended_parent_id?: string | null;
  reading_guide?: ReadingGuide;
  triage_decision?: string | null;
}

export interface DoItLaterItem {
  id: string;
  title: string;
  priority: number;
  urgency: string;
  allocated_minutes?: number | null;
  reason: string;
}

export interface FullState {
  today: string;
  goals: Goal[];
  nodes: GraphNode[];
  edges: GraphEdge[];
  active_block: FocusBlock | null;
  daily_session?: {
    date: string;
    daily_goals_text: string;
    time_budget_minutes: number;
    draft_subgraph?: any;
    status: string;
  } | null;
  captures: CaptureItem[];
  open_questions: CaptureItem[];
  do_it_later: DoItLaterItem[];
  resources: ResourceItem[];
  hpc_sync: {
    hpc_host?: string;
    last_synced_at?: string | null;
    last_sync_summary?: string | null;
  };
  ascii_tree: string;
  mermaid_graph: string;
}

export interface ActiveTabContext {
  url: string;
  title: string;
  selectedText: string;
  domSections: { heading: string; level: number; anchor: string; text: string }[];
}

export async function apiRequest<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return res.json();
}

export function isChromeExtension(): boolean {
  return typeof chrome !== "undefined" && Boolean(chrome.tabs && chrome.scripting);
}

export function extractSectionsFromRoot(
  root: ParentNode | null,
  docTitle: string,
  pageUrl: string,
  selectedText: string
): ActiveTabContext {
  const sections: { heading: string; level: number; anchor: string; text: string }[] = [];
  let curHeading = docTitle || "Overview";
  let curAnchor = "";
  let curLevel = 1;
  let curParts: string[] = [];

  const flush = () => {
    const txt = curParts.join("\n").trim();
    if (txt.length > 0) {
      sections.push({
        heading: curHeading.slice(0, 140),
        level: curLevel,
        anchor: curAnchor,
        text: txt.slice(0, 3200),
      });
    }
  };

  const elems = root ? root.querySelectorAll("h1, h2, h3, h4, dt.sig, p, li, pre") : [];
  elems.forEach((el) => {
    const tag = el.tagName.toLowerCase();
    if (tag === "h1" || tag === "h2" || tag === "h3" || tag === "h4" || tag === "dt") {
      flush();
      let anchor = el.getAttribute("id") || "";
      if (!anchor && typeof el.closest === "function") {
        const parentSec = el.closest("section[id], div[id]");
        if (parentSec) anchor = parentSec.getAttribute("id") || "";
      }
      if (!anchor) {
        const link = el.querySelector("a.headerlink, a.anchorjs-link, a[href^='#']");
        const href = link?.getAttribute("href") || "";
        if (href.startsWith("#")) anchor = href.slice(1);
      }
      curHeading = (el.textContent || "").replace(/[¶#]/g, "").trim() || "Section";
      curAnchor = anchor;
      curLevel = tag === "dt" ? 3 : parseInt(tag[1], 10);
      curParts = [];
    } else {
      const t = (el.textContent || "").replace(/\s+/g, " ").trim();
      if (t.length > 15) curParts.push(t);
    }
  });
  flush();

  return {
    url: pageUrl,
    title: docTitle,
    selectedText,
    domSections: sections.slice(0, 45),
  };
}

export async function extractActiveTabContext(): Promise<ActiveTabContext | null> {
  if (!isChromeExtension()) return null;
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab?.id || !tab.url || tab.url.startsWith("chrome://")) {
      return {
        url: tab?.url || "",
        title: tab?.title || "",
        selectedText: "",
        domSections: [],
      };
    }
    const results = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: () => {
        const selectedText = window.getSelection()?.toString().trim() || "";
        const root =
          document.querySelector("main") ||
          document.querySelector("article") ||
          document.querySelector('[role="main"]') ||
          document.querySelector(".document, .bd-article, .rst-content") ||
          document.body;

        const sections: { heading: string; level: number; anchor: string; text: string }[] = [];
        let curHeading = document.title || "Overview";
        let curAnchor = "";
        let curLevel = 1;
        let curParts: string[] = [];

        const flush = () => {
          const txt = curParts.join("\n").trim();
          if (txt.length > 0) {
            sections.push({
              heading: curHeading.slice(0, 140),
              level: curLevel,
              anchor: curAnchor,
              text: txt.slice(0, 3200),
            });
          }
        };

        const elems = root ? root.querySelectorAll("h1, h2, h3, h4, dt.sig, p, li, pre") : [];
        elems.forEach((el) => {
          const tag = el.tagName.toLowerCase();
          if (tag === "h1" || tag === "h2" || tag === "h3" || tag === "h4" || tag === "dt") {
            flush();
            let anchor = el.getAttribute("id") || "";
            if (!anchor) {
              const parentSec = el.closest("section[id], div[id]");
              if (parentSec) anchor = parentSec.getAttribute("id") || "";
            }
            if (!anchor) {
              const link = el.querySelector("a.headerlink, a.anchorjs-link, a[href^='#']");
              const href = link?.getAttribute("href") || "";
              if (href.startsWith("#")) anchor = href.slice(1);
            }
            curHeading = (el.textContent || "").replace(/[¶#]/g, "").trim() || "Section";
            curAnchor = anchor;
            curLevel = tag === "dt" ? 3 : parseInt(tag[1], 10);
            curParts = [];
          } else {
            const t = (el.textContent || "").replace(/\s+/g, " ").trim();
            if (t.length > 15) curParts.push(t);
          }
        });
        flush();

        return {
          url: window.location.href,
          title: document.title,
          selectedText,
          domSections: sections.slice(0, 45),
        };
      },
    });
    return (results?.[0]?.result as ActiveTabContext) || null;
  } catch {
    return null;
  }
}

export function formatSec(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}m ${String(r).padStart(2, "0")}s`;
}

export function formatActualShort(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  return `${m}m`;
}
