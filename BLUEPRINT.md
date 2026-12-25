# FocusGraph — System Blueprint & Specification

> **Working Codename**: `FocusGraph` (ADHD-Friendly Research & Coding Copilot)  
> **Status**: Revised Blueprint + MVP Implementation  
> **Host Environment**: macOS Laptop (Local-First Source of Truth) + Chrome Extension + Shared SLURM HPC GPU Cluster (VS Code Remote SSH + Duo 2FA)

---

## 1. Product Vision & Core Design Principles

### The Core Problem
Deep technical work—such as mastering Vision Transformers across arXiv papers, lecture videos, PyTorch/MONAI/NumPy documentation, Google Colab notebooks, and SLURM GPU cluster training runs—frequently sparks valuable mid-task **"aha moments"**, **open questions**, and **cited papers to read later**.

- Acting on those sparks immediately causes rabbit holes and derails the day's plan.
- Dumping them into a flat text file strips away the **temporal and causal context** (*which chain of readings and experiments made this idea click?*).
- Reading entire papers or documentation pages cover-to-cover wastes focus on irrelevant sections when you only need the paragraphs that answer a past question or unblock your next tree node.

### Five Core Design Pillars

1. **One Continuous Master Graph (Living Knowledge & Execution DAG)**  
   Instead of disposable daily to-do lists, the system maintains **one continuous multi-week project/skill graph**. Each morning, you expand or select today's active branch on this Master Graph. Traversed (completed) nodes accumulate visibly over weeks.
2. **User-Devoted Time + Measured Actual Time (No AI Time Guessing)**  
   Instead of having an AI guess how long reading a paper or writing code will take, the planner asks **how much time you want to devote** (`allocated_minutes`) and automatically measures the **actual time it took** (`actual_seconds`) from when you start a node until you manually mark it done (`completion_source = 'manual'`, extensible to `'screen_agent'` in the future).
3. **Question- & Tree-Guided Section Skimmer (PDFs + Technical Web Docs)**  
   Rather than estimating reading durations, the skimmer parses headings, paragraphs, PDF pages, and `#anchor` links from **PDFs** (`PyMuPDF`) AND **technical websites/docs** (PyTorch, NumPy, MONAI, tutorials, blogs). It cross-references them against your **past open questions/notes** and **next steps in your daily tree**, highlighting **Must-Read Sections** and **Safe-to-Skip** sections.
4. **90-Minute Focus Blocks + 10-Minute Briefing/Reflection Windows**  
   Capturing an aha moment, question, or citation during a focus block takes under 5 seconds (text/highlight + explicit **1–5 importance**) and **never mutates the active graph or interrupts you mid-block**. Silent background workers enrich captures and build section guides so everything is ready in the **10-minute briefing/reflection window** (or immediately via early-unlock override).
5. **Manual On-Demand HPC Sync (`< 5` Files Total, Zero Temp Files, Duo 2FA Safe)**  
   No 2-second background SSH polling and no atomic per-event files. Sync runs **only when manually triggered** on your MacBook (via Antigravity, Chrome Extension button, or CLI), transferring state in **1 single SSH roundtrip** (`ControlMaster` reuse for zero extra Duo pushes) into **strictly 3 fixed files** on the cluster (`planner_remote.py`, `state.json`, `outbox.jsonl`), updated strictly in-place so you stay well under the 1,000-file cluster inode limit.

---

## 2. High-Level System Architecture

```mermaid
flowchart LR
    subgraph MAC["Mac Laptop (Local-First Host and Source of Truth)"]
        CE["Chrome Extension MV3 (Popup + React Flow Side Panel)"]
        WEB["Local Web Dashboard (127.0.0.1:7420)"]
        API["FastAPI Daemon (REST + Local WebSocket /ws/state)"]
        BG["Async Background Worker (Silent Enrichment and Skimmer)"]
        DB[("SQLite planner.db (WAL + FTS5)")]
        MD["Plain Markdown and JSON Mirror (data/)"]
        SKIM["Section Skimmer (PyMuPDF + HTML/DOM for PyTorch, NumPy, MONAI)"]
        OR["OpenRouter LLM Client (FAST_MODEL + PLANNER_MODEL)"]
        LMCP["Local MCP Server and CLI (planner)"]
        SYNC["Manual On-Demand SSH Sync (1 Stream + ControlMaster / Duo 2FA)"]
    end

    subgraph HPC["Shared SLURM HPC Cluster (Strictly 3 Fixed Files in $HOME/.adhd-planner/)"]
        RPY["1. planner_remote.py (Zero-Dep Python 3.8+ CLI and Stdio MCP)"]
        RSTATE["2. state.json (In-Place Snapshot)"]
        ROUT["3. outbox.jsonl (In-Place Append + Truncate)"]
        AGENT["VS Code Remote SSH / Antigravity / Claude Code / Codex"]
    end

    CE <-->|"REST + Local WS"| API
    WEB <-->|"REST + Local WS"| API
    LMCP <-->|"Local SQLite / HTTP"| API
    API <--> DB
    API --> MD
    API --> BG
    BG <--> DB
    BG --> SKIM
    BG --> OR
    API --> SKIM
    API --> OR
    SYNC <--> DB
    SYNC <-->|"Manual Trigger Only: 1 SSH Stream"| RPY
    RPY <-->|"In-Place Read/Write"| RSTATE
    RPY <-->|"In-Place Append/Truncate"| ROUT
    AGENT <-->|"MCP Stdio / CLI"| RPY
```

---

## 3. Core Workflows & State Machines

### 3.1 Morning Check-In & Subgraph Selection Loop
Triggered via Chrome Side Panel / Web UI or inside Antigravity / Claude Code (`start_morning_checkin`).

1. **User Inputs**:
   - **Daily Goal(s)**: Anchored to active milestones in the Continuous Master Graph.
   - **Total Time You Want to Devote Today**: e.g., `270 minutes` (3 × 90m blocks).
   - **Planned Resources & Per-Task Devoted Time**: Tasks/papers/docs/coding exercises and **how much time you want to devote** to each (`allocated_minutes`), e.g., `ViT paper §3 (45m), MONAI ViT docs + PyTorch PatchEmbed (60m)`.
2. **Interactive Approval Loop**:
   - Proposes a **Daily Subgraph** grafted onto the Continuous Master Graph (respecting prerequisite edges and user-devoted budgets, never inventing AI duration guesses).
   - User responds with **Agree**, **Decline**, or **Comment to Regenerate** until satisfied.

### 3.2 The 90-Minute Focus / 10-Minute Reflection State Machine

```mermaid
stateDiagram-v2
    [*] --> Morning_Checkin: Start Day
    Morning_Checkin --> Focus_Block_Running: Agree on Today Subgraph

    state Focus_Block_Running {
        [*] --> Active_Task_Execution
        Active_Task_Execution --> Buffered_Capture: Quick Capture Importance 1-5
        Buffered_Capture --> Active_Task_Execution: Save under 100ms + Silent Async Enrich
        Active_Task_Execution --> Active_Task_Execution: User Marks Node Active or Done (Records Actual Time)
    }

    Focus_Block_Running --> Focus_Block_Paused: Pause Timer
    Focus_Block_Paused --> Focus_Block_Running: Resume Timer

    Focus_Block_Running --> Reflection_Briefing_Open: 90m Timer Elapsed
    Focus_Block_Running --> Reflection_Briefing_Open: User Early-Unlock Override

    state Reflection_Briefing_Open {
        [*] --> Review_Progress_Recap
        Review_Progress_Recap --> Triage_Enriched_Captures
        Triage_Enriched_Captures --> Commit_Graph_Updates
    }

    Reflection_Briefing_Open --> Focus_Block_Running: Start Next 90m Block
    Reflection_Briefing_Open --> Day_Complete: End Day
    Day_Complete --> [*]
```

#### Time Tracking & Anti-Distraction Invariants
- **Actual Time Tracking**: Starting a node (`status = 'active'`) stamps `active_started_at` (UTC). Switching away, pausing the block, or marking the node `completed` accumulates elapsed seconds into `actual_seconds` and records `completion_source = 'manual'` (schema ready for future `'screen_agent'` auto-completion).
- **Zero Mid-Block Graph Distraction**: Captures (`aha`, `question`, `citation`, `idea`, `resource`) save in under 100ms with full temporal provenance (`captured_at`, `block_offset_sec`, `active_node_id`, `traversed_chain`) and **never modify graph nodes/edges** until the 10-minute Reflection Window opens (automatically at 90m or via early-unlock override).
- **Batch Reflection Triage**: When promoting a capture into `today_subnode` or `future_branch`, the UI/agent asks how many minutes you want to devote (`allocated_minutes`).

---

## 4. Data Model & Dual Storage Layout (SQLite + Markdown/JSON)

### 4.1 Mac Local Directory Structure (`~/.adhd-planner/` or `FOCUSGRAPH_DATA_DIR`)

```text
~/.adhd-planner/
├── planner.db                                   # SQLite (WAL mode + FTS5)
└── data/                                        # Human-readable plain Markdown & JSON mirror
    ├── master_graph.json                        # Portable JSON export of Continuous Master Graph
    ├── do_it_later.md                           # Prioritized backlog view
    ├── daily/
    │   └── 2026-12-21.md                        # Daily plan, devoted vs. actual time, reflections, Mermaid
    ├── notes/
    │   └── 2026-12-21_cap_01J_vit-pos-embed.md  # Aha/question notes with YAML episodic provenance
    ├── resources/
    │   └── res_01J_pytorch-mha.md               # PDF or web-doc card with Must-Read vs. Skip guide
    └── pdfs/
        └── 2010.11929.pdf                       # Cached PDFs for PyMuPDF section skimming
```

### 4.2 SQLite Schema Highlights (`planner.db`)
- **`goals`**: Multi-week/monthly goals (`id`, `title`, `description`, `horizon`, `status`).
- **`resources`**: Unified table for PDFs, arXiv papers, AND technical websites/docs (`resource_kind` [`pdf` | `arxiv` | `web_doc`], `url`, `arxiv_id`, `local_path`, `title`, `source_site`, `summary`, `sections_json`, `reading_guide_json`).
- **`nodes`**: Continuous Master Graph nodes (`allocated_minutes` user-devoted time, `actual_seconds` measured actual time, `active_started_at`, `completed_at`, `completion_source` [`manual` | `screen_agent`], `status`, `node_type`, `resource_url`, `resource_id`, `position_x`, `position_y`).
- **`edges`**: Typed directed edges (`parent_of`, `precedes`, `depends_on`, `sparked_by`).
- **`daily_sessions`** & **`focus_blocks`**: UTC-anchored 90m/10m focus-reflection sessions and early-unlock tracking.
- **`captures`** + **`captures_fts` (FTS5)**: Buffered notes, open questions (`question_resolved`), citations, temporal provenance (`traversed_chain_json`), `user_importance` (1–5), `reading_guide_json`, and triage decisions.
- **`do_it_later`**, **`sync_events`**, **`sync_meta`**: Backlog queue, idempotent HPC sync log, and last manual sync status.

---

## 5. Question- & Tree-Guided Section Skimmer (PDFs + Web Documentation)

Instead of guessing reading time, `skimmer.py` tells you **which exact sections/paragraphs to read and what to skip** across both **PDFs** and **technical websites** (PyTorch docs, NumPy docs, MONAI docs, tutorials, arXiv pages):

1. **Structured Section Extraction**:
   - **PDFs (local or arXiv URLs)**: `PyMuPDF` (`fitz`) extracts outline/TOC or detected section headers (`1 Introduction`, `3.1 Patch Embedding`, `References`), page numbers, and paragraph blocks, plus reference resolution for `"ref [14]"`.
   - **Technical Websites & Docs**:
     - *Chrome Extension Live DOM Extractor*: Pulls headings (`h1`–`h4`), Sphinx/ReadTheDocs/PyData `#anchor` links, code/API signatures, and paragraphs straight from the active browser tab (works on JS-rendered docs and Colab).
     - *Backend Fetcher (`httpx` + `BeautifulSoup`)*: Fetches and parses HTML documentation URLs when invoked from CLI or Antigravity/Claude Code.
2. **Contextual Matching**:
   - Loads your **unresolved past `question` captures**, relevant past `aha`/`idea` notes (via FTS5), your **active node**, and **immediate next steps** in your daily tree.
   - Ranks sections (via OpenRouter `FAST_MODEL`, with a local keyword/TF-IDF scorer fallback when offline or before an API key is set) into:
     - **`must_read_sections`**: Exact section title, PDF page or clickable `#anchor` URL, match tag (`answers_past_question` | `needed_for_next_node` | `core_to_active_task`), which question/node it serves, and a concise `why_read`.
     - **`safe_to_skip`**: Sections irrelevant to your past questions and upcoming tree steps.

---

## 6. Manual On-Demand SLURM HPC Sync (`< 5` Files Total, Duo 2FA Safe)

### Strict Cluster Constraints
- **Filecount limit (1,000 inodes)**: No per-event files, no temp `.tmp` swap files, no subdirectories inside `$HOME/.adhd-planner/`.
- **Strictly 3 fixed files total on HPC**:
  1. `$HOME/.adhd-planner/planner_remote.py` — Single-file Python 3.8+ stdlib CLI + stdio MCP server.
  2. `$HOME/.adhd-planner/state.json` — Overwritten **in-place** (`open(..., "w")`).
  3. `$HOME/.adhd-planner/outbox.jsonl` — Appended **in-place** (`open(..., "a")`) on HPC, truncated **in-place** (`open(..., "w").close()`) during sync.
- **No 2-second auto-polling**: Sync runs **only when you explicitly ask for it** (typing `"sync with hpc"` in Antigravity on your MacBook, clicking **Sync HPC** in Chrome, or running `./bin/planner sync`).
- **Duo 2FA Friendly (1 Single SSH Stream + `ControlMaster`)**:
  - One SSH command (`ssh <host> python3 ~/.adhd-planner/planner_remote.py --sync-stdio`) reads `outbox.jsonl`, merges events into Mac SQLite, writes refreshed `state.json` in-place, and truncates `outbox.jsonl` in-place.
  - With OpenSSH `ControlMaster auto` (`ControlPath ~/.ssh/cm-%r@%h:%p`, `ControlPersist 8h`) configured in `~/.ssh/config`, syncing while VS Code Remote SSH is open requires **0 extra Duo pushes**; cold sync requires at most **1 single Duo Push**.

---

## 7. Multi-Surface UX & Agent Connectivity

- **Chrome Extension (MV3 — Popup + Side Panel)**:
  - Quick-Capture Popup (`Cmd+Shift+Y`): Auto-grabs URL, title, and highlight; `Aha | Question | Citation | Idea | Resource`; `1–5` importance pills; zero mid-block distraction.
  - Side Panel / Local Web UI (`http://127.0.0.1:7420`): React Flow Continuous Master Graph (`Actual / Devoted` time on nodes), Morning Check-In, **Skim Active Tab / PDF** section guide, 10m Reflection Briefing with early-unlock override, and manual **Sync HPC** button.
- **Local & Remote MCP Servers + CLI**:
  - MacBook: `mcp_server/local_mcp.py` (`FastMCP`) + `bin/planner`.
  - SLURM HPC (VS Code Remote SSH / `srun` GPU nodes): `mcp_server/planner_remote.py --mcp` (zero-dependency stdlib JSON-RPC 2.0 MCP server) and CLI (`tree`, `active`, `done`, `capture`, `guide`, `unlock`) printing both Unicode ASCII trees (`Actual: Xm / Devoted: Ym`) and Mermaid flowcharts.
