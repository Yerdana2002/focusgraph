# FocusGraph

## This is a vibecoded project created for fun. It may have some bugs and they will be fixed as time pasees. Nonetheless, I will keep working on it and hopefully it provides some utility.

## So what is it?

It is a harness around local coding agents such as Antigravity, Claude Code, Codex that helps you take notes, plan, and track your progress when working with codebases, personal projects, research papers, and so on. It can be had as an extension on Chrome, or you may also interact using Antigravity/Claude Code extensions in VS Cdoe especially if you are connecting to GPU clusters via SSH. One benefit is that it syncs your information across use cases, and your personal computer is where your information is stored. 

## Motivation behind this tool
Folks with ADHD will relate to this, when reading a research paper, or looking up a pytorch function can lead to a rabbit hole of knowledge discovery without your actual work getting done. On top of that, switching tabs and writing things down in obsidian was also not an optimal solution. So I wanted to build a harness around agents where I can define what I want to work on, as well as my long term goals, and work in 90 minute sessions with 10 minute breaks. During those sessions, if an aha moment came up, or if I wanted to add some paper to read later list without getting distracted, this tool would come in handy. As a main benefit though, I wanted to go back and reflect on chain of thoughts that led to some discovery, so this tool enables that. Specifically, it builds a personal working knowledge graph where you can visualize your working patterns, and it also can relate a new piece of information you found with an old question that it can answer. Getting a bit sidetracked, I understood the concept of identifying an axe over your head and finishing those tasks since they act as mental blocks for other tasks, and keeping them in your working memory leaves little room for other tasks. Therefore, this tool provides an object permanence in a form of a visual graph with beginning and an endpoint, and hopefully neurodivergent folks can stay on track. 

- Maintain one living multi-week task DAG with user-devoted vs. actual elapsed time. Mid-block captures (`1–5` importance) buffer silently with temporal provenance so the active graph never distracts you until your 10-minute reflection window (or early unlock).
- Parses headings, pages, and `#anchors` from local/arXiv PDFs (`PyMuPDF`) and technical documentation (PyTorch, NumPy, MONAI, tutorials) to highlight **Must-Read** sections matching your open questions and next tree steps vs.
- Stores in SQLite + plain Markdown/JSON (`~/.adhd-planner/`), exposes via MCP (Antigravity, Claude Code, Codex), local REST/WebSocket API, Chrome MV3 extension, and manual on-demand SLURM/SSH sync. It works with clusters where file limits exists, so it doesn't create ton of temporary files. 

See [BLUEPRINT.md](BLUEPRINT.md) for full architecture and schema details.

---

## 1. Install

Requires **Python 3.10+** (and **Node.js 18+** if building the optional Chrome extension / web dashboard).

```bash
git clone https://github.com/<YOUR_USERNAME>/<REPO_NAME>.git
cd <REPO_NAME>

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
```

Optional — build the Chrome Extension & local Web Dashboard:
```bash
npm --prefix extension install
npm --prefix extension run build
```

Verify everything works:
```bash
./bin/ci-test
```

---

## 2. Connect Coding Agents (MCP)

Replace `/ABSOLUTE/PATH/TO/focusgraph` with the path where you cloned this repository.

### Google Antigravity
Add `"focusgraph"` to `~/.gemini/config/mcp_config.json` and restart Antigravity:

```json
{
  "mcpServers": {
    "focusgraph": {
      "command": "/ABSOLUTE/PATH/TO/focusgraph/.venv/bin/python",
      "args": ["/ABSOLUTE/PATH/TO/focusgraph/mcp_server/local_mcp.py"]
    }
  }
}
```

> **Tip**: In Antigravity, set **Settings > General > Interface Layout** to **Software Engineering** to view **Plugins > Installed > MCP Servers**.

### Claude Code
Register globally via CLI (writes to `~/.claude.json`):

```bash
claude mcp add -s user focusgraph -- "/ABSOLUTE/PATH/TO/focusgraph/.venv/bin/python" "/ABSOLUTE/PATH/TO/focusgraph/mcp_server/local_mcp.py"
```

### OpenAI Codex
Register via CLI:

```bash
codex mcp add focusgraph -- "/ABSOLUTE/PATH/TO/focusgraph/.venv/bin/python" "/ABSOLUTE/PATH/TO/focusgraph/mcp_server/local_mcp.py"
```

Or add directly to `~/.codex/config.toml`:

```toml
[mcp_servers.focusgraph]
command = "/ABSOLUTE/PATH/TO/focusgraph/.venv/bin/python"
args = ["/ABSOLUTE/PATH/TO/focusgraph/mcp_server/local_mcp.py"]
```

### Remote SSH / SLURM Cluster (Optional, Zero Dependencies)
Install strictly 3 fixed files (`planner_remote.py`, `state.json`, `outbox.jsonl`) on your cluster once from your local machine:

```bash
./bin/planner hpc-bootstrap <ssh-host-alias>
```

On the remote cluster, register `python3 ~/.adhd-planner/planner_remote.py --mcp` in your remote agent's MCP config (pure Python 3.8+ stdlib — no `pip` required). Whenever you want to sync state between your laptop and the cluster (manual on-demand, Duo 2FA + `ControlMaster` friendly), run:

```bash
./bin/planner sync <ssh-host-alias>
```

---

## 3. Using with LLM APIs (OpenRouter) & Local REST / WebSocket API

### OpenRouter LLM API
Edit `.env` to enable LLM-powered morning subgraph planning, silent capture enrichment, and section skimming:

```dotenv
OPENROUTER_API_KEY=sk-or-...
OPENROUTER_FAST_MODEL=google/gemini-2.5-flash
OPENROUTER_PLANNER_MODEL=anthropic/claude-sonnet-4.5
```

If `OPENROUTER_API_KEY` is left blank, FocusGraph automatically falls back to a deterministic offline mode (local parser + TF-IDF section skimmer) so every feature remains usable with zero API cost.

### Local HTTP REST & WebSocket API
Start the local daemon (also serves the web dashboard if `extension/dist` is built):

```bash
./bin/planner serve
```

- **Dashboard**: `http://127.0.0.1:7420/`
- **Interactive OpenAPI / Swagger Docs**: `http://127.0.0.1:7420/docs`
- **Live State Stream**: `ws://127.0.0.1:7420/ws/state`

Core endpoints:
- `GET /api/state` — Master Graph, active focus timer, captures, ASCII tree & Mermaid output
- `POST /api/checkin/propose` & `POST /api/checkin/review` — Morning check-in & subgraph approval loop
- `POST /api/nodes` & `POST /api/nodes/{id}/status` — Create tasks with user-devoted minutes & track actual time
- `POST /api/captures` — Buffer a quick note / question / citation (`1–5` importance) mid-block
- `POST /api/skimmer/analyze` — Skim a PDF path, arXiv URL, web doc URL, or DOM sections
- `GET /api/reflection/briefing` & `POST /api/reflection/apply` — 10-minute reflection triage
- `POST /api/hpc/sync` — Trigger manual on-demand SSH/SLURM sync

---

## 4. Chrome Extension (Optional)

1. Build the extension: `npm --prefix extension install && npm --prefix extension run build`
2. Start the local server: `./bin/planner serve`
3. Open `chrome://extensions`, enable **Developer mode**, click **Load unpacked**, and select `extension/dist`.
4. Use `Cmd+Shift+Y` (`Ctrl+Shift+Y` on Linux/Windows) for quick capture, or open the **FocusGraph Side Panel** for the interactive React Flow graph and active-tab section skimmer.
