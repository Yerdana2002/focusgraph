import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";
import { build } from "esbuild";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const EXT_DIR = path.resolve(__dirname, "..");
const DIST_DIR = path.join(EXT_DIR, "dist");

async function loadCompiledTsModule(relEntry) {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "fg-ext-test-"));
  const outFile = path.join(tmpDir, "bundle.mjs");
  await build({
    entryPoints: [path.join(EXT_DIR, relEntry)],
    bundle: true,
    platform: "node",
    format: "esm",
    outfile: outFile,
    logLevel: "silent",
  });
  return import(pathToFileURL(outFile).href);
}

test("1. Chrome MV3 manifest.json and dist/ bundle artifacts integrity", () => {
  const manifestPath = path.join(DIST_DIR, "manifest.json");
  assert.ok(fs.existsSync(manifestPath), "extension/dist/manifest.json must exist after build");
  const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf-8"));

  assert.equal(manifest.manifest_version, 3);
  for (const perm of ["activeTab", "scripting", "sidePanel", "storage", "contextMenus"]) {
    assert.ok(manifest.permissions.includes(perm), `Missing MV3 permission: ${perm}`);
  }
  assert.ok(manifest.host_permissions.includes("http://127.0.0.1:7420/*"));
  assert.equal(manifest.action.default_popup, "popup.html");
  assert.equal(manifest.side_panel.default_path, "sidepanel.html");
  assert.equal(manifest.background.service_worker, "background.js");
  assert.equal(manifest.commands._execute_action.suggested_key.mac, "Command+Shift+Y");

  for (const rel of ["popup.html", "sidepanel.html", "background.js", "content.js"]) {
    const p = path.join(DIST_DIR, rel);
    assert.ok(fs.existsSync(p), `Built artifact missing: ${rel}`);
    assert.ok(fs.statSync(p).size > 50, `Built artifact unexpectedly empty: ${rel}`);
  }

  // Verify every asset referenced in built popup.html and sidepanel.html exists on disk
  for (const htmlName of ["popup.html", "sidepanel.html"]) {
    const html = fs.readFileSync(path.join(DIST_DIR, htmlName), "utf-8");
    const refs = [...html.matchAll(/(?:src|href)="\/(assets\/[^"]+)"/g)].map((m) => m[1]);
    assert.ok(refs.length >= 2, `${htmlName} should reference built JS and CSS assets`);
    for (const ref of refs) {
      assert.ok(fs.existsSync(path.join(DIST_DIR, ref)), `Referenced asset missing: ${ref}`);
    }
  }
});

test("2. Dynamic API/WebSocket origin resolution and time formatters (api.ts)", async () => {
  const apiMod = await loadCompiledTsModule("src/api.ts");

  const extEndpoints = apiMod.resolveApiEndpoints({
    protocol: "chrome-extension:",
    origin: "chrome-extension://abcdefghijklmnop",
    host: "abcdefghijklmnop",
  });
  assert.equal(extEndpoints.apiBase, "http://127.0.0.1:7420");
  assert.equal(extEndpoints.wsUrl, "ws://127.0.0.1:7420/ws/state");

  const webHttpEndpoints = apiMod.resolveApiEndpoints({
    protocol: "http:",
    origin: "http://127.0.0.1:7499",
    host: "127.0.0.1:7499",
  });
  assert.equal(webHttpEndpoints.apiBase, "http://127.0.0.1:7499");
  assert.equal(webHttpEndpoints.wsUrl, "ws://127.0.0.1:7499/ws/state");

  const webHttpsEndpoints = apiMod.resolveApiEndpoints({
    protocol: "https:",
    origin: "https://localhost:8443",
    host: "localhost:8443",
  });
  assert.equal(webHttpsEndpoints.apiBase, "https://localhost:8443");
  assert.equal(webHttpsEndpoints.wsUrl, "wss://localhost:8443/ws/state");

  assert.equal(apiMod.formatSec(5400), "90m 00s");
  assert.equal(apiMod.formatSec(65), "1m 05s");
  assert.equal(apiMod.formatActualShort(42), "42s");
  assert.equal(apiMod.formatActualShort(1080), "18m");
});

test("3. Dagre Continuous Master Graph layout, traversed styling, and Devoted vs Actual labels", async () => {
  const layoutMod = await loadCompiledTsModule("src/graphLayout.ts");

  const nodes = [
    {
      id: "n_done",
      title: "Read Attention §3.2",
      description: "",
      node_type: "reading",
      status: "completed",
      allocated_minutes: 40,
      actual_seconds: 2100,
      live_actual_seconds: 2100,
    },
    {
      id: "n_active",
      title: "Read ViT §3.1 Patch Embeddings",
      description: "",
      node_type: "reading",
      status: "active",
      allocated_minutes: 45,
      actual_seconds: 600,
      live_actual_seconds: 1080,
    },
    {
      id: "n_today",
      title: "Code PyTorch PatchEmbed",
      description: "",
      node_type: "coding",
      status: "today",
      allocated_minutes: 60,
      actual_seconds: 0,
      live_actual_seconds: 0,
    },
    {
      id: "n_future",
      title: "Swin Transformer Shifted Windows",
      description: "",
      node_type: "reading",
      status: "planned",
      allocated_minutes: 50,
      actual_seconds: 0,
      live_actual_seconds: 0,
    },
  ];
  const edges = [
    { id: "e1", source_node_id: "n_done", target_node_id: "n_active", edge_type: "precedes" },
    { id: "e2", source_node_id: "n_active", target_node_id: "n_today", edge_type: "depends_on" },
    { id: "e3", source_node_id: "n_active", target_node_id: "n_future", edge_type: "sparked_by" },
  ];

  const result = layoutMod.computeGraphLayout(nodes, edges);
  assert.equal(result.nodes.length, 4);
  assert.equal(result.edges.length, 3);

  const byId = Object.fromEntries(result.nodes.map((item) => [item.node.id, item]));
  // Topological TB ordering: completed above active above today
  assert.ok(byId.n_done.y < byId.n_active.y, "Completed predecessor must sit above active node");
  assert.ok(byId.n_active.y < byId.n_today.y, "Active node must sit above today successor");

  // Visual encoding of traversed vs active vs future branches
  assert.equal(byId.n_done.background, "#064e3b");
  assert.equal(byId.n_done.badgeText, "✓ TRAVERSED");
  assert.equal(byId.n_done.timeSummary, "Devoted 40m · Actual 35m");

  assert.equal(byId.n_active.background, "#312e81");
  assert.equal(byId.n_active.badgeText, "▶ ACTIVE");
  assert.equal(byId.n_active.timeSummary, "Devoted 45m · Actual 18m");

  assert.equal(byId.n_future.borderStyle, "dashed");

  // Edges: traversed emerald, active animated, sparked_by amber dashed
  const edgeById = Object.fromEntries(result.edges.map((item) => [item.edge.id, item]));
  assert.equal(edgeById.e1.traversed, true);
  assert.equal(edgeById.e1.stroke, "#10b981");
  assert.equal(edgeById.e2.animated, true);
  assert.equal(edgeById.e3.stroke, "#f59e0b");
  assert.equal(edgeById.e3.strokeDasharray, "5 4");
});

test("4. Frontend compliance audit: manual-only HPC sync (zero background auto-polling) & zero AI duration labels", () => {
  const sidepanelSrc = fs.readFileSync(path.join(EXT_DIR, "src/sidepanel/main.tsx"), "utf-8");
  const popupSrc = fs.readFileSync(path.join(EXT_DIR, "src/popup/main.tsx"), "utf-8");

  // Manual HPC sync button exists
  assert.ok(sidepanelSrc.includes("/api/hpc/sync"), "Manual HPC sync endpoint must be wired in Side Panel");
  // Verify NO setInterval calls fetch, apiRequest, or /api/hpc/sync
  const intervalBlocks = [...sidepanelSrc.matchAll(/setInterval\s*\(([\s\S]*?)\)/g)].map((m) => m[1]);
  for (const block of intervalBlocks) {
    assert.ok(!block.includes("hpc"), "HPC sync must NEVER run inside setInterval!");
    assert.ok(!block.includes("apiRequest"), "API polling must NEVER run inside setInterval!");
    assert.ok(!block.includes("fetch("), "Fetch polling must NEVER run inside setInterval!");
  }
  assert.ok(!popupSrc.includes("setInterval"), "Quick-Capture popup should have zero background polling");

  // Zero AI time-estimation labels anywhere in UI
  for (const src of [sidepanelSrc, popupSrc]) {
    assert.ok(!src.includes("estimated_minutes"), "UI must not reference estimated_minutes");
    assert.ok(!src.includes("estimated_read_minutes"), "UI must not reference estimated_read_minutes");
  }
});
