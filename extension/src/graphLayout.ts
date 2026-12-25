import dagre from "dagre";
import { GraphEdge, GraphNode, formatActualShort } from "./api";

export interface ComputedNodeLayout {
  node: GraphNode;
  x: number;
  y: number;
  background: string;
  borderColor: string;
  borderWidth: number;
  borderStyle: "solid" | "dashed";
  badgeText: string;
  timeSummary: string;
}

export interface ComputedEdgeLayout {
  edge: GraphEdge;
  traversed: boolean;
  animated: boolean;
  stroke: string;
  strokeWidth: number;
  strokeDasharray?: string;
}

export function computeGraphLayout(
  rawNodes: GraphNode[],
  rawEdges: GraphEdge[]
): { nodes: ComputedNodeLayout[]; edges: ComputedEdgeLayout[] } {
  const g = new dagre.graphlib.Graph();
  g.setDefaultEdgeLabel(() => ({}));
  g.setGraph({ rankdir: "TB", nodesep: 42, ranksep: 65 });

  const visIds = new Set(rawNodes.map((n) => n.id));
  rawNodes.forEach((n) => g.setNode(n.id, { width: 235, height: 84 }));
  rawEdges.forEach((e) => {
    if (visIds.has(e.source_node_id) && visIds.has(e.target_node_id)) {
      g.setEdge(e.source_node_id, e.target_node_id);
    }
  });
  dagre.layout(g);

  const nodes: ComputedNodeLayout[] = rawNodes.map((n) => {
    const pos = g.node(n.id) || { x: 120, y: 80 };
    const actualSec = n.live_actual_seconds ?? n.actual_seconds ?? 0;
    const isCompleted = n.status === "completed";
    const isActive = n.status === "active";
    const isFuture = n.status === "planned";

    return {
      node: n,
      x: pos.x - 117,
      y: pos.y - 42,
      background: isCompleted ? "#064e3b" : isActive ? "#312e81" : isFuture ? "#0f172a" : "#1e293b",
      borderColor: isCompleted ? "#10b981" : isActive ? "#818cf8" : isFuture ? "#334155" : "#475569",
      borderWidth: isActive ? 2.5 : 1.5,
      borderStyle: isFuture ? "dashed" : "solid",
      badgeText: isCompleted ? "✓ TRAVERSED" : isActive ? "▶ ACTIVE" : n.node_type,
      timeSummary: `Devoted ${n.allocated_minutes}m · Actual ${formatActualShort(actualSec)}`,
    };
  });

  const byId = new Map(rawNodes.map((n) => [n.id, n]));
  const edges: ComputedEdgeLayout[] = rawEdges
    .filter((e) => visIds.has(e.source_node_id) && visIds.has(e.target_node_id))
    .map((e) => {
      const srcNode = byId.get(e.source_node_id);
      const traversed = srcNode?.status === "completed";
      return {
        edge: e,
        traversed,
        animated: srcNode?.status === "active",
        stroke: traversed ? "#10b981" : e.edge_type === "sparked_by" ? "#f59e0b" : "#64748b",
        strokeWidth: traversed ? 2.5 : 1.5,
        strokeDasharray: e.edge_type === "sparked_by" ? "5 4" : undefined,
      };
    });

  return { nodes, edges };
}
