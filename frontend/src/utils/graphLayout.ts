import dagre from "@dagrejs/dagre";
import { Position, type Edge, type Node } from "@xyflow/react";

export type LayoutDirection = "LR" | "TB";

export const NODE_WIDTH = 236;
export const NODE_HEIGHT = 84;

/**
 * Compute crossing-minimized directed layered coordinates using Dagre.
 * Ensures zero node overlap even on deep multi-hop 50+ node AST call chains.
 */
export function applyDagreLayout(
  nodes: Node[],
  edges: Edge[],
  direction: LayoutDirection = "LR",
): { nodes: Node[]; edges: Edge[] } {
  const graph = new dagre.graphlib.Graph();
  graph.setDefaultEdgeLabel(() => ({}));
  graph.setGraph({
    rankdir: direction,
    nodesep: direction === "LR" ? 36 : 48,
    ranksep: direction === "LR" ? 115 : 88,
    marginx: 24,
    marginy: 24,
  });

  for (const node of nodes) {
    graph.setNode(node.id, { width: NODE_WIDTH, height: NODE_HEIGHT });
  }
  for (const edge of edges) {
    if (graph.hasNode(edge.source) && graph.hasNode(edge.target)) {
      graph.setEdge(edge.source, edge.target);
    }
  }

  dagre.layout(graph);

  const isHorizontal = direction === "LR";
  const positionedNodes = nodes.map((node) => {
    const pos = graph.node(node.id);
    return {
      ...node,
      sourcePosition: isHorizontal ? Position.Right : Position.Bottom,
      targetPosition: isHorizontal ? Position.Left : Position.Top,
      position: {
        x: Math.round((pos?.x ?? 0) - NODE_WIDTH / 2),
        y: Math.round((pos?.y ?? 0) - NODE_HEIGHT / 2),
      },
    };
  });

  return { nodes: positionedNodes, edges };
}
