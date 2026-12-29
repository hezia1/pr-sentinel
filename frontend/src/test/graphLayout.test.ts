import { describe, expect, it } from "vitest";
import { buildImpactGraphElements } from "../components/ImpactTopologyGraph";
import {
  applyDagreLayout,
  NODE_HEIGHT,
  NODE_WIDTH,
} from "../utils/graphLayout";
import type { ImpactGraphEdge, ImpactGraphNode } from "../types/review";

describe("Dagre AST impact graph layout", () => {
  it("maps target/depth=0 nodes to changed role, deduplicates tests, and separates layers left-to-right", () => {
    const rawNodes: ImpactGraphNode[] = [
      {
        id: "src/app/auth.py::verify_token",
        name: "verify_token",
        file_path: "src/app/auth.py",
        role: "target",
        depth: 0,
        start_line: 1,
        end_line: 2,
      },
      {
        id: "src/app/routes.py::login",
        name: "login",
        file_path: "src/app/routes.py",
        role: "caller",
        depth: 1,
      },
      {
        id: "src/app/routes.py::admin",
        name: "admin",
        file_path: "src/app/routes.py",
        role: "caller",
        depth: 1,
      },
      {
        id: "tests/test_auth.py::test_verify",
        name: "test_verify",
        file_path: "tests/test_auth.py",
        role: "test",
        depth: 1,
      },
    ];
    const rawEdges: ImpactGraphEdge[] = [
      {
        source: "src/app/routes.py::login",
        target: "src/app/auth.py::verify_token",
        call_expression: "verify_token(t)",
        call_site_line: 4,
      },
      {
        source: "src/app/routes.py::admin",
        target: "src/app/auth.py::verify_token",
        call_expression: "verify_token(t)",
        call_site_line: 10,
      },
      {
        source: "tests/test_auth.py::test_verify",
        target: "src/app/auth.py::verify_token",
      },
    ];

    const { nodes, edges, inspectorMap } = buildImpactGraphElements({
      rawNodes,
      rawEdges,
      relatedTests: [
        // Duplicate of tests/test_auth.py already covered by AST test node
        { test_file: "tests/test_auth.py", target_file: "src/app/auth.py" },
        // Distinct extra test file should still appear
        { test_file: "tests/test_routes.py", target_file: "src/app/routes.py" },
      ],
      sandboxStatus: "passed",
      direction: "LR",
    });

    // 4 AST nodes + 1 non-duplicate related test file = 5 nodes
    expect(nodes).toHaveLength(5);
    expect(edges.length).toBeGreaterThanOrEqual(4);
    expect(inspectorMap.get("src/app/auth.py::verify_token")?.role).toBe(
      "changed",
    );
    expect(inspectorMap.get("tests/test_auth.py::test_verify")?.testStatus).toBe(
      "passed",
    );

    const rootNode = nodes.find(
      (n) => n.id === "src/app/auth.py::verify_token",
    )!;
    const callerNode = nodes.find((n) => n.id === "src/app/routes.py::login")!;
    // In LR Dagre layout, root changed symbol sits strictly to the left of its callers
    expect(rootNode.position.x).toBeLessThan(callerNode.position.x);
  });

  it("produces non-overlapping coordinates for a 30-node multi-hop graph in both LR and TB modes", () => {
    const nodes = Array.from({ length: 30 }, (_, i) => ({
      id: `n-${i}`,
      position: { x: 0, y: 0 },
      data: { label: `Node ${i}` },
    }));
    const edges = Array.from({ length: 29 }, (_, i) => ({
      id: `e-${i}`,
      source: `n-${Math.floor(i / 3)}`,
      target: `n-${i + 1}`,
    }));

    for (const dir of ["LR", "TB"] as const) {
      const laidOut = applyDagreLayout(nodes, edges, dir);
      expect(laidOut.nodes).toHaveLength(30);

      for (let i = 0; i < laidOut.nodes.length; i++) {
        for (let j = i + 1; j < laidOut.nodes.length; j++) {
          const a = laidOut.nodes[i].position;
          const b = laidOut.nodes[j].position;
          const overlapX = Math.abs(a.x - b.x) < NODE_WIDTH;
          const overlapY = Math.abs(a.y - b.y) < NODE_HEIGHT;
          expect(overlapX && overlapY).toBe(false);
        }
      }
    }
  });
});
