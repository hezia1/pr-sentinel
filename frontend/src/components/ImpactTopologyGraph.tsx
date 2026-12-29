import { useMemo, useState } from "react";
import {
  Background,
  Controls,
  MarkerType,
  MiniMap,
  ReactFlow,
  type Edge,
  type Node,
} from "@xyflow/react";
import { FileCode2, GitFork, LayoutGrid, TestTube2, X } from "lucide-react";
import type {
  ImpactGraphEdge,
  ImpactGraphNode,
  RelatedTestItem,
} from "../types/review";
import {
  applyDagreLayout,
  NODE_WIDTH,
  type LayoutDirection,
} from "../utils/graphLayout";

interface ImpactTopologyGraphProps {
  rawNodes: ImpactGraphNode[];
  rawEdges: ImpactGraphEdge[];
  relatedTests: RelatedTestItem[];
  sandboxStatus?: string;
  failedTestNodeIds?: string[];
}

export interface InspectorItem {
  id: string;
  title: string;
  role: "changed" | "caller" | "test";
  filePath: string;
  lineRange?: string;
  detail?: string;
  testStatus?: "passed" | "failed" | "skipped";
}

function getNodeVisualStyle(
  role: "changed" | "caller" | "test",
  testStatus?: "passed" | "failed" | "skipped",
) {
  const base = {
    borderRadius: "10px",
    padding: "10px 12px",
    width: NODE_WIDTH,
    fontSize: "12px",
  };
  if (role === "changed") {
    return {
      ...base,
      background: "#2b1608",
      border: "1.5px solid #f97316",
      color: "#ffedd5",
    };
  }
  if (role === "caller") {
    return {
      ...base,
      background: "#261d09",
      border: "1.5px solid #f59e0b",
      color: "#fef3c7",
    };
  }
  if (testStatus === "failed") {
    return {
      ...base,
      background: "#2c0b14",
      border: "1.5px solid #f43f5e",
      color: "#ffe4e6",
    };
  }
  return {
    ...base,
    background: "#06261d",
    border: "1.5px solid #10b981",
    color: "#d1fae5",
  };
}

export function buildImpactGraphElements(params: {
  rawNodes: ImpactGraphNode[];
  rawEdges: ImpactGraphEdge[];
  relatedTests: RelatedTestItem[];
  sandboxStatus?: string;
  failedTestNodeIds?: string[];
  direction?: LayoutDirection;
}): {
  nodes: Node[];
  edges: Edge[];
  inspectorMap: Map<string, InspectorItem>;
} {
  const {
    rawNodes,
    rawEdges,
    relatedTests,
    sandboxStatus,
    failedTestNodeIds = [],
    direction = "LR",
  } = params;

  const changedList: ImpactGraphNode[] = [];
  const callerList: ImpactGraphNode[] = [];
  const testNodeList: ImpactGraphNode[] = [];

  for (const item of rawNodes) {
    if (
      item.role === "target" ||
      item.role === "changed" ||
      item.depth === 0
    ) {
      changedList.push(item);
    } else if (item.role === "test") {
      testNodeList.push(item);
    } else {
      callerList.push(item);
    }
  }

  const flowNodes: Node[] = [];
  const flowEdges: Edge[] = [];
  const details = new Map<string, InspectorItem>();

  for (const n of changedList) {
    const label = n.qualified_name || n.name || n.id;
    const lineRange = n.start_line
      ? `L${n.start_line}${n.end_line ? `-L${n.end_line}` : ""}`
      : undefined;
    flowNodes.push({
      id: n.id,
      position: { x: 0, y: 0 },
      data: {
        label: (
          <div>
            <div className="text-[10px] font-semibold uppercase tracking-wider text-orange-400">
              直接变更符号
            </div>
            <div className="mt-0.5 truncate font-mono font-semibold">
              {label}
            </div>
            <div className="mt-0.5 truncate font-mono text-[10px] text-orange-200/70">
              {n.file_path} {lineRange ?? ""}
            </div>
          </div>
        ),
      },
      style: getNodeVisualStyle("changed"),
    });
    details.set(n.id, {
      id: n.id,
      title: label,
      role: "changed",
      filePath: n.file_path || "",
      lineRange,
      detail: "本次 PR Diff 直接修改的函数/类定义",
    });
  }

  for (const n of callerList) {
    const label = n.qualified_name || n.name || n.id;
    const lineRange = n.start_line
      ? `L${n.start_line}${n.end_line ? `-L${n.end_line}` : ""}`
      : undefined;
    flowNodes.push({
      id: n.id,
      position: { x: 0, y: 0 },
      data: {
        label: (
          <div>
            <div className="text-[10px] font-semibold uppercase tracking-wider text-amber-400">
              受影响调用方{n.depth ? ` · ${n.depth} Hop` : ""}
            </div>
            <div className="mt-0.5 truncate font-mono font-semibold">
              {label}
            </div>
            <div className="mt-0.5 truncate font-mono text-[10px] text-amber-200/70">
              {n.file_path} {lineRange ?? ""}
            </div>
          </div>
        ),
      },
      style: getNodeVisualStyle("caller"),
    });
    details.set(n.id, {
      id: n.id,
      title: label,
      role: "caller",
      filePath: n.file_path || "",
      lineRange,
      detail: `通过 Tree-sitter AST 跨文件调用链定位（深度 ${n.depth ?? 1} 跳）`,
    });
  }

  const testEntries: Array<{
    id: string;
    label: string;
    filePath: string;
    reason: string;
    targetFile?: string;
  }> = [];
  const seenTestIds = new Set<string>();
  const seenTestFiles = new Set<string>();

  for (const tn of testNodeList) {
    seenTestIds.add(tn.id);
    if (tn.file_path) {
      seenTestFiles.add(tn.file_path);
    }
    testEntries.push({
      id: tn.id,
      label: tn.qualified_name || tn.name || tn.id,
      filePath: tn.file_path || tn.id,
      reason: "AST 直接引用被改符号的测试函数",
    });
  }
  for (const rt of relatedTests) {
    const tid = `test::${rt.test_file}`;
    if (seenTestIds.has(tid) || seenTestFiles.has(rt.test_file)) continue;
    seenTestIds.add(tid);
    seenTestFiles.add(rt.test_file);
    testEntries.push({
      id: tid,
      label: rt.test_file.split("/").pop() || rt.test_file,
      filePath: rt.test_file,
      reason: rt.matched_reason || "关联测试文件映射",
      targetFile: rt.target_file,
    });
  }

  const failedSet = new Set(failedTestNodeIds.map((f) => f.split("::")[0]));
  for (const t of testEntries) {
    const isFailed =
      sandboxStatus === "failed" &&
      (failedSet.size === 0 || failedSet.has(t.filePath));
    const testStatus: "passed" | "failed" | "skipped" = isFailed
      ? "failed"
      : sandboxStatus === "passed"
        ? "passed"
        : "skipped";

    flowNodes.push({
      id: t.id,
      position: { x: 0, y: 0 },
      data: {
        label: (
          <div>
            <div
              className={`text-[10px] font-semibold uppercase tracking-wider ${
                isFailed ? "text-rose-400" : "text-emerald-400"
              }`}
            >
              关联单测 ·{" "}
              {isFailed
                ? "沙箱失败"
                : testStatus === "passed"
                  ? "沙箱通过"
                  : "已定位"}
            </div>
            <div className="mt-0.5 truncate font-mono font-semibold">
              {t.label}
            </div>
            <div className="mt-0.5 truncate font-mono text-[10px] opacity-75">
              {t.filePath}
            </div>
          </div>
        ),
      },
      style: getNodeVisualStyle("test", testStatus),
    });
    details.set(t.id, {
      id: t.id,
      title: t.label,
      role: "test",
      filePath: t.filePath,
      detail: t.reason,
      testStatus,
    });

    if (t.id.startsWith("test::") && changedList.length > 0) {
      const anchor =
        changedList.find((c) => c.file_path === t.targetFile) ??
        changedList[0];
      flowEdges.push({
        id: `edge-${anchor.id}-${t.id}`,
        source: anchor.id,
        target: t.id,
        label: "tested_by",
        animated: false,
        style: {
          stroke: isFailed ? "#f43f5e" : "#10b981",
          strokeDasharray: "4 4",
        },
        labelStyle: { fill: "#94a3b8", fontSize: 10 },
        markerEnd: {
          type: MarkerType.ArrowClosed,
          color: isFailed ? "#f43f5e" : "#10b981",
        },
      });
    }
  }

  rawEdges.forEach((e, idx) => {
    if (!details.has(e.source) || !details.has(e.target)) return;
    flowEdges.push({
      id: `ast-${idx}-${e.source}-${e.target}`,
      source: e.target,
      target: e.source,
      animated: true,
      label: e.call_expression
        ? `${e.call_expression}${e.call_site_line ? ` :L${e.call_site_line}` : ""}`
        : "impacts",
      style: { stroke: "#f59e0b", strokeWidth: 1.6 },
      labelStyle: { fill: "#fcd34d", fontSize: 10, fontFamily: "monospace" },
      labelBgStyle: { fill: "#0f172a", fillOpacity: 0.9 },
      markerEnd: { type: MarkerType.ArrowClosed, color: "#f59e0b" },
    });
  });

  const laidOut = applyDagreLayout(flowNodes, flowEdges, direction);
  return {
    nodes: laidOut.nodes,
    edges: laidOut.edges,
    inspectorMap: details,
  };
}

export function ImpactTopologyGraph({
  rawNodes,
  rawEdges,
  relatedTests,
  sandboxStatus,
  failedTestNodeIds = [],
}: ImpactTopologyGraphProps) {
  const [selected, setSelected] = useState<InspectorItem | null>(null);
  const [direction, setDirection] = useState<LayoutDirection>("LR");

  const { nodes, edges, inspectorMap } = useMemo(
    () =>
      buildImpactGraphElements({
        rawNodes,
        rawEdges,
        relatedTests,
        sandboxStatus,
        failedTestNodeIds,
        direction,
      }),
    [rawNodes, rawEdges, relatedTests, sandboxStatus, failedTestNodeIds, direction],
  );

  if (nodes.length === 0) {
    return (
      <div className="rounded-xl border border-dashed border-slate-800 bg-slate-900/40 p-10 text-center text-sm text-slate-500">
        当前任务尚未产生 AST 跨文件调用链数据（需要修改 Python 源码中的函数/类定义，或等待 Impact_Analyzer 节点执行完成）。
      </div>
    );
  }

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex flex-wrap items-center gap-3">
          <span className="inline-flex items-center gap-1.5 text-orange-300">
            <span className="h-2.5 w-2.5 rounded-full bg-orange-500" />
            直接变更符号
          </span>
          <span className="inline-flex items-center gap-1.5 text-amber-300">
            <span className="h-2.5 w-2.5 rounded-full bg-amber-500" />
            受影响调用方
          </span>
          <span className="inline-flex items-center gap-1.5 text-emerald-300">
            <span className="h-2.5 w-2.5 rounded-full bg-emerald-500" />
            关联单测（通过/定位）
          </span>
          <span className="inline-flex items-center gap-1.5 text-rose-300">
            <span className="h-2.5 w-2.5 rounded-full bg-rose-500" />
            关联单测（沙箱失败）
          </span>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setDirection((d) => (d === "LR" ? "TB" : "LR"))}
            className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-300 hover:border-indigo-500 hover:text-indigo-200"
          >
            <LayoutGrid className="h-3 w-3" />
            Dagre 布局：{direction === "LR" ? "水平分层 (LR)" : "垂直分层 (TB)"}
          </button>
          <span className="text-slate-400">
            {nodes.length} 节点 / {edges.length} 边
          </span>
        </div>
      </div>

      <div className="relative h-[460px] w-full overflow-hidden rounded-xl border border-slate-800 bg-[#0a0f18]">
        <ReactFlow
          nodes={nodes}
          edges={edges}
          fitView
          fitViewOptions={{ padding: 0.2 }}
          onNodeClick={(_ev, node) => {
            setSelected(inspectorMap.get(node.id) ?? null);
          }}
        >
          <Background color="#1e293b" gap={20} />
          <Controls />
          <MiniMap
            nodeColor={(n) => {
              const info = inspectorMap.get(n.id);
              if (info?.role === "changed") return "#f97316";
              if (info?.role === "caller") return "#f59e0b";
              if (info?.testStatus === "failed") return "#f43f5e";
              return "#10b981";
            }}
          />
        </ReactFlow>

        {selected && (
          <div className="absolute right-3 top-3 z-10 w-80 rounded-xl border border-slate-700 bg-[#111827]/95 p-3.5 shadow-xl backdrop-blur">
            <div className="flex items-start justify-between gap-2">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-100">
                {selected.role === "changed" ? (
                  <FileCode2 className="h-4 w-4 text-orange-400" />
                ) : selected.role === "caller" ? (
                  <GitFork className="h-4 w-4 text-amber-400" />
                ) : (
                  <TestTube2 className="h-4 w-4 text-emerald-400" />
                )}
                <span className="font-mono">{selected.title}</span>
              </div>
              <button
                type="button"
                onClick={() => setSelected(null)}
                className="rounded p-0.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
            <div className="mt-2 space-y-1.5 text-xs">
              <div className="rounded bg-slate-950 px-2 py-1 font-mono text-[11px] text-slate-300">
                {selected.filePath}
                {selected.lineRange ? ` (${selected.lineRange})` : ""}
              </div>
              {selected.detail && (
                <p className="text-slate-400">{selected.detail}</p>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
