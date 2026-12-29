import { useState } from "react";
import { FileCode } from "lucide-react";
import type { DiffFilePreview } from "../types/review";

interface DiffViewerProps {
  files: DiffFilePreview[];
}

export function DiffViewer({ files }: DiffViewerProps) {
  const [selectedIdx, setSelectedIdx] = useState(0);

  if (files.length === 0) {
    return (
      <div className="rounded-xl border border-dashed border-slate-800 bg-slate-900/40 p-10 text-center text-sm text-slate-500">
        审查报告生成后将在此展示结构化 Unified Diff 高亮视图。
      </div>
    );
  }

  const activeFile = files[Math.min(selectedIdx, files.length - 1)];

  return (
    <div className="grid grid-cols-1 gap-3 lg:grid-cols-4">
      <div className="space-y-1.5 rounded-xl border border-slate-800 bg-[#111827] p-3">
        <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
          变更文件 ({files.length})
        </div>
        {files.map((file, idx) => (
          <button
            key={file.path}
            type="button"
            onClick={() => setSelectedIdx(idx)}
            className={`w-full rounded-lg border px-2.5 py-2 text-left transition ${
              idx === selectedIdx
                ? "border-indigo-500/70 bg-indigo-950/35"
                : "border-slate-800/80 bg-slate-900/50 hover:border-slate-700"
            }`}
          >
            <div className="flex items-center gap-1.5 font-mono text-[11px] text-slate-200">
              <FileCode className="h-3.5 w-3.5 shrink-0 text-slate-400" />
              <span className="truncate">{file.path}</span>
            </div>
            <div className="mt-1 flex items-center gap-2 font-mono text-[10px]">
              <span className="text-emerald-400">+{file.additions}</span>
              <span className="text-rose-400">-{file.deletions}</span>
              <span className="ml-auto uppercase text-slate-500">
                {file.status}
              </span>
            </div>
          </button>
        ))}
      </div>

      <div className="overflow-hidden rounded-xl border border-slate-800 bg-[#0d1117] lg:col-span-3">
        <div className="flex items-center justify-between border-b border-slate-800 bg-[#111827] px-4 py-2 font-mono text-xs text-slate-300">
          <span>{activeFile.path}</span>
          <span className="text-slate-500">{activeFile.language}</span>
        </div>
        <div className="max-h-[480px] overflow-auto font-mono text-xs leading-5">
          {activeFile.lines.map((line, i) => {
            const rowStyle =
              line.type === "addition"
                ? "bg-emerald-500/12 text-emerald-200"
                : line.type === "deletion"
                  ? "bg-rose-500/12 text-rose-200"
                  : line.type === "hunk"
                    ? "bg-indigo-500/12 text-indigo-300"
                    : "text-slate-300";
            const prefix =
              line.type === "addition"
                ? "+"
                : line.type === "deletion"
                  ? "-"
                  : line.type === "hunk"
                    ? ""
                    : " ";

            return (
              <div key={i} className={`flex px-3 py-0.5 ${rowStyle}`}>
                <span className="w-10 shrink-0 select-none text-right text-slate-600">
                  {line.old_line ?? ""}
                </span>
                <span className="w-10 shrink-0 select-none pr-3 text-right text-slate-600">
                  {line.new_line ?? ""}
                </span>
                <span className="whitespace-pre">
                  {prefix}
                  {line.content}
                </span>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
