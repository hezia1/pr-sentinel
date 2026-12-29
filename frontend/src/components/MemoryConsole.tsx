import { useState, type FormEvent } from "react";
import { Brain, Plus, Search, Trash2 } from "lucide-react";
import { createMemory, deactivateMemory, recallMemories } from "../api/client";
import type { MemoryKind, MemoryRecallHit } from "../types/review";

interface MemoryConsoleProps {
  defaultRepo: string;
  apiKey: string;
}

export function MemoryConsole({ defaultRepo, apiKey }: MemoryConsoleProps) {
  const [repoName, setRepoName] = useState(defaultRepo || "pr-sentinel");
  const [queryText, setQueryText] = useState("breaking_change pricing auth");
  const [hits, setHits] = useState<MemoryRecallHit[]>([]);
  const [loading, setLoading] = useState(false);
  const [feedback, setFeedback] = useState<string | null>(null);

  const [newKind, setNewKind] = useState<MemoryKind>("false_positive");
  const [newFile, setNewFile] = useState("");
  const [newSymbol, setNewSymbol] = useState("");
  const [newCategory, setNewCategory] = useState("breaking_change");
  const [newContent, setNewContent] = useState("");

  async function handleRecall(e: FormEvent) {
    e.preventDefault();
    setLoading(true);
    setFeedback(null);
    try {
      const res = await recallMemories(
        {
          repo_full_name: repoName.trim(),
          query_text: queryText.trim(),
          top_k: 10,
          min_similarity: 0.05,
        },
        apiKey,
      );
      setHits(res.hits);
      setFeedback(`从 pgvector 召回 ${res.total} 条相关记忆。`);
    } catch (err) {
      setFeedback(
        `召回失败：${err instanceof Error ? err.message : String(err)}`,
      );
    } finally {
      setLoading(false);
    }
  }

  async function handleAdd(e: FormEvent) {
    e.preventDefault();
    if (!newContent.trim()) return;
    setLoading(true);
    setFeedback(null);
    try {
      const created = await createMemory(
        {
          repo_full_name: repoName.trim(),
          memory_kind: newKind,
          file_pattern: newFile.trim(),
          symbol_name: newSymbol.trim(),
          category: newCategory.trim(),
          content: newContent.trim(),
          source_reviewer: "workbench-user",
        },
        apiKey,
      );
      setNewContent("");
      setFeedback(
        `已写入/合并长期记忆 ${created.id}（confirm_count=${created.confirm_count}）。`,
      );
    } catch (err) {
      setFeedback(
        `写入失败：${err instanceof Error ? err.message : String(err)}`,
      );
    } finally {
      setLoading(false);
    }
  }

  async function handleRevoke(memoryId: string) {
    try {
      await deactivateMemory(memoryId, apiKey);
      setHits((prev) => prev.filter((h) => h.entry.id !== memoryId));
      setFeedback(`已软删除记忆 ${memoryId}。`);
    } catch (err) {
      setFeedback(
        `撤销失败：${err instanceof Error ? err.message : String(err)}`,
      );
    }
  }

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
      <form
        onSubmit={(e) => void handleRecall(e)}
        className="space-y-3 rounded-xl border border-slate-800 bg-[#111827] p-4"
      >
        <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
          <Search className="h-4 w-4 text-cyan-400" />
          检索仓库长期记忆（pgvector）
        </h3>
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
          <input
            type="text"
            value={repoName}
            onChange={(e) => setRepoName(e.target.value)}
            placeholder="仓库名（repo_full_name）"
            className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 font-mono text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
          />
          <input
            type="text"
            value={queryText}
            onChange={(e) => setQueryText(e.target.value)}
            placeholder="查询文件 / 符号 / 风险描述"
            className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
          />
        </div>
        <button
          type="submit"
          disabled={loading}
          className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-cyan-500 disabled:opacity-50"
        >
          <Brain className="h-3.5 w-3.5" />
          语义召回
        </button>

        {feedback && <p className="text-xs text-cyan-300">{feedback}</p>}

        <div className="space-y-2 pt-1">
          {hits.map((hit) => (
            <div
              key={hit.entry.id}
              className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 text-xs"
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="rounded bg-cyan-500/15 px-1.5 py-0.5 font-mono text-[10px] text-cyan-300">
                    {hit.entry.memory_kind}
                  </span>
                  <span className="font-mono text-[11px] text-slate-400">
                    score={hit.effective_score.toFixed(2)} · confirm=
                    {hit.entry.confirm_count}
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => void handleRevoke(hit.entry.id)}
                  className="rounded p-1 text-slate-500 hover:bg-rose-500/15 hover:text-rose-300"
                  title="软删除此记忆"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
              <p className="mt-1.5 text-slate-200">{hit.entry.content}</p>
              <div className="mt-1 font-mono text-[10px] text-slate-500">
                file={hit.entry.file_pattern || "*"} · symbol=
                {hit.entry.symbol_name || "*"} · cat={hit.entry.category || "*"}
              </div>
            </div>
          ))}
        </div>
      </form>

      <form
        onSubmit={(e) => void handleAdd(e)}
        className="space-y-3 rounded-xl border border-slate-800 bg-[#111827] p-4"
      >
        <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
          <Plus className="h-4 w-4 text-emerald-400" />
          新增编码规范 / 误报抑制记忆
        </h3>
        <div className="grid grid-cols-2 gap-2">
          <select
            value={newKind}
            onChange={(e) => setNewKind(e.target.value as MemoryKind)}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100"
          >
            <option value="false_positive">false_positive（误报抑制）</option>
            <option value="coding_standard">coding_standard（团队规范）</option>
            <option value="past_risk_lesson">past_risk_lesson（历史教训）</option>
          </select>
          <input
            type="text"
            value={newCategory}
            onChange={(e) => setNewCategory(e.target.value)}
            placeholder="风险类别（如 breaking_change）"
            className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-slate-100"
          />
        </div>
        <div className="grid grid-cols-2 gap-2">
          <input
            type="text"
            value={newFile}
            onChange={(e) => setNewFile(e.target.value)}
            placeholder="文件模式（如 src/shop/*.py）"
            className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-slate-100"
          />
          <input
            type="text"
            value={newSymbol}
            onChange={(e) => setNewSymbol(e.target.value)}
            placeholder="符号名（如 calc_price）"
            className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-slate-100"
          />
        </div>
        <textarea
          rows={3}
          required
          value={newContent}
          onChange={(e) => setNewContent(e.target.value)}
          placeholder="填写规则或误报说明（相同指纹会自动原子合并并递增 confirm_count）..."
          className="w-full rounded-lg border border-slate-700 bg-slate-950 p-2.5 text-xs text-slate-100 focus:border-emerald-500 focus:outline-none"
        />
        <button
          type="submit"
          disabled={loading}
          className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
        >
          <Plus className="h-3.5 w-3.5" />
          持久化到 pgvector
        </button>
      </form>
    </div>
  );
}
