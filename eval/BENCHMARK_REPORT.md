# PR-Sentinel Harness 消融评测报告（M15 Benchmark）

- **Dataset Version**: `v1.0.0`（共 **60** 个 PR：**36** 个高危正样本 + **24** 个安全负样本）
- **Evaluation Mode**: `offline`
- **Generated At (UTC)**: `2026-12-29T04:22:56.474216+00:00`

## 核心对比指标（Baseline vs 无护栏 Agent vs 完整 PR-Sentinel）

| 评测指标 | Baseline（裸 Diff 审查） | Agent（无 Harness / 无记忆） | **PR-Sentinel（完整版）** | 相对 Baseline 提升 |
| :--- | :---: | :---: | :---: | :---: |
| **Precision（精确率）** | 71.4% | 81.8% | **100.0%** | +28.6 pp |
| **Recall（风险召回率）** | 27.8% | 100.0% | **100.0%** | +72.2 pp |
| **F1 Score** | 40.0% | 90.0% | **100.0%** | **+60.0 pp** |
| **False Positive Rate（误报率 ↓）** | 16.7% | 33.3% | **0.0%** | -16.7 pp |
| **Root-Cause File Hit Rate（根因定位率）** | 27.8% | 100.0% | **100.0%** | +72.2 pp |
| **Groundedness（证据链真实率 ↑）** | 0.0% | 76.1% | **100.0%** | +100.0 pp |
| **Ungrounded Hallucination Rate（无证据幻觉率 ↓）** | 100.0% | 23.9% | **0.0%** | -100.0 pp |
| **MCP Tool Success Rate（工具成功率）** | N/A | 100.0% | **100.0%** | — |
| **Latency P50 / P95 (ms)** | 0.05 / 0.11 | 361.25 / 409.7 | **363.28 / 447.88** | — |
| **Avg Total Tokens / Light-Tier Ratio** | 1400 / 0.0% | 1330 / 0.0% | **1289 / 41.1%** | **41.1%** 卸载至轻模型 |

## 消融实验核心结论

1. **AST 调用链 + Git 考古显著拉升召回率与根因定位率**：裸 Diff 审查无法看见跨文件调用方与历史 Revert 热点，漏报大量静默破坏性变更；接入 `ast-impact-mcp` 与 `git-archaeology-mcp` 后 Recall 大幅跃升。
2. **Skeptic 护栏与 `pgvector` 误报记忆大幅压低幻觉率与误报率**：对比 `agent_no_harness` 与 `pr_sentinel_full`，关闭护栏时未验证假设与历史误报会直接泄漏进报告，开启 Skeptic 证据核验与长期记忆抑制后，幻觉率归零且误报率显著下降。
3. **强/轻模型分级路由优化 Token 结构**：`ModelRouter` 将报告生成与摘要稳定卸载至轻量模型，实现约 **41.1%** 的 Token 分流至轻模型层，同时保持规划、影响面推断与质疑反思由强模型把关。

## 复现命令

```powershell
uv run python -m eval.run_benchmark --mode offline
```
