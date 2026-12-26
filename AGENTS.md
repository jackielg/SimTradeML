# AGENTS.md — SimTradeML

> 核验: 2026-12-11 | 权威范围: ML 框架仓库级唯一权威 | 保鲜规则: SimTradeLab/docs/Orca_五角色协作手册.md §13.11

> 批量删除 `log/png/csv/md` 前，必须按根目录 `PtradeProjects/AGENTS.md`「批量清理白名单与引用扫描」执行运行期引用扫描、非 git 运行/治理入口清点与引用完整性核对；本仓的 `AGENTS.md`、`CLAUDE.md`、`README*.md` 与 `docs/` 下的设计、约束文档永不按扩展名批量删除。

## 定位
ML 框架 v0.2.0，训练 XGBoost 预测模型，打包为 .ptp 文件部署到 SimTradeLab 和 PTrade 实盘。
从 SimTradeLab 读数据 → 训练模型 → 产出 .ptp 部署包。

## 关键命令
- 训练 MVP: `poetry run python examples/mvp_train.py`
- 训练 trends_up 模型: `poetry run python examples/trends_up_model.py`
- 验证 PTrade 部署: `poetry run python examples/validate_ptrade_deploy.py`
- 测试全部: `poetry run pytest`
- 按 marker 测试: `poetry run pytest -m unit`

## 核心架构
- `src/simtrademl/core/data/` — 数据源
  - `data_source.py` (DataSource ABC)
  - `data_sources/simtradelab_source.py` — 对接 SimTradeLab 数据
- `src/simtrademl/core/models/` — 模型打包
  - `package.py` (PTradeModelPackage) — .ptp = XGBoost + scaler + metadata
  - `predict()` / `save()` / `load()` / `summary()` — 部署包核心 API
- `src/simtrademl/core/utils/metrics.py` — 评估指标
  - IC, Rank IC, ICIR, quantile returns, direction accuracy
- `src/simtrademl/features/` — 特征工程
  - `registry.py` (FeatureRegistry) — 装饰器注册模式
  - `technical.py` — 32 个技术指标注册
- `examples/` — 训练/部署样例
  - `mvp_train.py` — 最小可运行训练
  - `trends_up_model.py` / `trends_up_model_v2.py` — trends_up 策略专用模型
  - `validate_ptrade_deploy.py` — PTrade 部署验证
  - `model_evolution_system.py` — 模型演进系统
  - `sample_stock_tracker.py` / `test_sample_stocks.py` — 样本股跟踪

## 规则

### 模型版本兼容
- XGBoost 版本：本框架 `>=1.7,<3.0`（`poetry.lock` 锁定 **1.7.4**）/ PTrade 生产 0.90（API 兼容）
- .ptp 文件格式包含模型 + scaler + 元数据，SimTradeLab 和 PTrade 通用
- 加载时检查 XGBoost 版本兼容性，必要时回退

### 特征注册
- FeatureRegistry 使用装饰器模式：`@registry.register("name")`
- 新增指标需在 `features/technical.py` 注册
- 注册名与 SimTradeLab 引用名保持一致（跨项目契约）

### 跨项目契约
- `SimTradeLabDataSource` 是 SimTradeLab 数据消费的官方入口
- .ptp 部署包格式由本仓库 `src/simtrademl/core/models/package.py` 定义（`PTradeModelPackage`）；SimTradeLab 侧无专用 loader（2026-12-11 实测），使用方按该 API 读取
- 训练样本股由 SimTradeLab 策略目录提供（如 `SimTradeLab/strategies/<name>/`）

### 评估标准
- 模型上线前必须验证 IC、Rank IC、ICIR、quantile returns
- direction accuracy 决定策略可不可用
- 模型退化（< 阈值）时通过 `model_evolution_system.py` 自动重训

## Out of Scope
- 🚫 永远不要推送到 upstream (kay-ou) 仓库


<!-- gitnexus:start -->
# GitNexus — Code Intelligence

This project is indexed by GitNexus as **SimTradeML**（统计数字随重建变化，以 `.gitnexus/meta.json` 现值为准）。

> Index stale? Run `node .gitnexus/run.cjs analyze --index-only` from the project root — it auto-selects an available runner. No `.gitnexus/run.cjs` yet? Bootstrap with `npx`, `bunx`, or `pnpm dlx` — e.g. `bunx gitnexus@latest analyze` (npm 11 npx crash; #1939).

## Always Do

- **MUST run impact before editing.** Use `impact({target: "symbolName", direction: "upstream"})` or `node .gitnexus/run.cjs impact "symbolName" --direction upstream --repo .`; report callers, processes, and risk. Never substitute grep for graph analysis.
- **MUST analyze graph changes before committing.** Use `detect_changes({scope: "all"})` (MCP) or `node .gitnexus/run.cjs detect-changes --scope all --repo .` (CLI fallback). `partial: true` or `truncated: true` is not a clean check — a zero means unseen, not unaffected; re-run it. For regression review: `detect_changes({scope: "compare", base_ref: "main"})` or `node .gitnexus/run.cjs detect-changes --scope compare --base-ref "main" --repo .`.
- MUST warn on HIGH/CRITICAL `risk` pre-edit; never use `riskSharedAxes` to waive a HIGH/CRITICAL `risk` warning. Compare File/symbol: MCP File omits axes; Graph-RAG expands File.
- **MUST treat `risk: UNKNOWN` as unresolved, not as low.** An empty caller set is not evidence the symbol is unused — it can also mean the callers are not resolvable by the index (plain-object property access, dynamic dispatch, cross-language calls). `impact` pairs `UNKNOWN` with a `riskNote` saying so. Confirm with a text search before treating the symbol as safe to change or delete; do not proceed on the strength of a zero.
- **MUST use `query({search_query: "concept"})` for concepts/flows, `context({name: "symbolName"})` for a named symbol, or `impact` for blast radius, on read-only callers, dependencies, imports, or execution flow.** Graph first; text search only for empty/`UNKNOWN`/literals.
- For security review, `explain({target: "fileOrSymbol"})` lists taint findings (source→sink flows; needs `analyze --pdg`).

## Never Do

- NEVER edit a function, class, or method before MCP/CLI impact analysis.
- NEVER ignore HIGH or CRITICAL risk warnings from impact analysis, and never read `UNKNOWN` as an all-clear — it means the walk could not answer, which is the one verdict that requires confirming by other means.
- NEVER rename symbols with find-and-replace — use `rename` which understands the call graph.
- NEVER commit before MCP/CLI graph change analysis.

## Resources

| Resource | Use for |
| --- | --- |
| `gitnexus://repo/SimTradeML/context` | Codebase overview, check index freshness |
| `gitnexus://repo/SimTradeML/clusters` | All functional areas |
| `gitnexus://repo/SimTradeML/processes` | All execution flows |
| `gitnexus://repo/SimTradeML/process/{name}` | Step-by-step execution trace |

## CLI

| Task | Read this skill file |
| --- | --- |
| Understand architecture / "How does X work?" | `.claude/skills/gitnexus-exploring/SKILL.md` |
| Blast radius / "What breaks if I change X?" | `.claude/skills/gitnexus-impact-analysis/SKILL.md` |
| Trace bugs / "Why is X failing?" | `.claude/skills/gitnexus-debugging/SKILL.md` |
| Rename / extract / split / refactor | `.claude/skills/gitnexus-refactoring/SKILL.md` |
| Tools, resources, schema reference | `.claude/skills/gitnexus-guide/SKILL.md` |
| Index, status, clean, wiki CLI commands | `.claude/skills/gitnexus-cli/SKILL.md` |

<!-- gitnexus:end -->
