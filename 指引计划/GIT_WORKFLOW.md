# GIT_WORKFLOW.md — Git 工作流规范

> 目的:让每次提交可追溯、可回退、可审计。个人项目也按此规范,养成专业习惯。
> 项目实际已在用 Conventional Commits(git log 可见),本文件将其成文化。

---

## 一、Commit 规范(Conventional Commits)

格式:`type(scope): 描述` — type 小写,scope 可省略,描述用中文、动词开头、< 50 字。

| type | 用途 | 例子 |
|------|------|------|
| `feat` | 新功能/新里程碑 | `feat(M2): 第一批量价因子IC检验+5分位回测(长窗口)` |
| `fix` | 修 bug | `fix(v6): 修复 PaperLedger 持久化失败` |
| `docs` | 文档/注释 | `docs(v7): 方法论调整报告更新 — 路线C确立为主路线` |
| `config` | 配置文件 | `config(M2): factor_config.yaml v1.0 确认版` |
| `chore` | 维护/杂项(清理、依赖、重命名) | `chore: 项目清理` |
| `data` | 数据文件更新(CSV/parquet 增量) | `data: 更新 8 指数日线至 2026-08-05` |
| `test` | 测试相关 | `test(M2): 敏感性测试框架验收` |

### scope 惯例
- 主线里程碑:`M1` / `M2` / `M3` / `M4`
- 系统版本:`v6` / `v7`
- 无 scope:跨模块或纯整理

### 描述要求
- 动词开头(feat/fix/docs…已含,描述里用"更新/新增/修复/重构")
- 一行放不下 → 换行加 bullet,每个 bullet 一行:
  ```
  feat(M2): AI相关度标签 — 130只软件开发成分股三档(LLM专家初判,需人工抽检)

  - 高相关 10 只 / 中 33 / 低 87
  - 数据源:LLM 专家判断,待人工抽检 5 只
  ```

## 二、提交粒度

- **一个逻辑变更 = 一次提交**。不要把"修 bug + 加功能 + 改文档"混在一起。
- 可参考的分组:代码功能 / 数据更新 / 文档 / 配置 / 运行产物,各自独立 commit。
- 提交前 `git status` 确认无意外文件;`git diff --stat` 复核范围。

## 三、运行产物如何处理(每日流水线)

v6 每日 cron 会产生三类产物,按规则提交:

| 产物 | 示例 | 处理 |
|------|------|------|
| 账本状态 | `v6/ledger/ledger_state.json` | 定期随批次提交(见下) |
| 每日报告 | `v6/reports/daily_*.json` | 定期随批次提交(见下) |
| 指数日线 | `数据/*.csv` | 定期随批次提交(见下) |

**不建议每次 cron 都提交**(刷屏)。建议:每周/每里程碑收口时一次性 `data:` 提交,描述里写日期区间。
gitignore 已排除的产物(`v6/logs/`、`v6/cache/model_weights/`、`archive/`)永不提交。

## 四、版本号与 CHANGELOG 联动

- 语义化版本 `vX.Y.Z`:X 重大方向 / Y 功能 / Z 修复。
- **每次提交前检查**:该变更是否值得进 CHANGELOG?值得 → 先更新 `指引计划/CHANGELOG.md` 再提交。
- CHANGELOG 模板(每个版本条目):
  ```
  ### vX.Y.Z 变更
  - **type**: 一句话描述(验收指标/数据结论放进来)
  ```
- 主线里程碑(如 M2 完成)同时更新 `TASKS.md` 勾选状态。

## 五、分支策略

- **个人研究项目:master 直推即可**,不需要 feature 分支(单人多机器,历史线性最清晰)。
- 例外:大规模重构(如 v7 新系统)可开 `v7-wip` 分支,合回时 `--no-ff` 保留分叉点。
- 永远不 `git push --force` 到共享/备份远端(如有);本地 rebase 前先确认无风险。

## 六、提交前检查清单

```
□ git status          — 无意外/无关文件
□ git diff --stat     — 变更范围符合预期
□ CHANGELOG.md        — 需要时已更新
□ TASKS.md            — 里程碑任务勾选状态正确
□ 密钥/路径            — 无 SendKey 等硬编码;cron 路径为 ~/Projects/Quant
□ 大文件               — parquet/csv 增量是否该提交(数据文件确认体积)
```

## 七、坏提交处理

- **提交后发现缺文件/漏改**:不修改历史,直接补一个 `fix:` 或 `chore:` 提交。
- **提交进错误分支/内容混乱**:个人本地仓库可 `git reset --soft HEAD~1` 撤销提交但保留改动,重新分组。
- **已推送的远端**:用新的修复提交覆盖,不 rewrite 历史。

## 八、参考

- `git log --oneline` — 查看历史(现有提交全部符合本规范)
- `git status` / `git diff --stat` — 日常复核
- Reasonix 会话中由 AI 协作者执行提交时,同样遵守本规范(见 `AGENTS.md` 协作流程)
