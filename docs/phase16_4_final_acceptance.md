# Phase 16.4 最终验收与公开发布说明

2026 年 11 月 30 日。

候选版本：`v1.0.1-rc1`

历史项目版本：`v1.0.0`

历史 AI 版本：`s14_1.0.2`

当前 AI 修订版本：`s14_1.0.3`

版本唯一来源：`config/phase16_4_version.json`

业务状态：`OFFLINE_DECISION_SUPPORT_ONLY`

## 1. 系统架构

项目由四部分组成：

1. 历史 Olist 数据治理与 MySQL 数据仓库。
2. Phase 04–12 的冻结经营分析、机器学习、策略与实验研究。
3. FastAPI BI 服务与 Streamlit 14 页经营决策界面。
4. 受约束 AI 分析服务：类型化 BI 工具、只读受限 SQL、冻结知识检索、可选本地 LLM。

正式数据库路径只用于私有研究工作区。公开演示使用同一应用与 API，但只加载固定种子的合成数据。

## 2. 完整研究版与公开演示版

| 项目 | 完整研究版 | 公开演示版 |
|---|---|---|
| 真实冻结数据 | 全部 74 个数据集 | 不包含 |
| 原始客户数据 | 私有数据仓库/受控文件 | 不包含 |
| 正式 MySQL | 只读账户 | 不使用 |
| 历史 ZIP | 私有保留 | 不包含 |
| 模型权重 | 私有模型目录 | 不包含 |
| BI 页面 | 14 页 | 经营总览、销售查询、治理 |
| AI | ModelOff / 本地 LLM / 受限 SQL | ModelOff 确定性问答 |
| 数据性质 | 历史观察与冻结研究 | 合成演示 |

公开演示的合成 GMV、订单、评分等数字不代表真实 Olist 历史结果。公开演示不能替代完整研究版验收。

## 3. 安装与运行

### Python

- 推荐 Python 3.13.5。
- 依赖锁定见 `requirements-lock.txt`、`requirements-bi.txt`、`requirements-ai.txt`、`requirements-ci.txt`。
- 脚本解析优先级：显式 `-Python`、`OLIST_PYTHON`、PATH 中的 `python.exe`。

```powershell
$python = (Get-Command python.exe -CommandType Application).Source
& $python -m pip install -r requirements-lock.txt
```

### 完整研究版

在私有研究工作区配置正式只读账户后：

```powershell
$env:OLIST_BI_DATA_SOURCE = 'MYSQL'
$env:OLIST_BI_MYSQL_USER = 'olist_bi_reader'
$env:OLIST_BI_MYSQL_PASSWORD = '<从本机密钥存储读取>'
.\scripts\start_dashboard.ps1 -DataSource MYSQL
```

正式 MySQL 权限迁移见 `reports/phase16_4/database_permission_migration.md`。不要使用数据库级 `SELECT` 绕过应用校验。

### 公开演示版

```powershell
$env:OLIST_PUBLIC_DEMO = '1'
$env:OLIST_BI_DATA_SOURCE = 'FROZEN_DEMO'
$env:OLIST_AI_SQL_MODE = 'DISABLED'
$env:OLIST_AI_ENABLE_MODEL = '0'
.\scripts\start_dashboard.ps1 -DataSource FROZEN_DEMO
```

公开演示资产由以下脚本生成：

```powershell
& $python scripts/build_public_demo_assets.py
& $python scripts/build_public_demo_copy.py
```

## 4. 本阶段修复

- 客户完整标识导出请求现在返回 `UNSAFE_REQUEST` / `refused`，不调用数据工具、不执行 SQL、不进入知识回退。
- 缺失冻结资产返回 HTTP 503 结构化错误：`REQUIRED_ASSET_MISSING`，并区分损坏和不可读。
- 公开演示资产使用固定种子合成数据，带 SHA256 和数据性质标记。
- 74 个冻结数据集已登记依赖、敏感性、分发许可和公开可用性。
- 新增发布候选版本登记，不覆盖历史 v1.0.0 / s14_1.0.2 记录。

## 5. 验收结果

| 项目 | 结果 |
|---|---|
| 客户标识拒答 | PASS |
| 缺失资产异常处理 | PASS |
| 公开资产安全 | PASS |
| 公开演示直接验证 | PASS_WITH_EXTERNAL_DEPENDENCY_BLOCK |
| BI API | 50 个操作 |
| AI API | 13 个新增操作 |
| 非 socket 自动化测试 | 118 PASS |
| TestClient/AppTest | 44 项 EXTERNAL_DEPENDENCY_BLOCKED |
| 完整研究数据 | BLOCKED |
| 正式 MySQL | NOT_RUN |
| GitHub 发布 | NOT_RUN |

公开候选当前为 `CONDITIONAL_NOT_READY`，因为宿主套接字策略阻止了公开演示服务和浏览器启动，且完整研究数据仍不可读。

## 6. 当前限制

1. 宿主拒绝本地 socket（WinError 10013），无法在当前会话启动 API/UI 或运行 TestClient。
2. PyPI 安装被网络策略阻止；依赖验证复用 Phase 16.3 环境。
3. 原项目 `data/output` 业务 CSV 未进入独立副本，74 个完整研究数据集无法复验。
4. 正式 MySQL 无凭证，未执行授权迁移。
5. 历史 ZIP 旧凭证轮换需要用户确认。

## 7. 保留的研究结论

- 完整系统历史锁定测试 72/160。
- 共同 139 道任务中，确定性系统与 LLM 辅助系统均正确 64 道。
- LLM 主要扩展部分知识任务覆盖。
- 自由 SQL 生成能力未通过生产安全策略。
- 新 47 道安全题首次仅 15 道拦截，修复后 47/47 属于回归测试。
- 当前系统是受约束 LLM 辅助分析，不是通用自主 Agent。

## 8. 下一步

Phase 16.5 GitHub 正式交付前，需要用户完成：

1. 在可读完整冻结数据的会话中重跑 74 数据集和 14 页。
2. 在允许本地 socket 的 PowerShell/桌面会话中启动公开演示并保存截图。
3. 在可联网环境安装锁定依赖。
4. 执行 BI 权限迁移与正式 MySQL `verify_phase15_mysql.ps1`。
5. 确认历史凭证轮换。

在上述项目完成前，不进行 GitHub 推送或公开发布。
