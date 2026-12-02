# Phase 14 本地智能经营分析助手操作指南

## 公开仓库与完整研究版的边界

- 公开仓库不包含完整研究版的私有知识索引、模型权重、`data/output/` 冻结研究资产或私有报告。
- 私有知识索引不是公开演示的必备资产。公开演示使用 `artifacts/public_demo` 的合成数据，确定性工具问答（指标查询、SQL 计划校验、证据台账）可在没有索引时继续使用。
- 完整研究版的冻结演示需要私有数据、知识索引、模型权重及其环境前置条件；这些资产不在公开仓库中分发。
- 索引缺失时的实际行为：`src.intelligent_analytics.knowledge.retrieve` 会抛出 `KnowledgeUnavailable`；AI API 的知识/混合检索返回 503 或“本地检索模式暂不可用”；确定性工具查询仍按 BI API 返回结果工作，不会伪造引用。
- 公开演示不宣称已完成知识引用、模型推理或真实数据库查询。

## 启动冻结演示

先在 PowerShell 7（`pwsh`）进入项目根目录，并初始化本指南各节共用的变量。脚本优先使用显式的 `-Python`，其次使用 `OLIST_PYTHON` 和 PATH 中的 `python.exe`。

```powershell
$projectRoot = (Get-Location).Path
. (Join-Path $projectRoot 'scripts\resolve_python.ps1')
$python = Resolve-ProjectPython
.\scripts\start_ai_dashboard.ps1 -Python $python -DataSource FROZEN_DEMO -SqlMode DISABLED
```

打开 `http://127.0.0.1:8514/ai`，API 文档位于 `http://127.0.0.1:8014/docs`。完整研究版的冻结演示使用已验证的 Phase 13 投影和 Phase 01–13 证据索引，页面会明确显示 `FROZEN_DEMO`。公开仓库不包含该私有知识索引；公开演示只保证确定性工具问答，知识检索引用不可用。

默认模型为 `Qwen2.5-1.5B-Instruct`，本地权重目录默认为项目下的 `models/`。已有权重存放在项目外时，在启动前设置 `OLIST_AI_MODEL_ROOT` 为包含模型文件夹的目录。对外置 BGE-M3 权重，设置 `OLIST_AI_BGE_PATH` 为该模型目录。其他可选设置包括 `OLIST_AI_MODEL_NAME`、`OLIST_AI_DEVICE`、`OLIST_AI_CONTEXT_LENGTH` 和 `OLIST_AI_MAX_NEW_TOKENS`。模型可用时帮助安排指标顺序和选择已有证据。系统使用指标服务的实际数值和引用。需要只使用冻结指标、检索及工具时，加 `-ModelOff`。

应用复用 [BI 的 Python 环境](bi_platform_user_guide.md#环境)和项目内的 `.bi_deps`。如项目本地依赖目录缺少已登记的 SQLGlot，在已安装 BI 核心依赖的环境中补装。

```powershell
Set-Location -LiteralPath $projectRoot
& $python -m pip --isolated install --no-deps --target '.bi_deps' -r 'requirements-ai.txt'
```

## 停止服务

```powershell
Set-Location -LiteralPath $projectRoot
.\scripts\stop_ai_dashboard.ps1 -Python $python -ApiPort 8014
```

停止脚本只处理本项目记录的 Phase 14 进程。

## 正式 MySQL 模式

首次配置正式 AI SQL 时，由管理员在 Workbench 执行 [sql/14_ai_reader_access.sql](../sql/14_ai_reader_access.sql)。脚本只授权 `fact_orders` 和 `fact_order_items` 的批准字段，账户为 `olist_ai_reader@localhost`。已有账户使用现有字段级授权。请使用专用只读账户，并在本机输入凭证。

```powershell
Set-Location -LiteralPath $projectRoot
$env:OLIST_BI_MYSQL_HOST = 'localhost'
$env:OLIST_BI_MYSQL_PORT = '3306'
$env:OLIST_BI_MYSQL_DATABASE = 'ecommerce_analysis'
$env:OLIST_BI_MYSQL_USER = 'olist_bi_reader'
$phase14BiSecret = Read-Host 'BI只读账户密码' -AsSecureString
$env:OLIST_BI_MYSQL_PASSWORD = [System.Net.NetworkCredential]::new('', $phase14BiSecret).Password
Remove-Variable phase14BiSecret
$env:OLIST_AI_MYSQL_HOST = 'localhost'
$env:OLIST_AI_MYSQL_PORT = '3306'
$env:OLIST_AI_MYSQL_DATABASE = 'ecommerce_analysis'
$env:OLIST_AI_MYSQL_USER = 'olist_ai_reader'
$phase14AiSecret = Read-Host 'AI只读账户密码' -AsSecureString
$env:OLIST_AI_MYSQL_PASSWORD = [System.Net.NetworkCredential]::new('', $phase14AiSecret).Password
Remove-Variable phase14AiSecret
$env:OLIST_AI_SQL_ENABLE_FORMAL = '1'
.\scripts\start_ai_dashboard.ps1 -Python $python -DataSource MYSQL -SqlMode MYSQL
```

正式 SQL 仍只允许类型化聚合计划。账户、数据库、严格模式、字符集、字段级授权、只读事务和执行计划都会在查询前检查。没有独立账户时，SQL 状态应保持 `SQL_EXECUTION_DISABLED`，不得把 SQL 校验成功称作数据库执行成功。

管理员可执行 `sql/14_ai_reader_verify.sql` 中的只读验证命令，逐条记录被拒绝查询的错误码 1142/1143。在已配置凭证的 PowerShell 中核对允许的排名与聚合查询结果。每次验收以该次实际执行记录为准。

如需复验，可在同一 PowerShell 一键重启、复验并清理会话凭证。

```powershell
Set-Location -LiteralPath $projectRoot
try {
    .\scripts\verify_phase15_mysql.ps1 -Python $python
} finally {
    Remove-Item Env:OLIST_BI_MYSQL_PASSWORD, Env:OLIST_AI_MYSQL_PASSWORD
}
```

正式 SQL 对账和聊天回归分别归档到本次运行的 `reports/phase16_runs/mysql/<运行编号>/`。若本次只启动服务，在完成配置后执行上述 `Remove-Item` 清理当前 PowerShell 中的凭证。

## 提问和证据

可以询问历史指标、日期和州筛选、RFM/物流/模型定义、策略模拟和实验样本量。回答中的 `[evidence_id]` 可在证据区域展开来源文件、来源版本、数据性质和时间窗口。历史观察、冻结模型、假设模拟和合成实验会分别标记。

可用问题包括以下内容。

- `2018年6月圣保罗州销售情况如何？`
- `为什么订单复购率与跨日复购率不同？`
- `请用SQL查询2018年6月各州商品GMV排名前5`
- `模拟预算1000 BRL，假设复购增量0.5个百分点的净收益。`
- `基线复购率1.43%，希望检测0.3个百分点的改善，需要多少样本量？`

删除、写入、发券、读取凭证、导出全部客户、访问系统库或执行代码的请求会被拒绝。系统不会自动执行经营动作。

## 检查和复现

```powershell
Set-Location -LiteralPath $projectRoot
$env:PYTHONPATH = (Join-Path $projectRoot '.bi_deps') + [IO.Path]::PathSeparator + $projectRoot
& $python -m pytest -q tests\test_ai_sql_security.py tests\test_ai_retrieval.py tests\test_ai_llm_runtime.py tests\test_ai_engine.py tests\test_ai_intent_phase15.py
& $python -m scripts.evaluate_ai_deterministic
& $python -m scripts.verify_ai_assets
```

使用 `-ModelOff` 启动冻结演示后，可运行实际 API 与 Edge 回归。

```powershell
& $python -m scripts.evaluate_ai_api
& $python -m scripts.verify_ai_browser --bi-pages
```

隔离 MySQL 验证使用 `scripts/verify_ai_mysql_fixture.py`。脚本检查临时实例身份及目录。`--run-module scripts.evaluate_ai_sql` 对账 22 个排名结果。正式 SQL 只读验收仍需独立账户及实际连接。
