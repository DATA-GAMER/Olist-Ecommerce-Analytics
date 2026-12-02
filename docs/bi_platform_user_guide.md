# Olist BI 本地操作指南

## 环境

当前应用版本为 `s13_1.0.1`。已验收的 Python 版本为 3.13.5。增量 Web 依赖安装到项目内的 `.bi_deps`。如该目录已能导入依赖，可以直接启动。先在 PowerShell 7（`pwsh`）进入项目根目录，再初始化后续示例共用的变量。

```powershell
$projectRoot = (Get-Location).Path
. (Join-Path $projectRoot 'scripts\resolve_python.ps1')
$python = Resolve-ProjectPython
& $python -B -m pip --isolated install --index-url https://pypi.org/simple --no-deps --target '.bi_deps' -r 'requirements-bi.txt'
& $python -B -m pip show streamlit plotly pandas scipy sqlalchemy pydantic httpx pymysql pytest psutil
```

已验收的核心环境包括 Streamlit 1.45.1、Plotly 5.24.1、Pandas 2.2.3、SciPy 1.15.3、SQLAlchemy 2.0.39、Pydantic 2.11.7、HTTPX 0.28.1、PyMySQL 1.2.0 和 pytest 8.3.4。请使用已安装核心依赖的环境运行 `--no-deps` 安装命令。浏览器验收使用本机 Edge。脚本按显式 `-Python`、`OLIST_PYTHON`、PATH 中的 `python.exe` 解析解释器。

## 公开演示与完整研究数据

- 公开演示仅使用 `artifacts/public_demo/data/raw/` 的 9 个合成 CSV；首次运行复制到 `data/raw/`：

```powershell
New-Item -ItemType Directory -Force data\raw | Out-Null
Copy-Item artifacts\public_demo\data\raw\*.csv data\raw\ -Force
```

- 公开演示设置 `OLIST_PUBLIC_DEMO=1`；`data/output/` 不是必需目录，不支持的页面返回 `REQUIRED_ASSET_MISSING`。
- 完整研究版使用 `data/output/` 等私有冻结资产，不在公开仓库中分发。
- 不得将 `artifacts/public_demo` 的合成数据描述为真实 Olist 研究结果。

## 运行冻结演示

```powershell
Set-Location -LiteralPath $projectRoot
.\scripts\start_dashboard.ps1 -Python $python -DataSource FROZEN_DEMO
.\scripts\verify_dashboard.ps1 -Python $python -DataSource FROZEN_DEMO -Browser
```

打开 [BI 平台](http://127.0.0.1:8501) 或 [API 交互文档](http://127.0.0.1:8000/docs)。使用左侧导航切换经营分析、冻结模型、决策工作台及治理。顶部显示当前模式及历史参考日期。总览与订单页使用选择器查询历史订单。RFM、留存、商家状态、严格履约、模型及策略研究使用各自的冻结窗口。页面的证据区提供来源及口径。

打开「销售与订单 → 订单明细」浏览分页。客户、商家和订单下钻使用完整标识，客户 ID 使用 `customer_unique_id`。明细 CSV 按本页导出。复购名单只供人工复核及随机试验，列表隐藏完整客户 ID。

在决策工作台输入参数后点击「计算情景」「运行优化」或「计算样本量与功效」。当前运行可导出 CSV、JSON 或 HTML。优化结果包含可行性、约束余量和最坏情景。实验可运行合成随机分组和 ITT 案例。通过 [OpenAPI 文档](http://127.0.0.1:8000/docs) 查看合法的实验 JSON 字段。上传数据会经过字段、入组、分组和重复检查。合成结果标记为 `SIMULATED_NOT_OBSERVED`，上传结果的因果有效性仍需核验真实实验执行。

## 配置 MySQL 正式只读账户

由具备授权权限的管理员在 MySQL Workbench 运行 [只读账户 SQL](../sql/13_bi_reader_access.sql)。脚本从服务器为 `olist_bi_reader@localhost` 生成随机密码，并逐张授权 61 张正式表的 `SELECT`。若账户已经存在，请先核对现有授权，由管理员单独处理密码轮换。账户凭证请留在用户本机。

在启动服务的同一个 PowerShell 中输入密码。进程环境变量会传给 FastAPI。Streamlit 进程通过本机 API 访问数据。

```powershell
Set-Location -LiteralPath $projectRoot
$env:OLIST_BI_MYSQL_HOST = 'localhost'
$env:OLIST_BI_MYSQL_PORT = '3306'
$env:OLIST_BI_MYSQL_DATABASE = 'ecommerce_analysis'
$env:OLIST_BI_MYSQL_USER = 'olist_bi_reader'
$biSecret = Read-Host '输入 BI 只读账户密码' -AsSecureString
$env:OLIST_BI_MYSQL_PASSWORD = [System.Net.NetworkCredential]::new('', $biSecret).Password
Remove-Variable biSecret

.\scripts\stop_dashboard.ps1 -Python $python
.\scripts\start_dashboard.ps1 -Python $python -DataSource MYSQL
.\scripts\verify_dashboard.ps1 -Python $python -DataSource MYSQL -Browser
Remove-Item Env:OLIST_BI_MYSQL_PASSWORD
```

系统状态页分别显示上次正式验收、当前连接及当前会话指纹状态。实际查询失败时，订单服务返回错误。明确标记来源的冻结研究仍可浏览。日常回归使用以上命令。需要进行一次新的正式库完整指纹审计时，才添加 `-DatabaseFingerprints`，或使用「数据治理与监控」中的单独审计操作。额外核对字段请访问 `/api/v1/system/schema?live=true`。

用户已完成 `s13_1.0.0` 正式库 27 项验收和 61 张表的实际指纹审计。每轮运行使用其报告记录的应用版本和数据模式。历史证据和 Phase 13B 的新运行分别存档。

通过 PowerShell 验收脚本运行时，输出目录为 `reports/bi_runs/<应用版本>/<数据模式>/<运行编号>/`。目录包含 API 逐请求、汇总和验证记录。添加 `-Browser` 后同时保存浏览器测量和实际截图。

[正式库历史验收](../reports/13_bi_platform_verification_mysql.csv) · [当前版本验收与性能](../reports/13_bi_platform_performance_optimization.md) · [最终验收清单](../reports/13_bi_platform_final_acceptance.csv)

## 停止、切换模式及端口

```powershell
Set-Location -LiteralPath $projectRoot
.\scripts\stop_dashboard.ps1 -Python $python
.\scripts\start_dashboard.ps1 -Python $python -DataSource FROZEN_DEMO -ApiPort 8002 -UiPort 8502
.\scripts\verify_dashboard.ps1 -Python $python -DataSource FROZEN_DEMO -ApiPort 8002 -UiPort 8502 -Browser
```

停止脚本按项目运行记录校对 PID、启动时间、命令和目录，再终止对应服务。日志位于 `reports/bi_runtime/`。端口冲突时请选择两个空闲的本机端口，并使用输出地址。

如果执行策略限制 `.ps1`，在项目根目录内按适用的组织应用策略直接调用 Python 入口。已配置 `OLIST_PYTHON` 时采用该路径，否则使用 PATH 中的解释器。

```powershell
$projectRoot = (Get-Location).Path
$python = $env:OLIST_PYTHON
if ([string]::IsNullOrWhiteSpace($python)) {
    $python = (Get-Command python.exe -CommandType Application -ErrorAction Stop).Source
}
& $python -B scripts/dashboard_lifecycle.py start --data-source FROZEN_DEMO --api-port 8000 --ui-port 8501
$env:PYTHONPATH = (Join-Path $projectRoot '.bi_deps') + [IO.Path]::PathSeparator + $projectRoot
$biRun = "reports/bi_runs/s13_1.0.1/FROZEN_DEMO/$([guid]::NewGuid().ToString('N'))"
& $python -X utf8 -B -m scripts.benchmark_dashboard --source FROZEN_DEMO --expected-version s13_1.0.1 --output-dir $biRun
& $python -X utf8 -B -m scripts.browser_benchmark_bi --source FROZEN_DEMO --expected-version s13_1.0.1 --output-dir $biRun --first-server-state already_running
& $python -B scripts/dashboard_lifecycle.py stop
```

## 常见问题

| 状态 | 处理方式 |
| --- | --- |
| API 无法连接 | 查看 `reports/bi_runtime/api.log`、端口和 Python 依赖。 |
| MySQL 连接失败 | 在同一 shell 中检查只读环境变量、账户授权、字符集及严格模式。 |
| 指纹不一致 | 根据数据质量接口列出的表名核对实际发布版本和回执。 |
| 过滤结果为空 | 核对收货州、订单日期、商品品类或标识。冻结模块采用独立窗口。 |
| 求解不可行或超时 | 检查最少分配、预算和容量约束，调整参数后重新提交。 |
| 浏览器验收无法启动 | 检查本机 Edge 是否可供 Playwright 使用，再运行相同验收命令。 |
