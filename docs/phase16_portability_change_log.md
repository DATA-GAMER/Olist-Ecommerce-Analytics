# Phase 16.1 可移植性与源码安全改造

> 历史阶段记录（`v1.0.0` / `s14_1.0.2`）。当前发布候选为 `v1.0.1-rc1`（AI `s14_1.0.3`）；版本唯一来源：`config/phase16_4_version.json`。

2026 年 11 月 29 日完成源码改造和本地回归。项目版本为 `v1.0.0`，AI 应用版本为 `s14_1.0.2`。正式 MySQL 当次复验为 `NOT_RUN`。Phase 15 的正式 SQL 22/22、聊天 9/9 和 Phase 14B 的 S8 锁定集 72/160 属于历史记录。

## 变更文件

| 文件 | 变更和原因 |
|---|---|
| `scripts/start_ai_dashboard.ps1` | 从脚本位置确定项目目录，使用共享 Python 解析器启动 AI 服务。 |
| `scripts/start_dashboard.ps1` | 使用同一解析器和项目目录启动 BI 服务，保留数据模式、端口参数和退出码。 |
| `scripts/stop_ai_dashboard.ps1` | 使用解析后的解释器停止相应端口登记的 AI 服务。 |
| `scripts/stop_dashboard.ps1` | 使用解析后的解释器停止当前项目登记的 BI 服务。 |
| `scripts/verify_dashboard.ps1` | 使用统一的解释器校验服务版本、运行验收和可选浏览器测试。 |
| `scripts/verify_phase15_mysql.ps1` | 按脚本位置设置默认项目目录，向启动和停止脚本传递同一解释器，将两项核验写入独立运行目录。 |
| `scripts/verify_ai_mysql_formal.py` | 增加端口和输出目录参数，使正式 SQL 验收与聊天验收指向相同服务，复验可生成独立回执。 |
| `src/01_check_data.py` | 根据脚本本身位置定位项目根目录，保留原始数据和报告相对位置。 |
| `src/02_load_mysql.py` | 从专用环境变量读取凭证，使用 SQLAlchemy `URL.create` 处理特殊字符。显式确认覆盖后才会连接。连接异常日志只记录错误类型。 |
| `src/08_logistics_report.py`、`src/09_ml_report.py`、`src/10_review_report.py`、`src/11_repurchase_report.py`、`src/12_strategy_reporting.py` | 更新未来生成报告中的运行示例。 |
| `src/publish_customer_repurchase_ml.py` | 更新未来生成发布报告里的 PowerShell 示例，使用项目解析器。 |
| `src/10_review_embeddings.py`、`src/intelligent_analytics/llm_runtime.py`、`src/intelligent_analytics/knowledge.py` | 默认从项目的 `models/` 定位权重，保留目录或模型环境变量。把 README 和 BI 指南的冻结引用解析至精确匹配的本地快照。 |
| `src/intelligent_analytics/intent.py` | 使现有本地文件路径识别兼容不同盘符和 Windows 路径分隔符，保持既有安全边界。 |
| `src/intelligent_analytics/engine.py` | 引用冻结文档时标明实际快照来源。 |
| `backend/governance.py`、`backend/main.py`、`config/phase16_source_fingerprints.json` | 对 9 个已审核的迁移源码，检查当前源码哈希和原有归档成员哈希。治理接口单独报告当前文件与历史快照的覆盖范围。 |
| `artifacts/bi_platform/release_archive/s16_1.0.0/docs/bi_platform_user_guide.md` | 保存 BI 指南与冻结索引所记录哈希一致的原件，供旧知识引用解析。 |
| `tests/test_import_mysql_safety.py` | 回归覆盖确认、凭证缺失、专用账户隔离、特殊字符和日志脱敏。 |
| `README.md`、`docs/bi_platform_user_guide.md`、`docs/github_delivery.md`、`docs/intelligent_analytics_user_guide.md` | 迁移安装、启动、停止、验收和账户配置示例，注明私有资产与公开候选范围。 |
| `.gitignore` | 使公开演示目录例外在最后一条归档排除规则之后生效，并保留其内部文件级安全规则。增加项目虚拟环境排除。 |
| `reports/phase16_source_path_review.txt` | 对阶段内路径调查中重复出现的旧凭证进行了脱敏。 |

使用现有 `Resolve-ProjectPython -RequestedPython`，优先级依次为显式 `-Python`、`OLIST_PYTHON`、PATH 中的 `python.exe`。脚本解析器原件保持字节一致。改造前文件在 `reports/backups/phase16_*` 下保存，导入脚本和此阶段路径调查采用脱敏副本。冻结评测文件、数据库结构、指标计算、模型推理、检索排序和正式表延用既有版本。

## 路径和凭证审计

| 类别 | 审计结论 |
|---|---|
| 私有项目和解释器绝对路径 | 已从启动脚本、运行入口和操作指南移除。历史报告、归档、运行元数据及已有 `.bak_*` 副本中的路径按原样保留。 |
| 私有模型目录 | 已迁移默认值。外置权重使用 `OLIST_AI_MODEL_ROOT`、`OLIST_AI_BGE_PATH` 和 `OLIST_REVIEW_MODEL_ROOT`。 |
| 系统字体和测试路径 | Windows 字体候选和已安装字体回退为系统资源检测。安全测试中的虚构 Windows 路径、正则与 HTTPS 文档链接保留。 |
| MySQL 凭证 | 清除了导入源码中的旧固定账户和密码。用户名和密码必填，目标可通过 `OLIST_IMPORT_MYSQL_HOST`、`OLIST_IMPORT_MYSQL_PORT` 和 `OLIST_IMPORT_MYSQL_DATABASE` 指定。没有数据库导入或写入。 |
| 其余凭证匹配 | 扫描 170 个 Git 候选路径。61 项匹配分别归入运行配置、SQL 模板、隔离夹具、合成测试文本、系统字体或一般正则。未匹配到待发布的实际凭证、带账户信息的数据库 URI 或私钥。逐处分类记录只保存路径、行号和类别。 |
| 历史 ZIP | v1.0.0 私有 ZIP 仍含历史导入源码中的旧凭证，SHA-256 与冻结清单相符。保留原件用于本地核验，限制访问并排除公开交付。旧打包脚本采用独立归档规则。 |
| Git 忽略规则 | 已检查环境配置、Streamlit secrets、日志、备份、模型及数据、证书、私有报告与归档。总报告和公开演示目录可纳入公开候选，公开演示内的敏感扩展名仍被排除。 |

## 当次验证结果

| 检查 | 结果 |
|---|---|
| PowerShell 7.6.9 语法 | 7/7 通过。含六个入口和原有解析器。 |
| PowerShell 解释器和工作目录 | 显式传参覆盖环境变量、环境变量、有效 PATH、项目目录和外部目录均已验证。六个入口通过隔离调用测试，正式脚本验证了端口透传、解释器一致和退出码传播。 |
| Python 3.13.5 编译与导入 | 17/17 源文件编译，15/15 可导入模块通过。Phase 01 在迁移后的夹具路径和外部工作目录各实际执行一次。 |
| 自动化测试 | `tests/` 113 项通过，含 11 项导入器回归。导入器测试使用合成环境变量及 mock，无实际数据库连接。 |
| FastAPI 与 Streamlit | AI 冻结演示从项目外启动，HTTP 健康检查、GMV、拒答、知识问答通过。本次 AI API 与 UI 分别用时 1.882 秒和 1.271 秒，测试服务已关闭。 |
| BI 冻结演示验收 | 从 `docs/` 执行真实 `verify_dashboard.ps1`，25 项通过、2 项 MySQL 检查为 `NOT_RUN`。108 次基准请求，经营总览暖请求 P95 为 1.52 毫秒，整数规划 P95 为 34.16 毫秒。临时 BI 服务已关闭。 |
| API 合同 | 50 个继承 BI 操作及 13 个 AI 操作通过，原接口和 Pydantic Schema 保持一致。 |
| 上游文件 | 当前路径 844 项精确匹配，含全部 9 个原始 CSV。另 9 项通过本次源码和历史原件双重哈希核验。Phase 13 历史归档 117/117 可核验。 |
| 知识及锁定评测 | 19 份知识源、4 个索引文件、475 条可引用证据均可核验。锁定 S0、S8 和配对记录与私有归档逐字节一致，2 项金标文件同时与清单规定的 JSON 载荷哈希一致。 |
| 正式 MySQL | `NOT_RUN`。本轮执行进程没有 BI 与 AI 的正式只读凭证。发布回执继续作为历史证据。 |

本地核验记录位于 `reports/phase16_runs/`，真实 BI 核验位于 `reports/bi_runs/s13_1.0.1/FROZEN_DEMO/20261129_202305_4889647/`。浏览器自动化本轮未运行。测试环境须允许 Windows 回环通信。系统 PATH 仅命中 Microsoft Store 别名时，使用已有的 Python 路径配置 `OLIST_PYTHON`。原解析器的 UTF-8 编码和本机执行策略限制了 Windows PowerShell 5.1 的直接运行，当次验证使用 PowerShell 7。

## 正式 MySQL 复验命令

在已配置 BI 和 AI 只读凭证的 PowerShell 7 会话中进入项目根目录。已设置有效 `OLIST_PYTHON` 或 PATH 时，可直接执行下列命令。

```powershell
.\scripts\verify_phase15_mysql.ps1
```

也可传入 `-Python` 指定解释器。脚本先重启登记的 AI 服务，再执行受限 SQL 与聊天对账，在 `reports/phase16_runs/mysql/<运行编号>/` 写入当次结果。运行后可使用 `.\scripts\stop_ai_dashboard.ps1` 停止该服务。完整历史文件核验需要本地私有归档。源码分发时按 GitHub 交付说明逐项检查公开候选。
