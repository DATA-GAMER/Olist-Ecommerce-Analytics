# Olist 电商分析与决策支持平台

一个面向电子商务运营的、以证据为基础的分析与决策支持平台，包含 14 个页面的商业智能（BI）应用和本地人工智能（AI）助手。公开演示版本仅使用**合成数据**，支持可复现的本地离线运行与项目评审。

> **当前发布候选版本：** `v1.0.1-rc1`
> **AI 应用版本：** `s14_1.0.3`
> **历史版本：** 项目 `v1.0.0` · AI `s14_1.0.2`
> 版本信息唯一来源：[`config/phase16_4_version.json`](config/phase16_4_version.json)

---

## 1. 项目概述

本项目构建了一套端到端的电子商务分析与决策支持系统，涵盖数据质量管理、数据仓库建模、客户与商家经营分析、物流履约与客户体验研究、机器学习、经营策略与实验设计，以及基于 Streamlit 的 BI 可视化平台和受约束的本地大语言模型助手。

项目仓库严格区分两个版本：

| 版本 | 数据来源 | 主要用途 |
|---|---|---|
| **公开演示版（Public Demo）** | `artifacts/public_demo/` 中的 9 个固定随机种子合成 CSV 文件 | 项目展示、代码评审与可复现演示 |
| **完整研究版（Full Research Version）** | 基于 Olist 数据开展的私有研究资产 | 本地研究分析与正式验收，不对外公开 |

公开仓库不包含真实客户记录、真实订单记录、私有研究报告、数据库凭证、模型权重或历史发布 ZIP 文件。

真实研究数据、真实客户及订单记录、私有研究报告均不属于本公开仓库的发布范围。

## 2. 核心功能

- **数据质量与数据仓库：** 数据质量检查，以及基于 MySQL 8 的订单、商品、支付、评价、商家、产品和物流数据仓库建模。
- **客户行为分析：** RFM 分析、客户留存、复购分析、队列分析及生存分析。
- **商家与商品分析：** 商家经营表现、商品类别、物流履约及客户体验分析。
- **机器学习：** 物流风险预测和客户复购倾向分析的冻结版本评估。
- **经营策略分析：** 经营策略模拟、资源优化、实验样本量及统计功效分析。
- **BI 可视化平台：** 基于 Streamlit 的 14 个分析页面，提供稳定的 FastAPI 接口契约（50 项 BI 操作）。
- **AI 智能分析助手：** 支持意图识别、本地知识索引、工具调用、证据 ID 和数值核验（13 项 AI 操作）。
- **受约束的 Text-to-SQL：** 基于 SQLGlot AST 策略、一次性执行计划、结果行数限制和隔离执行机制。
- **安全控制：** 对破坏性 SQL、任意数据表访问及客户身份标识查询进行安全拒绝。

## 3. 系统架构

```text
                         ┌─────────────────────────────┐
                         │          公开演示版          │
                         │     artifacts/public_demo   │
                         │       9 个合成 CSV 文件      │
                         │    固定随机种子及 SHA256 清单 │
                         └──────────────┬──────────────┘
                                        │
                                        │ 复制至 data/raw
                                        ▼
┌──────────────┐    HTTP     ┌──────────────────┐    只读访问    ┌──────────────┐
│   BI 前端    │────────────▶│    BI API        │──────────────▶│   本地数据   │
│  Streamlit   │             │  FastAPI（50项） │               │  CSV / MySQL │
└──────────────┘             └──────────────────┘               └──────────────┘
                                      ▲
                                      │ BI 工具调用
┌──────────────┐    HTTP     ┌──────────────────┐
│   AI 前端    │────────────▶│  AI API 独立层   │──▶ 本地知识索引
│  Streamlit   │             │ FastAPI（13项）  │──▶ 受约束 SQL 执行器
└──────────────┘             └──────────────────┘
```

系统遵循以下架构约束：

- **BI UI → BI API → 数据层：** BI 前端不直接连接数据库。
- **AI UI → AI API → BI API：** AI 工具通过 BI API 获取经营指标，不绕过 BI 接口直接使用 BI 数据库账户。
- **AI API → SQL 执行器：** 启用正式 SQL 功能时，仅允许通过专用只读 AI 账户和类型化执行计划进行受约束查询。

## 4. 技术栈

| 技术层 | 主要技术 |
|---|---|
| 开发语言与运行环境 | Python 3.13、PowerShell 7（Windows 10/11） |
| 数据处理 | pandas、NumPy、SciPy、statsmodels、scikit-learn |
| 数据仓库 | MySQL 8.0.36、SQLAlchemy、PyMySQL |
| BI 后端 | FastAPI、Uvicorn、Pydantic |
| BI 前端 | Streamlit、Plotly |
| AI 智能分析 | FastAPI、本地 Qwen 模型（可选）、BGE-M3 知识索引（可选）、BM25 / Dense / Hybrid 检索 |
| SQL 安全 | SQLGlot AST 策略、类型化执行计划、只读执行 |
| 自动化测试 | pytest、Playwright（Edge） |

## 5. 项目目录结构

```text
.
├─ app/                     Streamlit BI 与 AI 页面
├─ backend/                 FastAPI BI/AI 接口及业务服务
├─ src/                     数据分析、机器学习、策略及 AI 模块
├─ scripts/                 启动、验证及维护脚本
├─ sql/                     数据仓库与业务分析 SQL
├─ tests/                   公开测试子集
├─ config/                  版本登记及公开配置
├─ docs/                    API、用户指南及交付文档
├─ artifacts/public_demo/   已验证的合成演示数据及清单
├─ requirements-*.txt       固定版本的依赖配置
└─ README.md
```

以下内容仅保留在本地，不纳入 Git 公开仓库：

- `data/output/`
- `data/raw/`
- `models/`
- `.bi_deps/`
- `.bi_runtime/`
- 运行日志、历史 ZIP 文件及私有研究报告。

依赖分层：

- `requirements-lock.txt`：公开演示与基础应用
- `requirements-research.txt`：完整研究版额外依赖
- `requirements-models.txt`：可选本地模型运行时
- `requirements-ci.txt`：CI 确定性测试

## 6. 环境安装

### 6.1 环境要求

- Python 3.13
- PowerShell 7（或 PowerShell 5.1）
- MySQL 8（完整研究版本可选，公开演示版不强制要求）

### 6.2 安装依赖

进入项目根目录，执行：

```powershell
cd <project-root>
python -m pip install -r requirements-lock.txt
```

项目根据不同功能拆分了依赖文件：

| 文件 | 用途 |
|---|---|
| `requirements-bi.txt` | BI 接口、前端及数据处理依赖 |
| `requirements-ai.txt` | AI 助手及检索相关依赖 |
| `requirements-ci.txt` | 自动化测试与 CI 依赖 |
| `requirements-lock.txt` | 完整依赖版本锁定文件 |
| `requirements-research.txt` | 完整研究版额外依赖（非公开演示必需） |
| `requirements-models.txt` | 可选本地模型运行时（平台/CUDA 相关） |

不建议绕过网络或系统安全策略安装软件。如果当前计算机限制软件安装，请使用已经配置好依赖的 Python 环境。

安装模式：

- 公开演示 / 基础应用：`requirements-lock.txt`
- 完整研究版：`requirements-lock.txt` + `requirements-research.txt`
- 可选本地模型：`requirements-models.txt`（按匹配的 PyTorch 轮子索引安装；模型权重不随仓库分发）
- CI：`requirements-ci.txt`（仅确定性测试，不包含研究或可选模型依赖）

上述版本已在 CPython 3.13.5 / Windows 11 上核验；其他平台需自行确认兼容性。

## 7. 环境配置

公开演示版本通过环境变量配置：

```powershell
$env:OLIST_PUBLIC_DEMO = '1'
$env:OLIST_BI_DATA_SOURCE = 'FROZEN_DEMO'
$env:OLIST_AI_ENABLE_MODEL = '0'
$env:OLIST_AI_SQL_MODE = 'DISABLED'
```

参数说明：

| 环境变量 | 作用 |
|---|---|
| `OLIST_PUBLIC_DEMO` | 启用合成数据演示标识及公开演示边界 |
| `OLIST_BI_DATA_SOURCE` | 设置 BI 数据来源为固定演示模式 |
| `OLIST_AI_ENABLE_MODEL` | 设置为 `0`，关闭本地模型推理 |
| `OLIST_AI_SQL_MODE` | 设置为 `DISABLED`，关闭 SQL 执行 |

完整研究版本可选使用 `OLIST_BI_MYSQL_*` 和 `OLIST_AI_MYSQL_*` 环境变量配置数据库连接。

**禁止将密码、API Key 等敏感凭证提交至 GitHub。**

`.env`、`.streamlit/secrets.toml`、`*.pem`、`*.key` 以及数据库密码均通过 Git 忽略规则进行保护。

BI 和 AI API 的端口需要显式配置，且不能相同。

## 8. 快速启动

### 8.1 准备公开演示数据

公开演示版从 `data/raw/` 读取合成 CSV 文件。首次运行前，将已验证的公开演示数据复制至该目录：

```powershell
New-Item -ItemType Directory -Force data\raw | Out-Null

Copy-Item artifacts\public_demo\data\raw\*.csv data\raw\ -Force
```

`artifacts/public_demo/data/raw/` 是公开演示数据源；`data/raw/` 只是本地运行时副本。完整研究版的 `data/output/` 不在公开仓库中。

### 8.2 启动 BI 服务

```powershell
python -m scripts.dashboard_lifecycle start --data-source FROZEN_DEMO --api-port 8000 --ui-port 8501
```

### 8.3 启动 AI 服务

AI 服务启动时会先检查 BI API：

```powershell
python -m scripts.ai_dashboard start --source FROZEN_DEMO --sql-mode DISABLED --api-port 8014 --ui-port 8514 --bi-api-port 8000 --model-off
```

### 8.4 访问系统

| 服务 | 本地访问地址 |
|---|---|
| BI 可视化平台 | `http://127.0.0.1:8501` |
| AI 智能助手 | `http://127.0.0.1:8514/ai` |
| BI API 文档 | `http://127.0.0.1:8000/docs` |
| AI API 文档 | `http://127.0.0.1:8014/docs` |

### 8.5 停止服务

```powershell
python -m scripts.ai_dashboard stop --api-port 8014

python -m scripts.dashboard_lifecycle stop
```

启动器仅停止经过登记和验证、属于本项目的服务进程，不会随意终止其他 Python 或 Edge 进程。

## 9. BI 可视化分析平台

系统包含 14 个分析页面：

1. 经营总览（Overview）
2. 销售与订单分析（Sales and Orders）
3. 客户价值与 RFM 分析
4. 客户留存、复购与生存分析
5. 商品与品类分析
6. 商家经营分析
7. 物流履约分析
8. 客户满意度与文本分析
9. 物流机器学习分析
10. 客户复购机器学习分析
11. 经营策略模拟
12. 资源优化
13. A/B 实验工作台
14. 数据治理与监控

当前公开演示版支持：

- 经营总览
- 销售分析
- 数据治理
- AI 智能助手

其他依赖私有冻结研究资产的页面，在公开演示环境中会明确返回 `REQUIRED_ASSET_MISSING`，而不会使用虚构数据填充结果。

## 10. AI 智能分析助手

AI 助手在 **ModelOff（关闭模型）模式**下支持确定性分析流程：

- 自然语言意图识别与任务路由；
- 调用 BI 工具获取经营数据；
- 返回证据 ID 和数据来源版本；
- 对经营指标进行数值核验；
- BM25 / Hybrid 知识检索与引用（需要完整研究版私有知识索引，公开仓库不提供该索引）；
- 类型化 Text-to-SQL 计划验证（公开演示版默认关闭 SQL 执行）；
- 对危险 SQL 和客户身份标识查询进行安全拒绝。

本地模型属于可选组件，不是公开演示版的必要依赖，也不包含在 GitHub 仓库中。

在本地启用模型后，模型仅辅助执行受约束的排序、证据选择及执行计划确认任务；确定性安全检查仍然是最终判断依据。

## 11. 合成演示数据集

`artifacts/public_demo/` 包含以下公开演示资产：

- **9 个合成 CSV 文件**；
- **共 6,438 行数据**；
- 固定随机种子：**20261130**；
- `manifest.json`：记录每个文件的 SHA256、行数、字段列表及数据性质 `SYNTHETIC_DEMO`。

合成数据中的标识符采用固定哈希前缀生成，不复制真实客户、订单、商品或商家标识符。

### 数据验证

可以执行以下命令验证公开演示资产：

```powershell
python scripts/phase16_4_public_demo_validation.py --public-root <public-demo-root>
```

验证脚本具有安全限制：如果指定目录包含 `data/output` 研究 CSV 文件，则拒绝将其识别为公开演示数据目录，避免真实研究数据被误用为公开演示数据。

## 12. 自动化测试

### 12.1 本地测试

```powershell
$env:PYTHONPATH = "<project-root>/.bi_deps;<project-root>"

python -m pytest -q -ra tests
```

公开仓库包含经过筛选的测试子集，主要覆盖：

- API 接口契约；
- SQL 安全策略；
- 证据管理；
- 缺失资产处理；
- 本地服务安全。

完整研究版的其他验证测试及其锁定数据集仍保留在私有研究环境中，不属于公开仓库。

测试结果取决于运行环境中实际安装的可选依赖。

### 12.2 GitHub Actions

仓库通过 GitHub Actions 自动执行持续集成测试。

当向 `main` 分支推送代码或创建 Pull Request 时，自动触发 CI 工作流，使用 `requirements-ci.txt` 运行 13 个公开测试文件、145 个测试：

- 5 个 AI 测试文件；
- 8 个确定性公开回归测试文件（路径安全、SQL 权限、工具集成、标识拒答、缺失资产、本地服务安全、公开演示路径、Manifest 契约）。

未纳入公开 CI 的测试及原因：

- `tests/test_bi_overview_ui.py`：需要 Streamlit UI；
- `tests/test_bi_platform.py`：需要 BI app 与冻结资产；
- `tests/test_business_strategy.py`：需要私有策略研究资产；
- `tests/run_business_strategy_fixture.py`：需要隔离 MySQL；
- `tests/test_bi_queries.py`、`tests/test_bi_decisions.py`：未跟踪私有研究测试，含真实研究指标。

完整 MySQL、模型、浏览器和 Windows 启动脚本验收需在本地完成。

## 13. 安全与数据隐私

本项目在公开发布中遵循以下安全原则：

- 不公开真实客户、订单、商家或商品记录。
- 公开演示仅使用经过验证的合成数据资产。
- 不提交数据库密码、API Key、私钥或模型权重。
- `.env`、`secrets.toml`、`data/output/`、`data/raw/`、`models/`、`.bi_deps/`、`.bi_runtime/`、日志、备份和历史 ZIP 文件均通过 `.gitignore` 排除。
- 公开演示版本默认关闭 SQL 执行。
- 对危险 SQL 和客户身份标识查询实施安全拒绝。
- `reports/15_project_final_report.md` 和 `docs/portfolio.md` 属于完整研究版私有文档，不纳入公开发布范围。

## 14. 项目限制

当前公开演示版本存在以下明确限制：

1. 公开演示数据均为合成数据，不能将演示结果解释为真实 Olist 经营结果。
2. 公开仓库不包含私有 MySQL 数据仓库、真实研究数据、模型权重或历史发布归档。
3. 私有知识索引不包含在公开仓库中；确定性工具问答可以使用，但知识检索引用需要完整研究版本。
4. 公开演示仅支持经营总览、销售分析、数据治理和 AI ModelOff 助手，其他页面需要完整研究版资产。
5. Text-to-SQL 仅支持受约束的类型化执行计划，不支持任意 SQL 生成和执行。
6. 完整研究版本仍有 3 个 experience 数据集处于 `SCHEMA_CONTRACT_PENDING` 状态。
7. 本项目定位为离线决策支持系统，不属于生产自动化系统或交易系统。
8. 完整研究版额外依赖（`requirements-research.txt`）和可选模型依赖（`requirements-models.txt`）不包含在基础 lock/CI 中；上述版本仅在 Windows 11 / CPython 3.13.5 核验。

## 15. 后续开发计划

- 完成完整研究版本剩余 experience 数据集的 Schema 合同确认。
- 在不暴露私有研究指标的前提下，逐步扩展合成数据演示覆盖的 BI 页面。
- 完善项目打包和一键启动流程。
- 扩展 CI 自动化测试及文档检查。
- 持续完善受约束 SQL 执行和证据管理机制。

---

## 许可证与数据声明

原始 Olist 数据集属于公开电子商务数据集。本仓库公开演示部分使用合成数据，并非真实客户记录的复制品。

完整研究版属于独立的私有研究资产，不包含在本 GitHub 公开仓库中。
