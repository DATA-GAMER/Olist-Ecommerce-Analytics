# GitHub 交付说明

当前发布候选为 `v1.0.1-rc1`（AI `s14_1.0.3`）；历史版本 `v1.0.0` 与 `s14_1.0.2` 仅作为历史记录保留。本文件说明公开仓库范围、公开演示与完整研究版边界、白名单暂存流程和 CI 范围。

## 1. 公开仓库范围

公开仓库包含：

- 源码：`src/`、`backend/`、`app/`、`scripts/`、`tests/`、`sql/`
- 配置：`config/`、`.streamlit/config.toml`、`.github/workflows/ci.yml`
- 文档：`README.md`、`docs/`（公开文档与 `docs/screenshots/public_demo/`）
- 依赖：`requirements-*.txt`
- 公开演示资产：`artifacts/public_demo/`（9 个合成 CSV + `manifest.json`）
- 已审查的公开元数据：`artifacts/bi_platform/`、`artifacts/intelligent_analytics/`、`artifacts/business_strategy/`、`artifacts/customer_experience/run_manifest.json`、`artifacts/customer_repurchase_ml/release_manifest.json`，共 24 个文件
- 公开验证回执：`reports/11_customer_repurchase_ml_database_verification.json`、`reports/12_business_strategy_database_verification.json`、`reports/12_business_strategy_release_report.md`

不包含（私有）：

- `data/raw/`、`data/output/` 及真实 Olist 研究数据
- `reports/15_project_final_report.md` 及其他私有研究报告、历史 ZIP
- `docs/portfolio.md`
- 私有知识索引 `artifacts/intelligent_analytics/knowledge_index/`
- 模型权重、缓存、日志、备份、数据库文件和数据库凭证
- 未公开的研究与验收脚本

**受控状态以 `git ls-files` 为准。** `reports/15_project_final_report.md` 不在版本控制中；请用以下命令核验（应无输出），不能依据本地文件是否存在判断：

```powershell
git ls-files -- reports/15_project_final_report.md
```

## 2. 公开演示与完整研究版

### 公开演示

- 数据来源：`artifacts/public_demo/data/raw/` 的 9 个合成 CSV，seed `20261130`。
- 首次运行前，将合成 CSV 复制到 `data/raw/`：

```powershell
New-Item -ItemType Directory -Force data\raw | Out-Null
Copy-Item artifacts\public_demo\data\raw\*.csv data\raw\ -Force
```

- 设置 `OLIST_PUBLIC_DEMO=1`、`OLIST_BI_DATA_SOURCE=FROZEN_DEMO`、`OLIST_AI_ENABLE_MODEL=0`、`OLIST_AI_SQL_MODE=DISABLED`。
- `data/output/` 不是公开演示的必需目录；不支持的页面返回 `REQUIRED_ASSET_MISSING`。
- 私有知识索引不是公开演示的必备资产；确定性工具问答可用，知识检索引用不可用。

### 完整研究版

- 使用 `data/output/` 等私有冻结研究资产、私有知识索引、模型权重和本地研究环境。
- 依赖：`requirements-lock.txt` + `requirements-research.txt`；可选本地模型：`requirements-models.txt`。
- 完整研究版不在公开仓库中分发。

## 3. 白名单暂存流程

**严禁使用 `git add` 后接整个目录或通配符。** 当前工作区可能有本地私有研究/验收文件；它们通过 `.git/info/exclude` 精确排除，不属于公开提交。

提交前检查：

```powershell
git status --short --untracked-files=all
git ls-files --others --exclude-standard
git diff --name-only
git ls-files -- reports/15_project_final_report.md
```

- `git ls-files --others --exclude-standard` 只应显示已审核的公开新文件（例如 `requirements-research.txt`、`requirements-models.txt`）。
- `git diff --name-only` 显示本次修改的已跟踪公开文件。

仅暂存明确审核的路径。本次整改的示例：

```powershell
git add -- README.md docs/github_delivery.md docs/intelligent_analytics_user_guide.md docs/bi_platform_user_guide.md .github/workflows/ci.yml requirements-research.txt requirements-models.txt
```

如只提交其中一部分，请按实际审核结果调整路径；不要使用目录通配符。

暂存后核验：

```powershell
git diff --cached --name-only
git diff --cached --check
git status --short
git fetch origin
git status -sb
git log -1 --oneline
```

- `git diff --cached --check` 必须无输出。
- `git status -sb` 用于确认本地 `main` 与 `origin/main` 的关系。
- 不得在未审核的情况下 commit 或 push；是否提交、推送和发布由维护者确认。

## 4. CI

GitHub Actions 使用 `requirements-ci.txt`，运行不依赖本机 MySQL、模型权重、浏览器或 `data/raw` 的确定性测试：

- 5 个 AI 测试文件；
- 7 个公开确定性回归测试文件；
- 合计 12 个文件、140 个测试（本地 CI 等价运行验证）。

未纳入公开 CI 的测试及原因：

- `tests/test_bi_overview_ui.py`：需要 Streamlit UI。
- `tests/test_bi_platform.py`：需要 BI app 与冻结资产。
- `tests/test_business_strategy.py`：需要私有策略研究资产。
- `tests/run_business_strategy_fixture.py`：需要隔离 MySQL。
- `tests/test_bi_queries.py`、`tests/test_bi_decisions.py`：未跟踪私有研究测试，含真实研究指标。

完整 MySQL、模型、浏览器和 Windows 启动脚本验收在本地按 README 与用户指南执行。

## 5. 安全

- 公开演示仅使用合成数据，不得表述为真实 Olist 研究结果。
- 不提交密码、API Key、私钥、数据库文件、模型权重、私有知识索引或历史 ZIP。
- 历史 v1.0.0 ZIP 含旧导入凭证，必须限制访问并留作私有核验。
