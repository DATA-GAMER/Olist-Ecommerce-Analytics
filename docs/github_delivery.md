# GitHub 交付说明

本项目准备为本地可运行、可复现的历史 `v1.0.0` 工程；当前发布候选为 `v1.0.1-rc1`（AI `s14_1.0.3`）。未经用户确认不会推送远程仓库或公开发布。

> 公开演示数据仅限 `artifacts/public_demo` 的合成 CSV。`reports/15_project_final_report.md` 是历史全研究版报告，包含真实 Olist 聚合指标，不属于公开演示数据；是否纳入公开仓库需按其研究数据边界单独确认。版本唯一来源：`config/phase16_4_version.json`。

## 仓库范围

纳入版本控制：

- `src/`、`backend/`、`app/`、`scripts/`、`tests/`
- `sql/`、`config/`、`docs/`
- 经审查的 `artifacts/public_demo/` 与 `reports/15_project_final_report.md`
- 依赖说明、CI、启动与验收脚本

默认排除：

- `data/raw/` 与 `data/output/`（约 389 MB）
- `.bi_deps/`、`.bi_runtime/`、模型权重、缓存、环境变量文件
- 其余本地研究工件、运行报告、历史备份和浏览器截图

原始 Olist 数据从公开数据集下载，按 `docs/data_dictionary.md` 校验后放入 `data/raw/`。冻结演示需要 `data/output/`，可从各阶段研究报告与脚本复现，或从受控归档恢复。

## 推荐提交步骤

在 PowerShell 进入项目根目录。先核对候选文件及忽略规则，再由维护者决定是否创建本地提交。

```powershell
$projectRoot = (Get-Location).Path
git -C $projectRoot status --short --untracked-files=all
git -C $projectRoot check-ignore -v -- .env .streamlit/secrets.toml data/raw/ artifacts/final_release/ reports/backups/
```

如从无 Git 元数据的源码目录开始，维护者可在该目录执行 `git init`。审查通过后，在本地依次执行。

```powershell
Set-Location -LiteralPath $projectRoot
git add .
git status
git commit -m "Olist analytics v1.0.1-rc1"
```

发布前逐个审查暂存文件和公开演示内容，确认其中没有密码、客户明细、模型权重或大体积数据。历史 v1.0.0 ZIP 含旧导入凭证，须限制访问并留作私有核验。历史打包脚本的归档范围独立于 Git 忽略规则，公开交付按本节审核候选文件。是否推送及仓库地址由用户确认。

## CI

GitHub Actions 使用 `requirements-ci.txt`，运行不依赖本机 MySQL、模型权重和 `data/raw` 的确定性测试。完整 MySQL、模型与浏览器验收在本机按 README 与用户指南执行。
