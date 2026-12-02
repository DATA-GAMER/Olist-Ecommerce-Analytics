# Phase 16.2 安全加固与公开发布审计

> 历史阶段记录（`v1.0.0` / `s14_1.0.2`）。当前发布候选为 `v1.0.1-rc1`（AI `s14_1.0.3`）；版本唯一来源：`config/phase16_4_version.json`。

2026 年 11 月 29 日完成。项目版本保持 `v1.0.0`，AI 应用版本保持 `s14_1.0.2`。本阶段不增加业务功能，不改变业务分析逻辑，不改变 Phase 15 冻结结果。

## 1. 审计范围

| 范围 | 内容 |
|---|---|
| 历史发布包 | `artifacts/final_release/v1.0.0/olist_ecommerce_analytics_v1.0.0.zip` 的全部成员 |
| 当前源码 | `app/`、`backend/`、`src/`、`scripts/`、`config/`、`sql/`、`tests/` |
| 数据库权限 | BI 只读账户、AI 只读账户、导入账户的模板与运行时校验 |
| Git 边界 | `.gitignore`、公开演示目录、历史 ZIP、数据与报告 |
| 文档 | README、BI 指南、AI 指南、SQL 验证模板 |

正式 MySQL 未连接。当前进程没有 BI、AI 或导入账户凭证，因此正式账户、实际授权和角色状态标记为 `NOT_RUN`。

## 2. 历史凭证风险

历史 ZIP 中 `src/02_load_mysql.py` 仍保留旧的固定 MySQL 账户配置，账户为 `root`，目标为 `localhost`。本阶段只记录元数据，没有在报告、终端或 JSON 中输出密码。

| 项目 | 结果 |
|---|---|
| ZIP SHA256 | `d3380cf0aa9ae999c36b8122d00aeff70189e2c07d817f572a04d729bd85f745` |
| ZIP 大小 | 37,146,889 字节 |
| 与 Phase 15 清单哈希 | 一致 |
| 历史导入脚本成员哈希 | `7fdded5469ac17418e06e7736df95db597f3dec3a4d7cc9bfe7785e6668eec3b` |
| 涉及账户 | `root@localhost` |
| 当前是否仍有效 | 未认证，`UNKNOWN_NOT_AUTHENTICATED` |
| 处理状态 | 私有保留，禁止公开发布，等待账户轮换 |

该 ZIP 已由 `.gitignore` 排除，不能进入公开候选。原始文件未删除、未覆盖，继续用于私有核验。

## 3. 凭证轮换清单

以下操作需要由具备 MySQL 管理权限的人员手动执行。应用不会自动修改账户密码、删除用户或修改授权。

| 账户 | 处理 | 轮换后需要更新的环境变量 |
|---|---|---|
| `root@localhost` | 如历史密码仍可使用，立即轮换；确认没有应用再依赖 root | 无，应用不得使用 root |
| 原导入账户 / 当前导入账户 | 如与历史账户相同或存在密码复用，轮换 | `OLIST_IMPORT_MYSQL_USER`、`OLIST_IMPORT_MYSQL_PASSWORD` |
| `olist_bi_reader@localhost` | 如确认密码复用或其他暴露，轮换 | `OLIST_BI_MYSQL_PASSWORD` |
| `olist_ai_reader@localhost` | 如确认密码复用或其他暴露，轮换 | `OLIST_AI_MYSQL_PASSWORD` |
| `olist_publisher` | 如仍存在且与历史密码复用，轮换 | `OLIST_MYSQL_PASSWORD` |

建议流程：

1. 用管理员账户确认账户主机部分和当前授权。
2. 使用 `ALTER USER ... IDENTIFIED BY RANDOM PASSWORD` 或组织规定的密码管理器生成新密码。
3. 只把新密码写入本机进程环境或本机密钥存储，不写入源码、日志、报告或 Git。
4. 更新对应 `OLIST_*` 环境变量后重启相关本机服务。
5. 用只读查询验证新凭证，再撤销旧凭证。
6. 在本机记录轮换日期和账户，不记录密码本身。

## 4. 数据库最小权限

### BI 只读账户

- 模板 `sql/13_bi_reader_access.sql` 对 61 张已发布表逐表授予 `SELECT`。
- 没有 `INSERT`、`UPDATE`、`DELETE`、`DROP`、`ALTER`、全库通配或 `GRANT OPTION`。
- 运行时校验现在要求授权表名必须属于已发布表集合；`schema.*` 和非发布表会被拒绝。
- BI 连接现在拒绝 `root`、`olist_publisher`、`olist_ai_reader` 以及配置中的导入账户。
- BI 会话要求 `CURRENT_ROLE()` 为 `NONE`，避免通过激活角色绕过授权检查。
- 该账户仍可读取客户标识和评价原文，属于可信本机操作者范围，不用于公开部署。

### AI 只读账户

- `sql/14_ai_reader_access.sql` 只授予 `fact_orders` 的 11 个字段和 `fact_order_items` 的 7 个字段。
- 不授予 `customer_id`、`customer_unique_id`、其他库、历史表或写入权限。
- 运行时要求认证账户为 `olist_ai_reader@localhost`、数据库为 `ecommerce_analysis`、MySQL 8.0.36、严格 SQL 模式、`utf8mb4_unicode_ci`。
- 运行时要求 `CURRENT_ROLE()` 为 `NONE`；激活角色会被拒绝。
- 保留类型化查询计划、字段白名单、SQL 编译校验、只读事务、单查询并发限制、4.5 秒执行上限、50 万行扫描上限、100 行结果上限和 128 KiB 输出上限。

### 导入账户

- 必须显式设置 `OLIST_IMPORT_MYSQL_USER` 和 `OLIST_IMPORT_MYSQL_PASSWORD`。
- 目标可通过 `OLIST_IMPORT_MYSQL_HOST`、`OLIST_IMPORT_MYSQL_PORT`、`OLIST_IMPORT_MYSQL_DATABASE` 指定。
- 默认禁止覆盖；只有显式设置 `OLIST_IMPORT_ALLOW_REPLACE=1` 才会连接。
- 拒绝 BI、AI 只读账户和配置中的读者账户。
- 使用 SQLAlchemy `URL.create` 处理特殊字符；日志和异常不输出连接 URI 或密码。
- 本阶段没有执行任何数据导入或数据库写入。

## 5. Git 与公开发布边界

`.gitignore` 现在按以下顺序处理公开演示目录：

1. `artifacts/*` 排除全部生成工件。
2. `!artifacts/public_demo/` 和 `!artifacts/public_demo/**` 只放行策展演示目录。
3. 之后的 `*.log`、`*.bak*`、`*.jsonl`、`*.parquet`、`*.db`、`.env`、`*.env`、`secrets.toml` 等规则继续排除演示目录内的敏感文件。

实际验证 15 项全部通过：

| 检查 | 结果 |
|---|---|
| `artifacts/public_demo/README.md`、`index.html` | 可见 |
| `artifacts/public_demo/session.log` | 忽略 |
| `artifacts/public_demo/secrets.toml` | 忽略 |
| `artifacts/public_demo/.env` | 忽略 |
| `artifacts/public_demo/private.jsonl` | 忽略 |
| 历史发布 ZIP | 忽略 |
| `reports/15_project_final_report.md` | 可见 |
| Phase 16 审计报告和 JSON | 忽略 |
| `data/raw/`、`data/output/` | 忽略 |
| `.streamlit/secrets.toml`、`.env`、`config/local.env` | 忽略 |

未执行 Git 初始化、提交、推送或发布。仓库仍没有提交。

## 6. 源码安全扫描

扫描 166 个公开候选源码/配置文件，记录路径、行号和类别，不记录匹配值。

| 类别 | 数量 | 结论 |
|---|---:|---|
| 硬编码密码 | 0 | 无 |
| API Key / Token 前缀 | 0 | 无 |
| 私钥头 | 0 | 无 |
| 带密码数据库 URI | 0 | 无 |
| 私网地址 | 0 | 无 |
| `subprocess(..., shell=True)` | 0 | 无 |
| `os.system` | 0 | 无 |
| `eval` / `exec` | 0 | 无 |
| 不安全 `yaml.load` | 0 | 无 |
| `pickle.load` | 0 | 无 |
| CORS 通配 | 0 | 无 |
| 调试模式 | 0 | 无 |
| SQL 日志泄露凭证 | 0 | 无 |
| 内部 ETL SQL 插值 | 50 | 表名来自常量或发布清单，用户值参数绑定，已复核 |
| 历史备份中的绝对路径 | 2 | `.bak_*` 文件，已被 Git 忽略 |

公开候选源码中没有未处理的 CRITICAL 或 HIGH。唯一 CRITICAL 位于私有历史 ZIP，已隔离并等待轮换。

## 7. 测试与回归

| 检查 | 结果 |
|---|---|
| Phase 16.2 定向安全测试 | 74/74 通过 |
| 完整测试 | 118 通过，24 项被宿主 ACL 阻塞，0 项由本阶段源码改动造成的断言失败 |
| Python 编译 | 通过 |
| PowerShell 语法 | 7/7 通过 |
| AI API 合同 | 13 项通过 |
| BI API 合同 | 50 项通过 |
| 知识索引文件 | 4/4 通过 |
| 上游资产完整性 | 受宿主 ACL 阻塞，已记录 `PermissionError` |
| 正式 MySQL | `NOT_RUN` |

24 项阻塞集中在 `data/output/business_strategy`、`reports/bi_runs` 等受 ACL 保护的私有研究文件。没有修改文件权限，也没有伪造通过。

## 8. 变更文件

| 文件 | 变更 |
|---|---|
| `backend/bi_repository.py` | 精确发布表授权校验；拒绝 AI/导入身份；要求无激活角色 |
| `src/intelligent_analytics/sql_execution.py` | AI 会话要求 `CURRENT_ROLE()` 为 `NONE` |
| `sql/14_ai_reader_verify.sql` | 改为零行探测说明，写边界改由授权元数据确认 |
| `.gitignore` | 公开演示目录例外顺序修正；新增 `secrets.toml`、`*.env` 排除 |
| `tests/test_phase16_database_permissions.py` | 新增 BI 授权、身份隔离、AI 角色测试 |
| `reports/phase16_runs/credential_audit.json` | 重新扫描并更新哈希与分类 |
| `reports/phase16_runs/release_asset_audit.json` | 15 项 Git 边界验证 |
| `reports/phase16_runs/security_audit.json` | 源码安全扫描与人工复核结果 |
| `reports/phase16_runs/database_permission_audit.json` | 更新修复状态与正式库 `NOT_RUN` |
| `reports/phase16_security_audit.md` | 本阶段私有审计报告 |

## 9. 需要手动处理

1. 轮换 `root@localhost` 以及任何与历史密码复用的账户。
2. 在具备 BI、AI 正式凭证时运行 `scripts/verify_phase15_mysql.ps1`，确认实际授权和 `CURRENT_ROLE()`。
3. 在可读取私有研究 CSV 的宿主会话中重跑完整 pytest；当前环境的 24 项 ACL 阻塞不是代码失败。
4. 如准备公开 BI 平台，重新评估 61 表 BI 读者是否应继续保留客户标识和评价原文访问。
5. 确认历史 ZIP 始终保留在私有目录，不进入任何公开包。

## 10. 阶段结论

Phase 16.2 的源码加固、公开资产隔离和自动化安全测试已完成。公开候选无未处理的 CRITICAL/HIGH；正式 MySQL 权限为 `NOT_RUN`；历史 ZIP 凭证仍需要账户管理员手动轮换。本阶段完成后等待确认，再进入 Phase 16.3 独立环境复现。
