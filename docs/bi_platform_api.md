# Olist BI 接口与架构

本机 Streamlit 通过 HTTP 调用 FastAPI，FastAPI 按数据源访问正式 MySQL 或冻结投影。经营指标集中定义在 `backend/bi_data.py`。SQL 模板和聚合集中在 `backend/bi_repository.py`。`backend/bi_decisions.py` 将交互参数交给阶段十二既有经济、优化和实验函数。批次结果通过响应及用户下载存储，数据库连接仅供读取。

```mermaid
flowchart LR
    B[本机浏览器] --> U[Streamlit]
    U --> F[FastAPI v1]
    F --> Q[指标服务与只读查询]
    Q --> M[MySQL 正式表]
    Q --> C[冻结 CSV 与审计回执]
    F --> D[Phase 12 决策函数]
    F --> K[Schema、Metric、Evidence Catalog]
```

| 业务能力 | 请求示例 | 数据依据 |
| --- | --- | --- |
| 健康和系统状态 | `GET /health`、`GET /api/v1/system/status` | 本次连接及服务状态 |
| 元数据 | `GET /api/v1/system/versions`、`GET /api/v1/system/schema` | 正式回执或显式实时查询 |
| 指纹检查 | `GET /api/v1/system/data-quality?verify_files=true` | 本次 SHA-256 比对 |
| 指标定义 | `GET /api/v1/metrics?search=gmv` | 指标注册表 |
| 销售指标 | `GET /api/v1/overview/kpis?state=SP` | 订单聚合及商品行子查询 |
| 期间趋势 | `GET /api/v1/sales/monthly?period=quarter` | 订单事实、数据覆盖 |
| 历史视图 | `GET /api/v1/datasets/repurchase_metrics?scenario=U0&model=LightGBM&horizon_days=90&target=A` | 允许读取的锁定结果 |
| 情景模拟 | `POST /api/v1/strategy/simulate` | 阶段十二单位经济函数 |
| 约束优化 | `POST /api/v1/strategy/optimize` | 阶段十二 HiGHS 整数规划 |
| 实验设计 | `POST /api/v1/experiments/sample-size`、`POST /api/v1/experiments/power` | 阶段十二功效方法 |
| 模拟与统计 | `POST /api/v1/experiments/randomize`、`POST /api/v1/experiments/analyze` | 合成夹具或本地用户提供的实验数据 |

除轻量健康探针外，响应带 `status`、`data`、`metadata` 和 `warnings`。证据标记和分母定义应与结果一起保留。固定研究视图仅接受该数据集已登记的筛选。状态、模型、来源和时间口径由场景独立解释。

分析服务没有通用 SQL 执行入口。日期、状态、分组和分页经过参数校验，SQL 参数通过绑定传入。导出内容按查询和页面限制进行处理，API 日志不记录请求体及数据库连接串。可通过 OpenAPI 文档查看路径和 Pydantic 类型。

## Phase 14 接入资产

`artifacts/bi_platform/` 提供 `schema_catalog.json`、`metric_catalog.json`、`evidence_catalog.json`、`tool_registry.json` 及 `natural_language_reference_candidates.json`。表结构目录依据冻结 DDL 和导入合同，已授权实例可以额外获取实时列信息。工具目录将接口参数、数据证据和业务约束绑定到现有 API。自然语言样题用于后续编制评测集。接入方应继承稳定客户 ID、统一指标、固定观察窗、数据权限和业务准入状态。

Phase 13B 工具目录绑定应用版本 `s13_1.0.1`。新旧运行服务的 OpenAPI 在去除应用版本字段后通过逐项对比，50 个操作的路径、输入及结构一致。正式 MySQL 历史验收继续归属 `s13_1.0.0`，业务证据版本使用原发布回执。13 道候选题作为 Phase 14 评测开发种子。 [版本及验收清单](../reports/13_bi_platform_final_acceptance.csv)
