# 第十二阶段 MySQL 正式发布

研究版本 `s12_bc2deec68b1ee1f9f4`，发布版本 `s12pub_c384b49a8373302dd2`。
操作 ID `20261126_175840_381468`。业务状态 `OFFLINE_DECISION_SUPPORT_ONLY`。

发布通过 113 项检查。独立只读复验通过 96 项检查。
发布前后实际上游 51 张表与冻结指纹一致。

| 正式表 | 行数 | MySQL 校验和 |
| --- | ---: | ---: |
| `fact_experiment_assignment` | 93,472 | 1956225917 |
| `fact_experiment_design` | 2,160 | 3065265462 |
| `fact_experiment_simulation` | 18 | 2423680365 |
| `fact_strategy_assumption` | 78 | 1432516486 |
| `fact_strategy_candidate` | 239,792 | 2208023442 |
| `fact_strategy_governance` | 32 | 3614362296 |
| `fact_strategy_priority` | 60,689 | 1168529819 |
| `fact_strategy_resource_allocation` | 782 | 1601622509 |
| `fact_strategy_scenario_result` | 8,460 | 2113699201 |
| `fact_strategy_sensitivity` | 132 | 2597380964 |

```sql
RENAME TABLE `_s12_load_candidate_20261126_175840_381468` TO `fact_strategy_candidate`, `_s12_load_assumption_20261126_175840_381468` TO `fact_strategy_assumption`, `_s12_load_scenario_20261126_175840_381468` TO `fact_strategy_scenario_result`, `_s12_load_allocation_20261126_175840_381468` TO `fact_strategy_resource_allocation`, `_s12_load_sensitivity_20261126_175840_381468` TO `fact_strategy_sensitivity`, `_s12_load_priority_20261126_175840_381468` TO `fact_strategy_priority`, `_s12_load_design_20261126_175840_381468` TO `fact_experiment_design`, `_s12_load_assignment_20261126_175840_381468` TO `fact_experiment_assignment`, `_s12_load_simulation_20261126_175840_381468` TO `fact_experiment_simulation`, `_s12_load_governance_20261126_175840_381468` TO `fact_strategy_governance`;
```

```sql
RENAME TABLE `fact_strategy_candidate` TO `_s12_load_candidate_20261126_175840_381468`, `fact_strategy_assumption` TO `_s12_load_assumption_20261126_175840_381468`, `fact_strategy_scenario_result` TO `_s12_load_scenario_20261126_175840_381468`, `fact_strategy_resource_allocation` TO `_s12_load_allocation_20261126_175840_381468`, `fact_strategy_sensitivity` TO `_s12_load_sensitivity_20261126_175840_381468`, `fact_strategy_priority` TO `_s12_load_priority_20261126_175840_381468`, `fact_experiment_design` TO `_s12_load_design_20261126_175840_381468`, `fact_experiment_assignment` TO `_s12_load_assignment_20261126_175840_381468`, `fact_experiment_simulation` TO `_s12_load_simulation_20261126_175840_381468`, `fact_strategy_governance` TO `_s12_load_governance_20261126_175840_381468`;
```
