"""Phase 12 evidence tables, figures and research narrative."""

from importlib import import_module

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd


STYLE = import_module("05_user_analysis_charts")
BLUE, TEAL, ORANGE = "#29577b", "#007e80", "#c65d26"


def data(outputs, name):
    return outputs.get(name, pd.DataFrame())


def first_column(frame, choices):
    return next((name for name in choices if name in frame), None)


def figures(outputs, directory):
    with plt.rc_context({"font.family": STYLE._chinese_font(), "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False}):
        def finish(fig, name, source):
            fig.text(.02, .02, source, fontsize=8, color="#475569")
            fig.tight_layout(rect=(0, .06, 1, 1))
            fig.savefig(directory / f"{name}.png", dpi=150, facecolor="white", metadata={"Software": "Olist Phase 12"})
            plt.close(fig)

        def bar(name, f, x, y, title, xlabel, source, n=14):
            if f.empty or x not in f or y not in f:
                return
            frame = f[[x, y]].dropna().iloc[:n].iloc[::-1]
            if frame.empty:
                return
            fig, ax = plt.subplots(figsize=(9, max(3.4, len(frame) * .35+1.6)))
            ax.barh(np.arange(len(frame)), frame[y], color=[ORANGE if v < 0 else TEAL for v in frame[y]])
            ax.set_yticks(np.arange(len(frame)), frame[x].astype(str))
            ax.set(title=title, xlabel=xlabel)
            ax.axvline(0, color="#64748b", lw=.7)
            ax.grid(axis="x", alpha=.2)
            finish(fig, name, source)

        def lines(name, f, x, y, group, title, xlabel, ylabel, source):
            if f.empty or not {x, y, group} <= set(f):
                return
            fig, ax = plt.subplots(figsize=(9, 4.8))
            for key, rows in f.dropna(subset=[x, y]).groupby(group, observed=True, sort=True):
                rows = rows.sort_values(x)
                ax.plot(rows[x], rows[y], marker="o", ms=4, label=str(key))
            ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
            if ax.lines:
                ax.legend(fontsize=8, ncol=2)
            ax.grid(alpha=.2)
            finish(fig, name, source)

        candidates = data(outputs, "candidates")
        customers = candidates.loc[candidates.business_domain.eq("marketing")].groupby("strategy_id", observed=True).entity_id.nunique().rename("n").reset_index()
        bar("01_客户策略候选", customers.sort_values("n", ascending=False), "strategy_id", "n", "历史客户策略候选规模", "分策略去重客户数",
            "来源：冻结候选资产。跨策略可重叠，历史资格仅支持离线研究。")
        if {"entity_id", "strategy_id"} <= set(candidates):
            marketing = candidates.loc[candidates.business_domain.eq("marketing")]
            membership = marketing.groupby("entity_id").strategy_id.nunique().value_counts().sort_index()
            before = [len(marketing), marketing.entity_id.nunique()]
            fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
            ax[0].bar(["策略记录", "去重用户"], before, color=[BLUE, TEAL])
            ax[0].set(title="候选去重", ylabel="数量")
            ax[1].bar(membership.index, membership.values, color=TEAL)
            ax[1].set(title="客户候选策略重叠", xlabel="每位用户的候选策略数", ylabel="用户数")
            finish(fig, "02_客户去重与策略重叠", "来源：候选池，以 customer_unique_id 归并，场景及策略来源继续保留。")

        allocation = data(outputs, "allocation_summary")
        if {"allocation_method", "budget", "expected_net_benefit", "allocated_quantity"} <= set(allocation):
            selected = allocation.loc[allocation.allocation_method.isin(["no_action", "rule", "frozen_model", "milp_base", "milp_conservative", "milp_robust", "coupon"])]
            for index, y, title, unit in ((3, "expected_net_benefit", "预算与假设净收益", "净收益（BRL）"),
                                           (4, "allocated_quantity", "预算与分配覆盖", "客户数")):
                lines(f"{index:02d}_{title}", selected, "budget", y, "allocation_method", title, "预算（BRL）", unit,
                      "数据性质：假设模拟或假设整数优化。覆盖遵循预算、复核和互斥约束。")
            ref = selected.loc[selected.budget.eq(1000)].sort_values("expected_net_benefit", ascending=False)
            bar("05_资源方案比较", ref, "allocation_method", "expected_net_benefit", "同预算方案的假设净收益", "净收益（BRL）",
                "来源：相同候选池、成本假设和资源约束的离线方案。")
        sens = data(outputs, "sensitivities")
        if {"parameter_name", "parameter_name_2", "parameter_value", "parameter_value_2", "expected_net_benefit"} <= set(sens):
            for number, field, title, label in ((6, "incremental_repurchase_rate", "复购增量与贡献率敏感性", "假设复购增量（比例）"),
                                                 (7, "coupon_value", "券面额与核销敏感性", "券面额（BRL）")):
                subset = sens.loc[sens.parameter_name.eq(field) & sens.parameter_name_2.notna()]
                z = subset.pivot(index="parameter_value_2", columns="parameter_value", values="expected_net_benefit")
                if z.empty:
                    continue
                fig, ax = plt.subplots(figsize=(8.6, 4.8))
                colors = ax.imshow(z, cmap="RdBu", aspect="auto")
                ax.set_xticks(range(z.shape[1]), [f"{v:g}" for v in z.columns])
                ax.set_yticks(range(z.shape[0]), [f"{v:g}" for v in z.index])
                ax.set(title=title, xlabel=label, ylabel="贡献率" if number == 6 else "条件核销率")
                fig.colorbar(colors, ax=ax, label="净收益（BRL）")
                finish(fig, f"{number:02d}_{title}", "每格为配置参数下 100 位客户的假设结果。")
            swing = sens.loc[sens.parameter_name_2.isna() & sens.strategy_id.eq("M08")].groupby("parameter_name").expected_net_benefit.agg(["min", "max"])
            swing = swing.assign(span=swing["max"]-swing["min"]).sort_values("span", ascending=False)
            if not swing.empty:
                fig, ax = plt.subplots(figsize=(9, 5))
                ax.barh(swing.index[::-1], swing.span[::-1], left=swing["min"][::-1], color=TEAL)
                ax.axvline(0, color=ORANGE, ls="--")
                ax.set(title="优惠券方案净收益龙卷风图", xlabel="单因素网格净收益范围（BRL）")
                finish(fig, "08_净收益龙卷风图", "来源：M08 一次改变一个假设参数，其他配置固定。")

        pareto = data(outputs, "allocation_pareto")
        if "nondominated" in pareto:
            pareto = pareto.loc[pareto.nondominated]
        lines("09_营销多目标前沿", pareto, "allocated_quantity", "expected_net_benefit", "budget", "收益与覆盖的条件前沿", "分配客户数",
              "假设净收益（BRL）", "来源：预算分档与覆盖下限约束的非支配解。")
        scen = data(outputs, "allocations_by_scenario")
        if {"budget", "allocation_method", "scenario_id", "expected_net_benefit"} <= set(scen):
            z = scen.loc[scen.budget.eq(1000) & scen.allocation_method.isin(["no_action", "rule", "coupon", "milp_base", "milp_robust"])].pivot(
                index="allocation_method", columns="scenario_id", values="expected_net_benefit")
            if not z.empty:
                fig, ax = plt.subplots(figsize=(10, 4.8))
                color = ax.imshow(z, cmap="RdBu", aspect="auto")
                ax.set_xticks(range(z.shape[1]), z.columns)
                ax.set_yticks(range(z.shape[0]), z.index)
                ax.set(title="1,000 BRL 预算下的情景压力测试", xlabel="假设情景")
                fig.colorbar(color, ax=ax, label="假设净收益（BRL）")
                finish(fig, "10_联合情景收益矩阵", "来源：冻结方案在各情景重估，负值为假设损失。")

        for number, key, title, xkeys, ykeys, unit in (
            (11, "logistics_routes", "物流线路改善优先级", ("entity_id", "route", "route_id", "lane"), ("priority_score", "late_orders", "n_late"), "线路风险暴露或规则评分"),
            (12, "seller_priority", "商家扶持复核优先级", ("seller_id", "entity_id"), ("service_priority_score", "priority_score", "score"), "预设权重评分"),
            (13, "category_supply", "品类头部供给暴露", ("category_id", "category", "entity_id"), ("hhi", "hhi_gmv", "gmv_hhi", "top1_share"), "集中度或头部份额"),
            (14, "experience_priority", "体验复核优先级", ("entity_id", "review_entity_id", "entity_key", "action_key"), ("priority_score", "negative_rate", "negative_review_rate"), "历史质量风险或规则评分"),
        ):
            f = data(outputs, key)
            x, y = first_column(f, xkeys), first_column(f, ykeys)
            if x and y:
                f = f.assign(display=f[x].astype(str).str.slice(0, 30)).sort_values(y, ascending=False)
                bar(f"{number:02d}_{title}", f, "display", y, title, unit, "来源：已冻结历史成果。分数仅在各业务对象粒度内解释。")

        promise = data(outputs, "promise_pareto")
        x = first_column(promise, ("mean_promised_days", "avg_promised_days", "mean_promise_days", "avg_promise_days", "promise_mean_days"))
        y = first_column(promise, ("late_rate", "late_share", "late_rate_after", "simulated_late_rate"))
        label = first_column(promise, ("policy", "strategy", "strategy_id", "promise_strategy"))
        if x and y and label:
            f = promise.dropna(subset=[x, y]).groupby(label, observed=True)[[x, y]].mean().reset_index()
            fig, ax = plt.subplots(figsize=(8.6, 4.8))
            ax.scatter(f[x], f[y] * 100, color=TEAL, s=62)
            for _, row in f.iterrows():
                ax.annotate(str(row[label]), (row[x], row[y]*100), xytext=(5,5), textcoords="offset points")
            ax.set(title="配送承诺与逾期的离线权衡", xlabel="平均承诺天数", ylabel="逾期率（%）")
            finish(fig, "15_配送承诺与逾期权衡", "来源：共同订单样本下的承诺策略比较。")

        design = data(outputs, "experiment_design")
        if "primary_plan" in design:
            plan = design.loc[design.primary_plan.astype(bool)].drop_duplicates("experiment_id")
            if {"required_total", "available_n", "experiment_id"} <= set(plan):
                fig, ax = plt.subplots(figsize=(8.8, 4.7))
                x = np.arange(len(plan))
                ax.bar(x-.18, plan.required_total, width=.36, color=ORANGE, label="所需样本")
                ax.bar(x+.18, plan.available_n, width=.36, color=TEAL, label="历史池与资源上限")
                ax.set_xticks(x, plan.experiment_id)
                ax.set_yscale("log")
                ax.set(title="主要实验样本量与可行性", ylabel="随机化单位数（对数轴）", xlabel="实验")
                ax.legend()
                finish(fig, "16_实验样本可行性", "设计使用历史基线与配置假设。实际可入组人数待运营核实。")
        curves = data(outputs, "experiment_power_curves")
        power = first_column(curves, ("power", "achieved_power", "analytic_power", "estimated_power"))
        if power:
            primary = {"A": .005, "B": .0025, "C": -.02, "D": -.01}
            curves = curves.loc[curves.apply(lambda row: np.isclose(abs(row.mde), abs(primary[row.experiment_id])), axis=1)]
            curves = curves.sort_values("icc").drop_duplicates(["experiment_id", "sample_per_arm"])
            lines("17_样本量与功效", curves, "sample_per_arm", power, "experiment_id", "样本量与设计功效", "每组样本", "功效（0–1）", "来源：冻结基线和主设计 MDE，商家曲线采用所示网格的最低 ICC。")
        if {"experiment_id", "icc", "required_total", "mde"} <= set(design):
            cluster = design.loc[design.experiment_id.eq("D")].groupby("icc", observed=True).required_total.median().reset_index().assign(scope="商家整群")
            lines("18_整群ICC敏感性", cluster, "icc", "required_total", "scope", "组内相关和招募规模", "假设 ICC", "设计样本量中位数", "各 ICC 下设计网格的样本量中位数。")
        balance = data(outputs, "experiment_balance")
        metric = first_column(balance, ("smd", "standardized_mean_difference"))
        if metric and {"experiment_id", "feature"} <= set(balance):
            f = balance.assign(label=balance.experiment_id + " · " + balance.feature, absolute=balance[metric].abs()).sort_values("absolute", ascending=False)
            bar("19_随机入组平衡", f, "label", "absolute", "离线随机分组基线平衡", "标准化均值差绝对值", "来源：固定种子离线分组，展示绝对值最大的对比。")
        simulation = data(outputs, "experiment_simulation")
        if {"simulation_id", "rejection_holm", "ci_coverage"} <= set(simulation):
            fig, axes = plt.subplots(1, 2, figsize=(12, 6))
            y = np.arange(len(simulation))
            for ax, field, title, expected in ((axes[0], "rejection_holm", "Holm 拒绝比例", .05), (axes[1], "ci_coverage", "95% 区间覆盖率", .95)):
                ax.scatter(simulation[field], y, color=TEAL)
                ax.axvline(expected, ls="--", color=ORANGE)
                ax.set_yticks(y, simulation.simulation_id)
                ax.set(title=title, xlabel="经验比例（0–1）")
            finish(fig, "20_蒙特卡洛拒绝率及覆盖率", "完全合成数据，零效应与非零效应使用相同的固定种子方案。")

        marketing_scenarios = data(outputs, "scenario_results")
        if {"break_even_delta_pp", "scenario_id", "strategy_id"} <= set(marketing_scenarios):
            regular = marketing_scenarios.loc[marketing_scenarios.scenario_id.eq("S03") & ~marketing_scenarios.strategy_id.eq("M00")]
            values = regular.groupby("strategy_id").break_even_delta_pp.median().reset_index()
            bar("21_营销盈亏平衡", values.sort_values("break_even_delta_pp"), "strategy_id", "break_even_delta_pp",
                "基准情景下的盈亏平衡增量", "假设绝对复购增量（百分点）", "按独立互斥客群阈值取中位数，券成本涵盖自然购买者。")
        cross = data(outputs, "cross_business_summary")
        if {"budget", "allocated_cost", "business_domain", "profile"} <= set(cross):
            grid = cross.loc[cross.budget.eq(1000)].pivot(index="profile", columns="business_domain", values="allocated_cost")
            if not grid.empty:
                fig, ax = plt.subplots(figsize=(8.8,4.8))
                grid.plot.bar(stacked=True, ax=ax, color=[TEAL, BLUE, ORANGE, "#8764a4"][:len(grid.columns)])
                ax.set(title="1,000 BRL 预算下的跨业务偏好比较", xlabel="预设偏好", ylabel="配置成本（BRL）")
                finish(fig, "22_跨域预算配置", "来源：不同业务使用独立覆盖单位，仅成本在同一 BRL 口径下汇总。")


def markdown(frame, cols=None, limit=12):
    if frame.empty:
        return "该表当前没有符合条件的记录。\n"
    cols = [c for c in (cols or list(frame.columns[:10])) if c in frame]
    def printable(x):
        if x is None or (np.isscalar(x) and pd.isna(x)):
            return "—"
        return (f"{x:.6g}" if isinstance(x, (float, np.floating)) else str(x)).replace("|", "\\|").replace("\n", " ")
    def line(xs):
        return "| " + " | ".join(map(printable, xs)) + " |"
    return "\n".join([line(cols), line(["---"] * len(cols)), *(line(v) for v in frame[cols].head(limit).itertuples(index=False, name=None))]) + "\n"


def report(outputs, projection, version, upstream, count, charts):
    lines = ["# 第十二阶段 · 经营策略模拟、资源配置优化与随机实验设计", "",
             f"研究版本 `{version}`，业务状态 `OFFLINE_DECISION_SUPPORT_ONLY`。",
             f"来源为第十一阶段 `s11pub_38c4426e7ff0e061a3` 和此前已冻结资产。核验 {len(upstream['files'])} 个上游文件，保护范围为 51 张正式表。实际数据库指纹由发布和只读复验入口查询。", ""]
    def section(title, body, pairs=()):
        lines.extend(["## " + title, "", body, ""])
        for key, fields, limit in pairs:
            lines.extend([markdown(data(outputs, key), fields, limit), ""])
    section("1. 数据、粒度与证据边界", "一位客户由 `customer_unique_id` 标识，策略候选保留各来源。订单、线路、商家和品类分别统计。严格确认送达、多商家及截至日口径沿用上游。所有成本、处理效应和经营收益标记为假设或模拟，冻结复购与物流评分仅用于离线排序。",
            [("assets", None, 8), ("joins", None, 10)])
    candidate = outputs["candidates"]
    counts = candidate.groupby(["business_domain", "entity_type"], observed=True).agg(candidate_records=("entity_id", "size"), unique_entities=("entity_id", "nunique")).reset_index()
    rollup = data(outputs, "allocation_summary")
    base_plan = rollup.loc[rollup.budget.eq(1000) & rollup.allocation_method.isin(["milp_base", "milp_conservative", "milp_robust", "rule", "frozen_model", "coupon"])]
    overlap = data(outputs, "customer_overlap")
    manual = overlap.loc[overlap.source.eq("manual") & overlap.scene.eq("all")].iloc[0]
    lines.extend([f"已实际使用 {len(data(outputs,'assets'))} 份数据输入。历史候选的客户策略记录中，阶段十一的 {int(manual.input_rows):,} 条复核记录合并为 {int(manual.distinct_customers):,} 位用户。",
                  "", "### 1,000 BRL 预算下的假设比较", "", markdown(base_plan,["allocation_method","allocated_quantity","allocated_cost","expected_net_benefit","worst_scenario_benefit","solver_status"],10)])
    section("2. 策略候选与经营准入", "候选量按同业务同粒度去重。入选代表具备历史研究依据。客户触达、物流处置与商家扶持需要授权和真实执行资格。")
    lines.extend([markdown(counts), markdown(data(outputs,"customer_segments"), limit=14),
                  markdown(data(outputs,"strategy_governance"), ["strategy_id","business_domain","business_status","recommendation_reason","blocking_reason"], 35)])
    section("3. 营销单位经济与盈亏平衡", "增量订单 = 分配量 × 假设绝对复购变化。增量 GMV = 增量订单 × 每单商品金额。净收益 = 增量 GMV × 贡献率 − 触达 − 券 − 人工 − 增量服务成本。券支出包含自然购买者可核销成本。负效果时仅对非负增量订单计服务成本。总增量成本为零时 ROI 留空。",
            [("scenario_reconciliation", None, 14), ("assumptions", ["scenario_id","strategy_id","parameter_name","parameter_value","parameter_unit","data_nature"], 15)])
    s = data(outputs, "scenario_results")
    if {"scenario_id", "strategy_id", "expected_net_benefit"} <= set(s):
        valid = s.loc[s.expected_net_benefit.notna()]
        stress = valid.groupby("scenario_id").expected_net_benefit.agg(net_min="min", net_max="max", cells="size")
        stress["negative_cells"] = valid.assign(negative=valid.expected_net_benefit.lt(0)).groupby("scenario_id").negative.sum()
        lines.extend(["## 4. 多情景与敏感性", "", "下表按独立测算单元统计，各单元共享的候选群及预算要求逐方案解释。三角分布模拟提供假设区间。", "",
                      markdown(stress.reset_index(), limit=11), markdown(data(outputs, "monte_carlo"), limit=8)])
    section("5. 资源配置和最坏情景", "收益最大化可保留空置预算。启发式方案、整数规划和最大最小策略使用预设资源上限。跨域保留各自业务结果和统一成本暴露，组合目标以经情景配置的覆盖度表达。",
            [("allocation_summary", ["allocation_method","budget","allocated_quantity","allocated_cost","expected_net_benefit","worst_scenario_benefit","solver_status","constraint_status"], 18),
             ("cross_business_summary", None, 10)])
    section("6. 物流履约、承诺与体验复核", "线路、订单及体验规则沿用冻结风险证据，T2 仅支持影子评估和人工复核。物流时长变化是给定假设后对历史时钟的反事实重算。承诺放宽可改变达标率，实际运输时长仍用原观测值。",
            [("promise_pareto", None, 10),("logistics_process_scenarios", None,8),("logistics_exposure",None,8),("experience_priority",None,8)])
    section("7. 商家运营与集中度", "已冻结规模、履约与评分按证据门槛计算规则和权重排名。供给集中度的静态暴露用于复核，真实销量转移及扶持收益需要试验。投诉规则和模型候选保留各自证据等级。",
            [("seller_stability",None,10),("category_supply",None,8)])
    ops = data(outputs,"operational_economics")
    if not ops.empty:
        market_ops = ops.groupby(["business_domain","scenario_id"]).expected_net_benefit.agg(negatives=lambda x:(x<0).sum(), rows="size", minimum_brl="min", maximum_brl="max").reset_index()
        lines.extend(["### 非营销测算", "", "商家支持、配送过程与体验处理采用不同资源单位。每行的假设收益按对应历史暴露计算，重叠处理方案分别解释。", "", markdown(market_ops, limit=14)])
    design = data(outputs, "experiment_design")
    plan = design.loc[design.primary_plan.astype(bool)] if "primary_plan" in design else design
    lines.extend(["## 8. 四项随机实验与可行性", "", "实验 A 比较客户触达，B 在共同资格池按政策分组并对全集采用 ITT，C 评估主动通知或跟进与客户体验，D 以商家整群分组。三组主要对比按校正水平设计样本量。失访和整群设计效应纳入容量计算。", "",
                  markdown(plan,["experiment_id","active_arm","primary_endpoint","baseline_rate","mde","required_total","available_n","observed_pool_power","available_mde","feasibility_status"],12)])
    section("9. 随机分组与统计模拟", "离线分组保留稳定标识、分层、概率和固定种子。ITT 按原分组评价，缺失结果单列。完全合成数据验证零效应、不同强度及相关性下的拒绝率、统计功效、区间覆盖及 MCSE。",
            [("experiment_simulation",["simulation_id","experiment_id","simulated_effect","sample_per_arm","repetitions","empirical_power","familywise_type1","ci_coverage","rejection_mcse"],24),
             ("experiment_analysis",None,8)])
    lines.extend(["## 10. 交付、接口及局限", "", f"生成 {count} 份研究 CSV、{len(projection)} 份入库投影和 {charts} 张图。", "",
                  markdown(pd.DataFrame([{"target_table":v["table"],"local_rows":v["typed"]["rows"]} for v in projection.values()])),
                  "BI 筛选维度包括业务域、策略、情景、预算、数据性质、决策版本及业务状态。机器可读证据通过 `decision_evidence.json` 追溯输入、公式与输出。历史候选名单、预测评分和实验设计均需结合真实运营授权与后续统计证据。", "",
                  "方法参考 · [SciPy 混合整数规划](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html) · [Statsmodels 两独立样本 Z 检验的功效](https://www.statsmodels.org/stable/generated/statsmodels.stats.power.NormalIndPower.power.html)", ""])
    return "\n".join(lines)


def evidence(outputs, exports, version):
    decisions = {
        "marketing": ("按预算选择客户策略", "scenario_results", "allocation_summary", "增量贡献减触达、券、复核及服务成本"),
        "logistics": ("复核历史配送风险及承诺策略", "logistics_routes", "promise_performance", "共同订单自然日期限比较"),
        "seller": ("识别需核验的经营与供给风险", "seller_priority", "seller_stability", "按冻结秩及预设权重计算"),
        "experience": ("筛选体验人工复核事项", "experience_priority", "experiment_design", "用可观测评分和独立候选规则"),
        "experiments": ("用随机试验验证真实增量", "experiment_design", "experiment_simulation", "多重校正和基于随机化单位的 ITT"),
    }
    result = []
    for domain, (question, first, second, formula) in decisions.items():
        result.append({"business_domain":domain,"decision_question":question,"decision_version":version,
          "source_version":"s11pub_38c4426e7ff0e061a3","report":"reports/12_business_strategy_report.md",
          "results":{key:exports[key] for key in (first,second) if key in exports},"inputs":exports.get("assets"),
          "assumption_file":"artifacts/business_strategy/config_snapshot.yaml","formula":formula,
          "constraints":"source maturity, resource capacity, mutual exclusion and no automatic execution",
          "uncertainty":"historical exposures and assumption simulations have separate evidence categories",
          "business_status":"OFFLINE_DECISION_SUPPORT_ONLY","execution_allowed":False})
    return {"decision_version":version,"evidence":result}


def development(result, config, versions, elapsed):
    stats = markdown(pd.DataFrame([{"dependency":key,"version":value} for key,value in versions.items()]))
    return f"""# 第十二阶段开发与验证记录

研究批次 `{result['decision_version']}`，冻结运行耗时 {elapsed:.3f} 秒。默认 CPU，两线程上限，随机种子 {config['project']['random_seed']}。运行依赖如下。

{stats}
## 代码与证据

研究入口组织运营候选、经济模拟和优化、随机试验及报告模块。沿用第十一阶段冻结证据、MySQL 连接、校验和和文件原子写入工具。库发布入口与研究入口独立。数据、配置、源码、图和结果文件纳入研究清单。

首轮研究通过 {len(result['checks'])} 项检查。后续只读复验与完整重跑分别记录在复验 CSV。验收的运行产物为 {len(result['exports'])} 份分析 CSV、{len(result['publication'])} 张目标表的冻结投影及 {result['figures']} 张 PNG。

## 复现与发布

```powershell
# 在项目根目录执行
. ./scripts/resolve_python.ps1
$Python = Resolve-ProjectPython
& $Python -B 'src/12_export_business_strategy.py' --audit-inputs
& $Python -B 'src/12_export_business_strategy.py' --research-local
& $Python -B 'src/12_export_business_strategy.py' --verify-only
& $Python -B 'src/12_export_business_strategy.py' --recompute-verify
& $Python -B 'src/publish_business_strategy.py' --check-connection
& $Python -B 'src/publish_business_strategy.py' --publish-only
& $Python -B 'src/publish_business_strategy.py' --verify-only
```

发布前后以正式库当前校验和保护 51 张上游表。隔离演练结果与正式库发布记录独立。实际接入凭证从已配置进程读取。真实干预效果及实际经营成本等待后续随机实验和财务核对。

[执行日志](12_business_strategy_execution.log) · [复验记录](12_business_strategy_verification.csv) · [研究报告](12_business_strategy_report.md)
"""
