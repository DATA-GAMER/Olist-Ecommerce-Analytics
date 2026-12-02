"""Render the stage 08 Markdown report from a validated run."""

import pandas as pd


def number(value, digits=0):
    return "不可评价" if pd.isna(value) else f"{value:,.{digits}f}"


def percent(value):
    return number(value, 2) + "%" if pd.notna(value) else "不可评价"


def write_report(path, facts, outputs, diagnosed, counts, checks, figures, protected_files, replaced):
    cutoff = facts.reference_date.iloc[0].date()
    overview = outputs["订单履约总体概览"].set_index("analysis_scope")
    main, strict, lifecycle = (overview.loc[scope] for scope in ("main","strict","lifecycle"))
    strict_facts = facts.loc[facts.analysis_scope.eq("strict")]
    snapshot = facts.loc[facts.analysis_scope.eq("lifecycle")]
    pending = snapshot.promise_as_of.value_counts()
    stages = outputs["履约阶段时长分布"].query("analysis_scope == 'strict'")
    completeness = outputs["订单生命周期完整性"].query("analysis_scope == 'strict'")
    monthly = outputs["月度物流履约指标"].query("analysis_scope == 'main' and month_basis == 'purchase'")
    monthly = monthly.loc[monthly.order_count.gt(0)]
    peak = monthly.loc[monthly.order_count.idxmax()]
    nov = monthly.loc[monthly.month.eq("2017-11")].iloc[0]
    oct_row = monthly.loc[monthly.month.eq("2017-10")].iloc[0]
    dec = monthly.loc[monthly.month.eq("2017-12")].iloc[0]
    coverage = outputs["月度订单状态与观察完整性"].set_index("purchase_month")
    july = coverage.loc["2018-07"]
    comparison = outputs["配送时效与客户评价"].query("analysis_scope == 'strict' and dimension == 'late_status'").set_index("group")
    on_review, late_review = comparison.loc["准时含提前"],comparison.loc["逾期"]
    merchant_reviews = outputs["配送时效与客户评价"].query("analysis_scope == 'strict' and dimension == 'seller_scope'").set_index("group")
    contrasts = outputs["准时与逾期订单阶段差异"].query("analysis_scope == 'strict'").set_index("variable")
    diag = outputs["履约异常阶段诊断"].query("analysis_scope == 'strict'")
    sensitivity = outputs["历史回看与严格确认送达敏感性分析"].query("analysis_scope == 'strict'").set_index("subset")
    single = sensitivity.loc["single_seller"]
    backtest = outputs["配送承诺离线回测"].query("analysis_scope == 'strict' and row_kind == 'overall'").iloc[0]
    actions = [outputs[k] for k in ("高优先级运输线路名单","高优先级商品品类名单","高优先级商家履约复核名单","配送承诺调整候选")]
    routes, categories, sellers, promises = actions
    geography = outputs["地理关联覆盖"].set_index("analysis_scope").loc["strict"]
    within = outputs["同州与跨州物流差异"].query("analysis_scope == 'strict'").set_index("route_type")
    weights = outputs["商品重量与配送效率"].query("analysis_scope == 'strict'").set_index("weight_band")
    issue = outputs["物流时间及商品属性质量汇总"].set_index("issue")
    dimension_bad = int(issue.loc["invalid_item_dimensions","affected_orders"])
    weight_bad = int(issue.loc["invalid_item_weight","affected_orders"])
    is_high = "high_scale_high_risk"
    risks = outputs["物流风险矩阵"].query("analysis_scope == 'strict'").groupby(["entity_type","risk_class"]).size()
    diagnostics = diagnosed.query("analysis_scope == 'strict'")
    actual_p50, actual_p90, actual_p95 = strict_facts.actual_delivery_days.quantile([.5,.9,.95])
    issues = [("approved_time_before_purchase_time","审核早于下单"),
              ("carrier_time_before_approved_time","交承运早于审核"),
              ("delivery_time_before_carrier_time","签收早于交承运"),
              ("delivery_time_before_purchase_time","签收早于下单"),
              ("promise_before_purchase","承诺早于下单日期"),
              ("delivered_status_missing_event","最终送达但缺签收事件"),
              ("other_status_has_delivery_event","其他最终状态却有签收事件"),
              ("delivery_ge_60_calendar_days","有效配送周期至少60日")]
    amount_brl = strict_facts.loc[strict_facts.late_delivery_flag.eq(1),"item_amount"].sum()
    gross = strict.item_gmv_brl + strict.freight_brl

    lines = [
        "# 第八阶段 · Olist 物流履约、配送效率与运营瓶颈分析",
        "",
        "## 1. 业务目标",
        "",
        "量化订单生命周期损耗、承诺达成水平和长尾配送时间，识别优先复核的线路、商品品类及商家。"
        "用时间冻结的规则检验配送承诺调整候选，并记录后续延迟预测的特征可用时点。",
        "",
        "## 2. 数据来源与观察窗口",
        "",
        f"参考日为 {cutoff}。从第三阶段订单事实、第四阶段商品明细及维度、"
        "第七阶段严格商家经营画像读取数据。客户邮编与地理坐标来自原始客户和地理表，"
        "严格评价按评价答复时间筛选。以下三个口径有交集，订单量与金额按口径读取。",
        "",
        "| 口径 | 订单 | 买家 | 商品金额（BRL） | 运费（BRL） |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label, row in (("历史回看最终送达",main),("严格确认送达",strict),("参考日全订单事件快照",lifecycle)):
        lines.append(f"| {label} | {number(row.order_count)} | {number(row.buyers)} | {number(row.item_gmv_brl,2)} | {number(row.freight_brl,2)} |")
    lines.extend([
        "",
        "有效买家以 customer_unique_id 去重。商品金额逐项汇总，运费单列。快照金额包含尚未确认签收的订单，口径为已知商品金额。",
        "严格口径由最终送达记录与参考日前签收事件的交集构成，仅保留参考日可见的事件和评分。"
        "全订单快照依据已记录事件列出最晚进展，缺少取消、退款等状态转移时间的订单标记状态未知。完整最终状态另见回看补表。",
        "",
        "## 3. 生命周期和时间质量",
        "",
        f"严格口径有 {number(strict.complete_lifecycle_orders)} 笔订单四个履约事件完整且相邻阶段时序有效。"
        "保留基础订单，对应阶段缺失或有负时长时该指标留空。有效极端值参与分布和分位数。",
        "",
        "| 阶段 | 有效样本 | 均值 h | P25 h | 中位数 h | P75 h | P90 h | P95 h | P99 h | 最大 h |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in stages.itertuples():
        vals = [number(getattr(row,k),2) for k in ("mean_hours","p25_hours","p50_hours","p75_hours","p90_hours","p95_hours","p99_hours","max_hours")]
        lines.append(f"| {row.stage_cn} | {number(row.valid_stage_orders)} | "+" | ".join(vals)+" |")
    lines += ["", "严格口径事件记录完整率为" + "、".join(
        f"{r.event} {percent(r.completeness_pct)}" for r in completeness.itertuples()) + "。",
        "针对完整订单，按秒复核审核、交承运商和运输之和等于总时长。",
        "", "全源质量排查发现" + "、".join(
            f"{label} {number(issue.loc[key,'affected_orders'])} 笔" for key,label in issues) + "。",
        f"无有效重量的商品明细涉及 {number(weight_bad)} 笔订单，尺寸缺失或非正值涉及 {number(dimension_bad)} 笔。"
        "明细输出每个异常及处理方式，同一笔订单可出现多项异常。",
        "",
        "## 4. 平台配送效率与配送承诺",
        "",
        f"严格口径可评价 {number(strict.classifiable_delivery_orders)} 笔。准时率 {percent(strict.on_time_rate_pct)}，"
        f"其中提前率 {percent(strict.early_rate_pct)}、承诺日当天送达率 {percent(strict.on_date_rate_pct)}。"
        f"逾期 {number(strict.late_orders)} 笔，占 {percent(strict.late_rate_pct)}，"
        f"Wilson 95% 区间为 {percent(strict.late_ci_low_pct)}–{percent(strict.late_ci_high_pct)}。",
        f"提前订单平均提前 {number(strict.mean_early_days,2)} 天。实际配送自然日 P50、P90、P95 分别为 "
        f"{number(actual_p50)}、{number(actual_p90)}、{number(actual_p95)} 天。",
        f"逾期订单平均超期 {number(strict.mean_late_days,2)} 天，中位数 {number(strict.late_p50_days)} 天，"
        f"P90 {number(strict.late_p90_days)} 天。超期至少 8 天有 {number(strict.severe_orders)} 笔，"
        f"占可评价订单 {percent(strict.severe_rate_pct)}。实际配送自然日均值 {number(strict.actual_mean_days,2)} 天，"
        f"原承诺自然日均值 {number(strict.promised_mean_days,2)} 天。",
        f"预计送达时间全为 00:00，按自然日比较。若直接按时刻比较，严格单商家样本将额外产生 "
        f"{number(single.same_day_timestamp_false_late)} 笔逾期判定。",
        f"全订单快照有 {number(lifecycle.late_orders)} 笔已知逾期，"
        f"涉及全部快照订单的 {percent(lifecycle.known_late_share_of_all_orders_pct)}。"
        f"未确认签收的订单中，承诺日已过 {number(pending.get('overdue_unconfirmed',0))} 笔、"
        f"当日到期 {number(pending.get('due_today_unconfirmed',0))} 笔、尚未到期 "
        f"{number(pending.get('not_due_unconfirmed',0))} 笔、承诺未知 {number(pending.get('promise_unknown_unconfirmed',0))} 笔。"
        "这些订单均留空送达逾期标记。",
        "",
        "## 5. 月度变化",
        "",
        f"按下单月计算，历史回看最高量月份为 {peak.month} 的 {number(peak.order_count)} 笔。"
        f"2017-11 逾期率为 {percent(nov.late_rate_pct)}，相邻的 2017-10 和 2017-12 分别为 "
        f"{percent(oct_row.late_rate_pct)} 和 {percent(dec.late_rate_pct)}。"
        "月份样本有季节、商品和运输市场等构成差异，促销暴露未记录。",
        f"2018-07 严格确认送达覆盖回看送达订单 {percent(july.strict_vs_main_coverage_pct)}，"
        "月末跟进窗口短。下单月用于描述同一批成交订单，签收月用于描述当月已观测的签收流量。"
        "后续月份的源覆盖和观察不足标记见月度覆盖表，工作日、周末和下单时段对比见对应补表。",
        "",
        "## 6. 地理覆盖、州际线路与运费",
        "",
        f"严格口径单商家订单有 {number(geography.complete_single_seller_distances)} 笔可计算距离，"
        f"占 {percent(geography.distance_match_pct)}，其中 {number(geography.uncertain_complete_distances)} 笔存在坐标不确定标记。"
        "使用邮编与州的联合键，先按键去重坐标再求经纬度中位数，以 Haversine 计算直线距离。"
        "多商家订单的唯一商家州、线路及距离留空。",
        f"严格同州订单逾期率 {percent(within.loc['same_state','late_rate_pct'])}，跨州 "
        f"{percent(within.loc['interstate','late_rate_pct'])}，配送中位数分别为 "
        f"{number(within.loc['same_state','median_delivery_days'],1)} 天及 "
        f"{number(within.loc['interstate','median_delivery_days'],1)} 天。"
        "线路由商家和客户所在地推导，承运商与实际运输轨迹未记录。",
        f"严格口径运费合计 {number(strict.freight_brl,2)} BRL，占已知商品金额及运费合计 "
        f"{percent(100*strict.freight_brl/gross)}。"
        f"订单重量低于 500 g 与至少 10 kg 的组均运费分别为 "
        f"{number(weights.loc['0–<500','average_freight_brl'],2)} BRL 和 "
        f"{number(weights.loc['10000+','average_freight_brl'],2)} BRL。"
        "逐件体积之和只代理商品体积，包装形状和合箱信息未知。记录运费代表订单收费，平台成本和商家利润未知。",
        "每单主要品类按该单品类金额降序、件数降序、品类 ID 升序选取。品类物流表度量主要品类订单，"
        "商品品类销售口径沿用第四阶段商品明细。",
        "",
        "## 7. 履约阶段瓶颈",
        "",
    ]
    full = stages.set_index("stage")
    for field,label in (("approval_hours","审核"),("handling_hours","审核至交承运"),("shipping_hours","承运至签收")):
        row = contrasts.loc[field]
        lines.append(f"- {label}在严格完整生命周期中占累计时长 {percent(full.loc[field,'complete_stage_hours_share_pct'])}。"
                     f"准时与逾期订单中位数分别为 {number(row.on_time_median,2)}、{number(row.late_median,2)} 小时，"
                     f"秩二列相关 {number(row.effect_size,3)}。")
    lines.extend(["",
        "阶段诊断使用完整生命周期订单，以月份、距离、主要品类、承诺分组，低样本逐级回退，超过本组 P90 标记异常。"
        "诊断属于全窗口回看，不用于预测。承运段与整体逾期定义共享签收时点，诊断与统计检验仅量化相对差异。",
        "严格口径标签构成为" + "、".join(f"{r.diagnosis} {number(r.order_count)} 笔" for r in diag.itertuples()) + "。",
        f"逐订单保留 {number(len(diagnostics))} 条严格口径诊断记录，阶段标签可按基准与原始阶段时长复算。",
        "",
        "## 8. 配送与客户评价",
        "",
        f"严格口径准时订单评分 {number(on_review.mean_review_score,2)}，"
        f"评价覆盖 {percent(on_review.reviewed_rate_pct)}（{number(on_review.reviewed_orders)} 笔已评价）。"
        f"逾期订单评分 {number(late_review.mean_review_score,2)}，"
        f"评价覆盖 {percent(late_review.reviewed_rate_pct)}（{number(late_review.reviewed_orders)} 笔已评价）。"
        f"差评率分别为 {percent(on_review.low_review_rate_pct)}（Wilson 95% "
        f"{percent(on_review.low_ci_low_pct)}–{percent(on_review.low_ci_high_pct)}）与 "
        f"{percent(late_review.low_review_rate_pct)}（{percent(late_review.low_ci_low_pct)}–{percent(late_review.low_ci_high_pct)}）。",
        "差评按有效订单平均评分 ≤2 定义，分母为各组有评分的订单。"
        "评分可能在签收前产生，未评价订单与已评价订单也可能存在选择差异。完整多因素研究沿用独立后续阶段。",
        f"按商家数划分，单商家订单均分 {number(merchant_reviews.loc['单商家','mean_review_score'],2)}，"
        f"多商家订单均分 {number(merchant_reviews.loc['多商家','mean_review_score'],2)}。"
        "多商家评价按整单统计。",
        "",
        "## 9. 经营风险矩阵与优先行动",
        "",
        f"严格口径最少 50 笔可评价订单，逾期点估计达到可比基准 +2 个百分点且 Wilson 下界高于基准时进入高风险。"
        f"规模阈值为满足门槛的同类实体订单量 P75。高规模、高风险包含 "
        f"{number(risks.get(('route',is_high),0))} 条线路、{number(risks.get(('category',is_high),0))} 个品类、"
        f"{number(risks.get(('seller',is_high),0))} 个商家。"
        f"严格逾期订单涉及商品金额 {number(amount_brl,2)} BRL，可用于比较复核优先级。"
        "风险敏感性表另行复算 25、50、100 笔及 0、2、4 个百分点阈值。",
        f"最终行动名单有 {len(routes)} 条线路、{len(categories)} 个品类、{len(sellers)} 家商家和 "
        f"{len(promises)} 条承诺调整候选。路线与商家证据按单商家订单汇总，"
        "商家经营价值和服务标签取自第七阶段严格表。",
        "",
        "| 优先线路 | 可评价订单 | 逾期率和 Wilson 95% 区间 | 涉及商品金额（BRL） | 常见异常阶段 |",
        "| --- | ---: | --- | ---: | --- |",
    ])
    for row in routes.head(8).itertuples():
        lines.append(f"| {row.seller_state}→{row.customer_state} | {number(row.evaluable_orders)} | "
                     f"{percent(row.late_rate_pct)}（{percent(row.late_ci_low_pct)}–{percent(row.late_ci_high_pct)}） | "
                     f"{number(row.late_gmv_brl,2)} | {row.modal_late_diagnosis if pd.notna(row.modal_late_diagnosis) else '数据不足'} |")
    lines.extend([""])
    if not categories.empty:
        names = "、".join(f"{r.primary_category_label}（{number(r.evaluable_orders)} 笔，{percent(r.late_rate_pct)} 逾期）"
                        for r in categories.itertuples())
        lines.append(f"优先复核品类包括 {names}。名单纳入至少 100 笔可评价订单的具风险证据品类，原规模标签保留。")
    lines.extend([
        "",
        "| 对象和优先级 | 复核依据 | 建议动作 | 监测和验证 | 风险 |",
        "| --- | --- | --- | --- | --- |",
        f"| 高 · 优先运输线路 | {len(routes)} 条高规模高风险线路，见上表 | 联查交接和承运扫描，选高交易量线路分批试点 | 用同周同市场对照，跟踪逾期率、运输 P90、每单运费及事件覆盖 | 直线距离和订单级事件可能与运输轨迹有差异 |",
        f"| 高 · 重点品类 | {len(categories)} 个至少百笔且区间支持高风险的品类 | 复核包装约束和按重量、距离分层的运输安排 | 按可比路线、重量带匹配，比较逾期率、运费和售后反馈 | 商品尺寸代理与实际包裹有差异 |",
        f"| 高 · 商家履约复核 | {len(sellers)} 家结合阶段七画像入选 | 对名单抽样核对平台交接、商家和承运记录 | 跟踪单商家逾期 Wilson 区间、样本量、审核至交接 P90 | 平台订单事件无法独立确认责任 |",
        f"| 中 · 承诺窗口候选 | {len(promises)} 条符合离线复核门槛 | 复核冻结规则通过的线路，开展逐线路小流量试验 | 跟踪承诺时长、达成率、取消、客户满意度及新订单覆盖 | 已签收样本选择偏差和季节迁移 |",
        f"| 中 · 参考日超期未确认样本 | {number(pending.get('overdue_unconfirmed',0))} 笔承诺已过 | 将已过承诺日但未确认签收的订单加入人工信息核对 | 监测后续可确认进展、扫描完整性与误报率 | 无法从事件快照重建历史取消信息 |",
        "",
        "## 10. 配送承诺离线回测",
        "",
        "用 2017-02-01 至 2018-03-31 下单、2018-05-01 前已签收订单建立线路实际天数 P80/P90/P95，"
        "线路起训门槛 100 笔，5 月 1 日冻结。用 2018-05 至 2018-06 下单、参考日已确认且可同时计算旧新承诺的订单评估。"
        "候选取线路 P90，限制新承诺最多 35 天且每单延长最多 3 天。线路进入复核至少 50 个测试样本，"
        "另外校验开发期尾部波动、承诺和逾期权衡。",
        f"严格配对样本为 {number(backtest.test_orders)} 笔，占可比较线路订单 "
        f"{percent(backtest.candidate_coverage_comparable_orders_pct)}、占全测试窗严格确认送达订单 "
        f"{percent(backtest.candidate_coverage_all_test_orders_pct)}。模拟逾期率从 "
        f"{percent(backtest.existing_late_rate_pct)} 变为 {percent(backtest.candidate_late_rate_pct)}，"
        f"平均承诺从 {number(backtest.existing_mean_promise_days,2)} 变为 {number(backtest.candidate_mean_promise_days,2)} 天。"
        "以候选清单继续独立时段验证，整体混合结果用于决策门槛。",
    ])
    if not promises.empty:
        lines.extend(["","| 候选线路 | 测试样本 | 逾期变化 pp | 平均承诺变化 天 | 动作 |",
                      "| --- | ---: | ---: | ---: | --- |"])
        for row in promises.head(6).itertuples():
            lines.append(f"| {row.route} | {number(row.test_orders)} | {number(row.late_rate_change_pp,2)} | "
                         f"{number(row.mean_promise_change_days,2)} | {row.recommendation} |")
    feature = outputs["机器学习候选特征字典"]
    lines += [
        "",
        "## 11. 预测特征可用性与泄漏防护",
        "",
        f"候选字典记录 {len(feature)} 个字段与派生量，按下单、审核、交承运、签收或评价、严格历史滚动五类标记，"
        "列出来源、计算规则、缺失和可见时点。下单阶段字段的历史版本、平台承诺修订、坐标版本和数据入库时延需核查。"
        "实际签收、配送时长、逾期状态及答复后评分属于事后字段。"
        "商家、线路和品类统计只使用预测时点前已知的结局滚动计算，全窗口画像和诊断参考值仅供回看。",
        "",
        "## 12. 敏感性、对账与局限",
        "",
        f"历史回看的逾期率为 {percent(main.late_rate_pct)}，严格确认送达为 {percent(strict.late_rate_pct)}。"
        f"严格单商家逾期为 {number(single.late_orders)}/{number(single.delivery_evaluable)}（"
        f"{percent(single.calendar_late_rate*100)}），差评率 {percent(single.low_review_rate*100)}，与第七阶段独立对账一致。"
        "口径差异包含之后签收与后来答复的样本。参考日前已确认签收的近期订单通常较快，不能推广到全部近期订单。",
        "缺少承运商标识、真实出货/转运路线、物流成本、历史状态转移、属性版本与运营干预记录。"
        "评价包含反馈选择和购买体验差异。Wilson 区间刻画二项抽样不确定性，线路、商家及品类的订单集合有重叠，"
        "高风险标签用于排查与试验设计，观察数据无法识别独立责任或因果效应。",
        "",
        f"发布前 {len(checks)} 项关键质量检查全通过。覆盖订单粒度、商品及运费逐分核验、"
        f"截点与阶段时间、地理关联、评价、Wilson 区间、行动最小样本量、CSV/PNG 读回和上游保护。"
        f"原始与前七阶段 23 张数据库表及 {protected_files} 个文件在运行前后指纹一致。",
        "",
        "## 13. 正式产物与重跑",
        "",
        "| 正式表 | 行数 |",
        "| --- | ---: |",
    ]
    for name, count in counts.items():
        lines.append(f"| {name} | {count:,} |")
    lines += [
        "",
        f"生成 {len(outputs)+1} 个 CSV 和 {figures} 张 PNG。发布以候选表为起点，经对账后原子换名。"
        + ("本次重跑保留上一版正式表及文件备份。" if replaced else "本次为首次发布。"),
        "数据库换名和文件恢复路径见执行日志，后续运行使用同一入口。",
        "",
        "    # 在项目根目录执行",
        "    . ./scripts/resolve_python.ps1",
        "    $Python = Resolve-ProjectPython",
        "    & $Python -B 'src/08_export_logistics_analysis.py'",
        "",
        "- [分析 CSV](../data/output/logistics_analysis/)",
        "- [质量检查结果](../data/output/logistics_analysis/数据质量检查结果.csv)",
        "- [物流图表](figures/logistics_analysis/)",
        "- [执行日志](08_logistics_analysis_execution.log)",
        "- [数据字典](../docs/data_dictionary.md)",
        "",
    ]
    path.write_text("\n".join(lines),encoding="utf-8")
