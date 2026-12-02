"""Render Phase 10 Markdown from actual validated result frames."""

import pandas as pd


SENSITIVITY = {
    "strict_after_customer_cluster":"严格签收后／买家聚类","strict_after_ordinary_se":"严格签收后／普通标准误",
    "strict_all_review_timings":"严格／所有评价时序","main_after_customer_cluster":"历史回看／签收后",
    "strict_first_after":"严格／首次有效评价","strict_last_after":"严格／末次有效评价",
    "strict_after_score_one":"严格／仅 1 分为差评","strict_single_customer_cluster":"严格单商家／买家聚类",
    "strict_single_seller_cluster":"严格单商家／商家聚类","strict_complete_case":"严格／完整病例",
    "strict_after_selection_ipw":"严格／截尾逆概率加权",
}
TIMING = {"after_delivery":"签收后","before_delivery":"签收前","temporal_invalid":"时序异常","unknown":"时序未知"}
LABEL_TEXT = {
    "delivery_delay":"配送延迟","not_received":"未收到商品","product_quality":"商品质量问题",
    "product_damaged":"商品损坏","not_as_described":"与描述不符","wrong_product":"错发商品",
    "missing_items":"缺少商品或配件","packaging":"包装问题","service_communication":"服务沟通",
    "other_complaint":"其他投诉",
}


def num(value,digits=0):
    return "—" if pd.isna(value) else f"{float(value):,.{digits}f}"


def pct(value):
    return "—" if pd.isna(value) else f"{float(value):.2%}"


def pp(value):
    return "—" if pd.isna(value) else f"{float(value)*100:.2f} 个百分点"


def pvalue(value):
    if pd.isna(value):
        return "—"
    return "<0.0001" if value<.0001 else f"{value:.4f}"


def interval(low,high,formatter=pct):
    return formatter(low)+"–"+formatter(high)


def first(frame):
    return frame.iloc[0] if len(frame) else pd.Series(dtype=object)


def table(lines,header,rows):
    def render(row):
        return "| " + " | ".join(str(cell).replace("|","\\|").replace("\n"," ") for cell in row) + " |"
    lines.extend([render(header),render(["---"]*len(header)),*[render(row) for row in rows],""])


def section(lines,title,*paragraphs):
    lines.extend(["## "+title,""])
    for p in paragraphs:
        lines.extend([p,""])


def data_links(lines,*names):
    lines.extend([" · ".join(f"[{n}](../data/output/customer_experience/{n}.csv)" for n in names),""])


def write(path,lines):
    path.write_text("\n".join(lines).rstrip()+"\n",encoding="utf8")


def facts_report(lines,outputs):
    scopes=outputs["客户满意度总体概览"]
    timeline=outputs["评价覆盖率及时间顺序"]
    phase8=outputs["阶段八评分口径差异"]
    section(lines,"1. 分析范围、评价覆盖与时序质量",
            "参考日为 2018-07-31，订单、去重买家、商品 GMV 及配送逾期沿用第八阶段口径。严格口径同时要求评价实际答复在参考日内可得。"
            "评分按订单去重，评分 1–2 为差评、3 为中评、4–5 为好评。差评率分母为有效评分订单，文本覆盖率以有效评分为分母。",
            "严格口径先筛除参考日后才可得的评价和无效记录，再按已验证的确定性顺序取得代表评价。历史回看保留后续答复，正文分析把创建与答复时间分开。")
    table(lines,["范围","订单","买家","商品 GMV / BRL","配送逾期","有效评分","覆盖率","均分","评分中位数","差评率 95% CI"],
          [(r.analysis_scope,num(r.orders),num(r.buyers),num(r.gmv_brl,2),num(r.late_orders),
            num(r.reviewed_orders),pct(r.review_rate),num(r.mean_score,2),num(r.median_score,1),
            pct(r.negative_rate)+"（"+interval(r.negative_ci_low,r.negative_ci_high)+"）") for r in scopes.itertuples(index=False)])
    table(lines,["范围","中评率","好评率","五星率","1 分率","评价文本","评分中有文本","差评中有文本"],
          [(r.analysis_scope,pct(r.neutral_rate),pct(r.positive_rate),pct(r.five_star_rate),pct(r.severe_rate),
            num(r.text_reviews),pct(r.text_rate),pct(r.negative_text_rate)) for r in scopes.itertuples(index=False)])
    stats=outputs.get("原始评价数据质量",pd.DataFrame())
    if {"metric","count"}.issubset(stats.columns):
        raw=stats.set_index("metric")["count"].to_dict()
        lines.extend([f"原始表 {num(raw.get('raw_review_rows'))} 条评价，非空去重 review_id {num(raw.get('distinct_nonempty_review_id'))} 个，"
                      f"有多条评价的订单 {num(raw.get('orders_multiple_reviews'))} 笔，评分冲突 {num(raw.get('orders_conflicting_scores'))} 笔。"
                      f"评分异常 {num(raw.get('invalid_score_rows'))} 条，先于创建答复 {num(raw.get('answer_before_creation_rows'))} 条，"
                      f"先于下单答复 {num(raw.get('answer_before_purchase_rows'))} 条，先于签收答复 {num(raw.get('answer_before_delivery_rows'))} 条，"
                      f"参考日后答复 {num(raw.get('answer_after_reference_rows'))} 条。",""])
    strict=timeline.loc[timeline.analysis_scope.eq("strict")]
    table(lines,["严格评价时序","订单","有效评分","差评","差评率","文本"],
          [(TIMING.get(r.review_time_order,r.review_time_order),num(r.orders),num(r.reviewed_orders),
            num(r.negative_orders),pct(r.negative_rate),num(r.text_reviews)) for r in strict.itertuples(index=False)])
    pr=phase8.loc[phase8.analysis_scope.eq("strict") & phase8.late_delivery_flag.isin([0,1])]
    table(lines,["评价选择规则","配送结果","评分数","与阶段八评分数差","差评率","与阶段八差","均分"],
          [(r.review_rule,"逾期" if r.late_delivery_flag else "准时",num(r.reviewed_orders),num(r.reviewed_orders_difference),
            pct(r.negative_rate),pp(r.negative_rate_difference),num(r.mean_score,3)) for r in pr.itertuples(index=False)])
    lines.extend(["阶段八以订单所有适用评价的均分为口径，本阶段主要分析使用代表评价。评分选择及时间限制带来的逐单差异仍留在核查表。",""])
    data_links(lines,"客户满意度总体概览","原始评价数据质量","评价覆盖率及时间顺序","评价样本筛选流程",
               "阶段八评分口径差异","阶段八评分差异逐单","多维满意度指标")


def statistics_report(lines,outputs):
    models=outputs["模型诊断"]
    coefs=outputs["多因素Logistic回归"]
    m1=first(coefs.loc[coefs.model.eq("M1") & coefs.term.eq("late_delivery_flag")])
    prob=outputs["调整后差评概率"]
    p1=prob.loc[prob.model.eq("M1") & prob.population.eq("common_support")]
    exposure={r.contrast:r for r in p1.itertuples(index=False)}
    section(lines,"2. 调整后差评关联与评价选择",
        f"主样本使用严格口径中答复时间晚于实际签收、评分及逾期可判断的订单。M1 共 {num(m1.get('n'))} 笔、"
        f"{num(m1.get('events'))} 个差评事件、{num(m1.get('clusters'))} 个聚类买家。"
        "M0 依据业务纳入下单及交易协变量，M1 加入配送逾期，M2 使用互斥超期等级，M3 使用有符号延迟样条，M4 在完整生命周期中评估三个阶段。",
        f"M1 逾期调整 OR 为 **{num(m1.get('odds_ratio'),2)}**（买家聚类稳健 95% CI "
        f"**{interval(m1.get('ci_low'),m1.get('ci_high'),lambda v:num(v,2))}**，"
        f"P {pvalue(m1.get('p_value'))}）。OR 表示差评优势的倍数。"
        "不同模型避免同时纳入可由其他时长确定性推算的变量。")
    if models.estimator.astype(str).str.contains("ridge").any():
        lines.extend(["模型诊断触发稳定性规则时使用 λ=1 的岭惩罚。相关 OR 和区间对应惩罚估计，"
                      "采用买家聚类的近似 Sandwich 推断。", ""])
    table(lines,["标准化比较","共同支持样本","调整后概率或差","Delta 95% CI"],
          [(r.contrast,num(r.n),pp(r.estimate) if r.contrast=="late_minus_on_time" else pct(r.estimate),
            interval(r.ci_low,r.ci_high,pp if r.contrast=="late_minus_on_time" else pct)) for r in p1.itertuples(index=False)])
    table(lines,["模型","样本","差评事件","自由参数","收敛","估计方法","表观 Brier"],
          [(r.model,num(r.n),num(r.events),num(r.df),"是" if r.converged else "否",r.estimator,
            num(r.apparent_brier,4)) for r in models.itertuples(index=False)])
    ipw=first(outputs.get("评价逆概率加权诊断",pd.DataFrame()))
    if len(ipw):
        lines.extend([f"签收后评价逆概率加权敏感性分析比较 {num(ipw.get('eligible_n'))} 笔候选订单。"
                      f"评价样本权重在 1% 和 99% 分位截尾，有效样本量 {num(ipw.get('weight_ess'),1)}，"
                      f"占已纳入数量 {pct(ipw.get('weight_ess_ratio'))}。该分析依赖可测协变量所支持的评价缺失假设。",""])
    data_links(lines,"统计样本筛选流程","单因素统计","多因素Logistic回归","调整后差评概率",
               "逾期共同支持诊断","评价覆盖率与样本差异","评价逆概率加权诊断","模型诊断","模型表观校准")

    section(lines,"3. 非线性、交互及敏感性",
        "样条以承诺日为 0，自然日差可为负。图表限制在中部实际观察范围内。"
        "M2 和 M3 的概率在 M1 公共支持内边际标准化。交互在观测分组各自应用支持范围，以下为关联差异。")
    tests=outputs["样条与嵌套模型检验"]
    curves=outputs["配送延迟样条"]
    table(lines,["样条检验","样本","节点（天）","Wald 自由度","P"],
          [(r.test,num(r.n),r.knots_days,num(r.wald_df),pvalue(r.p_value)) for r in tests.itertuples(index=False)])
    if len(curves):
        ends=[curves.iloc[0],curves.loc[curves.delay_day.eq(0)].iloc[0] if curves.delay_day.eq(0).any() else curves.iloc[len(curves)//2],curves.iloc[-1]]
        table(lines,["差值（天）","调整后概率","Delta 95% CI","距此 2 天内实测订单"],
              [(num(r.delay_day),pct(r.estimate),interval(r.ci_low,r.ci_high),num(r.observed_days_within_2)) for r in ends])
    bands=prob.loc[prob.model.eq("M2")]
    table(lines,["超期等级","观测等级样本","调整后差评概率","95% CI"],
          [(r.contrast,num(r.observed_level_n),pct(r.estimate),interval(r.ci_low,r.ci_high)) for r in bands.itertuples(index=False)])
    inter=outputs["交互效应"]
    idelta=outputs["交互边际概率"].query("contrast=='risk_difference_difference'").set_index("moderator")
    table(lines,["预设交互","支持样本","检验状态","P","BH q","概率差的差"],
          [(r.moderator,num(getattr(r,"n",None)),r.test_status,pvalue(r.p_value),pvalue(getattr(r,"q_value_bh",None)),
            pp(idelta.loc[r.moderator,"estimate"]) if r.moderator in idelta.index else "—") for r in inter.itertuples(index=False)])
    sensitivity=outputs["统计敏感性"]
    table(lines,["敏感性口径","样本","事件","OR","OR 95% CI"],
          [(SENSITIVITY.get(r.specification,r.specification),num(r.n),num(r.events),num(r.odds_ratio,2),
            interval(r.ci_low,r.ci_high,lambda v:num(v,2))) for r in sensitivity.itertuples(index=False)])
    ordinal=outputs.get("有序评分敏感性",pd.DataFrame())
    if len(ordinal):
        lines.extend(["有序评分敏感性表记录比例优势假设的检验或诊断，并汇报实际使用的替代估计。"
                      "时序混合、单商家范围和评分阈值各改变目标样本，解读时同时检查事件数和区间。",""])
    data_links(lines,"配送延迟样条","样条与嵌套模型检验","交互效应","交互边际概率","统计敏感性","有序评分敏感性")
    return m1,exposure,tests

def nlp_report(lines,outputs):
    quality=first(outputs["葡萄牙语评价文本质量"])
    topics=outputs["传统主题关键词"]
    selected=outputs["传统主题稳定性与选择"]
    trials=outputs["传统主题模型比较"]
    annotations=outputs["人工待标注评价"]
    separate=first(outputs["人工样本隔离审计"])
    section(lines,"4. 葡萄牙语文本、传统主题及待标注数据",
        f"严格评价有 **{num(quality.get('text_documents'))}** 份文本，"
        f"{num(quality.get('usable_tokens'))} 份含可分析词项。"
        f"{num(quality.get('contains_negation'))} 份含否定词，{num(quality.get('repeat_or_template_docs'))} 份是规范化后可重复文本。"
        f"常见识别信息在 {num(quality.get('docs_with_pii_redaction'))} 份文本中被遮盖。"
        "导出使用遮盖后的内容和本地溯源指纹。正则识别仍需人工隐私检查。",
        f"实际训练 {num(len(trials))} 个 NMF/LDA 配置。主题选择同时参考 NPMI、一致性词项、多样性、跨主题词重叠、"
        "不同随机种子的组件匹配及最小主题占比。下表名称根据实际权重词生成供业务复核。")
    table(lines,["模型","选定主题数","跨种子余弦匹配稳定性","NPMI","多样性"],
          [(r.model,num(r.topics),num(r.stability,3),num(r.npmi,3),num(r.diversity,3))
           for r in selected.loc[selected.is_selected.eq(1)].itertuples(index=False)])
    table(lines,["候选主题","权重最高的 5 个词"],
          [(group.candidate_topic_name.iloc[0],"、".join(group.sort_values("rank").term.head(5)))
           for _,group in topics.groupby("topic_id",sort=True) if group.model.iloc[0]=="NMF"])
    labels=outputs["L0投诉主题占比"]
    table(lines,["L0 文本候选","命中","占全部适用文本"],
          [(r.name_cn,num(r.reports),pct(r.share_of_text_orders))
           for r in labels.sort_values(["reports","complaint_label"],ascending=[False,True]).itertuples(index=False)])
    sizes=annotations.annotation_split.value_counts().to_dict()
    lines.extend([f"人工待标注共 **{num(len(annotations))}** 份，开发、验证和锁定测试分别为 "
                  f"{num(sizes.get('development'))}、{num(sizes.get('validation'))}、{num(sizes.get('test'))}。"
                  f"跨分区字符 TF-IDF 最大余弦相似度 {num(separate.get('max_cross_partition_char_tfidf_cosine'),3)}，"
                  f"近重复分组阈值 {num(separate.get('near_duplicate_threshold'),2)}。"
                  "锁定测试表的人工标签、证据和审核字段为空，正式分类评测等待真实人工金标准。",""])
    data_links(lines,"葡萄牙语评价文本质量","关键词与短语","差评特异性关键词","传统主题模型比较","传统主题稳定性与选择",
               "传统主题关键词","投诉标签定义","L0结构化技术检查","人工待标注评价","人工样本隔离审计")
    return quality,labels,sizes


def ai_report(lines,outputs):
    section(lines,"5. 本地语义和大模型技术实验",
            "候选预测来自文本和标签定义。文本始终在本机经过处理。以下结构化有效率、证据匹配和拒判数据是技术验证。"
            "正式 Micro-F1、Macro-F1、人工一致性及标签准确率等待真实金标准。L2 Few-shot 需要人工确认的开发样例。")
    l0=outputs["L0结构化技术检查"]
    lines.extend([f"L0 对 {num(len(l0))} 条文本生成结构化对象，结构有效率 {pct(l0.schema_valid.mean())}，"
                  f"全部引用逐字匹配的文档比例 {pct(l0.all_quotes_exact.mean())}，拒判率 {pct(l0.abstain.mean())}。"
                  "L0 与 L1 的技术运行分母各自记录。正式有效性比较须使用同一批人工锁定样本。",""])
    embedding=first(outputs.get("语义嵌入运行记录",pd.DataFrame()))
    if embedding.get("status")=="completed":
        lines.extend([f"语义嵌入 {embedding.get('model','—')}，维度 {num(embedding.get('embedding_dim'))}，"
                    f"{embedding.get('device','—')}／{embedding.get('precision','—')}，"
                    f"峰值分配显存 {num(embedding.get('peak_allocated_mib'),1)} MiB，"
                    f"吞吐 {num(embedding.get('reviews_per_second'),2)} 条每秒。",""])
        matches=[v for k,v in outputs.items() if {"representation","method","outlier_share","silhouette_cosine_retained"}.issubset(v.columns)]
        if matches:
            table(lines,["表示","方法","文本","主题","离群率","轮廓系数","跨种子 ARI"],
                  [(r.representation,r.method,num(r.documents),num(r.observed_topics),pct(r.outlier_share),
                    num(r.silhouette_cosine_retained,3),num(r.same_group_seed_ari_retained,3))
                   for r in matches[0].itertuples(index=False)])
    else:
        lines.extend([f"语义嵌入状态 {embedding.get('status','未运行')}。{embedding.get('reason','')}", ""])
    llm=first(outputs.get("本地大模型运行记录",pd.DataFrame()))
    if llm.get("status")=="completed":
        lines.extend([f"L1 本地模型 {llm.get('model','—')}，{llm.get('precision','—')}，量化方式 "
                      f"{llm.get('quantization','—')}，运行设备 {llm.get('device','—')}。"
                      f"峰值分配显存 **{num(llm.get('peak_allocated_mib'),1)} MiB**，吞吐 "
                      f"**{num(llm.get('reviews_per_second'),2)} 条每秒**。",
                      "",
                      f"技术样本 {num(llm.get('documents'))} 条，直接 JSON 解析 {pct(llm.get('plain_json_parse_rate'))}，"
                      f"允许完整代码块规范化后为 {pct(llm.get('json_parse_rate'))}，"
                      f"结构校验通过率 {pct(llm.get('schema_valid_rate'))}，证据逐字匹配 "
                      f"{num(llm.get('quotes_exact'))}/{num(llm.get('proposed_quotes'))}（{pct(llm.get('evidence_exact_rate'))}）。"
                      f"结构通过的输出中模型拒判率 {pct(llm.get('model_abstain_rate_schema_valid'))}。",""])
    else:
        lines.extend([f"L1 状态 {llm.get('status','未运行')}。{llm.get('reason','')}", ""])
    if "扩展实验执行状态" in outputs:
        state=outputs["扩展实验执行状态"]
        if len(state):
            table(lines,list(state.columns),state.itertuples(index=False,name=None))
    data_links(lines,*[x for x in ("语义嵌入运行记录","本地大模型运行记录","本地大模型结构校验","AI评测状态") if x in outputs])
    return embedding,llm


def experience_report(lines,outputs):
    actions=outputs["客户体验改善名单"]
    crosses=outputs["客户体验经营风险交叉名单"]
    bridge=outputs["投诉主题与物流经营关联"]
    stage9=outputs["阶段九风险分层与评价"]
    budget=outputs["阶段九T2人工复核预算及时间"]
    line_count=actions.action_type.value_counts().to_dict()
    section(lines,"6. 客户体验复核名单及阶段九衔接",
            f"严格口径行动名单有 {num(len(actions))} 项，涵盖 {num(line_count.get('route',0))} 条线路、"
            f"{num(line_count.get('category',0))} 个品类及 {num(line_count.get('seller',0))} 家商家。"
            f"{num(len(crosses))} 项也进入阶段八物流复核口径。筛选考虑有效样本、覆盖率、Wilson 区间和经营规模。"
            "文本标签作为人工抽样线索，单商家身份只能从订单商家关系确认。",
            "阶段九仅联读已冻结结果，取 T0、T1、T2 均有效的锁定订单。评价需在最后共同预测时点之后提交。")
    table(lines,["行动类型","对象","评分数","差评数","差评率 95% CI","优先级","复核"],
          [(r.action_type,r.entity_key,num(r.reviewed_orders),num(r.negative_orders),
            pct(r.negative_rate)+"（"+interval(r.negative_ci_low,r.negative_ci_high)+"）",r.priority,r.action)
            for r in actions.head(8).itertuples(index=False)])
    table(lines,["阶段九 T2 风险层","共同订单","后续评价率","差评率","距承诺日结束中位小时数"],
          [(r.risk_tier,num(r.shared_orders),pct(r.review_coverage),pct(r.negative_rate),num(r.median_hours_before_deadline,1))
           for r in stage9.loc[stage9.scenario.eq("T2")].itertuples(index=False)])
    table(lines,["T2 复核预算","模拟复核","后续差评","共同组差评捕获","距承诺结束尚有正时长"],
          [(pct(r.budget_share),num(r.screened_orders),num(r.negative_orders),pct(r.negative_capture_share),
            num(r.has_positive_time_before_deadline)) for r in budget.itertuples(index=False)])
    lines.extend(["同一评价可命中多个投诉主题，各主题附带 GMV、订单量和占比可能重叠。阶段九结果保留原有物流逾期预测用途。",""])
    data_links(lines,"客户体验风险矩阵","客户体验改善名单","客户体验经营风险交叉名单","投诉主题与物流经营关联",
               "投诉主题分组与月度变化","阶段九风险分层与评价","阶段九T2人工复核预算及时间")
    return actions,bridge,stage9,budget


def business_summary(lines,outputs,m1,exposure,spline_tests,labels,actions,bridge,stage9):
    strict=outputs["客户满意度总体概览"].query("analysis_scope=='strict'").iloc[0]
    p=exposure.get("late_minus_on_time")
    top=first(labels.sort_values("reports",ascending=False))
    prospective=stage9.loc[stage9.scenario.eq("T2")&stage9.risk_tier.eq("high")]
    caption=first(prospective)
    on_time=bridge.loc[bridge.complaint_label.isin(["product_quality","wrong_product","not_as_described"])].sort_values(
        "on_time_orders",ascending=False)
    on=first(on_time)
    nonlinear=first(spline_tests.loc[spline_tests.test.eq("spline_nonlinear")])
    section(lines,"7. 五项经营发现及验证建议")
    rows=[
        f"- **评价覆盖和样本有选择性。** 严格评价覆盖 {pct(strict.review_rate)}，差评文本覆盖 {pct(strict.negative_text_rate)}。"
        "建议按下单月和实际履约时序同时追踪评价覆盖，单列没有文本和没有评价的订单。",
        f"- **逾期和差评在调整后仍有关联。** 签收后样本的调整 OR {num(m1.get('odds_ratio'),2)}。"
        f"在共同支持样本中，估计概率差为 {pp(p.estimate) if p is not None else '—'}。"
        "可分批比较优先线路的主动沟通试点，监测覆盖、实际处置和客户体验。",
        f"- **按超期程度分组复核。** 有符号延迟样条相对线性项的 Wald P {pvalue(nonlinear.get('p_value'))}。"
        "对超期分组分别复查交接及签收记录，在低样本超期段保留区间。",
        f"- **准时组也存在产品类投诉。** L0 最常捕获的候选为 {top.get('name_cn','—')}，"
        f"共 {num(top.get('reports'))} 笔。准时文本中 {LABEL_TEXT.get(on.get('complaint_label',''),'产品类候选')} "
        f"有 {num(on.get('on_time_orders'))} 笔规则命中。建议针对质量和错发抽样核实，分别归因到商品描述、履约记录及质检证据。",
        f"- **分开复核名单和实际干预。** 客户体验名单有 {num(len(actions))} 项。阶段九 T2 高风险组后续评价覆盖 "
        f"{pct(caption.get('review_coverage'))}，到承诺日结束的中位数 {num(caption.get('median_hours_before_deadline'),1)} 小时。"
        "可据剩余时间设计小流量沟通试点，记录触达、复核耗时、实际签收和后续反馈。",
    ]
    lines.extend(rows+[""])


def engineering(lines,outputs,counts,checks,config,figures_n,protected_file_n,replaced):
    section(lines,"8. 质量检查、局限与回滚",
        f"运行批次 {config['run_id']}，核心验收 {num(len(checks))} 项。"
        f"交付 {num(len(outputs)+1)} 份 CSV 及 {num(figures_n)} 张图，保护上游 {num(protected_file_n)} 个文件。"
        "正式表以候选暂存、回读验收、多表原子换名的顺序发布。"
        +("上一版正式表及文件有同批恢复映射。" if replaced else "首版反向映射把本阶段表还原为候选名。"),
        "评价参与和评价时点带来选择差异，日期精度、未观测因素、阶段过程代理以及同一订单时序限制也影响解释。"
        "文本标签和主题为消费者自述的候选线索，模型结构校验只证明工件与证据规则通过。"
        "共支持概率来自统计标准化，实际干预效果需按受控试点测量。")
    table(lines,["正式数据库表","行数"],[(name,num(count)) for name,count in counts.items()])
    lines.extend(["    # 在项目根目录执行",
                  "    . ./scripts/resolve_python.ps1",
                  "    $Python = Resolve-ProjectPython",
                  "    & $Python -B 'src/10_export_customer_experience.py'",
                  "    & $Python -B 'src/10_export_customer_experience.py' --verify-only","",
                  "[执行日志](10_customer_experience_execution.log) · [开发与回滚](10_customer_experience_development.md) · "
                  "[SQL](../sql/10_customer_experience.sql) · [工件](../artifacts/customer_experience/) · "
                  "[图表](figures/customer_experience/) · [上游指纹](10_customer_experience_upstream_fingerprints.json)",""])
    data_links(lines,"数据质量检查结果")
    lines.extend(["README 和数据字典按要求追加第十阶段。旧版正文按原始指纹留存。"
                  "第九阶段历史只读入口会核对旧文档字节，复验该历史批次时应使用对应文档快照。"
                  " 第九阶段正式表、预测和模型工件校验和一致。"
                  " [旧版文档快照](backups/customer_experience_documentation_before/)",""])


def write_reports(report_path,dev_path,outputs,counts,checks,config,figures_n,protected_file_n,replaced):
    lines=["# 第十阶段 · Olist 客户满意度、差评相关因素及评价文本分析","",
           "本报告以签收后的严格评价解释配送与差评关联，并以文本证据支持经营复核。",""]
    facts_report(lines,outputs)
    m1,exposure,tests=statistics_report(lines,outputs)
    quality,labels,_=nlp_report(lines,outputs)
    ai_report(lines,outputs)
    actions,bridge,stage9,budget=experience_report(lines,outputs)
    business_summary(lines,outputs,m1,exposure,tests,labels,actions,bridge,stage9)
    engineering(lines,outputs,counts,checks,config,figures_n,protected_file_n,replaced)
    write(report_path,lines)

    dev=["# 第十阶段开发与发布记录","",f"运行批次 {config['run_id']}。",""]
    section(dev,"输入、口径和范围",
      "在 MySQL 8.0.36 严格模式执行。复用第八阶段物流、阶段七商家和第九阶段冻结结果。"
      "订单双口径事实保留未评级订单，聚合支付后关联。评价提交截断后编号选择，原文留在源库，"
      "本地工件使用规范化脱敏文本与文本级审计标识。",
      f"固定种子 {config.get('seed',42)}。依赖版本和输入指纹随运行配置记录。")
    dev.extend([*(f"- {name} {version}" for name,version in sorted(config.get("library_versions",{}).items())),""])
    section(dev,"统计及文本实现",
       "主回归使用客户聚类稳健标准误。同样本上比较基础与扩展模型，在公共支持人群做边际标准化和 Delta 区间。"
       "单商家聚类、选择加权、评分阈值和完整病例属于敏感性诊断。模型表观校准使用原估计样本。",
       "传统主题模型比较多 K 和随机种子。独立语义和 LLM 脚本只读本地模型，运行统计与输入证据均留痕。"
       "人工分区按近重复组隔离，锁定测试文件留空供独立标注。",
       "[scikit-learn NMF/LDA 方法示例](https://scikit-learn.org/stable/auto_examples/applications/plot_topics_extraction_with_nmf_lda.html)")
    section(dev,"发布、只读复跑及恢复",
      "按运行日志记录的指纹核对上游及正式表。保持会话建议锁，暂存表验收通过后在一条语句内换名。"
      "重复发布时按本批次保存上一版数据库表和文件。出现异常时，根据 PREPARED、PUBLISHED 与 ROLLBACK 映射核对数据库实际名称，"
      "用同一条换名语句恢复数据库，并恢复对应批次目录。可选模型复跑按已保存工件的签名校验后重建结构指标。",
      f"浮点比对绝对容差 {config.get('atol','见运行清单')}。确定性文本标识和分区映射采用精确比较。")
    table(dev,["表","回读行数"],[(name,num(count)) for name,count in counts.items()])
    dev.extend(["[运行日志](10_customer_experience_execution.log) · [分析报告](10_customer_experience_report.md) · "
                "[上游指纹](10_customer_experience_upstream_fingerprints.json)",""])
    write(dev_path,dev)
