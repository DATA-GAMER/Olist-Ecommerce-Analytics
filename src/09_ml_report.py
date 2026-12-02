"""Generate phase 09 business and engineering Markdown from validated artifacts."""

import pandas as pd


SCENARIOS = ("T0", "T1", "T2")
SPLITS = ("train", "tune", "calibrate", "validation", "test")
TIERS = {"low":"低", "medium":"中", "high":"高", "critical":"极高"}
STATES = {
    "observed":"严格确认送达且标签有效",
    "invalid_promise_or_time":"无有效承诺或时序异常",
    "signoff_final_status_conflict":"签收记录与最终状态冲突",
    "invalid_delivery_timestamp":"实际签收时间异常",
    "right_censored_delivery_after_reference":"参考日后签收",
    "retrospective_canceled":"回看最终取消",
    "retrospective_unavailable":"回看最终不可用",
    "final_delivered_missing_signature":"最终送达但缺实际签收时间",
    "right_censored_or_unknown_status":"右删失或参考日状态未知",
}


def number(value, digits=0):
    return "—" if pd.isna(value) else f"{value:,.{digits}f}"


def pct(value):
    return "—" if pd.isna(value) else f"{value:.2%}"


def table(lines, header, records):
    def row(values):
        return "| " + " | ".join(str(v).replace("|","\\|").replace("\n"," ") for v in values) + " |"
    lines.extend([row(header), row(["---"]*len(header)), *map(row,records), ""])


def section(lines,title,*paragraphs):
    lines.extend(["## "+title,""])
    for p in paragraphs:
        lines.extend([p,""])


def links(lines,*names):
    lines.extend([" · ".join(f"[{n}](../data/output/logistics_ml/{n}.csv)" for n in names),""])


def write(path,lines):
    path.write_text("\n".join(lines).rstrip()+"\n",encoding="utf-8")


def sample_design(lines,outputs,config):
    scopes = outputs["来源阶段对账"]
    label_counts = outputs["订单目标与观测清单"].label_state.value_counts()
    sample = outputs["样本时间切分汇总"].set_index(["scenario","split"])
    section(lines,"1. 范围、标签和排除",
        "参考日为 2018-07-31。历史回看、严格确认送达及单商家范围继承第八阶段。"
        "实际签收自然日超过承诺日即逾期，超期至少 8 天为严重逾期。签收日减下单日得到实际配送自然日，时间戳差得到补充小时数。",
        "全订单事件快照保留未确认签收、取消及未知状态。严格标签以签收事件为标签观察时点，并以最终送达范围作回看审定。"
        "模型估计的是符合条件且最终确认签收订单的逾期风险。未成熟订单可在历史模拟中离线评分，判别及概率评估使用可评价的已送达订单。")
    table(lines,["阶段八口径","订单","已知逾期","严重逾期","单商家订单"],
          ((r.analysis_scope,number(r.orders),number(r.late_orders),number(r.severe_orders),number(r.single_seller_orders))
           for r in scopes.itertuples(index=False)))
    table(lines,["订单级标签状态","订单"],((STATES.get(state,state),number(n)) for state,n in label_counts.items()))
    test = sample.loc[("T0","test")]
    july = sample.loc[("T0","july_holdout")]
    lines.extend([f"T0 锁定期间可评分 {number(test.usable_clocks)} 笔，"
                  f"有合格标签 {number(test.included_rows)} 笔，覆盖 {pct(test.included_share)}。"
                  f"2018-07 的 {number(july.candidate_rows)} 笔下单留在观察保留区。"
                  "靠近参考日时，配送耗时较长的订单更容易缺失签收结局。",""])
    links(lines,"样本排除及右删失汇总","月份终局观察覆盖","订单目标与观测清单")
    section(lines,"2. 时间划分",
        "按每个预测场景的实际事件时间划分，窗口起点包含当天，终点与标签冻结时点为排他边界。"
        "只有签收观察严格早于该分区冻结时点的订单才入评。保留间隔以容纳结局观察延迟。")
    table(lines,["分区","预测起点","预测终点","签收冻结","用途","T0","T1","T2"],
          ((split,*config["windows"][split],use,*(number(sample.loc[(sc,split),"included_rows"]) for sc in SCENARIOS))
           for split,use in zip(SPLITS,("拟合预处理和模型","选择模型与参数","拟合校准器","校准选择和阈值冻结","锁定测试"),strict=True)))
    links(lines,"样本时序冻结规则","样本时序划分及排除明细")


def features_section(lines,outputs,config):
    audit = outputs["逐字段泄漏审计"]
    section(lines,"3. 时点特征与泄漏审计",
        "T0 输入下单时间、归档商品金额、件数、运费、买家州、平台历史订单压力及单商家历史已知事件。"
        "T1 增加审核等待，T2 再增加审核到交承运商的耗时。不存在合法后续事件或签收已可观察的情形记录在排除明细。",
        "PIT 聚合只使用预测秒之前已下单或签收的历史事件，排除本单和同秒事件。"
        "近窗按历史事件时间切片。单商家历史签收少于 20 笔时，历史时长留空，由训练期拟合的中位数和缺失指示处理。"
        "新商家及缺少商家键设单独标记。",
        "商品属性、品类及商家地理缺少历史版本，归档承诺缺少修订记录。"
        "这些字段，以及由此派生的线路、品类及历史逾期统计，仅进入 T0_proxy 快照敏感性方案。"
        "主要模型的归档交易字段及商家匹配也须在实际使用前核验入库时间和历史变动。")
    table(lines,["预测场景","核心数值特征","核心类别特征","实际事件"],
          ((s,len(config["feature_specs"][s]["numeric"]),len(config["feature_specs"][s]["categorical"]),clock)
           for s,clock in zip(SCENARIOS,("下单","审核完成","交承运商"),strict=True)))
    lines.extend([f"PIT 模块实际通过 {number(audit.status.eq('PASS').sum())} 项检查，包括时点唯一性、"
                  "同秒上界、目标隔离、阶段可用性及抽样逐行重算。",""])
    links(lines,"实际特征可用性字典","逐字段泄漏审计")


def performance(lines,outputs):
    metrics = outputs["锁定测试集模型指标"]
    final = metrics.loc[metrics.variant.eq("selected_calibrated")].set_index("model_variant")
    t0 = final.loc["T0"]
    section(lines,"4. 模型选择与锁定评价",
        f"T0 按调参期表现选择 **{t0.model_name}**，采用 **{t0.calibration_method}** 概率方案。"
        "正式场景比较七类模型和有限 CPU 配置。调参窗按 AP 优先、ROC-AUC 其次、Brier 再次选择。"
        "预处理使用训练集拟合。非 Dummy 模型比较原始类分布和类别加权配置。")
    compare = metrics.loc[metrics.model_variant.eq("T0") & metrics.variant.eq("family_selected_on_tune")]
    table(lines,["T0 家族，原始概率","ROC-AUC","AP","Brier","Log Loss"],
          ((r.model_name,number(r.roc_auc,4),number(r.average_precision,4),number(r.brier_score,5),number(r.log_loss,5))
           for r in compare.sort_values("average_precision",ascending=False,kind="stable").itertuples(index=False)))
    table(lines,["场景","有效样本","模型","概率方案","ROC-AUC","AP","Brier","Log Loss"],
          ((s,number(r.n),r.model_name,r.calibration_method,*(number(r[k],4) for k in ("roc_auc","average_precision","brier_score","log_loss")))
           for s,r in final.loc[list(SCENARIOS)].iterrows()))
    table(lines,["冻结阈值场景","阈值","准确率","Precision","Recall","F1","Specificity","Balanced Acc.","MCC"],
          ((s,number(r.threshold,5),*(number(r[k],4) for k in ("accuracy","precision","recall","f1","specificity","balanced_accuracy","mcc")))
           for s,r in final.loc[list(SCENARIOS)].iterrows()))
    ci = outputs["锁定测试Bootstrap区间"]
    ap = ci.loc[ci.model_variant.eq("T0") & ci.metric_name.eq("average_precision")].iloc[0]
    lines.extend([f"T0 实际逾期率 {pct(t0.prevalence)}，AP 为 {number(t0.average_precision,4)}。"
                  f"日历日簇 Bootstrap {number(ap.bootstrap_reps)} 次，95% 区间 "
                  f"{number(ap.ci_low,4)}–{number(ap.ci_high,4)}。配对比较复用重采样，并输出 Holm 校正。",""])
    links(lines,"模型训练试验","模型冻结配置","锁定测试集模型指标","配对Bootstrap比较")
    return final,t0


def risk_section(lines,outputs,predictions):
    cuts = outputs["模型冻结配置"].set_index("scenario").loc["T0"]
    cal = outputs["校准方法验证比较"]
    levels = outputs["风险层级与命中表现"]
    budget = outputs["复核预算敏感性"]
    alerts = outputs["高风险订单预警名单"]
    pending = predictions.loc[predictions.model_variant.eq("T0") & predictions.split.eq("test")
                              & predictions.risk_tier.isin(["high","critical"]) & ~predictions.included]
    section(lines,"5. 概率校准、风险分层及复核预算",
        "独立校准月拟合 Platt Scaling 和 Isotonic Regression。在验证月比较原始概率和两种校准方法，Brier 优先，"
        "Log Loss 用于平局。测试订单只应用冻结后的模型、校准器和阈值。",
        f"T0 二分类阈值由验证 F1 冻结为 {number(cuts.threshold,5)}。风险分层使用验证概率 P80、P95、P99，"
        f"阈值分别是 {number(cuts.mid_threshold,5)}、{number(cuts.high_threshold,5)}、{number(cuts.critical_threshold,5)}，同分同层。")
    table(lines,["概率方案","验证 AP","Brier","Log Loss","采用"],
          ((r.calibration_method,number(r.average_precision,4),number(r.brier_score,5),number(r.log_loss,5),"是" if r.selected else "—")
           for r in cal.loc[cal.scenario.eq("T0")].itertuples(index=False)))
    table(lines,["T0 层级","评分数","可评价数","平均概率","实际逾期率","逾期捕获"],
          ((TIERS[r.risk_tier],number(r.scored_orders),number(r.n),pct(r.mean_probability),pct(r.late_rate),pct(r.late_capture))
           for r in levels.loc[levels.model_variant.eq("T0")].itertuples(index=False)))
    table(lines,["人工预算","复核量","命中逾期","逾期召回","命中率","Lift"],
          ((pct(r.budget_fraction),number(r.budget_orders),number(r.late_hits),pct(r.capture_recall),pct(r.precision),number(r.lift,2))
           for r in budget.loc[budget.model_variant.eq("T0") & budget.budget_fraction.isin([.01,.05,.10,.20])]
           .sort_values("budget_fraction").itertuples(index=False)))
    high = levels.loc[levels.model_variant.eq("T0")].set_index("risk_tier")
    lines.extend([f"T0 历史高风险及极高风险名单共有 **{number(len(alerts))} 笔**，其中 "
                  f"{number(len(pending))} 笔缺少锁定评价结局。极高风险层的实测逾期率 "
                  f"{pct(high.loc['critical','late_rate'])}，高风险层为 {pct(high.loc['high','late_rate'])}。"
                  "风险排序和校准需要继续验证，名单标记为离线研究，可用于回看抽样。"
                  "按人工预算降序截取评分，边界同分采用订单 ID 稳定排序。",""])
    links(lines,"高风险订单预警名单","风险阈值敏感性","复核预算敏感性","模型累计增益与提升","测试校准曲线")


def interpretation(lines,outputs,final,t0):
    shap = outputs["SHAP全局重要性"]
    core = shap.loc[shap.model_variant.eq("T0")].sort_values("rank").head(8)
    additive = outputs["SHAP可加性审计"].set_index("model_variant").loc["T0"]
    section(lines,"6. 模型解释与典型错误",
        f"T0 SHAP 尺度为 {additive.output_scale}，按未校准模型输出计算。最大可加性残差 "
        f"{number(additive.max_abs_additivity_error,8)}。相关特征的贡献取决于模型和背景样本，应用于复核线索。")
    table(lines,["T0 特征","特征组","平均绝对 SHAP","有符号均值","样本"],
          ((r.feature,r.feature_group,number(r.importance,6),number(r.mean_signed_shap,6),number(r.sample_n))
           for r in core.itertuples(index=False)))
    lines.extend([f"T0 锁定阈值下出现假阳性 **{number(t0.fp)} 笔**、假阴性 **{number(t0.fn)} 笔**。"
                  "结合高风险、假阳性和假阴性的逐单解释复核事件质量及冷启动。"
                  "第八阶段记录的地理、商品属性和承诺差异可作为分组核查线索。",""])
    links(lines,"分组特征贡献","置换重要性","SHAP典型案例","预测错误按月分析")
    section(lines,"7. 共同订单与分组稳健性",
        "共同订单满足三个预测时点的锁定评价条件，按相同订单标签配对。"
        "分组覆盖州内外、单/多商家、线路频率、冷启动、品类、重量、月份及承诺。"
        "分组不足 200 笔或任一类别少于 20 笔时标记探索。")
    common = outputs["共同订单预测时点比较"]
    table(lines,["时点","共同样本","ROC-AUC","AP","Brier"],
          ((r.scenario,number(r.n),number(r.roc_auc,4),number(r.average_precision,4),number(r.brier_score,5))
           for r in common.itertuples(index=False)))
    sub = outputs["分组稳健性评价"]
    sub = sub.loc[sub.model_variant.eq("T0") & sub.dimension.isin(["州内外","商家数","线路频率","商家冷启动","预测月份"])]
    table(lines,["T0 维度","分组","样本","实际逾期","ROC-AUC","AP","平均概率","Brier","探索"],
          ((r.dimension,r.subgroup,number(r.n),pct(r.prevalence),number(r.roc_auc,4),number(r.average_precision,4),
            pct(r.mean_probability),number(r.brier_score,5),"是" if r.exploratory_only else "—") for r in sub.itertuples(index=False)))
    if "T0_proxy" in final.index:
        r = final.loc["T0_proxy"]
        lines.extend([f"快照敏感性 T0_proxy 有 {number(r.n)} 笔锁定评价。AP 与 Brier 为 "
                      f"{number(r.average_precision,4)} 和 {number(r.brier_score,5)}。"
                      f"核心 T0 对应 {number(t0.average_precision,4)} 和 {number(t0.brier_score,5)}。"
                      "快照版本和可得时点需核验后才适合应用。",""])
    if "T0_nov_shadow" in final.index:
        r = final.loc["T0_nov_shadow"]
        lines.extend(["2017 年 11 月以独立固定 Logistic Regression 做历史压力分析。"
                      "训练使用 10 月前下单且 11 月前签收的订单，评价使用 11 月下单且 2018-01-01 前可见结局的订单。"
                      f"入评 {number(r.n)} 笔，逾期率 {pct(r.prevalence)}，AP {number(r.average_precision,4)}，"
                      f"ROC-AUC {number(r.roc_auc,4)}，Brier {number(r.brier_score,5)}。",""])
    links(lines,"共同订单预测时点比较","分组稳健性评价")


def extensions(lines,outputs):
    section(lines,"8. 严重逾期、时长与配送承诺模拟")
    state = outputs["扩展任务状态"].iloc[0]
    if state.status != "completed":
        lines.extend([f"扩展任务状态为 {state.status}，原因类型 {state.details}。主任务独立完成。",""])
        return
    table(lines,["严重逾期模型","样本","严重逾期","ROC-AUC","AP","Brier"],
          ((r.estimator,number(r.n),number(r.events),number(r.roc_auc,4),number(r.average_precision,4),number(r.brier_score,5))
           for r in outputs["严重逾期模型指标"].itertuples(index=False)))
    table(lines,["配送时长","估计量","估计器","样本","MAE","RMSE","Pinball","覆盖率"],
          ((r.target,r.measure,r.estimator,number(r.n),number(r.mae,3),number(r.rmse,3),number(r.pinball_loss,4),pct(r.empirical_coverage))
           for r in outputs["配送时长回归及分位数指标"].itertuples(index=False)))
    lines.extend(["原平台承诺、阶段八冻结线路规则和分位数模型共同使用配对锁定样本。候选承诺最多 35 天且单笔最多延长 3 天。"
                  "离线模拟采用原已观测签收日期重算，适合筛选试点。",""])
    table(lines,["配对策略","共同订单","覆盖率","平均承诺（天）","逾期率","严重逾期率","平均缩短（天）"],
          ((r.policy,number(r.orders),pct(r.coverage_of_locked_labelled_T0),number(r.mean_promise_days,2),pct(r.sim_late_rate),
            pct(r.sim_severe_rate),number(r.mean_shortening_days,2))
           for r in outputs["配送承诺三策略配对回测"].query("dimension == 'overall'").itertuples(index=False)))
    links(lines,"严重逾期模型指标","配送时长回归及分位数指标","配送承诺三策略配对回测")


def engineering(lines,counts,checks,config,figures_n,protected_file_n,replaced,outputs):
    section(lines,"9. 工程产物、验收和恢复",
        f"模型版本 {config['model_version']}，运行批次 {config['run_id']}。"
        f"候选发布前通过 {number(len(checks))} 项验收，生成 {number(len(outputs)+1)} 份 CSV 及 {number(figures_n)} 张图。"
        f"运行核对 {number(len(config['input_tables']))} 张上游表及 {number(protected_file_n)} 个文件指纹。"
        "源数据在同一订单粒度准备，候选表通过检查后整体原子换名。")
    table(lines,["正式表","行数"],((name,number(n)) for name,n in counts.items()))
    previous = "上一版已保留在日志对应的表及目录。" if replaced else "首发反向映射将本阶段表恢复为候选名称。"
    lines.extend([previous+" 恢复时检查 PREPARED、PUBLISHED 和 ROLLBACK 记录，"
                  "核对实际状态后用同一条 RENAME TABLE 恢复批次，再恢复该批次文件。","",
                  "    # 在项目根目录执行",
                  "    . ./scripts/resolve_python.ps1",
                  "    $Python = Resolve-ProjectPython",
                  "    & $Python -B 'src/09_export_logistics_ml.py'",
                  "    & $Python -B 'src/09_export_logistics_ml.py' --verify-only",
                  "    & $Python -B 'src/09_export_logistics_ml.py' --verify-only --refit","",
                  "[执行日志](09_logistics_ml_execution.log) · [SQL](../sql/09_logistics_ml.sql) · "
                  "[模型工件](../artifacts/logistics_ml/) · [图表](figures/logistics_ml/) · "
                  "[开发与恢复](09_logistics_ml_development.md)",""])
    links(lines,"分类模型清单","数据质量检查结果","逐订单风险预测")
    section(lines,"10. 剩余限制与试点验证",
        "右删失、最终状态和不同阶段适用群体导致选择偏差。缺少线上入库时延、归档地址和商家变更、承诺改版时点、"
        "真实承运路线及实际物流事件完整性。因此已送达条件风险还需要全订单部署场景验证。",
        "客户与商家分组有样本和类不平衡限制。SHAP 与置换重要性解释模型分数，"
        "业务因素的因果解释需要实际试验。试点应保存触达及处置时间，监控实际确认签收、误报、"
        "复核耗时和客户体验指标。")


def development(path,outputs,counts,checks,config,protected_file_n):
    lines = ["# 第九阶段模型开发与发布记录","",f"运行批次 {config['run_id']}。",""]
    section(lines,"输入与依赖",
        f"MySQL 8.0.36 严格模式。保护阶段一至八 {number(len(config['input_tables']))} 张数据库表及 "
        f"{number(protected_file_n)} 个文件。CPU 种子 {config['seed']}，线程上限 {config['cpu_threads']}。")
    lines.extend([*(f"- {name} {version}" for name,version in sorted(config["library_versions"].items())),""])
    freeze = outputs["模型冻结配置"]
    table(lines,["场景","模型","类别加权","校准","验证 F1","验证 Brier"],
          ((r.scenario,r.model_name,r.class_weight,r.calibration_method,number(r.validation_f1,5),number(r.validation_brier,5))
           for r in freeze.itertuples(index=False)))
    section(lines,"时点与质量验证",
        "时点历史窗口通过已排序事件的左侧二分边界定位，全量检查历史事件上界并独立抽样重算。"
        "训练窗口拟合模型及预处理，调参窗口选模型，校准窗口拟合校准器，验证窗口选择校准器并冻结阈值。"
        "SHAP 背景样本来自训练，解释和置换重要性使用测试样本。",
        "[NumPy searchsorted](https://numpy.org/doc/stable/reference/generated/numpy.searchsorted.html) · "
        "[scikit-learn 概率校准](https://scikit-learn.org/stable/modules/calibration.html) · "
        "[SHAP TreeExplainer](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html)")
    section(lines,"复现与恢复",
        f"候选发布前检查 {number(len(checks))} 项。只读复跑重算特征并加载已发布模型。"
        f"确定性数据精确比较，浮点重放容差 {config['replay_atol']:.0e}。选用独立重训时用预设数值容差 {config['refit_atol']:.0e}。",
        "模型与预处理器、特征列表、时间分区、模型参数和依赖版本见模型工件。"
        "运行清单包含工件 SHA-256 和候选校验和。数据库和文件回滚按同一批次映射。"
        "备份索引 previous_output_0 至 previous_output_4 依次对应 CSV、PNG、模型工件、分析报告和开发报告。"
        "强制中断或失去换名回执时，先通过实际正式表名、候选名和日志恢复映射确认进度。")
    table(lines,["验收回读表","行数"],((name,number(n)) for name,n in counts.items()))
    lines.extend(["[运行清单](../artifacts/logistics_ml/run_manifest.json) · "
                  "[分析报告](09_logistics_ml_report.md) · [执行日志](09_logistics_ml_execution.log) · "
                  "[上游指纹](09_ml_upstream_fingerprints.json)",""])
    write(path,lines)


def write_reports(report_path,dev_path,outputs,predictions,counts,checks,config,figures_n,protected_file_n,replaced):
    """Record validated data in staged Markdown reports before atomic publication."""
    lines = ["# 第九阶段 · Olist 物流履约风险预测与可解释机器学习","",
             "主分析评估下单时预测，另以审核完成和交承运商预测进行独立及配对比较。",""]
    locked = outputs["锁定测试集模型指标"]
    primary = locked.loc[locked.model_variant.eq("T0") & locked.variant.eq("selected_calibrated")].iloc[0]
    naive = locked.loc[locked.model_variant.eq("T0") & locked.model_name.eq("Dummy")
                       & locked.variant.eq("family_selected_on_tune")].iloc[0]
    lines.extend([
        f"**锁定测试结论。** T0 的 AP 为 {number(primary.average_precision,4)}，Dummy 为 "
        f"{number(naive.average_precision,4)}。T0 和 Dummy 的 Brier 分数分别为 "
        f"{number(primary.brier_score,5)} 和 {number(naive.brier_score,5)}。"
        "这一结果支持保留回测基线和离线复核清单。上线前还需证明风险排序在后续月份稳定，"
        "并在实际可得事件、取消与未签收订单上验证适用性。","",
    ])
    sample_design(lines,outputs,config)
    features_section(lines,outputs,config)
    final,t0 = performance(lines,outputs)
    risk_section(lines,outputs,predictions)
    interpretation(lines,outputs,final,t0)
    extensions(lines,outputs)
    engineering(lines,counts,checks,config,figures_n,protected_file_n,replaced,outputs)
    write(report_path,lines)
    development(dev_path,outputs,counts,checks,config,protected_file_n)
