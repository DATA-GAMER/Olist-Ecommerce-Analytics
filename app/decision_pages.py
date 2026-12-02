"""Controlled local decision forms and data governance pages."""

import json

import pandas as pd
import streamlit as st

from bi_ui import cards, chart, dataframe, dataset, evidence, exports, fixed, heatmap, insight, number, paged, request, selected_option, table


SCENARIOS={"S01":"负向情景","S02":"保守情景","S03":"基准情景","S04":"乐观情景","S00":"零效果","S05":"高触达成本","S06":"低贡献率","S07":"高核销成本","S08":"复核容量受限","S09":"预算减少","S10":"多重不利"}
SOLVERS={"no_action":"不投入","random":"随机配置","uniform":"均匀配置","gmv":"历史 GMV 排序","rule":"简单规则","milp_base":"基准整数规划","milp_conservative":"保守情景优化","milp_robust":"最大最小稳健优化"}
EXPERIMENTS={"A":"A · 客户触达","B":"B · 筛选政策","C":"C · 物流体验","D":"D · 商家扶持"}
GROUPS={"high_spend_single":"高消费单次","high_value_recent":"高价值近期","historical_repeat_silent":"历史复购沉默","other_confirmed":"其他确认客户","other_repeat":"其他复购客户","rfm_high":"高 RFM"}
STRATEGIES={"M01":"随机触达","M02":"历史 GMV","M03":"高 RFM","M04":"高消费单次","M05":"业务规则","M06":"冻结模型","M07":"关联推荐","M08":"优惠券"}


def _numeric_grid(fields, *, columns=3, namespace=""):
    grid = st.columns(columns)
    payload = {}
    for i,(name,label,init,minimum,maximum,step) in enumerate(fields):
        with grid[i%columns]:
            precision = None if isinstance(init,int) else "%.4f" if abs(step)<.01 else "%.2f"
            payload[name] = st.number_input(label, min_value=minimum,max_value=maximum,value=init, step=step, format=precision, key=f"{namespace}_{name}")
    return payload


def _output(endpoint, submitted, payload, slot):
    if submitted:
        with st.spinner("后端正在计算…"):
            result=request(endpoint,payload=payload)
        st.session_state[slot]=result if result.data is not None else None
    return st.session_state.get(slot)


def _kv(value):
    return [{"指标":key,"结果":v if isinstance(v,str) else json.dumps(v,ensure_ascii=False)} for key,v in value.items()]


def _restore(keys):
    for key in tuple(st.session_state):
        if key.startswith(keys) and key != f"{keys}reset":
            del st.session_state[key]


def strategy():
    insight("假设情景模拟，并非实际经营收益。自然复购量与假设干预增量分别列示。")
    tab_input, tab_frozen = st.tabs(["动态策略模拟", "冻结参考及参数"])
    with tab_input:
        header = st.columns([3,1], vertical_alignment="bottom")
        with header[0]:
            preset=st.selectbox("情景预设",["S03","S02","S04","S01"],format_func=SCENARIOS.get,key="sim_preset")
        with header[1]:
            st.button("恢复默认配置",on_click=_restore,args=("sim_",),key="sim_reset",use_container_width=True)
        if st.session_state.get("sim_previous_preset") != preset:
            st.session_state["sim_previous_preset"]=preset
            st.session_state.pop("sim_result",None)
            st.session_state.pop("sim_input_effect_pct",None)
        default_effect={"S01":-.30,"S02":.50,"S03":1.20,"S04":2.20}[preset]
        with st.form("simulate_marketing",border=True):
            values=_numeric_grid([
                ("budget","总营销预算（BRL）",1000.0,0.0,100000.0,25.0),
                ("candidate_count","候选客户数",1750,0,100000,50),
                ("contact_cost","单用户触达成本（BRL）",.20,0.0,100.0,.05),
                ("effect_pct","假设增量复购率（百分点）",default_effect,-100.,100.,.05),
                ("incremental_order_value","增量订单商品金额（BRL）",150.0,0.0,10000.0,10.0),
                ("margin_pct","贡献率（%）",15.0,0.0,100.0,1.0),
                ("coupon_value","优惠券金额（BRL）",0.0,0.0,500.0,1.0),
                ("redemption_pct","券核销概率（无条件，%）",0.0,0.0,100.0,1.0),
                ("platform_pct","平台承担比例（%）",60.0,0.0,100.0,5.0),
                ("review_cost","人工复核成本（BRL/人）",0.0,0.0,100.0,.05),
                ("incremental_service_cost","其他服务成本（BRL/增量单）",1.0,0.0,500.,.10),
            ],namespace="sim_input")
            sent=st.form_submit_button("计算情景",type="primary",use_container_width=True)
        payload=dict(values,scenario=preset)
        for local,api in (("effect_pct","incremental_repurchase_rate"),("margin_pct","contribution_margin_rate"),
                          ("redemption_pct","coupon_redemption_rate"),("platform_pct","coupon_platform_share")):
            payload[api]=payload.pop(local)/100
        result=_output("strategy/simulate",sent,payload,"sim_result")
        if result and isinstance(result.data,dict):
            d=result.data
            m=d.get("metrics",{})
            displayed={**m,"roi_pct":m.get("roi"),"break_even_pp":m.get("break_even_delta_pp")}
            defs=[("allocated_quantity","可触达客户","int","预算内可配置人数"),("allocated_cost","总增量成本","money","触达、券、复核及服务"),
                  ("expected_net_benefit","假设净收益","money","增量贡献减总成本"),("roi_pct","假设 ROI","rate","净收益÷成本"),
                  ("break_even_pp","盈亏平衡增量（百分点）","float","正贡献下的成本平衡增量"),
                  ("remaining_budget","未使用预算","money","提交预算减占用预算")]
            cards(displayed,defs,context="本次交互计算",source="阶段十二单位经济模型")
            series=d.get("series",{})
            a,b=st.columns(2)
            with a:
                chart(series.get("budget",[]),"预算与净收益","budget","expected_net_benefit",mode="line",key="sim_budget",y_label="假设净收益（BRL）")
            with b:
                chart(series.get("incremental_rate",[]),"复购增量敏感性",("incremental_repurchase_rate","incremental_rate"),"expected_net_benefit",mode="line",key="sim_delta",x_label="假设增量复购比例",y_label="假设净收益（BRL）")
            parts=[{"成本": label,"金额":m.get(key)} for key,label in (("contact_cost","触达"),("coupon_cost","优惠券"),("review_cost","人工复核"),("incremental_service_cost","增量服务"))]
            a,b=st.columns(2)
            with a:
                chart(parts,"成本构成","成本","金额",key="sim_cost")
            with b:
                chart(series.get("scenarios",[]),"预设情景对照",("scenario_name","scenario"),"expected_net_benefit",key="sim_cases",y_label="假设净收益（BRL）")
            heatmap(series.get("sensitivity",[]),"贡献率 × 增量复购敏感性","contribution_margin_rate","incremental_repurchase_rate","expected_net_benefit",key="sim_heatmap")
            table(_kv(m),"计算结果与单位",key="sim_details",export=False)
            exports(d,"simulation")
            evidence(result,note="成本以 BRL 计。比例详情以 0–1 输出，复购增量输入与盈亏平衡卡以百分点表示。")
    with tab_frozen:
        default=st.selectbox("冻结情景",list(SCENARIOS),index=2,format_func=SCENARIOS.get,key="ui_frozen_scenario")
        for source,title,key in (("strategy_scenarios","冻结模拟结果","frozen_strategy"),("strategy_assumptions","冻结假设参数","frozen_assumptions"),("strategy_governance","业务准入","frozen_governance")):
            filters={"scenario":default} if source!="strategy_governance" else {}
            paged(lambda p,s,source=source,filters=filters:dataset(source,page=p,page_size=s,**filters),title,key=key)


def optimization():
    insight("优化基于明确的费用、容量及干预假设。允许零投入时，保守和稳健方案可能选择空配置。")
    submit, cross=st.tabs(["动态资源配置","跨业务冻结比较"])
    with submit:
        with st.form("optimize_resources",border=True):
            a,b=st.columns(2)
            with a:
                method=st.selectbox("优化方法",list(SOLVERS),index=5,format_func=SOLVERS.get,key="opt_method")
            with b:
                scenario=st.selectbox("优化情景",list(SCENARIOS),index=2,format_func=SCENARIOS.get,key="opt_scenario")
            nums=_numeric_grid([("budget","总预算（BRL）",1000.0,0.0,100000.0,25.0),("daily_contact_capacity","每日触达容量",125,0,10000,5),
                      ("review_capacity","人工复核容量",300,0,100000,10),("strategy_capacity","单策略容量（0 表示沿用冻结上限）",0,0,100000,20),
                      ("min_contacts","最少触达人数",0,0,100000,10),("time_limit_seconds","求解时间上限（秒）",8.0,.10,15.0,.5)],namespace="opt_input")
            a,b=st.columns(2)
            with a:
                strategies=st.multiselect("策略集合（空表示所有策略）",list(STRATEGIES),format_func=lambda k:f"{k} · {STRATEGIES[k]}",key="opt_strategies")
            with b:
                groups=st.multiselect("互斥客户分层（空表示所有分层）",list(GROUPS),format_func=GROUPS.get,key="opt_groups")
            no_action=st.checkbox("允许零投入",value=True,key="opt_allow_no_action")
            sent=st.form_submit_button("运行优化",type="primary",use_container_width=True)
        payload=dict(nums,method=method,scenario=scenario,allow_no_action=no_action)
        if not payload["strategy_capacity"]:
            del payload["strategy_capacity"]
        if strategies:
            payload["strategies"]=strategies
        if groups:
            payload["segments"]=groups
        result=_output("strategy/optimize",sent,payload,"opt_result")
        if result and isinstance(result.data,dict):
            d=result.data
            m=d.get("metrics",{})
            cards(m,[("solver_status","求解状态","float","HiGHS 或规则输出"),("feasible","可行性","float","约束核验"),
                     ("allocated_quantity","分配客户","int","互斥人群内分配"),("allocated_cost","占用预算","money","假设成本"),
                     ("expected_net_benefit","假设净收益","money","当前情景"),("worst_scenario_benefit","最坏情景收益","money","同一分配方案")],context="本次交互计算")
            if not m.get("feasible"):
                st.warning("当前约束下未确认可行解，请查看求解状态和约束明细。")
            a,b=st.columns(2)
            with a:
                chart(d.get("allocations",[]),"策略分配结构","strategy_id","allocated_quantity",color="group_id",key="opt_detail")
            with b:
                chart(d.get("scenario_results",[]),"同一方案的情景收益","scenario_id","expected_net_benefit",key="opt_scenarios",y_label="假设净收益（BRL）")
            table(d.get("constraints",[]),"约束使用量与剩余容量",key="opt_constraints")
            table(_kv(m),"求解明细",key="opt_metrics",export=False)
            ref=d.get("frozen_reference",{})
            if ref and isinstance(ref,dict):
                st.caption(f"冻结基准参数复算一致性 {ref.get('match','未适用')}")
                table(ref.get("reference_rows",[]),"冻结 1,000 BRL 参考结果",key="opt_reference",limit=12)
            exports(d,"optimization")
            evidence(result)
        frozen=dataset("strategy_allocations",page_size=50,budget=1000)
        table(frozen,"阶段十二冻结分配参考",key="opt_frozen_plan",columns=["allocation_method","budget","scenario_id","allocated_quantity","allocated_cost","expected_net_benefit","worst_scenario_benefit","solver_status"],limit=18)
    with cross:
        st.caption("客户、订单和商家使用不同资源单位。成本以 BRL 显示，覆盖数按业务分别列出。")
        paged(lambda p,s:dataset("strategy_cross",page=p,page_size=s),"跨业务情景分配",key="strategy_cross",columns=["budget","profile","business_domain","resource_unit","allocated_quantity","allocated_cost","review_units","ops_hours","solver_status"])


def experiment_lab():
    design, random, analyze = st.tabs(["样本量与功效","模拟随机分组","ITT 与统计分析"])
    with design:
        study=st.selectbox("实验类型",list(EXPERIMENTS),format_func=EXPERIMENTS.get,key="design_experiment")
        frozen=dataset("experiment_designs",page_size=40,experiment_id=study,primary_plan=True)
        frame=dataframe(frozen)
        if "primary_plan" in frame:
            frame=frame.loc[frame.primary_plan.astype(str).str.lower().isin(["true","1","1.0"])]
        table(frame,"阶段十二冻结主设计",key="design_frozen",columns=["experiment_id","active_arm","primary_endpoint","baseline_rate","mde","required_total","available_n","observed_pool_power","available_mde","feasibility_status"],limit=8)
        fixed("历史可用规模用于情景可行性估算，实际入组资格另行核实。")
        base=frame.iloc[0].to_dict() if len(frame) else {}
        with st.form("experiment_design",border=True):
            cols=st.columns(3)
            with cols[0]:
                operation=st.selectbox("计算目标",["sample-size","power"],format_func={"sample-size":"样本量与最小可检测效应","power":"给定样本的功效"}.get,key=f"design_mode_{study}")
            with cols[1]:
                adjustment=st.selectbox("多重比较校正",["bonferroni","holm","none"],key=f"design_correction_{study}")
            with cols[2]:
                mode=st.selectbox("处理效应输入方式",["绝对 MDE（百分点）","相对 MDE（%）","实验组事件率（%）"],key=f"design_effect_input_{study}")
            values=_numeric_grid([
                ("baseline_pct","对照组事件率（%）",max(.001,min(99.9,100*float(base.get("baseline_rate",.015)))),.001,99.9,.05),
                ("effect","所选口径的效应数值",100*float(base.get("mde",.005)),-99.,100.,.05),
                ("alpha","显著性水平",.05,.0001,.25,.005),
                ("power","目标功效",.80,.50,.999,.05),
                ("groups","实验组数量",3,2,6,1),("ratio","对照组 / 干预组",1.0,.25,4.0,.25),
                ("attrition_pct","失访率（%）",10.0,0.0,90.0,1.0),
                ("icc","ICC",float(base.get("icc") or 0),0.0,.99,.01),
                ("mean_cluster_size","平均群大小",float(base.get("cluster_mean_orders") or 1),1.,1000.,1.),
                ("cluster_cv","群规模变异系数",float(base.get("cluster_imbalance_cv") or 0),0.,10.,.10),
                ("available_n","可用随机化单位数",int(base.get("available_n") or 1500),0,10000000,100),
                ("sample_per_arm","功效以上述每组样本计算",500,2,10000000,100),
            ],namespace=f"design_{study}")
            submitted=st.form_submit_button("计算样本量与功效",type="primary",use_container_width=True)
        body={**values,"experiment_id":study,"correction":adjustment}
        body["baseline_rate"]=body.pop("baseline_pct")/100
        body["attrition"]=body.pop("attrition_pct")/100
        alternate={"绝对 MDE（百分点）":"mde","相对 MDE（%）":"relative_mde","实验组事件率（%）":"experimental_rate"}[mode]
        body[alternate]=body.pop("effect")/100
        if operation == "sample-size":
            body.pop("sample_per_arm")
        result=_output(f"experiments/{operation}",submitted,body,f"design_result_{study}")
        if result and isinstance(result.data,dict):
            d=result.data
            cards(d.get("metrics",{}),[("required_active_arm_n","干预组所需单位","int","校正和失访后的单组"),("required_total","总样本量","int","按当前分组比例"),
                    ("sample_gap","样本缺口","int","当前可用与所需差额"),("observed_pool_power","可用样本功效","rate","当前容量"),
                    ("available_mde","可检测绝对效应","pp","按可用容量"),("design_effect","设计效应","float","ICC 与簇大小")],context="本次交互计算")
            curves=d.get("curves",{})
            if isinstance(curves,list):
                chart(curves,"样本量与功效","sample_per_arm","power",mode="line",key="exp_power",percent_y=True)
            elif isinstance(curves,dict):
                choices=[("power","样本量与功效",("sample_per_arm","n"),"power"),("mde","最小可检测效应与样本量",("mde","absolute_mde"),("required_total","sample_total","sample_per_arm"))]
                for k,title,x,y in choices:
                    chart(curves.get(k,[]),title,x,y,mode="line",key=f"exp_{k}",percent_y=k=="power")
            dimensions={"mde":"MDE","baseline_rate":"基线率","icc":"ICC","ratio":"分组比例","correction":"多重比较阈值"}
            sensitivity=d.get("power_sensitivity",{})
            if sensitivity:
                choice=st.selectbox("功效敏感性维度",list(dimensions),format_func=dimensions.get,key=f"power_dimension_{study}")
                axis="adjusted_alpha" if choice=="correction" else choice
                fig_a,fig_b=st.columns(2)
                with fig_a:
                    chart(sensitivity.get(choice,[]),"参数变化与样本量",axis,"required_total",mode="line",x_label=dimensions[choice],y_label="随机化单位数",key="exp_sensitivity_size")
                with fig_b:
                    chart(sensitivity.get(choice,[]),"参数变化与功效",axis,"power",mode="line",x_label=dimensions[choice],y_label="功效",percent_y=True,key="exp_sensitivity_power")
            table(_kv(d.get("metrics",{})),"实验设计计算明细",key="design_detail",export=False)
            exports(d,"sample_size")
            evidence(result)
    with random:
        insight("SIMULATED_NOT_OBSERVED · 模拟随机分组仅供设计验证。")
        with st.form("randomize_experiment"):
            a,b=st.columns(2)
            with a:
                experiment=st.selectbox("随机分组实验",list(EXPERIMENTS),format_func=EXPERIMENTS.get,key="rand_exp")
            with b:
                method=st.selectbox("随机化方法",["stratified","complete","blocked","cluster"],format_func={"stratified":"分层","complete":"完全","blocked":"区组","cluster":"整群"}.get,key="rand_method")
            values=_numeric_grid([("n_units","分组单位数",300,3,2000,50),("seed","随机种子",42,0,2**32-1,1),("ratio","对照组 / 干预组",1.0,.25,4.,.25),("block_size","区组大小",24,6,100,6)],namespace="rand_inputs")
            sent=st.form_submit_button("运行模拟分组",type="primary",use_container_width=True)
        result=_output("experiments/randomize",sent,dict(values,experiment_id=experiment,method=method),"rand_result")
        if result and isinstance(result.data,dict):
            d=result.data
            for name,title in (("summary","分组人数及比例"),("balance","基线平衡及 SMD"),("srm","样本比例诊断"),("assignments","前 100 条模拟分组记录")):
                payload=d.get(name,[])
                table(payload,title,key=f"rand_{name}",limit=100,export=name!="assignments")
            evidence(result)
    with analyze:
        insight("默认数据为 SIMULATED_NOT_OBSERVED。上传结果按原始随机分组分析，并保留数据来源和验证限制。")
        with st.form("analyze_experiment"):
            study=st.selectbox("ITT 分析实验",list(EXPERIMENTS),format_func=EXPERIMENTS.get,key="analysis_experiment")
            source=st.file_uploader("可选 · 上传分组和结局 JSON",type=["json"],help="对象须含 assignments 与 outcomes 两个数组。未上传时运行合成示例。",key="exp_upload")
            alpha=st.number_input("分析显著性水平",min_value=.0001,max_value=.25,value=.05,step=.005,format="%.4f",key="analysis_alpha")
            adjust=st.selectbox("CUPED 干预前协变量",["","baseline_gmv","baseline_volume","baseline_risk"],format_func=lambda t:t or "无",key="analysis_covariate")
            sent=st.form_submit_button("执行 ITT 分析",type="primary",use_container_width=True)
        payload=dict(experiment_id=study,alpha=alpha)
        if adjust:
            payload["pre_treatment_covariate"]=adjust
        if sent and source:
            try:
                if source.size>2_000_000:
                    raise ValueError("JSON 大于 2 MB")
                decoded=json.loads(source.getvalue())
                if not isinstance(decoded,dict) or set(decoded)!={"assignments","outcomes"} or any(not isinstance(v,list) for v in decoded.values()):
                    raise ValueError("JSON 必须包含 assignments 与 outcomes 数组")
                payload.update(decoded)
            except (ValueError, UnicodeError) as exc:
                st.error(f"上传格式无效 · {exc}")
                sent=False
        result=_output("experiments/analyze",sent,payload,"analysis_result")
        if result and isinstance(result.data,dict):
            d=result.data
            st.caption(f"会话结果来源 {d.get('source', '请查看证据元数据')}")
            table(d.get("results",[]),"分析对比与估计",key="experiment_itt",limit=20)
            exports(d,"experiment_analysis")
            evidence(result)
        paged(lambda p,s:dataset("experiment_simulation",page=p,page_size=s),"冻结实验模拟性能",key="experiment_simulation",columns=["experiment_id","simulation_id","sample_per_arm","simulated_effect","repetitions","type1_error","empirical_power","ci_coverage","rejection_mcse","data_nature"],page_size=12)


def governance():
    status=request("system/status")
    versions=request("system/versions")
    quality=request("system/data-quality")
    summary=status.data if isinstance(status.data,dict) else {}
    values={**summary,"database_connected":summary.get("database",{}).get("connected") if isinstance(summary.get("database"),dict) else summary.get("database_connected")}
    cards(values,[("data_source","当前数据来源","float","当前服务连接模式"),("database_connected","当前 MySQL 连接","float","本会话连接探针"),("application_version","应用版本","float","运行中应用版本"),("data_cutoff","历史参考日","float","冻结历史参考日期")],context="系统状态")
    tabs=st.tabs(["版本与验收","指标字典","数据服务状态","证据目录"])
    with tabs[0]:
        if isinstance(versions.data,dict):
            version_rows = versions.data.get("phases", [])
            table(version_rows,"阶段版本与正式回执",key="governance_versions",
                  columns=["phase","name","research_version","release_version","official_tables","row_count","passed_database_checks","status"])
            st.caption(f"正式回执范围 {versions.data.get('official_tables')} 张表")
        if st.button("重新检查上游指纹",type="primary",key="audit_inputs"):
            # This request deliberately bypasses the Streamlit read cache if the backend
            # exposes the read-only audit action.
            with st.spinner("正在验证文件和可用的数据表…"):
                st.session_state["quality_result"]=request("system/data-quality",{"verify_files":True})
        if summary.get("data_source")=="MYSQL" and st.button("复验当前数据库指纹",key="audit_mysql"):
            with st.spinner("正在读取正式表校验和…"):
                st.session_state["quality_result"]=request("system/data-quality",{"verify_database":True})
        selected=st.session_state.get("quality_result",quality)
        data=selected.data
        table(_kv(data) if isinstance(data,dict) else selected,"历史验收与当前会话核验",key="governance_qa")
    with tabs[1]:
        metrics=request("metrics")
        frame=dataframe(metrics)
        needle=st.text_input("搜索指标",placeholder="指标名称、ID、公式或来源表",key="metrics_query").strip().casefold()
        if needle and not frame.empty:
            frame=frame[frame.astype(str).apply(lambda row:needle in " ".join(row).casefold(),axis=1)]
        table(frame,"统一指标目录",key="metric_catalog",limit=100)
        if "metric_id" in frame:
            choice=selected_option("指标解释",frame.metric_id.dropna().astype(str).tolist(),key="metric_detail")
            if choice:
                info=request(f"metrics/{choice}")
                table(_kv(info.data) if isinstance(info.data,dict) else info,"指标定义",key="metric_explain")
        evidence(metrics)
    with tabs[2]:
        table(_kv(summary),"运行状态",key="platform_status",export=False)
    with tabs[3]:
        st.write("冻结版资产包括正式表目录、指标词典、证据摘要及后续工具定义。")
        for kind,title in (("schema","数据库结构目录"),("evidence","历史证据目录")):
            result=request(f"system/{kind}",quiet=True)
            if result.data is not None:
                item=result.data
                if isinstance(item,dict):
                    item=next((item[key] for key in ("tables","evidence","records","items","sources") if isinstance(item.get(key),list)),_kv(item))
                table(item,title,key=f"catalog_{kind}",limit=25)
        st.caption("项目工件目录 artifacts/bi_platform 下可查看完整结构化目录。")
    evidence(status,versions,quality,note="历史正式验收、当前连接和本次指纹复验各自独立记录。")
