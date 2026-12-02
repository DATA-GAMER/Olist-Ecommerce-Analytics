"""Historical analysis pages backed by the Phase 13 API."""

from datetime import date
from urllib.parse import quote

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bi_ui import (Result, cards, chart, dataframe, dataset, evidence, first_column, fixed, heatmap, insight, number, paged,
                   query_context, request, selected_option, subtitle, table)


KPI = {
    "gmv": ("商品 GMV", "compact_money", "已送达订单商品金额，不含运费"),
    "orders": ("订单量", "int", "匹配的唯一订单数"),
    "customers": ("独立客户", "int", "匹配订单的稳定客户去重"),
    "aov": ("平均订单商品额", "money", "已送达有效商品额 ÷ 已知金额订单"),
    "active_sellers": ("活跃商家", "int", "有匹配成交明细的商家数"),
    "products": ("活跃商品", "int", "有匹配成交明细的商品数"),
    "completion_rate": ("订单完成率", "rate", "已送达订单 ÷ 匹配订单"),
    "cancellation_rate": ("订单取消率", "rate", "取消订单 ÷ 匹配订单"),
    "repurchase_rate": ("跨日复购率", "rate", "在窗内多个自然日购买的客户占有效购买客户比例"),
    "delivery_days": ("平均配送时长（天）", "float", "可测量的已送达订单"),
    "late_rate": ("逾期率", "rate", "超过承诺日期 ÷ 可判定的已送达订单"),
    "review_score": ("平均评价（分）", "float", "有评分的已送达订单的平均评价"),
    "negative_rate": ("负面评价率", "rate", "评价不高于 2 分的已送达订单 ÷ 有效评分订单"),
    "items": ("商品件数", "int", "销售明细中的件数"),
    "payment": ("支付金额", "compact_money", "订单级支付合计"),
    "freight": ("运费", "compact_money", "运费合计"),
    "gmv_per_buyer": ("商品客单价", "money", "已送达商品额 ÷ 去重购买客户"),
}


def _kpis(kpis, keys, context):
    cards(kpis.data or {}, [(key, *KPI[key]) for key in keys], context=context, source=kpis.meta.get("source_version", "指标服务"))


def _period(options, namespace, *, detailed=False):
    data = options if isinstance(options, dict) else {}
    left, right = date.fromisoformat(data.get("date_min") or "2016-09-01"), date.fromisoformat(data.get("date_max") or "2018-10-18")
    end = min(right, date(2018, 7, 31))
    columns = st.columns([1.45, .9, .8] if not detailed else [1.45, .85, .95, .8])
    with columns[0]:
        chosen = st.date_input("历史订单日期", value=(left, end), min_value=left, max_value=right, format="YYYY-MM-DD", key=f"{namespace}_dates")
    with columns[1]:
        state = selected_option("收货州", data.get("states", []), key=f"{namespace}_state")
    with columns[2]:
        period = st.selectbox("时间粒度", ["month", "quarter", "year"], format_func={"month":"月度", "quarter":"季度", "year":"年度"}.get, key=f"{namespace}_period")
    if len(chosen) != 2:
        st.info("请选择完整的历史起止日期。")
        return None
    params = dict(start_date=str(chosen[0]), end_date=str(chosen[1]), state=state, period=period)
    if detailed:
        with columns[3]:
            params["status"]=selected_option("订单状态", data.get("statuses", []), key=f"{namespace}_status")
        cols = st.columns(3)
        with cols[0]:
            params["city"] = selected_option("收货城市", data.get("cities", []), key=f"{namespace}_city")
        with cols[1]:
            params["category"] = selected_option("商品品类", data.get("categories", []), key=f"{namespace}_category")
        with cols[2]:
            seller = st.text_input("商家 ID", max_chars=32, placeholder="精确匹配（可留空）", key=f"{namespace}_seller")
            params["seller_id"] = seller.strip() or None
    return params


def _scope(namespace, *, all_scope=False):
    values = ["strict", "main", ""] if all_scope else ["strict", "main"]
    return st.selectbox("统计口径", values, format_func={"strict":"严格确认窗", "main":"主研究窗", "":"全部口径"}.get, key=f"{namespace}_scope") or None


def _small(name, title, x, y, key, **kwargs):
    filters = kwargs.pop("filters", {})
    frame = dataset(name, page_size=100, **filters)
    chart(frame, title, x, y, key=key, **kwargs)
    return frame


def _drill(prefix, label, key, *, initial=None):
    with st.form(f"form_{key}"):
        ident = st.text_input(label, value=initial or "", max_chars=100, placeholder="粘贴完整标识")
        go = st.form_submit_button("查询明细", type="primary")
    if go:
        st.session_state[f"selected_{key}"] = ident.strip()
    ident = st.session_state.get(f"selected_{key}")
    if not ident:
        return None
    return request(prefix + quote(ident, safe=""))


def overview():
    availability = request("sales/options")
    params = _period(availability.data, "overview")
    if params is None:
        return
    context = query_context(params["start_date"], params["end_date"])
    totals = {key:value for key,value in params.items() if key!="period"}
    kpi = request("overview/kpis", totals)
    _kpis(kpi, tuple(KPI)[:13], context)
    view = st.radio("经营总览视图", ("经营走势", "品类与市场", "履约与体验"), horizontal=True, key="overview_section")
    note = "商品 GMV、支付和运费分别统计。部分观察期的同比、环比不推断。客户数不能跨期加总。"
    if view == "品类与市场":
        region = request("sales/regions", totals)
        payments = request("sales/payments", totals)
        first, second = st.columns(2)
        with first:
            fixed("品类与集中度面板采用独立冻结窗口，不随历史订单筛选联动。")
            category = _small("category", "商品品类销售排名", ("category_name_en","category_id"), ("gmv","gmv_brl"),"overview_categories", y_label="商品 GMV（BRL）")
        with second:
            chart(region, "州级经营规模", ("state","customer_state","region","period"), "gmv", y_label="商品 GMV（BRL）", x_label="收货州", key="overview_state_chart")
        first, second = st.columns(2)
        with first:
            chart(payments, "支付方式", ("payment_type","payment_method","method"), ("payment","payment_value","orders","count","payment_count"), key="overview_payment")
        with second:
            concentration = _small("seller_concentration", "商家贡献曲线", ("seller_share_pct","seller_rank"), ("cumulative_gmv_pct","gmv_share_pct"), "overview_concentration", mode="line", y_label="累计 GMV 比例（%）")
        evidence(kpi, region, payments, category, concentration, note=note)
        return

    historical = request("overview/trends", params)
    trend = dataframe(historical)
    if view == "经营走势":
        if {"period","orders"}.issubset(trend) and trend.orders.notna().any():
            eligible = trend.loc[trend.complete_period.eq(True)] if "complete_period" in trend else trend
            eligible = eligible.loc[pd.to_numeric(eligible.orders,errors="coerce").gt(0)]
            if not eligible.empty:
                row = eligible.loc[eligible.orders.idxmax()]
                insight(f"当前筛选中，完整观察期内订单量最高的期间是 {row.period}，共 {number(row.orders, 'int')} 笔。")
        first, second = st.columns([1.42,1])
        with first:
            chart(trend,"销售规模走势", "period", "gmv", mode="line", y_label="商品 GMV（BRL）", key="overview_gmv")
        with second:
            chart(trend,"订单规模走势", "period", "orders", mode="line", key="overview_orders")
        first, second = st.columns(2)
        with first:
            chart(trend,"客户规模", "period", "customers", mode="line", key="overview_customers")
        with second:
            chart(trend,"商品客单价", "period", "gmv_per_buyer", mode="line", y_label="商品客单价（BRL/客户）", key="overview_buyer_gmv")
    else:
        first, second = st.columns(2)
        with first:
            chart(trend,"物流逾期率", "period", "late_rate", mode="line", percent_y=True, key="overview_late")
        with second:
            chart(trend,"客户满意度", "period", "review_score", mode="line", key="overview_rating")
    evidence(kpi, historical, note=note)


def sales():
    availability = request("sales/options")
    params = _period(availability.data,"sales",detailed=True)
    if params is None:
        return
    totals = {k:v for k,v in params.items() if k!="period"}
    kpi = request("overview/kpis",totals)
    trend = request("sales/monthly",params)
    _kpis(kpi,("gmv","orders","aov","items","payment","freight"),query_context(params["start_date"], params["end_date"]))
    time, geo, payment, detail = st.tabs(["销售趋势", "区域与状态", "支付结构", "订单明细"])
    with time:
        metric = st.selectbox("走势指标", ["gmv","orders","aov","gmv_per_buyer","items","payment","freight"], format_func=lambda k: KPI[k][0], key="sales_trend_metric")
        chart(trend,"趋势与期间对照", "period", metric, mode="line", y_label=KPI[metric][0]+("（BRL）" if metric in {"gmv","aov","gmv_per_buyer","payment","freight"} else ""), key="sales_time")
        frame=dataframe(trend)
        if {"period","gmv","complete_period"} <= set(frame):
            frame=frame.sort_values("period").copy()
            valid=frame.gmv_growth_rate.notna() if "gmv_growth_rate" in frame else pd.Series(False,index=frame.index)
            prices=pd.to_numeric(frame.gmv,errors="coerce")
            frame["商品 GMV 绝对变化（BRL）"]=prices.diff().where(valid)
            if {"priced_orders","aov"} <= set(frame):
                counts, amount = frame.priced_orders, frame.aov
                frame["笔数贡献（BRL）"] = (counts.diff()*amount.shift()).where(valid)
                frame["均额贡献（BRL）"] = (counts*amount.diff()).where(valid)
            table(Result(frame.to_dict("records"),trend.meta,[]),"完整连续期间比较",
                  columns=["period","gmv","orders","aov","gmv_per_buyer","items","complete_period","商品 GMV 绝对变化（BRL）","笔数贡献（BRL）","均额贡献（BRL）"],key="period_change")
    with geo:
        regions=request("sales/regions",totals)
        chart(regions,"区域经营规模",("state","customer_state","region"),"gmv",y_label="商品 GMV（BRL）",key="sales_geo")
        table(regions,"区域经营数据",key="sales_regions",limit=50)
    with payment:
        pays=request("sales/payments",totals)
        chart(pays,"支付方式构成",("payment_type","payment_method","method"),("payment","payment_value","orders","count","payment_count"),key="sales_payment")
        table(pays,"支付与分期明细",key="sales_payment_data",limit=50)
    with detail:
        fingerprint=tuple(sorted(params.items()))
        if st.session_state.get("sales_order_filter")!=fingerprint:
            st.session_state["sales_order_filter"]=fingerprint
            st.session_state["page_sales_orders"]=1
        paged(lambda page,size: request("sales/orders",dict(totals,page=page,page_size=size)),"订单记录",key="sales_orders",columns=["order_id","purchase_date","customer_state","customer_city","status","gmv","freight","payment","items","delivery_days","late_flag","review_score"])
        row = _drill("sales/orders/","订单 ID","order_drill")
        if row and isinstance(row.data,dict):
            table(row.data.get("order",{}),"订单概况",key="order_head",export=False)
            table(row.data.get("items",[]),"订单商品明细",key="order_lines")
            evidence(row)
    evidence(kpi,trend,note="品类和商家筛选按订单命中，商品金额口径见 API 元数据。GMV、运费及支付金额分别列示。")


def customers():
    segments=dataset("segments",page_size=50)
    frame=dataframe(segments)
    fixed("RFM 分数、阈值与分层沿用阶段五冻结快照。客户明细按稳定客户 ID 精确查询。")
    if "user_count" in frame:
        vals=dict(users=frame.user_count.sum(),total_gmv=frame.gmv.sum() if "gmv" in frame else None,
                  high=int(frame.loc[frame.segment_label.astype(str).str.contains("高价值"),"user_count"].sum()) if "segment_label" in frame else None)
        rfm_core = dataframe(dataset("rfm",page_size=12))
        if {"cutoff_date","valid_users","cutoff_month_first_observed_users","single_purchase_rate_pct"} <= set(rfm_core):
            primary = rfm_core.loc[rfm_core.cutoff_date.eq("2018-07-31") & rfm_core.valid_users.eq(vals["users"])]
            if not primary.empty:
                vals.update(primary.iloc[0][["cutoff_month_first_observed_users","single_purchase_rate_pct"]].to_dict())
        cards(vals,[("users","客户数","int","互斥分层的用户合计"),("total_gmv","客户商品 GMV","compact_money","分层 GMV 合计"),
                    ("high","标注高价值客户","int","冻结分层名称中含高价值的客户数"),
                    ("cutoff_month_first_observed_users","截止月首购客户","int","本数据中首次观察到的购买"),
                    ("single_purchase_rate_pct","单次购买客户占比","percent","有效订单数为一的客户")])
    main, dist, drill = st.tabs(["RFM 分层", "频次与集中度", "客户下钻"])
    with main:
        a,b=st.columns(2)
        with a:
            chart(segments,"分层规模",("segment_label","segment_code"),"user_count",key="rfm_segments",top=24)
        with b:
            chart(segments,"消费与购买频次矩阵",("avg_order_count","avg_orders"),("avg_gmv_per_customer","avg_user_gmv_brl"),mode="scatter",color=("segment_label","segment_code"),key="rfm_matrix",x_label="平均订单数",y_label="人均商品 GMV（BRL）",hover=["user_count","avg_recency_days"])
        a,b=st.columns(2)
        with a:
            chart(segments,"分层 GMV 贡献",("segment_label","segment_code"),"gmv_share_pct",key="rfm_gmv_share",y_label="GMV 占比（%）")
        with b:
            matrix = dataframe(dataset("rfm_matrix",page_size=200))
            if {"r_score","m_score","user_count"} <= set(matrix):
                cells=matrix.groupby(["r_score","m_score"],as_index=False).user_count.sum()
                heatmap(cells,"R × M 价值分布","r_score","m_score","user_count",key="rfm_heat")
        choices=frame.segment_code.dropna().astype(str).unique().tolist() if "segment_code" in frame else []
        segment=selected_option("客户分层",choices,key="rfm_segment_selection")
        selected=frame if not segment or "segment_code" not in frame else frame.loc[frame.segment_code.eq(segment)]
        table(selected.to_dict("records"),"分层指标",columns=["segment_label","user_count","user_share_pct","gmv","gmv_share_pct","avg_gmv_per_customer","avg_order_count","avg_recency_days","repeat_customer_rate_pct"],key="rfm_segments_detail")
    with dist:
        a,b=st.columns(2)
        with a:
            _small("frequency","订单频次分布","order_count","user_count","frequency",top=30)
        with b:
            _small("spend","购买金额分布","amount_band","user_count","spend",top=30)
        _small("customer_concentration","客户 GMV 累计贡献","top_user_pct","gmv_share_pct","customer_concentration",mode="line",x_label="头部客户占比（%）",y_label="GMV 占比（%）")
    with drill:
        result=_drill("customers/","稳定客户 ID（customer_unique_id）","customer_drill")
        if result and isinstance(result.data,dict):
            table(result.data.get("customer",{}),"客户概况",key="customer_profile",export=False)
            table(result.data.get("orders",[]),"历史订单",columns=["order_id","purchase_date","status","gmv","freight","delivery_days","late_flag","review_score"],key="customer_orders")
            evidence(result)
    evidence(segments,note="跨日购买事件和订单级复购是不同口径。客户明细限制为本次查询，并使用稳定客户 ID。")


def retention():
    fixed("阶段六冻结结果。KM 保留原风险集、成熟性判定及右删失定义。")
    rates=dataset("retention_rates",page_size=50)
    rate=dataframe(rates)
    if {"snapshot_id","repeat_definition","repeat_rate_pct"} <= set(rate):
        snapshots=rate.snapshot_id.dropna().astype(str).unique().tolist()
        choose=st.selectbox("冻结观察窗",snapshots,key="retention_snapshot")
        active=rate.loc[rate.snapshot_id.eq(choose)]
        vals=dict(zip(active.repeat_definition,active.repeat_rate_pct))
        cards(vals,[(key,{"order":"订单级复购率","cross_day":"跨日复购率","cross_month":"跨月复购率"}.get(key,key),"percent","阶段六冻结分母") for key in vals])
    else:
        choose=None
    cohort, km, comparison=st.tabs(["Cohort 留存","KM 生存曲线","复购口径"])
    with cohort:
        c=dataset("cohort",page_size=100)
        df=dataframe(c)
        if "cohort_month" in df and any(col.startswith("M") and col[1:].isdigit() for col in df):
            columns=[col for col in df if col.startswith("M") and col[1:].isdigit()]
            wide=df.melt(id_vars=["cohort_month"],value_vars=columns,var_name="观察月序",value_name="留存率")
            heatmap(wide.to_dict("records"),"原始冻结 Cohort 留存热力图","cohort_month","观察月序","留存率",key="cohort_heatmap")
        elif {"cohort_month","month_offset","retention_rate"} <= set(df):
            heatmap(c,"Cohort 留存热力图","cohort_month","month_offset","retention_rate",key="cohort_heatmap")
        table(c,"Cohort 留存明细",key="cohort_values",limit=30)
        _small("retention_months","月度新老用户",("purchase_month","period"),("returning_users","repeat_users"),"retention_months",mode="line")
    with km:
        defin=selected_option("生存事件定义",["cross_day","order","cross_month"],key="survival_event",include_all=False)
        filters={"scope":choose,"event_definition":defin}
        kmdata=dataset("survival",page_size=200,**filters)
        df=dataframe(kmdata)
        if choose and "snapshot_id" in df and df.snapshot_id.eq(choose).any():
            df=df.loc[df.snapshot_id.eq(choose)]
        chart(df.to_dict("records"),"累计复购概率",("timeline_days","day"),"cumulative_probability",mode="line",color="event_definition",key="survival",percent_y=True,hover=["at_risk","events","censored","lower_95","upper_95"])
        paged(lambda page,size:dataset("survival",page=page,page_size=size,**filters),"冻结风险集与删失明细",key="survival_table",columns=["snapshot_id","event_definition","timeline_days","cumulative_probability","lower_95","upper_95","at_risk","events","censored"])
    with comparison:
        table(rates,"口径及分母",key="retention_rates")
        same_day=dataset("retention_same_day",page_size=20)
        table(same_day,"同日重复下单与跨日复购",key="repeat_same_day")
        gaps=dataset("repurchase_gaps",page_size=100)
        chart(gaps,"首次复购间隔",("day_band","interval_band"),("repeat_users","user_count"),color="repeat_definition",key="gaps_chart")
        table(gaps,"首次复购间隔人数",key="gaps_detail")
    evidence(rates,note="同日重复下单、跨日复购和跨月复购采用各自的时间与事件定义。")


def products():
    data=dataset("category",page_size=100)
    frame=dataframe(data)
    competition=dataset("category_competition",page_size=100,scope="strict")
    fields=("category_id","category_name_en","gmv","units_sold","distinct_orders","avg_selling_price")
    tabs=st.tabs(["品类规模", "竞争与增长", "品类下钻"])
    with tabs[0]:
        picked=chart(data,"品类 GMV 排名",("category_id","category_name_en"),("gmv","gmv_brl"),key="category_rank",top=16,y_label="商品 GMV（BRL）",interactive=True,hover=["category_name_en","distinct_orders","units_sold"])
        if picked and picked.selection.points:
            st.session_state["picked_category"]=str(picked.selection.points[0].get("x",""))
        table(data,"品类经营指标",columns=fields,key="category_summary")
        rank=dataset("product_rank",page_size=50)
        table(rank,"冻结商品销售排名",key="product_rank",columns=["ranking_type","ranking_position","product_id","category_id","gmv","units_sold","order_count","avg_selling_price"],limit=40)
    with tabs[1]:
        a,b=st.columns(2)
        with a:
            chart(competition,"品类竞争矩阵",("gmv_brl","gmv"),"hhi",mode="scatter",color="quadrant",key="category_hhi",hover=["category_id","sellers","orders"],x_label="商品 GMV（BRL）",y_label="商家 HHI")
        with b:
            _small("category_growth","品类规模与增长",("current_gmv","gmv_brl"),("gmv_yoy_pct","growth_rate"),"category_growth",mode="scatter",color="growth_segment",hover=["category_id","prior_gmv"],x_label="当前窗商品 GMV（BRL）",y_label="匹配比较期增速（%）")
        _small("category_repeat","首购品类与跨日复购",("first_purchase_category_label","first_purchase_category_id"),"cross_day_repeat_rate_pct","cat_repeat",top=15,hover=["horizon_days","eligible_users","repeat_users"],filters={"horizon_days":90})
        _small("product_concentration","头部商品累计贡献","gmv_rank","cumulative_gmv_share_pct","products_concentration",mode="line",y_label="累计商品 GMV（%）")
        table(competition,"集中度与供给指标",key="category_competition",columns=["category_id","orders","sellers","products","gmv_brl","hhi","top5_share","quadrant"])
    with tabs[2]:
        cp=st.session_state.get("picked_category")
        cat=st.selectbox("品类",[""]+frame.category_id.dropna().astype(str).tolist() if "category_id" in frame else [""],index=1+frame.category_id.tolist().index(cp) if cp and "category_id" in frame and cp in frame.category_id.tolist() else 0,format_func=lambda x:x or "请选择…",key="category_drill")
        if cat:
            result=request("products/category-detail/"+quote(cat,safe=""))
            if isinstance(result.data,dict):
                table(result.data.get("products",[]),"品类商品",key="category_products")
                table(result.data.get("sellers",[]),"品类相关商家",key="category_sellers")
                evidence(result)
    evidence(data,competition,note="商品明细用于品类经营。订单指标按品类内订单去重。跨品类计数不直接相加。")


def sellers():
    scope=_scope("seller")
    segment = dataset("seller_segments",page_size=100,scope=scope)
    snapshot = dataframe(dataset("seller_overview",page_size=20,scope=scope))
    if not snapshot.empty:
        cards(snapshot.iloc[0].to_dict(),[("dimension_sellers","商家总数","int","冻结商家维度"),
             ("active_sellers","活跃商家数","int","观察窗内有有效交易"),("gmv_brl","商家商品 GMV","compact_money","已送达有效商品明细")])
    stages, risks, details=st.tabs(["贡献与活跃", "风险与商家分层", "商家下钻"])
    with stages:
        a,b=st.columns(2)
        with a:
            _small("seller_concentration","商家累计贡献曲线",("seller_share_pct","seller_rank"),("cumulative_gmv_pct","gmv_share_pct"),"seller_cum",mode="line")
        with b:
            _small("seller_transition","月度商家活跃变化",("purchase_month","period"),("active_sellers","active_seller"),"seller_changes",mode="line")
        growth=dataset("seller_growth",page_size=100)
        table(growth,"完整月份经营变化分解",key="seller_growth",columns=["purchase_month","coverage_status","actual_delta_brl","first_contribution_brl","resumed_contribution_brl","continuing_growth_brl","continuing_decline_brl","stopped_contribution_brl"],limit=24)
        decomposition = dataframe(growth)
        if {"comparison_eligible","purchase_month"} <= set(decomposition):
            decomposition = decomposition.loc[decomposition.comparison_eligible.eq(True)].sort_values("purchase_month")
            if not decomposition.empty:
                months = decomposition.purchase_month.tolist()
                month = st.selectbox("完整商家贡献对比月份",months,index=len(months)-1,key="seller_waterfall_month")
                picked = decomposition.loc[decomposition.purchase_month.eq(month)].iloc[0]
                fields = {
                    "first_contribution_brl":"新增", "resumed_contribution_brl":"恢复", "continuing_growth_brl":"存续增长",
                    "continuing_decline_brl":"存续下降", "stopped_contribution_brl":"停止交易", "actual_delta_brl":"实际变化",
                }
                if set(fields) <= set(picked.index):
                    subtitle("商家经营变化瀑布图")
                    figure = go.Figure(go.Waterfall(x=list(fields.values()),y=[picked[key] for key in fields],
                                                   measure=["relative"]*5+["total"], connector={"line":{"color":"#80a1b5"}}))
                    figure.update_layout(template="plotly_white",height=320,yaxis_title="商品 GMV 变化（BRL）",
                                         margin=dict(l=30,r=20,t=12,b=38))
                    st.plotly_chart(figure, use_container_width=True, key="seller_growth_waterfall")
        paged(lambda p,s:dataset("seller_performance",page=p,page_size=s,scope=scope),"商家经营指标",key="seller_overview",columns=["seller_id","seller_state","orders","gmv_brl","active_months","categories","segment_label"])
    with risks:
        risk=dataset("seller_priority",page_size=100)
        chart(risk,"商家 GMV 与服务风险",("gmv_brl","gmv"),("service_risk","service_priority_score"),mode="scatter",color="quality_code",x_label="商品 GMV（BRL）",y_label="服务风险评分",key="seller_matrix",hover=["seller_id","orders","late_denominator","low_review_denominator"])
        table(segment,"商家分层覆盖",key="seller_segment",columns=["segment_code","segment_label","seller_count","gmv_brl","orders","quality_eligible_sellers"])
        paged(lambda p,s:dataset("seller_quality",page=p,page_size=s,scope=scope),"服务质量与样本量",key="seller_quality",columns=["seller_id","service_orders","latency_n","late_n","review_n","mean_delivery_days","low_review_rate_pct"])
    with details:
        row=_drill("sellers/","商家 ID","seller_drill")
        if row and isinstance(row.data,dict):
            table(row.data.get("seller",{}),"商家概况",key="seller_profile",export=False)
            chart(row.data.get("monthly",[]),"商家月度 GMV","period","gmv",mode="line",y_label="商品 GMV（BRL）",key="seller_detail_month")
            table(row.data.get("categories",[]),"商家品类构成",key="seller_detail_categories")
            evidence(row)
    evidence(segment,note="成交中断反映观察窗内的记录。优先级得分仅支持人工复核。请同时检查服务风险的样本量和不确定性。")


def logistics():
    scope=_scope("logistics")
    over=dataset("logistics_overview",page_size=50,scope=scope)
    table(over,"冻结物流口径",key="logistics_overview",columns=["analysis_scope","order_count","classifiable_delivery_orders","late_orders","actual_mean_days","late_p50_days","late_p90_days","late_rate_pct","mean_late_days"],limit=8)
    tabs=st.tabs(["时效和瓶颈","线路风险","配送承诺"])
    with tabs[0]:
        a,b=st.columns(2)
        with a:
            _small("logistics_monthly","月度逾期走势",("month","month_key","purchase_month","period"),("late_rate_pct","late_rate"),"logistics_monthly",mode="line",filters={"scope": scope,"month_basis":"purchase"},x_label="月度",y_label="逾期率（%）")
        with b:
            stages=_small("logistics_stages","履约环节耗时",("stage_cn","stage","metric"),("p50_hours","median_hours","median","mean_hours"),"logistics_stages",filters={"scope":scope},y_label="中位时长（小时）")
        table(stages,"配送时长和高分位数",key="logistics_percentiles",columns=["stage_cn","valid_stage_orders","mean_hours","p50_hours","p90_hours","p95_hours"],limit=12)
        table(dataset("logistics_interstate",page_size=30,scope=scope),"同州及跨州差异",key="logistics_interstate",limit=18)
        table(dataset("logistics_bottlenecks",page_size=50,scope=scope),"冻结履约瓶颈",key="logistics_bottlenecks",limit=20)
        paged(lambda p,s:dataset("logistics_distribution",page=p,page_size=s,scope=scope),"配送耗时及延迟分布",key="logistics_distribution")
    with tabs[1]:
        origin=st.text_input("起运州或线路代码",key="route_filter",max_chars=14,placeholder="如 SP 或 SP→RJ，可留空")
        filter_route={"route":origin.strip()} if origin.strip() else {}
        routes=dataset("routes",page_size=100,scope=scope,**filter_route)
        rf=dataframe(routes)
        if {"seller_state","customer_state"} <= set(rf):
            rf["lane"]=rf.seller_state.astype(str)+" → "+rf.customer_state.astype(str)
        chart(rf.to_dict("records"), "线路逾期排名",("lane","route_id","route","entity_id"),("late_rate_pct","late_rate"),key="route_late",hover=["orders","late_orders","late_ci_low_pct","late_ci_high_pct"])
        if {"seller_state","customer_state","late_rate_pct"} <= set(rf):
            heatmap(rf,"州际逾期矩阵","seller_state","customer_state","late_rate_pct",key="route_matrix")
        paged(lambda p,s:dataset("routes",page=p,page_size=s,scope=scope,**filter_route), "线路样本",key="route_table",columns=["seller_state","customer_state","orders","late_orders","late_rate_pct","mean_delivery_days","p90_delivery_days","late_ci_low_pct","late_ci_high_pct"])
        _small("logistics_category","品类履约差异",("category_name_en","primary_category_id","category_id"),("late_rate_pct","late_rate"),"logistics_category",filters={"scope":scope},hover=["orders","classifiable_delivery_orders"])
    with tabs[2]:
        pair=dataset("promise",page_size=30)
        pf=dataframe(pair)
        if "dimension" in pf and pf.dimension.eq("overall").any():
            pf=pf.loc[pf.dimension.eq("overall")]
        chart(pf.to_dict("records"),"配送承诺与逾期权衡", "mean_promise_days", "late_rate", mode="scatter",color="policy",percent_y=True,key="promise_frontier",x_label="平均承诺时长（天）",hover=["orders","median_promise_days","p90_promise_days","observed_actual_mean_days"])
        table(pf,"同一订单样本的承诺方案",key="promise_table",columns=["policy","orders","mean_promise_days","median_promise_days","p90_promise_days","late_rate","observed_actual_mean_days","shorter_share","longer_share","pareto_efficient"])
        evidence(pair,note="每种承诺方案使用同一批实际配送记录。逾期率的变化来自承诺时点定义。")
    evidence(over)


def experience():
    scope=_scope("experience")
    result=dataset("experience_reviews",page_size=30,scope=scope)
    frame=dataframe(result)
    if len(frame):
        row=frame.iloc[0].to_dict()
        card_names=[("orders","历史订单","int"),("reviewed_orders","有效评价","int"),("review_rate","评价覆盖率","rate"),("mean_score","平均评价","float"),("positive_rate","正面评价率","rate"),("negative_rate","负面评价率","rate")]
        cards(row,[(key,label,kind,"冻结评价研究口径") for key,label,kind in card_names])
        st.caption(f"有可用文本的评价 {number(row.get('text_reviews'), 'int')} 条")
    tabs=st.tabs(["满意度与分布","关联与敏感性","葡语文本分析"])
    with tabs[0]:
        a,b=st.columns(2)
        with a:
            _small("experience_monthly","月度负面评价比例",("purchase_month","month_key","month"),"negative_rate","review_trend",mode="line",percent_y=True,filters={"scope":scope})
        with b:
            _small("experience_rating","评价等级分布",("review_score","rating","score"),("orders","n","reviewed_orders"),"rating_counts",filters={"scope":scope})
        paged(lambda p,s:dataset("experience_dimensions",page=p,page_size=s,scope=scope),"品类与商家评价差异",key="review_dimensions",columns=["dimension","group_key","orders","reviewed_orders","review_rate","mean_score","negative_rate","negative_ci_low","negative_ci_high"])
    with tabs[1]:
        a=dataset("experience_sensitivity",page_size=50)
        chart(a,"历史关联敏感性",("specification","model"),"odds_ratio",key="review_or",hover=["ci_low","ci_high","n","events"],y_label="逾期关联 OR")
        table(a,"OR 与 95% 区间",key="review_or_table",columns=["specification","n","events","odds_ratio","ci_low","ci_high","estimator","p_value"])
        reg=dataset("experience_association",page_size=100)
        table(reg,"调整后回归报告",key="review_adjusted",columns=["model","term","n","events","odds_ratio","ci_low","ci_high","estimator","p_value"],limit=20)
        fixed("这是历史观察性关联。估计值不能用于标注经营干预的实际效果。")
    with tabs[2]:
        status=dataset("experience_ai",page_size=50)
        insight("投诉规则及无监督主题供人工核对。大模型结构化标签的独立人工金标准评测状态见下表。")
        table(status,"AI 验证状态及结构输出",key="review_ai_status",limit=20)
        table(dataset("experience_structure",page_size=40),"结构校验结果",key="review_structure",limit=12,export=False)
        for name,title,key in (("experience_keywords","葡语 TF-IDF 词项","review_keywords"),("experience_topics","无监督主题","review_topics"),("experience_embeddings","BGE-M3 语义与聚类","review_embeddings"),("experience_complaints","规则投诉类别","review_complaints")):
            paged(lambda p,s,name=name:dataset(name,page=p,page_size=s),title,key=key,page_size=12,export=False,meta=False)
    evidence(result,note="评分、规则标签、无监督主题和未经金标准验证的生成模型结果各自保留证据性质。")


T_LABELS={"T0":"T0 下单时","T1":"T1 审核完成时","T2":"T2 交承运商时"}
U_LABELS={"U0":"U0 首购日结束","U1":"U1 首次签收","U2":"U2 签收后 7 天"}
U_STATUS={"U0":"优先保留简单业务规则。","U1":"存在排序信号，证据不足以支持自动营销。","U2":"未显示稳定增量价值。"}


def logistics_ml():
    scene=st.selectbox("预测时点",list(T_LABELS),index=2,format_func=T_LABELS.get,key="logistics_scene")
    insight("T2 仅用于影子比较与人工复核。各时点的目标定义、评价窗和样本量以冻结记录为准。")
    selected=dataset("logistics_metrics",page_size=100,scenario=scene)
    model_rows=dataframe(selected)
    model_name=first_column(model_rows,("model_name","model"))
    models=sorted(set(model_rows[model_name].dropna().astype(str))) if model_name else []
    model=selected_option("冻结模型",models,key="logistics_model")
    if model:
        selected=dataset("logistics_metrics",page_size=100,scenario=scene,model=model)
    performance, selection, audit=st.tabs(["模型效果","风险名单","范围与证据"])
    with performance:
        a,b=st.columns(2)
        with a:
            chart(selected,"ROC-AUC",("model","model_name","model_family"),("roc_auc","auc"),color="scenario",key="logistics_auc",y_label="ROC-AUC")
        with b:
            chart(selected,"Average Precision",("model","model_name","model_family"),("ap","average_precision","pr_auc"),color="scenario",key="logistics_ap",y_label="AP")
        table(selected,"冻结测试指标和混淆矩阵",key="logistics_metrics",columns=["scenario","model_name","model_variant","n","positives","roc_auc","average_precision","precision","recall","f1","brier_score","tp","fp","tn","fn"])
        trace=dataset("logistics_curves",page_size=200,scenario=scene,model=model,curve="PR")
        chart(trace,"精确率与召回率", "x", "y", mode="line",color="model_variant",key="logistics_pr",x_label="召回率",y_label="精确率")
        c=dataset("logistics_calibration",page_size=100,scenario=scene)
        chart(c,"概率校准",("mean_probability","mean_predicted","mean_predicted_probability","predicted_mean"),("observed_rate","fraction_of_positives","observed_frequency"),mode="line",color=("calibration","model"),percent_y=True,key="logistics_cal")
        c=dataset("logistics_lift",page_size=100,scenario=scene)
        chart(c,"Top-K 风险捕获",("budget_fraction","actual_budget_fraction"),("capture_recall","lift"),mode="line",color="model_variant",key="logistics_lift",percent_y=True)
        table(c,"冻结 Lift 与捕获数据",key="logistics_lift_data",limit=22)
    with selection:
        paged(lambda p,s:dataset("logistics_actions",page=p,page_size=s,scenario=scene),"物流风险人工复核",key="logistics_actions",columns=["order_id","scenario","probability","risk_tier","risk_rank","recommended_action","action_scope","deployment_status","prediction_time"],export=False)
    with audit:
        for name,title,key in (("logistics_models","实际运行的模型及状态","log_models"),("logistics_splits","风险样本与冻结时窗","log_split"),("logistics_features","冻结特征贡献","log_feat")):
            paged(lambda p,s,name=name:dataset(name,page=p,page_size=s,scenario=scene),title,key=key,meta=False)
    evidence(selected)


def repurchase_ml():
    scene=st.selectbox("预测场景",list(U_LABELS),format_func=U_LABELS.get,key="repurchase_scene")
    insight(f"{U_STATUS[scene]} 所有场景仅支持离线分析及试验入组。")
    selected=dataset("repurchase_metrics",page_size=100,scenario=scene,horizon_days=90,target="A")
    f=dataframe(selected)
    models=sorted(set(f.model.dropna().astype(str))) if "model" in f else []
    m=selected_option("模型及业务基线",models,key="repurchase_model")
    if m and "model" in f:
        f=f.loc[f.model.eq(m)]
    if {"horizon_days","target"}<=set(f):
        f=f.loc[f.horizon_days.eq(90)&f.target.eq("A")]
    performance,budget,candidates,scope=st.tabs(["锁定测试","预算与校准","人工复核与推荐","入组及业务状态"])
    with performance:
        a,b=st.columns(2)
        with a:
            chart(f,"模型与基线 AP","model","ap",key="repurchase_ap",hover=["roc_auc","n","events"])
        with b:
            chart(f,"模型与基线 ROC-AUC","model","roc_auc",key="repurchase_auc",hover=["brier","n","events"])
        table(f,"固定 90 天跨日下单任务",key="repurchase_metric",columns=["model","split","n","events","prevalence","ap","roc_auc","brier","log_loss","f1","mcc"])
    with budget:
        b=dataset("repurchase_budget",page_size=100,scenario=scene)
        chart(b,"历史预算与自然复购捕获率","budget_share","recall_at_k",mode="line",color="model",percent_y=True,key="repurchase_gains")
        chart(b,"预算范围内的 Lift","budget_share","lift_at_k",mode="line",color="model",key="repurchase_lift")
        cal=dataset("repurchase_calibration",page_size=100,scenario=scene,horizon_days=90,target="A",model=m)
        chart(cal,"锁定校准曲线",("average_probability","predicted_rate"),("observed_rate","fraction_of_positives"),mode="line",color="model",percent_y=True,key="repurchase_calibration")
        table(b,"预算捕获率",key="repurchase_budget",columns=["scenario","model","budget_share","selected_users","outcome_events","precision_at_k","recall_at_k","lift_at_k"])
        fixed("Top-K 表示历史自然复购排序表现。干预增量需要随机试验估计。")
    with candidates:
        paged(lambda p,s:dataset("repurchase_candidates",page=p,page_size=s,scenario=scene),"人工复核候选",key="repurchase_candidate_table",columns=["customer_unique_id","scenario","prediction_ts","first_gmv","value_segment","propensity_score","experience_label","validation_status","priority_rank"],export=False)
        paged(lambda p,s:dataset("repurchase_recommendations",page=p,page_size=s,scenario=scene),"离线品类推荐",key="repurchase_recommendation_table",columns=["customer_unique_id","scenario","source_category","recommended_category","policy","rank","validation_status"],export=False)
        table(dataset("recommendation_evaluation",page_size=40,scenario=scene),"离线推荐规则对照",key="recommendation_evaluation",limit=18)
    with scope:
        for source,title,key in (("repurchase_splits","训练、校准与锁定样本","repurchase_split"),("repurchase_gate","正式业务验收结论","repurchase_gate"),("repurchase_models","冻结模型配置","repurchase_models")):
            paged(lambda p,s,source=source:dataset(source,page=p,page_size=s,scenario=scene),title,key=key,meta=False)
    evidence(selected)
