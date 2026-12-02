"""Customer-experience business views built from strict order and text evidence."""

from itertools import combinations

import numpy as np
import pandas as pd

from importlib import import_module

CORE=import_module("10_review_core")
PLACEHOLDERS={"no_explicit_complaint","no_clear_complaint","uncertain","unrecognized","abstain","no_complaint"}
GAP=.02
GROUP_MIN={"route":50,"category":100,"seller":50}


def route_fields(frame):
    out=frame.copy()
    out["route"]=out.seller_state.astype("string").str.cat(out.customer_state.astype("string"),sep="→")
    return out


def valid_texts(clean_docs):
    if "usable_text" in clean_docs:
        return clean_docs.usable_text.eq(True)
    if "usable" in clean_docs:
        return clean_docs.usable.eq(True)
    if "token_count" in clean_docs:
        return clean_docs.token_count.gt(0)
    return clean_docs.clean_text.fillna("").str.strip().ne("")


def text_business(facts,clean_docs,complaints):
    strict=route_fields(facts.loc[facts.analysis_scope.eq("strict")])
    fields=["text_id","order_id","review_score","negative_review_flag","late_delivery_flag","purchase_month",
            "route","primary_category_id","primary_category_label","weight_g","volume_cm3","item_amount","single_seller_id"]
    usable=set(clean_docs.loc[valid_texts(clean_docs),"text_id"])
    text=strict.loc[strict.text_id.isin(usable),fields].copy()
    labels=complaints.loc[~complaints.complaint_label.isin(PLACEHOLDERS),["text_id","complaint_label"]].drop_duplicates()
    labeled=labels.merge(text,on="text_id",validate="many_to_one")
    rows=[]
    for key,group in labeled.groupby("complaint_label",sort=True):
        late_count=int(group.late_delivery_flag.notna().sum())
        ontime=group.loc[group.late_delivery_flag.eq(0)]
        rows.append({"complaint_label":key,"orders":len(group),"text_denominator":len(text),
                     "share_of_usable_text":CORE.ratio(len(group),len(text)),
                     "late_evaluable":late_count,"late_orders":int(group.late_delivery_flag.sum()),
                     "late_rate":group.late_delivery_flag.mean(),"mean_review_score":group.review_score.mean(),
                     "one_star_orders":int(group.review_score.eq(1).sum()),"two_star_orders":int(group.review_score.eq(2).sum()),
                     "three_star_orders":int(group.review_score.eq(3).sum()),"four_star_orders":int(group.review_score.eq(4).sum()),
                     "five_star_orders":int(group.review_score.eq(5).sum()),
                     "on_time_orders":len(ontime),"on_time_text_denominator":int(text.late_delivery_flag.eq(0).sum()),
                     "share_within_ontime_text":CORE.ratio(len(ontime),int(text.late_delivery_flag.eq(0).sum())),
                     "gmv_brl":group.item_amount.sum(min_count=1),"median_weight_g":group.weight_g.median(),
                     "median_volume_cm3":group.volume_cm3.median(),"validation_status":"unverified"})
    group_columns={"purchase_month":"month","primary_category_id":"category","route":"route","single_seller_id":"seller"}
    grouped=[]
    for key,dimension in group_columns.items():
        denominator=text.groupby(key,dropna=True).size().rename("eligible_texts")
        counts=(labeled.groupby(["complaint_label",key],dropna=True).agg(
            complaint_orders=("order_id","size"),negative_orders=("negative_review_flag","sum"),
            evaluable_delivery=("late_delivery_flag","count"),late_orders=("late_delivery_flag","sum"),
            mean_review_score=("review_score","mean"),gmv_brl=("item_amount",lambda s:s.sum(min_count=1))).reset_index())
        counts["analysis_dimension"]=dimension
        counts["text_denominator"]=counts[key].map(denominator)
        counts["label_share"]=counts.complaint_orders/counts.text_denominator
        grouped.append(counts.rename(columns={key:"group_key"}))
    pairs={}
    for labels in labeled.groupby("text_id",sort=True).complaint_label:
        for pair in combinations(sorted(set(labels[1])),2):
            pairs[pair]=pairs.get(pair,0)+1
    co=pd.DataFrame([{"label_a":a,"label_b":b,"cooccurring_texts":n,"text_denominator":len(text),
                      "cooccurrence_rate":CORE.ratio(n,len(text))} for (a,b),n in sorted(pairs.items())],
                    columns=["label_a","label_b","cooccurring_texts","text_denominator","cooccurrence_rate"])
    cohort=[]
    for name,b in (("with_usable_text",strict.loc[strict.text_id.isin(usable)]),
                   ("scored_without_usable_text",strict.loc[strict.reviewed_flag & ~strict.text_id.isin(usable)]),
                   ("without_review",strict.loc[~strict.reviewed_flag])):
        cohort.append({"cohort":name,**CORE.summary(b)})
    return {"投诉主题与物流经营关联":pd.DataFrame(rows),"投诉主题分组与月度变化":pd.concat(grouped,ignore_index=True),
            "投诉主题共现":co,"评分与可用文本覆盖差异":pd.DataFrame(cohort)},labeled


def rank_risk(facts,groups,sellers,logistics_actions,labeled):
    strict=route_fields(facts.loc[facts.analysis_scope.eq("strict")])
    overall=CORE.summary(strict)
    route_and_category=groups.loc[groups.analysis_scope.eq("strict") & groups.dimension.isin(["route","category"])].copy()
    one=strict.loc[strict.seller_count.eq(1)&strict.single_seller_id.notna()].copy()
    merchant=one.groupby("single_seller_id",sort=True).agg(
        orders=("order_id","size"),reviewed_orders=("reviewed_flag","sum"),negative_orders=("negative_review_flag","sum"),
        covered_late=("late_delivery_flag","count"),late_orders=("late_delivery_flag","sum"),
        gmv_brl=("item_amount",lambda x:x.sum(min_count=1)),mean_score=("review_score","mean"),
        text_reviews=("review_text_available","sum")).reset_index().rename(columns={"single_seller_id":"group_key"})
    merchant["analysis_scope"]="strict"
    merchant["dimension"]="seller"
    merchant["negative_rate"]=merchant.negative_orders/merchant.reviewed_orders.replace(0,np.nan)
    merchant["review_rate"]=merchant.reviewed_orders/merchant.orders
    merchant["late_rate"]=merchant.late_orders/merchant.covered_late.replace(0,np.nan)
    base=pd.concat([route_and_category,merchant],ignore_index=True)
    base=base.loc[base.group_key.ne("unknown")&base.group_key.ne("__unknown__")].copy()
    valid=base.reviewed_orders.gt(0)
    low,high=CORE.proportion_confint(base.loc[valid,"negative_orders"],base.loc[valid,"reviewed_orders"],method="wilson")
    base.loc[valid,"negative_ci_low"]=low
    base.loc[valid,"negative_ci_high"]=high
    base["minimum_reviews"]=base.dimension.map(GROUP_MIN)
    base["meets_sample_minimum"]=base.reviewed_orders.ge(base.minimum_reviews)
    base["platform_negative_rate"]=overall["negative_rate"]
    base.loc[base.dimension.eq("seller"),"platform_negative_rate"]=CORE.summary(one)["negative_rate"]
    base["higher_risk"]=base.meets_sample_minimum & base.negative_rate.ge(base.platform_negative_rate+GAP) & base.negative_ci_low.gt(base.platform_negative_rate)
    size=base.loc[base.meets_sample_minimum].groupby("dimension").reviewed_orders.quantile(.75)
    base["high_scale_threshold"]=base.dimension.map(size)
    base["higher_scale"]=base.meets_sample_minimum & base.reviewed_orders.ge(base.high_scale_threshold)
    base["risk_quadrant"]=np.select(
        [~base.meets_sample_minimum,base.higher_risk & base.higher_scale,base.higher_risk,base.higher_scale],
        ["insufficient","high_scale_high_risk","lower_scale_high_risk","high_scale_other"],default="lower_scale_other")
    lists={(r.action_type,r.action_key) for r in logistics_actions.itertuples(index=False)}
    base["phase08_logistics_priority"]=[(d,key) in lists for d,key in base[["dimension","group_key"]].itertuples(index=False,name=None)]
    base=base.merge(sellers.rename(columns={"seller_id":"group_key"}),on="group_key",how="left",validate="many_to_one")
    topic=[]
    for field,dimension in (("route","route"),("primary_category_id","category"),("single_seller_id","seller")):
        maxrows=(labeled.dropna(subset=[field]).groupby([field,"complaint_label"]).size().rename("dominant_complaint_orders")
                 .reset_index().sort_values(["dominant_complaint_orders","complaint_label"],ascending=[False,True],
                                            kind="stable").drop_duplicates(field))
        topic.append(maxrows.rename(columns={field:"group_key","complaint_label":"exploratory_dominant_complaint"}).assign(dimension=dimension))
    base=base.merge(pd.concat(topic,ignore_index=True),on=["dimension","group_key"],how="left",validate="one_to_one")
    base["complaint_validation_status"]="unverified"
    base["action_type"]=base.dimension
    base["entity_key"]=base.group_key
    base["reference_date"]=CORE.CUTOFF
    seller_value=base.seller_gmv_brl.notna() & base.higher_scale
    selected=base.loc[base.higher_risk & np.where(base.dimension.eq("seller"),seller_value,
                                    base.higher_scale | base.phase08_logistics_priority)].copy()
    selected["priority"]=np.where(selected.phase08_logistics_priority,"P1_joint","P2_review")
    selected["action"]=selected.action_type.map({
        "route":"核对交接与签收事件，抽查逾期和准时差评各一组",
        "category":"抽查商品描述、质量及包装，区分消费者反馈与质检证据",
        "seller":"结合阶段七画像核对服务记录及订单归属，执行人工复核",
    })
    selected["monitoring"]=selected.action_type.map({
        "route":"已评价订单差评率、覆盖率、独立逾期率",
        "category":"评价差评率、人工核实投诉命中和覆盖率",
        "seller":"单商家订单差评数、覆盖率和区间",
    })
    selected["limitation"]="投诉标签为未经人工验证的探索性上下文，行动用于人工复核"
    return {"客户体验风险矩阵":base.sort_values(["dimension","group_key"]).reset_index(drop=True),
            "客户体验改善名单":selected.sort_values(["priority","negative_orders","entity_key"],ascending=[True,False,True]).reset_index(drop=True),
            "客户体验经营风险交叉名单":selected.loc[selected.phase08_logistics_priority].copy()}


def ml_business(facts,predictions,labeled):
    o=facts.loc[facts.analysis_scope.eq("strict"),["order_id","purchase_time","promised_delivery_days","review_answer_timestamp",
                "negative_review_flag","review_time_order","delivery_time","review_score","reviewed_flag","review_text_available",
                "item_amount","late_delivery_flag"]]
    p=predictions.loc[predictions.model_test_eligible.eq(1)].copy()
    shared=p.groupby("order_id").scenario.nunique().loc[lambda n:n.eq(3)].index
    # Any response must follow the latest (handoff) prediction to be shared as a review outcome.
    latest=p.loc[p.order_id.isin(shared)].groupby("order_id").prediction_time.max().rename("latest_prediction")
    joined=p.loc[p.order_id.isin(shared)].merge(o,on="order_id",validate="many_to_one").merge(latest,on="order_id",validate="many_to_one")
    future_review=joined.reviewed_flag & joined.review_answer_timestamp.gt(joined.latest_prediction)
    joined["score_available_after_shared_prediction"]=future_review
    joined["analysis_negative"]=joined.negative_review_flag.where(future_review)
    deadline=joined.purchase_time.dt.normalize()+pd.to_timedelta(joined.promised_delivery_days+1,unit="D")
    joined["hours_until_promise_day_end"]=(deadline-joined.prediction_time).dt.total_seconds()/3600
    joined["complaint_available"]=joined.order_id.isin(labeled.order_id)&future_review
    cohorts=[]
    for (scenario,tier),g in joined.groupby(["scenario","risk_tier"],sort=True):
        count=int(g.analysis_negative.count())
        n=int(g.analysis_negative.sum())
        lo,hi=CORE.wilson(n,count)
        intervention=g.hours_until_promise_day_end
        cohorts.append({"scenario":scenario,"risk_tier":tier,"shared_orders":len(g),"shared_total_orders":len(shared),
            "reviewed_after_prediction":count,"review_coverage":CORE.ratio(count,len(g)),"negative_orders":n,
            "negative_rate":CORE.ratio(n,count),"negative_ci_low":lo,"negative_ci_high":hi,
            "mean_review_score":g.review_score.where(g.score_available_after_shared_prediction).mean(),
            "complaint_orders_unverified":int(g.complaint_available.sum()),"observed_late_rate":g.late_delivery_flag.mean(),
            "median_hours_before_deadline":intervention.median(),"already_after_deadline":int(intervention.le(0).sum())})
    t2=joined.loc[joined.scenario.eq("T2")].sort_values(["probability","order_id"],ascending=[False,True],kind="stable")
    counts=[]
    for cap in (.01,.05,.10,.20):
        sample=t2.head(int(np.ceil(len(t2)*cap)))
        counts.append({"budget_share":cap,"shared_t2_orders":len(t2),"screened_orders":len(sample),
                       "reviewed_after_prediction":int(sample.analysis_negative.count()),
                       "negative_orders":int(sample.analysis_negative.sum()),
                       "all_negative_orders":int(t2.analysis_negative.sum()),
                       "negative_capture_share":CORE.ratio(int(sample.analysis_negative.sum()),int(t2.analysis_negative.sum())),
                       "has_positive_time_before_deadline":int(sample.hours_until_promise_day_end.gt(0).sum())})
    mapped=t2.loc[t2.score_available_after_shared_prediction,["order_id","risk_tier"]].merge(
        labeled[["order_id","complaint_label"]].drop_duplicates(),on="order_id",validate="one_to_many")
    by_label=mapped.groupby(["risk_tier","complaint_label"]).size().rename("reported_complaints").reset_index()
    by_label["potential_reviewed_denominator"]=by_label.risk_tier.map(t2.groupby("risk_tier").score_available_after_shared_prediction.sum())
    by_label["complaints_per_reviewed"]=by_label.reported_complaints/by_label.potential_reviewed_denominator
    by_label["validation_status"]="unverified"
    return {"阶段九风险分层与评价":pd.DataFrame(cohorts),"阶段九T2人工复核预算及时间":pd.DataFrame(counts),
            "阶段九T2风险分层与投诉":by_label}
