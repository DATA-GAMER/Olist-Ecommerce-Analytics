"""Phase 10 review event governance and reproducible order-scope facts."""

from hashlib import sha256

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

CUTOFF = pd.Timestamp("2018-07-31")
NEXT_DAY = CUTOFF + pd.Timedelta(days=1)
SCOPES = ("main","strict")
MONEY = ("item_amount","freight_amount","freight_share","distance_km","weight_g","volume_cm3",
         "approval_hours","handling_hours","shipping_hours","fulfillment_hours","legacy_review_score")
BOOL_FIELDS = ("late_delivery_flag","severe_delay_flag","is_interstate")
SLICE_BANDS = {
    "item_amount": ([0,50,100,200,500,np.inf],["0–<50","50–<100","100–<200","200–<500","500+"]),
    "freight_amount": ([0,10,20,35,60,np.inf],["0–<10","10–<20","20–<35","35–<60","60+"]),
    "item_count": ([1,2,3,5,np.inf],["1","2","3–4","5+"]),
}


def normalized_inputs(frames):
    orders=frames["orders"]
    for name in ("reference_date","purchase_time","delivery_time"):
        orders[name]=pd.to_datetime(orders[name])
    for name in MONEY + BOOL_FIELDS:
        orders[name]=orders[name].astype(float)
    orders["is_multi_seller"]=orders.is_multi_seller.eq(1)
    clocks=frames["clocks"]
    for name in ("purchase_time","delivery_time"):
        clocks[name]=pd.to_datetime(clocks[name])
    frames["ml_predictions"]["prediction_time"]=pd.to_datetime(frames["ml_predictions"]["prediction_time"])
    frames["ml_predictions"]["probability"]=frames["ml_predictions"]["probability"].astype(float)
    return frames


def order_history(clocks):
    history=pd.DataFrame(index=clocks.index)
    history["prior_purchase_count"]=0
    history["prior_confirmed_purchases"]=0
    for _, index in clocks.groupby("customer_unique_id",sort=False,dropna=True).groups.items():
        if len(index)<=1:
            continue
        group=clocks.loc[index]
        entries=group.purchase_time.to_numpy(dtype="datetime64[ns]")
        happened=np.sort(entries[~np.isnat(entries)])
        valid=group.delivery_time.ge(group.purchase_time)
        settled=np.sort(group.loc[valid,"delivery_time"].to_numpy(dtype="datetime64[ns]"))
        good=~np.isnat(entries)
        history.loc[group.index[good],"prior_purchase_count"]=np.searchsorted(happened,entries[good],side="left")
        history.loc[group.index[good],"prior_confirmed_purchases"]=np.searchsorted(settled,entries[good],side="left")
    history["order_id"]=clocks.order_id
    history["first_observed_purchase"]=history.prior_purchase_count.eq(0).astype(float).where(clocks.customer_unique_id.notna())
    return history


def date_field(text):
    neat=text.fillna("").astype(str).str.strip()
    fixed=neat.str.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d")
    return pd.to_datetime(neat.where(fixed),format="%Y-%m-%d %H:%M:%S",errors="coerce")


def review_governance(reviews,clocks):
    raw=reviews.copy()
    for col in ("order_id","review_id","review_comment_title","review_comment_message","review_score"):
        raw[col]=raw[col].fillna("").astype(str).str.strip()
    raw["source_creation"]=raw.review_creation_date
    raw["source_answer"]=raw.review_answer_timestamp
    raw["review_creation_date"]=date_field(raw.review_creation_date)
    raw["review_answer_timestamp"]=date_field(raw.review_answer_timestamp)
    raw["score"]=pd.to_numeric(raw.review_score.where(raw.review_score.str.fullmatch("[1-5]")),errors="coerce")
    raw=raw.merge(clocks[["order_id","purchase_time","delivery_time"]],on="order_id",how="left",validate="many_to_one",indicator=True)
    raw["matched"]=raw._merge.eq("both")
    raw["answer_before_creation"]=raw.review_answer_timestamp.lt(raw.review_creation_date)
    raw["answer_before_purchase"]=raw.review_answer_timestamp.lt(raw.purchase_time)
    raw["logical_conflict"]=raw.answer_before_creation|raw.answer_before_purchase
    raw["answer_before_delivery"]=raw.review_answer_timestamp.lt(raw.delivery_time)
    raw["has_title"]=raw.review_comment_title.ne("")
    raw["has_body"]=raw.review_comment_message.ne("")
    raw["has_text"]=raw.has_title|raw.has_body
    raw["valid_answered"]=raw.matched&raw.score.notna()&raw.review_answer_timestamp.notna()&~raw.logical_conflict
    raw["raw_duplicate"]=raw.duplicated(list(reviews.columns),keep=False)
    # Stable hash breaks ties without relying on MySQL ordering of duplicate review IDs.
    cols=["order_id","review_id","review_score","source_creation","source_answer","review_comment_title","review_comment_message"]
    raw["fingerprint"]=[sha256("\0".join("" if x is None else str(x) for x in row).encode("utf8")).hexdigest()
                        for row in raw[cols].itertuples(index=False,name=None)]
    raw["text_id"]="rv_"+raw.fingerprint.str[:32]
    raw["review_text"]=raw.review_comment_title.str.cat(raw.review_comment_message,sep="\n").str.strip()
    # Source-order chronology belongs to the raw audit. The per-scope interpretation is rebuilt below.
    raw["source_review_time_order"]=np.select(
        [raw.logical_conflict,raw.review_answer_timestamp.gt(raw.delivery_time),raw.answer_before_delivery],
        ["temporal_invalid","after_delivery","before_delivery"],default="unknown"
    )
    by_order=raw.loc[raw.matched].groupby("order_id",sort=True)
    alternate_ids=raw.loc[raw.review_id.ne("")].groupby("review_id").order_id.nunique()
    stats = [
        ("raw_review_rows",len(raw)),("distinct_nonempty_review_id",raw.loc[raw.review_id.ne(""),"review_id"].nunique()),
        ("empty_review_id_rows",int(raw.review_id.eq("").sum())),("duplicate_review_id_rows",int(raw.loc[raw.review_id.ne(""),"review_id"].duplicated(keep=False).sum())),
        ("review_ids_cross_order",int(alternate_ids.gt(1).sum())),
        ("review_ids_single_order",int(alternate_ids.eq(1).sum())),
        ("orders_matched_to_review",int(raw.loc[raw.matched,"order_id"].nunique())),
        ("raw_rows_unmatched",int((~raw.matched).sum())),("orders_multiple_reviews",int(by_order.size().gt(1).sum())),
        ("orders_conflicting_scores",int(by_order.score.nunique().gt(1).sum())),("exact_duplicate_group_rows",int(raw.raw_duplicate.sum())),
        ("exact_redundant_rows",int(raw.fingerprint.duplicated().sum())),("invalid_score_rows",int(raw.score.isna().sum())),
        ("title_missing_rows",int((~raw.has_title).sum())),("body_missing_rows",int((~raw.has_body).sum())),
        ("text_missing_rows",int((~raw.has_text).sum())),("creation_missing_or_invalid_rows",int(raw.review_creation_date.isna().sum())),
        ("answer_missing_or_invalid_rows",int(raw.review_answer_timestamp.isna().sum())),
        ("answer_before_creation_rows",int(raw.answer_before_creation.sum())),("answer_before_purchase_rows",int(raw.answer_before_purchase.sum())),
        ("answer_before_delivery_rows",int(raw.answer_before_delivery.sum())),
        ("answer_tied_delivery_rows",int(raw.review_answer_timestamp.eq(raw.delivery_time).sum())),
        ("answer_after_reference_rows",int(raw.review_answer_timestamp.ge(NEXT_DAY).sum())),
    ]
    audit_fields=["order_id","review_id","text_id","score","review_creation_date","review_answer_timestamp",
                  "matched","logical_conflict","answer_before_creation","answer_before_purchase","source_review_time_order",
                  "raw_duplicate","has_title","has_body"]
    unusual=(~raw.valid_answered | raw.review_answer_timestamp.ge(NEXT_DAY) | raw.logical_conflict |
             raw.answer_before_delivery | raw.review_id.duplicated(keep=False) | raw.raw_duplicate)
    return raw,pd.DataFrame(stats,columns=["metric","count"]),raw.loc[unusual,audit_fields].copy()


def classify_timing(review,delivery,has_invalid):
    answered=review.notna()
    return np.select([review.gt(delivery),review.lt(delivery),~answered & has_invalid],
                     ["after_delivery","before_delivery","temporal_invalid"],default="unknown")


def score_flag(score,which):
    return which.astype(float).where(score.notna())


def build_facts(frames):
    frames=normalized_inputs(frames)
    orders=frames["orders"]
    reviews,audit,detail=review_governance(frames["reviews"],frames["clocks"])
    history=order_history(frames["clocks"])
    orders=orders.merge(history,on="order_id",validate="many_to_one").merge(frames["payments"],on="order_id",how="left",validate="many_to_one")
    selection_fields=["order_id","review_id","text_id","score","review_creation_date","review_answer_timestamp","has_text","review_text"]
    selections=[]
    for scope in SCOPES:
        target=orders.loc[orders.analysis_scope.eq(scope)].copy()
        visible=reviews if scope=="main" else reviews.loc[reviews.review_answer_timestamp.lt(NEXT_DAY)]
        all_counts=visible.groupby("order_id",sort=True).size().rename("raw_review_count")
        conflict=visible.groupby("order_id",sort=True).logical_conflict.any().rename("had_invalid_review_time")
        subset=visible.loc[visible.valid_answered].sort_values(["order_id","review_answer_timestamp","review_creation_date","review_id","fingerprint"],
                                                  kind="stable",na_position="last").drop_duplicates("fingerprint")
        counts=subset.groupby("order_id",sort=True).size().rename("eligible_review_count")
        ordered=subset.drop_duplicates("order_id",keep="first")[selection_fields].rename(
            columns={"score":"review_score","has_text":"review_text_available"})
        last=subset.drop_duplicates("order_id",keep="last")[["order_id","score","review_answer_timestamp"]].rename(
            columns={"score":"last_review_score","review_answer_timestamp":"last_review_answer_timestamp"})
        target=(target.merge(ordered,on="order_id",how="left",validate="one_to_one")
                .merge(last,on="order_id",how="left",validate="one_to_one")
                .merge(counts,on="order_id",how="left",validate="one_to_one")
                .merge(all_counts,on="order_id",how="left",validate="one_to_one")
                .merge(conflict,on="order_id",how="left",validate="one_to_one"))
        for col in ("raw_review_count","eligible_review_count"):
            target[col]=target[col].fillna(0).astype(int)
        target["multiple_review_flag"]=target.raw_review_count.gt(1)
        target["reviewed_flag"]=target.review_score.notna()
        target["valid_review_flag"]=target.reviewed_flag
        target["review_available_flag"]=target.reviewed_flag
        has_invalid=target.had_invalid_review_time.eq(True)
        target["review_time_order"]=classify_timing(target.review_answer_timestamp,target.delivery_time,has_invalid)
        target["first_review_time_order"]=target.review_time_order
        target["last_review_time_order"]=classify_timing(target.last_review_answer_timestamp,target.delivery_time,has_invalid)
        target["review_after_delivery_flag"]=np.select([target.review_time_order.eq("after_delivery"),
                                                       target.review_time_order.eq("before_delivery")],[1.,0.],default=np.nan)
        target["first_review_score"]=target.review_score
        target["negative_review_flag"]=score_flag(target.review_score,target.review_score.le(2))
        target["neutral_review_flag"]=score_flag(target.review_score,target.review_score.eq(3))
        target["positive_review_flag"]=score_flag(target.review_score,target.review_score.ge(4))
        target["severe_review_flag"]=score_flag(target.review_score,target.review_score.eq(1))
        target["review_text_available"]=target.review_text_available.eq(True)
        target["review_text_length"]=target.review_text.str.len().where(target.review_text_available)
        target["text_id"]=target.text_id.where(target.review_text_available)
        selections.append(target)
    facts=pd.concat(selections,ignore_index=True)
    documents=facts.loc[facts.analysis_scope.eq("strict")&facts.review_text_available,
        ["text_id","order_id","review_id","review_text","review_score","negative_review_flag",
         "delay_band","late_delivery_flag","purchase_month","primary_category_id","review_time_order"]].sort_values("text_id").reset_index(drop=True)
    return facts.drop(columns=["review_text"]),documents,{"原始评价数据质量":audit,"评价异常及时间顺序明细":detail}


def wilson(hits,n):
    return proportion_confint(hits,n,method="wilson") if n else (np.nan,np.nan)


def ratio(x,n):
    return x/n if n else np.nan


def summary(group):
    n=len(group)
    score=group.review_score.dropna()
    reviewed=len(score)
    negative=int(score.le(2).sum())
    booleans=group.review_text_available
    robust={}
    for stem,total,denom in (("review",reviewed,n),("negative",negative,reviewed),
                             ("neutral",int(score.eq(3).sum()),reviewed),("positive",int(score.ge(4).sum()),reviewed),
                             ("text",int(booleans.sum()),reviewed),("severe",int(score.eq(1).sum()),reviewed)):
        low,high=wilson(total,denom)
        robust.update({stem+"_rate":ratio(total,denom),stem+"_ci_low":low,stem+"_ci_high":high})
    return {"orders":n,"reviewed_orders":reviewed,"unreviewed_orders":n-reviewed,
            "negative_orders":negative,"positive_orders":int(score.ge(4).sum()),"neutral_orders":int(score.eq(3).sum()),
            "severe_reviews":int(score.eq(1).sum()),"five_star_orders":int(score.eq(5).sum()),
            "five_star_rate":ratio(int(score.eq(5).sum()),reviewed),"text_reviews":int(booleans.sum()),
            "negative_text_reviews":int((booleans & group.negative_review_flag.eq(1)).sum()),
            "negative_text_rate":ratio(int((booleans & group.negative_review_flag.eq(1)).sum()),negative),
            "mean_score":score.mean(),"median_score":score.median(),
            "buyers":group.customer_unique_id.nunique(),"gmv_brl":group.item_amount.sum(min_count=1),
            "evaluable_delivery_orders":int(group.late_delivery_flag.notna().sum()),
            "late_orders":int(group.late_delivery_flag.sum()),"late_rate":group.late_delivery_flag.mean(),
            "complete_lifecycle_orders":int(group.order_complete.sum()),**robust}


def split_review_quality(facts):
    rows,changed,flows=[],[],[]
    timelines=[]
    for scope,frame in facts.groupby("analysis_scope",sort=True):
        for late,group in frame.groupby("late_delivery_flag",dropna=False):
            for method in ("legacy_review_score","first_review_score","last_review_score"):
                s=group[method].dropna()
                rows.append({"analysis_scope":scope,"late_delivery_flag":late,"review_rule":method,"orders":len(group),
                             "reviewed_orders":len(s),"negative_orders":int(s.le(2).sum()),"negative_rate":s.le(2).mean(),
                             "mean_score":s.mean()})
        original=frame.legacy_review_score
        first=frame.review_score
        diff=(~original.eq(first)&~(original.isna()&first.isna()))
        changed.append(frame.loc[diff,["analysis_scope","order_id","legacy_review_score","first_review_score","last_review_score",
                                       "review_time_order","raw_review_count","eligible_review_count"]])
        flows.extend({"analysis_scope":scope,"stage":k,"orders":v} for k,v in [
            ("all_scope_orders",len(frame)),("with_raw_reviews",int(frame.raw_review_count.gt(0).sum())),
            ("legacy_eligible",int(original.notna().sum())),("chosen_eligible",int(first.notna().sum())),
            ("chosen_after_delivery",int(frame.review_time_order.eq("after_delivery").sum())),
            ("chosen_after_delivery_evaluable",int((frame.review_time_order.eq("after_delivery") & frame.late_delivery_flag.notna()).sum())),
            ("chosen_after_delivery_negative",int((frame.review_time_order.eq("after_delivery") & frame.negative_review_flag.eq(1)).sum())),
            ("chosen_with_text",int(frame.review_text_available.sum())),
        ])
        for timing,g in frame.groupby("review_time_order",sort=True):
            timelines.append({"analysis_scope":scope,"review_time_order":timing,**summary(g)})
    coverage=pd.DataFrame(rows)
    base=(coverage.loc[coverage.review_rule.eq("legacy_review_score"),
          ["analysis_scope","late_delivery_flag","reviewed_orders","negative_orders","negative_rate","mean_score"]]
          .rename(columns={k:"phase8_"+k for k in ("reviewed_orders","negative_orders","negative_rate","mean_score")}))
    coverage=coverage.merge(base,on=["analysis_scope","late_delivery_flag"],validate="many_to_one")
    for k in ("reviewed_orders","negative_orders","negative_rate","mean_score"):
        coverage[k+"_difference"]=coverage[k]-coverage["phase8_"+k]
    return {"阶段八评分口径差异":coverage,"阶段八评分差异逐单":pd.concat(changed,ignore_index=True),
            "评价样本筛选流程":pd.DataFrame(flows),"评价覆盖率及时间顺序":pd.DataFrame(timelines)}


def descriptive(facts):
    overview,monthly,dimensions,scores=[],[],[],[]
    for scope,group in facts.groupby("analysis_scope",sort=True):
        overview.append({"analysis_scope":scope,**summary(group)})
        score=group.review_score
        scores.extend({"analysis_scope":scope,"review_score":i,"orders":int(score.eq(i).sum()),
                       "reviewed_denominator":int(score.notna().sum()),"scope_denominator":len(group)}
                      for i in range(1,6))
        for month,frame in group.groupby("purchase_month",sort=True):
            monthly.append({"analysis_scope":scope,"purchase_month":month,**summary(frame)})
        frame=group.copy()
        frame["route"]=frame.seller_state.str.cat(frame.customer_state,sep="→")
        frame["merchant_group"]=np.where(frame.is_multi_seller,"multiple",np.where(frame.seller_count.eq(1),"single","unknown"))
        frame["delivery_result"]=frame.late_delivery_flag.map({0.:"on_time",1.:"late"})
        frame["cross_state_flag"]=frame.is_interstate.map({0.:"within_state",1.:"interstate"})
        grouping={"primary_category_id":"category","customer_state":"customer_state","route":"route",
                  "merchant_group":"merchant_type","delivery_result":"delivery","delay_band":"delay_band",
                  "cross_state_flag":"interstate","payment_method":"payment"}
        for key,(edges,names) in SLICE_BANDS.items():
            frame[key+"_band"]=pd.cut(frame[key],edges,labels=names,right=False).astype("string")
            grouping[key+"_band"]=key
        for column,dimension in grouping.items():
            for key,block in frame.groupby(frame[column].astype("string").fillna("unknown"),sort=True):
                dimensions.append({"analysis_scope":scope,"dimension":dimension,"group_key":key,**summary(block)})
    return {"客户满意度总体概览":pd.DataFrame(overview),"月度客户满意度":pd.DataFrame(monthly),
            "多维满意度指标":pd.DataFrame(dimensions),"客户评分分布":pd.DataFrame(scores),**split_review_quality(facts)}
