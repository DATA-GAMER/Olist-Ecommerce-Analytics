"""Locked-test evaluation for the phase-nine logistics classifiers."""

from importlib import import_module
from math import ceil

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

SEED = 42
BOOTSTRAP_REPS = 400
THRESHOLD_GRID = (0.01, .025, .05, .075, .1, .15, .20, .30, .50, .70, .90)
BUDGETS = (.01, .02, .05, .075, .10, .15, .20, .30, .50, 1.)
TIERS = ("low", "medium", "high", "critical")
CORE_SCENARIOS = ("T0","T1","T2")
CLIP = 1e-12


def ratio(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def metrics(y, probability, threshold, weight=None):
    """Return explicit denominators and null when a metric is undefined."""
    y = np.asarray(y, dtype=np.int8)
    p = np.asarray(probability, dtype=float)
    w = np.ones(len(y)) if weight is None else np.asarray(weight, dtype=float)
    estimate = p >= threshold
    tp, fp = w[(y == 1) & estimate].sum(), w[(y == 0) & estimate].sum()
    fn, tn = w[(y == 1) & ~estimate].sum(), w[(y == 0) & ~estimate].sum()
    n, positives, negatives = tp+fp+fn+tn, tp+fn, tn+fp
    precision, recall, specificity = ratio(tp,tp+fp), ratio(tp,positives), ratio(tn,negatives)
    brier = ratio(np.dot(w,(p-y)**2),n)
    clip = np.clip(p,CLIP,1-CLIP)
    logloss = -ratio(np.dot(w,y*np.log(clip)+(1-y)*np.log1p(-clip)),n)
    return dict(
        sample_n=int(n), n=int(n), positives=int(positives), negatives=int(negatives),
        prevalence=ratio(positives,n), mean_probability=ratio(np.dot(w,p),n),
        roc_auc=roc_auc_score(y,p,sample_weight=weight) if positives and negatives else np.nan,
        average_precision=average_precision_score(y,p,sample_weight=weight) if positives and negatives else np.nan,
        accuracy=ratio(tp+tn,n), precision=precision, recall=recall, specificity=specificity,
        balanced_accuracy=(recall+specificity)/2, f1=ratio(2*tp,2*tp+fp+fn),
        mcc=ratio(tp*tn-fp*fn,np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))),
        brier_score=brier, log_loss=logloss, tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),
    )


def score_bins(y,p,bins=10):
    p,y=np.asarray(p),np.asarray(y)
    codes = np.minimum((p*bins).astype(int),bins-1)
    return [{"bin":b+1,"lower":b/bins,"upper":(b+1)/bins,"n":int((codes==b).sum()),
             "positives":int(y[codes==b].sum()),
             "mean_probability":float(p[codes==b].mean()),"observed_rate":float(y[codes==b].mean())}
            for b in range(bins) if (codes==b).any()]


def bootstrap_weights(times):
    """Paired calendar-day cluster resampling preserves orders sharing an operational day."""
    days = pd.to_datetime(times).dt.normalize()
    codes, day_values = pd.factorize(days,sort=True)
    g = len(day_values)
    if g < 5:
        return np.empty((0,len(days)),dtype=np.int16),g
    rng = np.random.default_rng(SEED)
    weight = rng.multinomial(g, np.full(g,1/g), size=BOOTSTRAP_REPS).astype(np.int16)
    return weight[:,codes],g


def _rank_metric_boot(y,p,weights):
    """Vectorized tie-aware ROC AUC and non-interpolated AP on the same resamples."""
    y,p=np.asarray(y),np.asarray(p)
    order=np.argsort(-p,kind="stable")
    y_sorted,p_sorted=y[order],p[order]
    ends=np.flatnonzero(np.r_[p_sorted[:-1]!=p_sorted[1:],True])
    w=weights[:,order]
    tp=np.cumsum(w*y_sorted,axis=1,dtype=np.int32)[:,ends]
    fp=np.cumsum(w*(1-y_sorted),axis=1,dtype=np.int32)[:,ends]
    p_count,n_count=tp[:,-1],fp[:,-1]
    valid=(p_count>0)&(n_count>0)
    with np.errstate(divide="ignore",invalid="ignore"):
        tpr=tp/p_count[:,None]
        fpr=fp/n_count[:,None]
        steps=np.diff(tpr,axis=1,prepend=0.)
        precision=np.divide(tp,tp+fp,out=np.zeros_like(tpr),where=(tp+fp)>0)
        ap=np.sum(steps*precision,axis=1)
        auc=np.sum(np.diff(fpr,axis=1,prepend=0.)*(tpr+np.c_[np.zeros(len(w)),tpr[:,:-1]])/2,axis=1)
    ap[~valid]=auc[~valid]=np.nan
    return {"roc_auc":auc,"average_precision":ap}


def boot_distribution(y,p,threshold,weights):
    y,p=np.asarray(y),np.asarray(p)
    estimates = _rank_metric_boot(y,p,weights)
    predicted=p>=threshold
    count_weights=weights.astype(np.int32)
    tn,fp,fn,tp=(count_weights @ cond.astype(np.int32) for cond in (
        (y==0)&~predicted,(y==0)&predicted,(y==1)&~predicted,(y==1)&predicted))
    tn,fp,fn,tp=[v.astype(float) for v in (tn,fp,fn,tp)]
    n=tn+fp+fn+tp
    with np.errstate(divide="ignore",invalid="ignore"):
        sensitivity=tp/(tp+fn)
        specificity=tn/(tn+fp)
        estimates |= dict(
            accuracy=(tp+tn)/n,precision=tp/(tp+fp),recall=sensitivity,specificity=specificity,
            balanced_accuracy=(sensitivity+specificity)/2,f1=2*tp/(2*tp+fn+fp),
            mcc=(tp*tn-fn*fp)/np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)),
            brier_score=(weights@(p-y)**2)/n,
        )
        clipped=np.clip(p,CLIP,1-CLIP)
        estimates["log_loss"]=-(weights@(y*np.log(clipped)+(1-y)*np.log1p(-clipped)))/n
    return estimates


def ci_bounds(values):
    valid=values[np.isfinite(values)]
    return tuple(np.quantile(valid,[.025,.975])) if len(valid) else (np.nan,np.nan)


def paired_record(design, scenario, left_name, right_name, key, left, right, point, clusters, sample_n):
    difference=(left-right)
    lo,hi=ci_bounds(difference)
    finite=difference[np.isfinite(difference)]
    pval=min(1., 2*min((1+np.sum(finite>=0))/(1+len(finite)),
                       (1+np.sum(finite<=0))/(1+len(finite)))) if len(finite) else np.nan
    return dict(design=design,scenario=scenario,model_left=left_name,model_right=right_name,
                metric=key,estimate=point,ci_low=lo,ci_high=hi,p_value=pval,
                sample_n=sample_n,calendar_day_clusters=clusters,bootstrap_reps=len(finite))


def holm_adjust(frame):
    frame=frame.copy()
    frame["p_holm"]=np.nan
    if frame.empty:
        return frame
    valid=frame.p_value.dropna().sort_values()
    if len(valid):
        adjusted=np.minimum(1,np.maximum.accumulate(valid.to_numpy()*np.arange(len(valid),0,-1)))
        frame.loc[valid.index,"p_holm"]=adjusted
    return frame


def prediction_frame(run_name, run, features, manifest, targets):
    train=import_module("09_ml_train")
    scenario=run_name[:2]
    case=manifest.loc[manifest.scenario.eq(scenario)&manifest.prediction_time.notna()].copy()
    is_shadow=run_name.endswith("nov_shadow")
    if is_shadow:
        dates=case.prediction_time.dt.strftime("%Y-%m")
        case=case.loc[dates.eq("2017-11")].copy()
        case["source_split"]=case.split
        case["split"]="historical_nov_shadow"
    else:
        # Keep both observed outcomes and operationally eligible unlabeled test rows.
        case=case.loc[case.split.eq("test")].copy()
    for column in ("is_applicable","prediction_eligible","clock_eligible","eligible_clock"):
        if column in case:
            case=case.loc[case[column].fillna(False).astype(bool)]
            break
    if "exclusion_reason" not in case:
        case["exclusion_reason"]=""
    label=targets.loc[:,["order_id","late_delivery_flag","label_observed_at"]]
    projection=features.loc[features.scenario.eq(scenario),["order_id",*dict.fromkeys(
        run["numeric"]+run["categorical"])]]
    x=case[["order_id","scenario","prediction_time","split","included","exclusion_reason"]].merge(
        projection,on="order_id",how="inner",validate="one_to_one")
    if len(x)!=len(case):
        raise ValueError(f"{run_name} feature/manifest prediction grain mismatch ({len(x)} != {len(case)})")
    out=x.iloc[:,:6].merge(label,on="order_id",how="left",validate="one_to_one")
    if is_shadow:
        mature=out.label_observed_at.lt(pd.Timestamp("2018-01-01"))
        out["included"]=out.included.fillna(False).astype(bool)&mature
    out["late_delivery_flag"]=out.late_delivery_flag.where(out.included)
    out["model_variant"]=run_name
    out["model_name"]=run["model_name"]
    out["raw_probability"]=train.predict_probability(run,x,method="raw")
    out["probability"]=train.predict_probability(run,x)
    out["calibrated_probability"]=out.probability
    out["calibration_method"]=run["calibration_method"]
    if not out[["probability","raw_probability"]].apply(lambda s:s.between(0,1).all()).all():
        raise ValueError(f"{run_name} probabilistic output outside [0,1]")
    out["threshold"]=float(run["threshold"])
    out["criterion_flag"]=out.probability.ge(out.threshold).astype("int8")
    out["predicted_late"]=out.criterion_flag
    mid,high,critical=map(float,run["risk_thresholds"])
    if not 0<=mid<=high<=critical<=1:
        raise ValueError(f"{run_name} risk thresholds are not monotonic")
    out["risk_tier"]=np.select([out.probability.ge(critical),out.probability.ge(high),out.probability.ge(mid)],
                               ["critical","high","medium"],default="low")
    return out


def subgroup_evaluation(predict,orders,features):
    analysis=predict.loc[predict.included&predict.late_delivery_flag.notna()].copy()
    fields=["order_id","seller_count","is_interstate","primary_category_id","weight_g","promised_delivery_days"]
    descriptive=orders[fields].copy()
    f=features.loc[:,[c for c in ("scenario","order_id","seller_is_new","seller_key_missing",
                                    "route_prior_orders_90d","route_key_missing") if c in features]]
    analysis=analysis.merge(descriptive,on="order_id",how="left",validate="many_to_one").merge(
        f,on=["scenario","order_id"],how="left",validate="many_to_one")
    interstate=pd.to_numeric(analysis.is_interstate,errors="coerce")
    analysis["州内外"]=np.select([interstate.eq(1),interstate.eq(0)],["跨州","同州"],"未知或多商家")
    analysis["商家数"]=np.select([analysis.seller_count.eq(1),analysis.seller_count.gt(1)],["单商家","多商家"],"未知")
    route=pd.to_numeric(analysis.get("route_prior_orders_90d",pd.Series(np.nan,index=analysis.index)),errors="coerce")
    known_route=analysis.get("route_key_missing",pd.Series(0,index=analysis.index)).eq(0).fillna(False)
    route=route.where(known_route&analysis.seller_count.eq(1))
    analysis["线路频率"]=np.select([route.ge(50).fillna(False).to_numpy(dtype=bool),route.notna()],
                                     ["近90日≥50笔","近90日<50笔"],"未知或多商家")
    known_seller=analysis.get("seller_key_missing",pd.Series(0,index=analysis.index)).eq(0).fillna(False)
    seller=analysis.get("seller_is_new",pd.Series(np.nan,index=analysis.index)).where(
        known_seller&analysis.seller_count.eq(1))
    analysis["商家冷启动"]=np.select([seller.eq(1).fillna(False).to_numpy(dtype=bool),
                                       seller.eq(0).fillna(False).to_numpy(dtype=bool)],
                                      ["未见历史","已有历史"],"未知或多商家")
    analysis["主要品类"]=analysis.primary_category_id.fillna("未知")
    weight=pd.to_numeric(analysis.weight_g,errors="coerce")
    analysis["订单重量"]=pd.cut(weight,[-np.inf,500,1000,3000,10000,np.inf],right=False,
        labels=["<500 g","500–999 g","1–2.99 kg","3–9.99 kg","≥10 kg"]).astype("string").fillna("未知")
    promise=pd.to_numeric(analysis.promised_delivery_days,errors="coerce")
    analysis["配送承诺"]=pd.cut(promise,[-np.inf,7,14,21,28,35,np.inf],
        labels=["≤7天","8–14天","15–21天","22–28天","29–35天",">35天"]).astype("string").fillna("未知")
    analysis["预测月份"]=analysis.prediction_time.dt.strftime("%Y-%m")
    rows=[]
    for (scenario,variant,split),sample in analysis.groupby(["scenario","model_variant","split"],sort=True):
        for dim in ("州内外","商家数","线路频率","商家冷启动","主要品类","订单重量","配送承诺","预测月份"):
            for group,block in sample.groupby(dim,sort=True):
                m=metrics(block.late_delivery_flag,block.probability,block.threshold.iloc[0])
                rows.append(dict(scenario=scenario,model_variant=variant,split=split,dimension=dim,subgroup=str(group),
                   exploratory_only=int(m["n"]<200 or min(m["positives"],m["negatives"])<20),**m))
    return pd.DataFrame(rows)


def evaluate_models(features,manifest,targets,orders,runs,logger):
    train=import_module("09_ml_train")
    outputs,all_predictions={},[]
    summaries,curves,cals,bounds,paired,common,thresholds=[],[],[],[],[],[],[]
    blocks={}
    for name,run in runs.items():
        if not isinstance(run,dict) or "model" not in run:
            continue
        pred=prediction_frame(name,run,features,manifest,targets)
        all_predictions.append(pred)
        scored=pred.loc[pred.included&pred.late_delivery_flag.notna()].reset_index(drop=True)
        if scored.empty:
            raise ValueError(f"{name} has no mature labeled evaluation orders")
        blocks[name]=scored
        split=str(scored.split.iloc[0])
        y=scored.late_delivery_flag.astype(int).to_numpy()
        p=scored.probability.to_numpy()
        cut=float(run["threshold"])
        base=dict(scenario=name[:2],model_variant=name,split=split,model_name=run["model_name"])
        main=metrics(y,p,cut)
        summaries.append({**base,"variant":"selected_calibrated","calibration_method":run["calibration_method"],
                          "threshold":cut,**main})
        raw=scored.raw_probability.to_numpy()
        summaries.append({**base,"variant":"selected_raw","calibration_method":"raw","threshold":.5,
                          **metrics(y,raw,.5)})
        weights,n_days=bootstrap_weights(scored.prediction_time)
        if len(weights):
            estimates=boot_distribution(y,p,cut,weights)
            for key,values in estimates.items():
                lo,hi=ci_bounds(values)
                bounds.append({**base,"metric_name":key,"estimate":main[key],"ci_low":lo,"ci_high":hi,
                               "sample_n":len(scored),"calendar_day_clusters":n_days,
                               "bootstrap_reps":int(np.isfinite(values).sum())})
        for method,estimated in (("selected_calibrated",p),("selected_raw",raw)):
            cals.extend({**base,"variant":method,**row} for row in score_bins(y,estimated))
        if len(np.unique(y))==2:
            fpr,tpr,_=roc_curve(y,p)
            precision,recall,_=precision_recall_curve(y,p)
            curves.extend({**base,"curve":"ROC","x":i,"y":j} for i,j in zip(fpr,tpr))
            curves.extend({**base,"curve":"PR","x":i,"y":j} for i,j in zip(recall,precision))
        for threshold in sorted(set((*THRESHOLD_GRID,cut))):
            thresholds.append({**base,"threshold":threshold,"frozen_selected":int(threshold==cut),
                               **metrics(y,p,threshold)})
        if run.get("candidates") and name in CORE_SCENARIOS:
            x=scored[["order_id"]].merge(features.loc[features.scenario.eq(name)],on="order_id",validate="one_to_one")
            for family in run["candidates"]:
                candidate=train.predict_candidate(run,family,x)
                m=metrics(y,candidate,.5)
                summaries.append({**base,"model_name":family,"variant":"family_selected_on_tune","calibration_method":"raw",
                                  "threshold":.5,**m})
                if len(weights) and family!=run["model_name"]:
                    candidate_boot=_rank_metric_boot(y,candidate,weights)
                    for key,values in candidate_boot.items():
                        paired.append(paired_record("same_scenario_final_vs_family",name,run["model_name"]+"/calibrated",
                                      family+"/raw",key,estimates[key],values,main[key]-m[key],n_days,len(y)))
        logger.info("LOCKED EVALUATION %s %s n=%s positives=%s AP=%.6f",name,split,len(scored),int(y.sum()),main["average_precision"])
    present=[s for s in CORE_SCENARIOS if s in blocks]
    if len(present)>1:
        match=blocks[present[0]][["order_id","late_delivery_flag","prediction_time"]].set_index("order_id")
        for sc in present:
            columns=blocks[sc].set_index("order_id")[["probability","threshold","late_delivery_flag"]]
            match=match.join(columns.add_suffix("_"+sc),how="inner")
        if not match.empty:
            y=match.late_delivery_flag.astype(int).to_numpy()
            ws,c=bootstrap_weights(match.prediction_time)
            states={}
            for sc in present:
                if not match[f"late_delivery_flag_{sc}"].astype(int).eq(match.late_delivery_flag.astype(int)).all():
                    raise ValueError("Unequal labels for shared scenario orders")
                p=match[f"probability_{sc}"].to_numpy()
                actual=metrics(y,p,float(match[f"threshold_{sc}"].iloc[0]))
                common.append(dict(scenario=sc,model_name=runs[sc]["model_name"],**actual))
                if len(ws):
                    states[sc]=(actual,_rank_metric_boot(y,p,ws)|{"brier_score":(ws@(p-y)**2)/ws.sum(axis=1)})
            for n,left in enumerate(present):
                for right in present[n+1:]:
                    if left not in states:
                        continue
                    lpoint,la=states[left]
                    rpoint,ra=states[right]
                    for key in la:
                        paired.append(paired_record("common_order_prediction_time",left+" vs "+right,left,right,
                                      key,la[key],ra[key],lpoint[key]-rpoint[key],c,len(y)))
    predictions=pd.concat(all_predictions,ignore_index=True)
    outputs.update({
        "锁定测试集模型指标":pd.DataFrame(summaries),
        "锁定测试Bootstrap区间":pd.DataFrame(bounds),
        "配对Bootstrap比较":holm_adjust(pd.DataFrame(paired)),
        "测试判别曲线":pd.DataFrame(curves),
        "测试校准曲线":pd.DataFrame(cals),
        "共同订单预测时点比较":pd.DataFrame(common),
        "分组稳健性评价":subgroup_evaluation(predictions,orders,features),
        "风险阈值敏感性":pd.DataFrame(thresholds),
    })
    return outputs,predictions


def build_risk_outputs(predictions,orders):
    """Risk summaries use labeled test orders; alerts include both mature and censored clocks."""
    rows,budgets,gains=[],[],[]
    test=predictions.loc[predictions.split.eq("test")]
    for (scenario,variant),all_rows in test.groupby(["scenario","model_variant"],sort=True):
        sample=all_rows.loc[all_rows.included&all_rows.late_delivery_flag.notna()]
        model=all_rows.model_name.iloc[0]
        keys=dict(scenario=scenario,model_variant=variant,model_name=model,split="test")
        events=int(sample.late_delivery_flag.sum())
        for tier in TIERS:
            block=sample.loc[sample.risk_tier.eq(tier)]
            hits=int(block.late_delivery_flag.sum())
            n=len(block)
            hi_n=int(all_rows.risk_tier.eq(tier).sum())
            z=norm.ppf(.975)
            pct=ratio(hits,n)
            den=1+z*z/n if n else np.nan
            shift=(pct+z*z/(2*n))/den if n else np.nan
            margin=z*np.sqrt(pct*(1-pct)/n+z*z/(4*n*n))/den if n else np.nan
            rows.append({**keys,"risk_tier":tier,"n":n,"scored_orders":hi_n,"late_orders":hits,"late_rate":pct,
                         "late_ci_low":max(0.,shift-margin) if n else np.nan,
                         "late_ci_high":min(1.,shift+margin) if n else np.nan,
                         "mean_probability":block.probability.mean(),"late_capture":ratio(hits,events)})
        ranked=sample.sort_values(["probability","order_id"],ascending=[False,True],kind="stable")
        cum=ranked.late_delivery_flag.astype(int).cumsum().to_numpy()
        n=len(ranked)
        for budget in sorted(set((*BUDGETS,*(i/100 for i in range(1,101))))):
            k=min(n,ceil(n*budget-1e-10))
            hits=int(cum[k-1]) if k else 0
            result={**keys,"budget_fraction":budget,"budget_orders":k,"sample_n":n,"positive_n":events,
                    "late_hits":hits,"capture_recall":ratio(hits,events),"precision":ratio(hits,k),
                    "actual_budget_fraction":ratio(k,n),"lift":ratio(ratio(hits,k),ratio(events,n))}
            if budget in BUDGETS:
                budgets.append(result)
            gains.append(result)
    visible=test.loc[test.model_variant.eq("T0")&test.risk_tier.isin(["high","critical"])].copy()
    fields=["scenario","model_variant","order_id","model_name","split","prediction_time",
            "risk_tier","probability","threshold","criterion_flag","calibration_method"]
    alerts=visible[fields].merge(orders[["order_id","customer_state","seller_count","item_count"]],
                                on="order_id",how="left",validate="one_to_one")
    alerts=alerts.sort_values(["probability","order_id"],ascending=[False,True],kind="stable")
    alerts["risk_rank"]=np.arange(1,len(alerts)+1)
    alerts["recommended_action"]=alerts.risk_tier.map({"critical":"优先人工核对履约信息与承诺日期",
                                                      "high":"进入轮值复核，查看地址与出库状态"})
    alerts["action_scope"]="锁定测试期历史模拟，条件风险分值，订单当前真实状态需另行核实"
    alerts["deployment_status"]="offline_research_only"
    return {"风险层级与命中表现":pd.DataFrame(rows),"复核预算敏感性":pd.DataFrame(budgets),
            "模型累计增益与提升":pd.DataFrame(gains),"高风险订单预警名单":alerts.reset_index(drop=True)}
