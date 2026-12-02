"""Model-native SHAP and locked-test error analysis for Olist phase nine."""

from importlib import import_module
from pathlib import Path
from warnings import catch_warnings, filterwarnings

import numpy as np
import pandas as pd
import shap
from scipy import sparse
from scipy.special import expit
from sklearn.metrics import average_precision_score

SEED = 42
SAMPLE_SHAP = 360
SAMPLE_PERMUTATION = 1200
PERMUTATION_REPEATS = 4
SOURCES = "数据来源：Olist / ecommerce_analysis，已送达、标签成熟的锁定测试样本"
style = import_module("05_user_analysis_charts")
chart = import_module("06_retention_charts")
plt = style.plt


def _raw_groups(names, raw):
    keys=sorted(raw,key=len,reverse=True)
    output=[]
    for name in names:
        token=str(name).split("__",1)[-1].removeprefix("missingindicator_")
        matches=[key for key in keys if token==key or token.startswith(key+"_")]
        if not matches:
            raise ValueError(f"Unknown transformed feature lineage: {name}")
        output.append(matches[0])
    return output


def _matrix(value):
    return value.toarray() if sparse.issparse(value) else np.asarray(value)


def _shap_values(estimator,matrix,background,raw_probability):
    model=type(estimator).__name__
    if model=="XGBClassifier":
        import xgboost as xgb

        dmatrix=xgb.DMatrix(matrix)
        contributions=estimator.get_booster().predict(dmatrix,pred_contribs=True)
        expected=estimator.get_booster().predict(dmatrix,output_margin=True)
        return contributions[:,:-1],contributions[:,-1],expected,"log_odds","XGBoost TreeSHAP"
    if model=="LGBMClassifier":
        contributions=_matrix(estimator.predict(matrix,pred_contrib=True))
        expected=estimator.predict(matrix,raw_score=True)
        return contributions[:,:-1],contributions[:,-1],expected,"log_odds","LightGBM TreeSHAP"
    if model=="CatBoostClassifier":
        from catboost import Pool

        pool=Pool(matrix)
        contributions=estimator.get_feature_importance(pool,type="ShapValues",thread_count=2)
        expected=estimator.predict(pool,prediction_type="RawFormulaVal",thread_count=2)
        return contributions[:,:-1],contributions[:,-1],expected,"log_odds","CatBoost TreeSHAP"
    if model=="LogisticRegression":
        explainer=shap.LinearExplainer(estimator,shap.maskers.Independent(background,max_samples=100))
        values=explainer(matrix)
        expected=estimator.decision_function(matrix)
        return values.values,np.broadcast_to(values.base_values,len(expected)),expected,"log_odds","SHAP LinearExplainer"
    if model in {"DecisionTreeClassifier","RandomForestClassifier"}:
        explainer=shap.TreeExplainer(estimator,feature_perturbation="tree_path_dependent")
        values=explainer(_matrix(matrix))
        return values.values[:,:,1],values.base_values[:,1],raw_probability,"probability","SHAP TreeExplainer"
    if model=="DummyClassifier":
        return np.zeros(matrix.shape),raw_probability,raw_probability,"probability","SHAP constant-output identity"
    raise ValueError(f"Unsupported SHAP classifier {model}")


def _group(feature):
    if feature.startswith(("seller_prior","seller_hist","seller_is_new","seller_history","seller_cold")):
        return "商家历史"
    if feature.startswith(("route_prior","route_hist","route_cold")):
        return "历史线路"
    if feature.startswith(("category_prior","category_hist","category_cold")):
        return "历史品类"
    if feature.startswith(("purchase_","prediction_","order_hour","order_week","order_month","clock_")):
        return "时点与季节"
    if "approval" in feature or "handling" in feature:
        return "已发生履约事件"
    if "promis" in feature:
        return "承诺周期"
    if "weight" in feature or "volume" in feature or "category" in feature or "dimension" in feature:
        return "品类及商品属性"
    if "state" in feature or "distance" in feature or "route" in feature:
        return "地理"
    if any(part in feature for part in ("amount","freight","item","seller_count","value")):
        return "金额与件数"
    if any(part in feature for part in ("prior","hist","pressure","recent","volume")):
        return "平台活动历史"
    return "其余字段"


def _case_selection(rows):
    problem=rows.loc[rows.included&rows.late_delivery_flag.notna()]
    conditions=[
        ("高风险",rows,False),
        ("假阳性",problem.loc[problem.criterion_flag.eq(1)&problem.late_delivery_flag.eq(0)],False),
        ("假阴性",problem.loc[problem.criterion_flag.eq(0)&problem.late_delivery_flag.eq(1)],True),
    ]
    report=[]
    for label,subset,asc in conditions:
        chosen=subset.sort_values(["probability","order_id"],ascending=[asc,True],kind="stable").head(3).copy()
        chosen["case_type"]=label
        chosen["case_rank"]=np.arange(1,len(chosen)+1)
        report.append(chosen)
    return pd.concat(report,ignore_index=True)


def _sample(frame,n,offset=0):
    return frame.sample(n=min(n,len(frame)),random_state=SEED+offset).sort_values("order_id",kind="stable")


def _prepare(train,run,frame):
    return train.prepare_inputs(frame,run["numeric"],run["categorical"])


def _permute(train,run,x,y,identity):
    rng=np.random.default_rng(SEED+7)
    y=y.to_numpy(dtype=int)
    base=average_precision_score(y,train.predict_probability(run,x))
    rows=[]
    for feature in run["numeric"]+run["categorical"]:
        original=x[feature].to_numpy()
        shuffled=x.copy()
        differences=[]
        for _ in range(PERMUTATION_REPEATS):
            shuffled[feature]=rng.permutation(original)
            differences.append(base-average_precision_score(y,train.predict_probability(run,shuffled)))
        rows.append({**identity,"feature":feature,"feature_group":_group(feature),"method":"permutation_AP",
                     "importance":float(np.mean(differences)),"importance_sd":float(np.std(differences,ddof=1)),
                     "baseline_ap":base,"sample_n":len(y),"repeats":PERMUTATION_REPEATS,
                     "score_scale":"calibrated_AP"})
    return rows


def _charts(path,x,grouped,names,raw_case,importance,scale):
    """Render primary-T0 grouped beeswarm, dependence and a top-case waterfall."""
    paths=[]
    config={"max_display":12,"show":False,"plot_size":(12,7)}
    x_numeric=np.column_stack([pd.to_numeric(x[k],errors="coerce").to_numpy(dtype=float,na_value=np.nan)
                               for k in names])
    explanation=shap.Explanation(grouped,data=x_numeric,feature_names=names)
    fig,axis=plt.subplots(figsize=(12,7))
    config.pop("plot_size")
    rng_state=np.random.get_state()
    try:
        np.random.seed(SEED)
        with catch_warnings():
            filterwarnings("ignore",message="All-NaN slice encountered",category=RuntimeWarning)
            shap.plots.beeswarm(explanation,ax=axis,plot_size=None,**config)
    finally:
        np.random.set_state(rng_state)
    fig.subplots_adjust(left=.33,right=.92,top=.80,bottom=.17)
    axis.tick_params(axis="y",labelsize=10)
    style._header(fig,"SHAP 全局 Beeswarm",f"T0 锁定测试 · n={len(grouped):,} · 原始模型输出尺度 {scale}")
    chart._note(fig,"类别特征不显示数值颜色。坐标表示贡献方向和相对大小。",source=SOURCES)
    path_plot=path/"09_SHAP_Beeswarm.png"
    style._save(fig,path_plot)
    paths.append(path_plot)

    options=[f for f in importance if f in x and pd.to_numeric(x[f],errors="coerce").nunique()>=5][:4]
    if not options:
        options=importance[:1]
    fig,axes=plt.subplots(2,2,figsize=(12.8,8.8))
    fig.subplots_adjust(left=.10,right=.94,top=.79,bottom=.13,hspace=.5,wspace=.32)
    style._header(fig,"SHAP 数值特征依赖图",f"T0 锁定测试 · n={len(grouped):,} · {scale}")
    for idx,axis in enumerate(axes.flat):
        if idx>=len(options):
            axis.set_visible(False)
            continue
        f=options[idx]
        numeric=pd.to_numeric(x[f],errors="coerce")
        style._style_axes(axis)
        axis.scatter(numeric,grouped[:,names.index(f)],alpha=.55,s=15,color=style.BLUE,linewidths=0)
        axis.axhline(0,color=style.MUTED,linewidth=.8)
        axis.set_xlabel(f,fontsize=8)
        axis.set_ylabel("SHAP 贡献",fontsize=9)
    chart._note(fig,"绘制原始字段值与对原始模型输出的 SHAP 贡献，特征关联保留样本构成影响。",source=SOURCES)
    path_plot=path/"10_SHAP_依赖图.png"
    style._save(fig,path_plot)
    paths.append(path_plot)

    case_values,base,score,display_id=raw_case
    fig,axis=plt.subplots(figsize=(12.5,7))
    fig.subplots_adjust(left=.28,right=.94,top=.80,bottom=.18)
    style._header(fig,"SHAP 高风险订单瀑布图",f"T0 实际订单 {display_id[:12]} · 原始模型 {scale}")
    ranks=np.argsort(-np.abs(case_values),kind="stable")
    kept=ranks[:10]
    label=[names[i] for i in kept]
    values=list(case_values[kept])
    if len(ranks)>len(kept):
        values.append(float(case_values[ranks[len(kept):]].sum()))
        label.append("其余字段")
    start=base+np.r_[0,np.cumsum(values)[:-1]]
    ypos=np.arange(len(values))
    for n,(left,value) in enumerate(zip(start,values)):
        axis.barh(n,width=value,left=left,height=.68,color=style.BLUE if value>=0 else style.TEAL)
        if n+1<len(values):
            axis.vlines(left+value,n+.34,n+1-.34,color=style.MUTED,linewidth=.7)
    axis.set_yticks(ypos,labels=label,fontsize=8)
    axis.invert_yaxis()
    axis.axvline(base,color=style.MUTED,linestyle="--",linewidth=1,label=f"基线 {base:.3f}")
    axis.axvline(score,color=style.NAVY,linestyle="--",linewidth=1,label=f"模型输出 {score:.3f}")
    style._style_axes(axis)
    axis.set_xlabel(scale)
    axis.legend(loc="best")
    chart._note(fig,"加总后的尺度为未经概率校准的原始模型输出。",source=SOURCES)
    path_plot=path/"11_SHAP_高风险订单瀑布.png"
    style._save(fig,path_plot)
    paths.append(path_plot)
    return paths


def explain_model(features,manifest,targets,runs,predictions,folder,logger):
    train=import_module("09_ml_train")
    out_importance,out_groups,permutation,out_cases,audit,error_groups=[],[],[],[],[],[]
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    for scenario in [c for c in ("T0","T1","T2","T0_proxy") if c in runs]:
        run=runs[scenario]
        base=scenario[:2]
        identity=dict(scenario=base,model_variant=scenario,model_name=run["model_name"],split="test")
        selection=predictions.loc[predictions.model_variant.eq(scenario)&predictions.split.eq("test")].copy()
        mature=selection.loc[selection.included&selection.late_delivery_flag.notna()]
        selected=_sample(mature,SAMPLE_SHAP)
        cases=_case_selection(selection)
        query=features.loc[features.scenario.eq(base)].set_index("order_id")
        identifiers=pd.Index(pd.unique(pd.concat([selected.order_id,cases.order_id],ignore_index=True)))
        order_data=query.loc[identifiers]
        raw_features=run["numeric"]+run["categorical"]
        fitted=run["model"]
        prep=fitted.named_steps["preprocess"]
        estimator=fitted.named_steps["estimator"]
        matrix=prep.transform(_prepare(train,run,order_data))
        names=prep.get_feature_names_out()
        owners=_raw_groups(names,raw_features)
        background_keys=manifest.loc[manifest.scenario.eq(base)&manifest.split.eq("train")&manifest.included,["order_id"]]
        background=prep.transform(_prepare(train,run,query.loc[_sample(background_keys,100,1).order_id]))
        predicted=train.predict_probability(run,order_data,method="raw")
        values,base_value,original,scale,method=_shap_values(estimator,matrix,background,predicted)
        probability_error=float(np.max(np.abs((expit(original) if scale=="log_odds" else original)-predicted)))
        residual=np.abs(values.sum(axis=1)+base_value-original)
        allowed=.003 if scale=="log_odds" else .0001
        if not np.isfinite(residual).all() or residual.max()>allowed or probability_error>1e-4:
            raise ValueError(f"{scenario} SHAP additivity or score mismatch {residual.max():.6g} {probability_error:.6g}")
        field_values=np.empty((len(values),len(raw_features)),dtype=float)
        for idx,field in enumerate(raw_features):
            positions=np.flatnonzero(np.asarray(owners)==field)
            field_values[:,idx]=values[:,positions].sum(axis=1)
        sample_values=field_values[:len(selected)]
        importance=np.mean(np.abs(sample_values),axis=0)
        order=np.argsort(-importance,kind="stable")
        for rank,i in enumerate(order,1):
            out_importance.append({**identity,"feature":raw_features[i],"feature_group":_group(raw_features[i]),
                "method":"mean_abs_shap","explainer":method,"rank":rank,"importance":importance[i],
                "mean_signed_shap":sample_values[:,i].mean(),"sample_n":len(selected),"score_scale":scale})
        for name in sorted(set(map(_group,raw_features))):
            mask=[_group(f)==name for f in raw_features]
            vals=sample_values[:,mask].sum(axis=1)
            out_groups.append({**identity,"feature_group":name,"features_n":sum(mask),"sample_n":len(selected),
                               "mean_abs_group_sum_shap":np.abs(vals).mean(),"mean_signed_group_shap":vals.mean(),
                               "score_scale":scale})
        for case in cases.itertuples(index=False):
            i=identifiers.get_loc(case.order_id)
            j=np.argsort(-np.abs(field_values[i]),kind="stable")
            for rank,f in enumerate(j[:10],1):
                key=raw_features[f]
                out_cases.append({**identity,"order_id":case.order_id,"case_type":case.case_type,"case_rank":case.case_rank,
                                  "risk_tier":case.risk_tier,"probability":case.probability,"raw_probability":case.raw_probability,
                                  "actual_label":case.late_delivery_flag,"raw_output":original[i],"base_value":base_value[i],
                                  "feature":key,"feature_value":order_data.loc[case.order_id,key],
                                  "shap_value":field_values[i,f],"feature_rank":rank,"score_scale":scale})
        audit.append({**identity,"method":method,"output_scale":scale,"rows":len(identifiers),
                      "max_abs_additivity_error":float(residual.max()),"tolerance":allowed,
                      "probability_alignment_error":probability_error,"passed":1})
        perm_rows=_sample(mature,SAMPLE_PERMUTATION,2)
        if perm_rows.late_delivery_flag.nunique()>=2:
            permutation.extend(_permute(train,run,query.loc[perm_rows.order_id,raw_features],
                                    perm_rows.late_delivery_flag,identity))
        classified=mature.assign(error_type=np.select(
            [mature.criterion_flag.eq(1)&mature.late_delivery_flag.eq(0),
             mature.criterion_flag.eq(0)&mature.late_delivery_flag.eq(1),
             mature.criterion_flag.eq(1)&mature.late_delivery_flag.eq(1)],["假阳性","假阴性","真阳性"],"真阴性"))
        for (tag,month),fr in classified.groupby(["error_type",classified.prediction_time.dt.strftime("%Y-%m")]):
            error_groups.append({**identity,"prediction_month":month,"classification":tag,"orders":len(fr),
                                 "mean_probability":fr.probability.mean(),"mean_raw_probability":fr.raw_probability.mean()})
        if scenario=="T0":
            high=cases.loc[cases.case_type.eq("高风险")].iloc[0]
            i=identifiers.get_loc(high.order_id)
            with plt.rc_context({"font.family":[style._chinese_font(),"DejaVu Sans"],
                                 "font.size":10,"axes.unicode_minus":False}):
                paths=_charts(folder,order_data.iloc[:len(selected)],sample_values,raw_features,
                              (field_values[i],base_value[i],original[i],high.order_id),
                              [raw_features[k] for k in order],scale)
            logger.info("Primary SHAP graphics %s",[p.name for p in paths])
        logger.info("SHAP %s native=%s n=%s max_additivity_error=%.8g",scenario,method,len(identifiers),residual.max())

    return {"SHAP全局重要性":pd.DataFrame(out_importance),"分组特征贡献":pd.DataFrame(out_groups),
            "置换重要性":pd.DataFrame(permutation),"SHAP典型案例":pd.DataFrame(out_cases),
            "SHAP可加性审计":pd.DataFrame(audit),"预测错误按月分析":pd.DataFrame(error_groups)}
