"""Evaluation selection, predeclared sensitivities and statistics for Phase 10."""

from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits

MODEL=import_module("10_review_models")


def eligible(facts):
    return (facts.late_delivery_flag.notna()&facts.delivery_delay_days.notna()&facts.delivery_time.notna()&
            facts.customer_unique_id.notna())


def subgroup_selection(strict):
    rows=[]
    choices=[("has_rating",strict.review_score.notna(),strict.index==strict.index),
             ("after_vs_before",strict.review_time_order.eq("after_delivery"),
              strict.review_time_order.isin(["before_delivery","after_delivery"])),
             ("has_text_among_scores",strict.review_text_available.fillna(False).astype(bool),strict.review_score.notna()),
             ("primary_vs_all_classifiable",strict.review_time_order.eq("after_delivery")&strict.review_score.notna(),
              eligible(strict))]
    fields=["item_amount","item_count","freight_amount","weight_g","distance_km","seller_count",
            "promised_delivery_days","late_delivery_flag","first_observed_purchase","shipping_hours"]
    for label,marker,available in choices:
        yes=marker&available
        no=~marker&available
        for key in fields:
            number=pd.to_numeric(strict[key],errors="coerce")
            a=number[yes].dropna()
            b=number[no].dropna()
            pooled=np.sqrt((a.var(ddof=0)+b.var(ddof=0))/2)
            rows.append({"selection":label,"field":key,"yes_orders":int(yes.sum()),"no_orders":int(no.sum()),
                         "yes_evaluable":len(a),"no_evaluable":len(b),"yes_mean":a.mean(),"no_mean":b.mean(),
                         "yes_missing":int(yes.sum())-len(a),"no_missing":int(no.sum())-len(b),
                         "standardized_difference":((a.mean()-b.mean())/pooled) if pooled>0 else np.nan})
    return pd.DataFrame(rows)


def univariate(frame):
    y=frame.negative_review_flag.astype(int)
    rows=[]
    for key in ("late_delivery_flag","delay_band","primary_category_id","purchase_month","customer_state",
                "is_interstate","seller_count","first_observed_purchase","payment_method"):
        group=frame[key].astype("string")
        known=group.notna()
        counts=group[known].value_counts()
        cut=counts[counts.ge(80)].index
        grouped=group[known].where(group[known].isin(cut),"other")
        pivot=pd.crosstab(grouped,y[known])
        if pivot.shape[0]<2 or pivot.shape[1]!=2:
            continue
        stat,p,df,expected=stats.chi2_contingency(pivot,correction=False)
        test_name="Pearson chi square"
        if pivot.shape==(2,2) and expected.min()<5:
            _,p=stats.fisher_exact(pivot)
            test_name="Fisher exact; Pearson statistic only for effect"
        n=int(pivot.sum().sum())
        def ci_bound(probability):
            if stats.ncx2.cdf(stat,df,0)<=probability:
                return 0.
            endpoint=optimize.brentq(lambda x:stats.ncx2.cdf(stat,df,x)-probability,0,max(100,n*2))
            return min(1.,float(np.sqrt(endpoint/n)))
        rows.append({"field":key,"contrast":"overall","method":test_name,"n":n,"missing":len(frame)-n,
                  "statistic":stat,"df":df,"effect_type":"Cramers_V","effect":np.sqrt(stat/n),
                  "ci_low":ci_bound(.975),"ci_high":ci_bound(.025),"min_expected":expected.min(),"p_value":p,
                  "interval_method":"asymptotic noncentral chi square"})
        if key=="late_delivery_flag":
            late=pd.to_numeric(frame[key],errors="coerce")
            cells=[int((late.eq(a)&y.eq(b)).sum()) for a,b in [(1,1),(1,0),(0,1),(0,0)]]
            a,b,c,d=[float(x) for x in cells]
            if min(cells)==0:
                a,b,c,d=[x+.5 for x in cells]
            v1,v0=a/(a+b),c/(c+d)
            rd=v1-v0
            items=[
             ("odds_ratio",a*d/(b*c),np.sqrt(1/a+1/b+1/c+1/d),True),
             ("risk_ratio",v1/v0,np.sqrt(1/a-1/(a+b)+1/c-1/(c+d)),True),
             ("risk_difference",rd,np.sqrt(v1*(1-v1)/(a+b)+v0*(1-v0)/(c+d)),False),
            ]
            for method,value,se,on_log_scale in items:
                z=np.log(value) if on_log_scale else value
                lo,hi=z-1.96*se,z+1.96*se
                rows.append({"field":key,"contrast":"late_vs_on_time","method":"unadjusted 2x2 Wald",
                       "n":sum(cells),"missing":len(frame)-sum(cells),"effect_type":method,"effect":value,
                       "ci_low":np.exp(lo) if on_log_scale else lo,"ci_high":np.exp(hi) if on_log_scale else hi,
                       "p_value":2*stats.norm.sf(abs(z/se))})
    for key in ("item_amount","item_count","weight_g","freight_amount","freight_share","distance_km",
                "promised_delivery_days","delivery_delay_days","approval_hours","handling_hours","shipping_hours"):
        numeric=pd.to_numeric(frame[key],errors="coerce")
        bad=numeric[y.eq(1)].dropna()
        good=numeric[y.eq(0)].dropna()
        if len(bad)<3 or len(good)<3:
            continue
        result=stats.mannwhitneyu(bad,good,alternative="two-sided",method="asymptotic")
        effect=2*result.statistic/(len(bad)*len(good))-1
        good_sorted=np.sort(good.to_numpy())
        bad_sorted=np.sort(bad.to_numpy())
        placement_a=(np.searchsorted(good_sorted,bad_sorted,"left")+
                     np.searchsorted(good_sorted,bad_sorted,"right"))/(2*len(good_sorted))
        placement_b=1-(np.searchsorted(bad_sorted,good_sorted,"left")+
                       np.searchsorted(bad_sorted,good_sorted,"right"))/(2*len(bad_sorted))
        se=2*np.sqrt(np.var(placement_a,ddof=1)/len(placement_a)+np.var(placement_b,ddof=1)/len(placement_b))
        rows.append({"field":key,"contrast":"negative_vs_other","method":"Mann–Whitney U",
                    "n":len(bad)+len(good),"missing":len(frame)-len(bad)-len(good),
                    "effect_type":"rank_biserial","effect":effect,"negative_median":bad.median(),"other_median":good.median(),
                    "ci_low":max(-1,effect-1.96*se),"ci_high":min(1,effect+1.96*se),
                    "interval_method":"asymptotic independent order placements","statistic":result.statistic,"p_value":result.pvalue})
        valid=numeric.notna()
        values=numeric[valid].to_numpy(dtype=float)
        if np.std(values)>1e-10:
            x=np.column_stack((np.ones(len(values)),(values-np.median(values))/np.std(values)))
            fit=MODEL.fit_logit(x,y[valid].to_numpy(dtype=float),["Intercept",key],MODEL.cluster_id(frame.loc[valid]))
            inference=MODEL.infer(fit.beta,fit.covariance,1)
            rows.append({"field":key,"contrast":"per_raw_sample_sd","method":"univariate logit",
                         "n":fit.n,"missing":len(frame)-fit.n,"effect_type":"odds_ratio","effect":inference["odds_ratio"],
                         "ci_low":inference["ci_low"],"ci_high":inference["ci_high"],"p_value":inference["p_value"],
                         "interval_method":"customer cluster","estimator":fit.estimator})
    out=pd.DataFrame(rows)
    mask=out.p_value.notna()
    out.loc[mask,"q_value_bh"]=multipletests(out.loc[mask,"p_value"],method="fdr_bh")[1]
    return out


def selection_model(strict,primary):
    usable=strict.loc[eligible(strict)].copy()
    design=MODEL.BaseDesign(usable)
    x=np.column_stack((design.transform(usable),MODEL.as_number(usable,"late_delivery_flag")))
    names=design.names+["late_delivery_flag"]
    selected=usable.order_id.isin(primary.order_id).to_numpy(dtype=float)
    clusters=MODEL.cluster_id(usable)
    fit=MODEL.fit_logit(x,selected,names,clusters)
    rows=MODEL.coef_table("after_delivery_review_observed",fit)
    diagnostic=MODEL.diagnostics("after_delivery_review_observed",fit,selected,design.dropped)
    p=fit.probability
    pos=p[selected==1]
    none=p[selected==0]
    raw=np.clip(selected.mean()/np.maximum(pos,.01),0,np.inf)
    low,high=np.quantile(raw,[.01,.99])
    cap=np.clip(raw,low,high)
    ipw=pd.Series(cap,index=usable.loc[selected==1,"order_id"]).reindex(primary.order_id)
    if ipw.isna().any():
        raise ValueError("Selection-weight linkage failed")
    effective=cap.sum()**2/np.square(cap).sum()
    detail={"eligible_n":len(usable),"selected_n":int(selected.sum()),"not_selected_n":int((1-selected).sum()),
            "propensity_min":p.min(),"propensity_p01":np.quantile(p,.01),"propensity_p99":np.quantile(p,.99),
            "propensity_selected_min":pos.min(),"propensity_selected_max":pos.max(),
            "propensity_nonselected_min":none.min(),"propensity_nonselected_max":none.max(),
            "share_propensity_below_0_05":np.mean(p<.05),"share_propensity_above_0_95":np.mean(p>.95),
            "raw_weight_max":raw.max(),"trim_low":low,"trim_high":high,"trimmed_weight_max":cap.max(),
            "weight_ess":effective,"weight_ess_ratio":effective/len(pos),
            "estimand":"availability IPW sensitivity, 1st/99th percentile truncation; fixed-weight sandwich",
            "caution":"missingness at random conditional on modeled covariates is not testable"}
    return ipw.to_numpy(),pd.DataFrame(rows),diagnostic,pd.DataFrame([detail])


def sensitivity(facts,primary,model,ipw):
    rows=[]
    for title,cov in (("strict_after_customer_cluster",model.covariance),("strict_after_ordinary_se",model.model_cov)):
        rows.append({"specification":title,"n":model.n,"events":model.events,"clusters":model.clusters,
                     "covariance":title,"estimator":model.estimator,"converged":model.converged,
                     **MODEL.infer(model.beta,cov,len(model.names)-1)})
    strict=facts.loc[facts.analysis_scope.eq("strict")&eligible(facts)]
    main=facts.loc[facts.analysis_scope.eq("main")&eligible(facts)]
    single=primary.loc[primary.seller_count.eq(1)&primary.single_seller_id.notna()]
    ccase=primary.copy()
    for key in MODEL.NUMERIC:
        # Distances are structurally undefined for multi-seller cases. The
        # complete-case population records that change of eligibility.
        ccase=ccase.loc[pd.to_numeric(ccase[key],errors="coerce").notna()]
    specs=[
        ("strict_all_review_timings",strict.loc[strict.review_score.notna()],"review_score",2,"customer_unique_id",None),
        ("main_after_customer_cluster",main.loc[main.review_score.notna()&main.review_time_order.eq("after_delivery")],
         "review_score",2,"customer_unique_id",None),
        ("strict_first_after",strict.loc[strict.first_review_score.notna()&strict.first_review_time_order.eq("after_delivery")],
         "first_review_score",2,"customer_unique_id",None),
        ("strict_last_after",strict.loc[strict.last_review_score.notna()&strict.last_review_time_order.eq("after_delivery")],
         "last_review_score",2,"customer_unique_id",None),
        ("strict_after_score_one",primary,"review_score",1,"customer_unique_id",None),
        ("strict_single_customer_cluster",single,"review_score",2,"customer_unique_id",None),
        ("strict_single_seller_cluster",single,"review_score",2,"single_seller_id",None),
        ("strict_complete_case",ccase,"review_score",2,"customer_unique_id",None),
        ("strict_after_selection_ipw",primary,"review_score",2,"customer_unique_id",ipw),
    ]
    for name,frame,field,cut,group,weights in specs:
        if len(frame)<250 or frame.late_delivery_flag.nunique()!=2 or pd.to_numeric(frame[field]).le(cut).nunique()!=2:
            rows.append({"specification":name,"n":len(frame),"estimator":"not fitted; incomplete support","converged":False})
            continue
        row,_=MODEL.sensitivity_binary(frame,name,weights,group,field,cut)
        rows.append(row)
    return pd.DataFrame(rows)


def sample_flow(facts):
    rows=[]
    for scope,frame in facts.groupby("analysis_scope",sort=True):
        mask=frame.index==frame.index
        rules=[("all_eligible_orders",mask),
               ("valid_customer_and_classifiable_delivery",eligible(frame)),
               ("valid_representative_score",frame.review_score.notna()),
               ("review_answer_after_signature",frame.review_time_order.eq("after_delivery")),
               ("complete_logistics_stage",frame.order_complete.fillna(False).astype(bool))]
        for rank,(step,valid) in enumerate(rules,1):
            before=int(mask.sum())
            mask=mask&valid
            s=frame.loc[mask]
            rows.append({"analysis_scope":scope,"stage_order":rank,"stage":step,"arriving_orders":before,
                         "remaining_orders":len(s),"removed_orders":before-len(s),"known_low_reviews":int(s.negative_review_flag.eq(1).sum()),
                         "known_late_deliveries":int(s.late_delivery_flag.eq(1).sum())})
    return pd.DataFrame(rows)


def covariate_audit(primary,design):
    distributions=[]
    for key in [*MODEL.NUMERIC,*MODEL.STAGES,"delivery_delay_days","late_delivery_flag",
                "prior_purchase_count","seller_count"]:
        if key not in primary:
            continue
        values=pd.to_numeric(primary[key],errors="coerce")
        known=values.dropna()
        quantiles=known.quantile([.01,.05,.50,.95,.99])
        row={"field":key,"n":len(values),"known_n":len(known),"missing_n":int(values.isna().sum()),
             "min":known.min(),"q01":quantiles.loc[.01],"q05":quantiles.loc[.05],"median":quantiles.loc[.50],
             "q95":quantiles.loc[.95],"q99":quantiles.loc[.99],"max":known.max()}
        if key in design.numeric:
            logged,center,scale,indicator=design.numeric[key]
            row.update(log1p=logged,model_impute_and_center=center,model_scale=scale,missing_indicator=indicator)
        distributions.append(row)
    categories=[]
    for key,(kept,pooled_levels) in design.categories.items():
        values=design.category(primary,key)
        for level,n in values.value_counts().items():
            bucket=level if level in kept else "other"
            categories.append({"field":key,"raw_level":level,"n":n,"modeled_bucket":bucket,
                               "baseline":pooled_levels[0],"indicator_in_model":f"{key}[{bucket}]" in design.names})
    return pd.DataFrame(distributions),pd.DataFrame(categories)


def quality(outputs):
    diag=outputs["模型诊断"]
    coefficients=outputs["多因素Logistic回归"]
    margins=pd.concat([outputs["调整后差评概率"],outputs["交互边际概率"]],ignore_index=True)
    checks=[
      ("M0_M1_M2_M3_common_n",diag.loc[diag.model.isin(["M0","M1","M2","M3"]),"n"].nunique()==1),
      ("all_main_models_converged",diag.loc[diag.model.isin(["M0","M1","M2","M3","M4"]),"converged"].all()),
      ("valid_cluster_covariance_diagnostics",bool((diag.clusters.gt(1)&diag.max_abs_score.lt(.01)).all())),
      ("OR_transform",bool(np.allclose(coefficients.odds_ratio,np.exp(coefficients.coefficient)))),
      ("valid_OR_interval",bool(((coefficients.ci_low>0)&coefficients.ci_low.le(coefficients.odds_ratio)&
                             coefficients.ci_high.ge(coefficients.odds_ratio)).all())),
      ("standardized_estimates_legal_ci",bool((margins.estimate.between(-1,1)&margins.ci_low.le(margins.estimate)&
                                               margins.ci_high.ge(margins.estimate)).all())),
      ("spline_supported_range",bool(outputs["配送延迟样条"].delay_day.between(outputs["配送延迟样条"].plotting_lower,
                                                            outputs["配送延迟样条"].plotting_upper).all())),
      ("sensitivity_executed",int(outputs["统计敏感性"].converged.sum())>=8),
      ("exposure_review_scope_no_before",bool(outputs["统计主样本纳入标识"].review_time_order.eq("after_delivery").all())),
    ]
    out=pd.DataFrame(checks,columns=["check","passed"])
    out["status"]=np.where(out.passed,"PASS","FAIL")
    if not out.passed.all():
        raise ValueError("Statistics internal audit failed: "+str(out.loc[~out.passed,"check"].tolist()))
    return out


def run_statistics(facts,logger,artifacts_dir):
    """Fit explainable retrospective associations. Artifacts contain no raw review text."""
    with threadpool_limits(limits=2):
        strict=facts.loc[facts.analysis_scope.eq("strict")]
        primary=strict.loc[eligible(strict)&strict.review_time_order.eq("after_delivery")&
                           strict.negative_review_flag.notna()&strict.review_score.notna()].copy()
        logger.info("STAT primary strict after-delivery n=%d low=%d",len(primary),primary.negative_review_flag.eq(1).sum())
        fit,design,base,support,outputs=MODEL.main_models(primary)
        logger.info("STAT finished M0-M3 %s",[(k,x.n,x.iterations) for k,x in fit.items()])
        m4,coefs,diag,stages=MODEL.stage_model(primary)
        outputs["多因素Logistic回归"]=pd.concat([outputs["多因素Logistic回归"],pd.DataFrame(coefs)],ignore_index=True)
        outputs["模型诊断"]=pd.concat([outputs["模型诊断"],pd.DataFrame([diag])],ignore_index=True)
        tests,margins=MODEL.interaction_models(primary,base,support,design.names)
        ipw,selection_coef,selection_diag,weight_check=selection_model(strict,primary)
        logger.info("STAT finished selection and interactions n=%d",len(tests))
        distribution_audit,categories=covariate_audit(primary,design)
        outputs.update({
            "交互效应":tests,"交互边际概率":margins,"评价覆盖率与样本差异":subgroup_selection(strict),
            "评价选择模型":selection_coef,"评价选择模型诊断":pd.DataFrame([selection_diag]),"评价逆概率加权诊断":weight_check,
            "单因素统计":univariate(primary),"统计敏感性":sensitivity(facts,primary,fit["M1"],ipw),
            "有序评分敏感性":MODEL.ordinal_check(primary,base,design.names),"统计样本筛选流程":sample_flow(facts),
            "统计主样本纳入标识":primary[["order_id","review_time_order","late_delivery_flag","negative_review_flag"]].assign(
                model_common_support=support.astype(int)),
            "阶段模型缩放规则":stages,"建模缺失与分布诊断":distribution_audit,"分类变量稀有水平诊断":categories,
        })
        outputs["模型表观校准"]=pd.concat([MODEL.calibration_rows(k,x,MODEL.as_number(primary,"negative_review_flag"))
                                             for k,x in fit.items()],ignore_index=True)
        outputs["统计数据质量"]=quality(outputs)
        np.savez_compressed(Path(artifacts_dir)/"logit_coefficients.npz",
                            **{f"{label}_{field}":np.asarray(getattr(result,field))
                               for label,result in (fit|{"M4":m4}).items() for field in ("beta","covariance","names")})
        logger.info("STAT audit %d/%d",outputs["统计数据质量"].passed.sum(),len(outputs["统计数据质量"]))
        return outputs


def generate_figures(outputs,folder):
    """Render statistical outputs with existing project typography."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    style=import_module("05_user_analysis_charts")
    available=style._chinese_font()
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    result=[]
    subtitle="严格截断、签收后提交有效评分 · 客户聚类稳健推断"

    def plot(title,note,filename):
        fig,axis=plt.subplots(figsize=(12,7.2))
        fig.subplots_adjust(left=.26,right=.93,top=.79,bottom=.17)
        style._header(fig,title,subtitle)
        style._style_axes(axis)
        style._footer(fig,note)
        result.append((fig,folder/filename))
        return fig,axis

    with plt.rc_context({"font.family":available,"axes.unicode_minus":False}):
        rows=outputs["多因素Logistic回归"]
        subset=rows.loc[rows.model.eq("M1") & rows.term.isin(
            ["late_delivery_flag","log1p_item_amount_per_sd","log1p_item_count_per_sd","log1p_weight_g_per_sd",
             "log1p_freight_amount_per_sd","log1p_distance_km_per_sd","log1p_promised_delivery_days_per_sd",
             "multi_seller[multi]","first_observed[no]","interstate[cross_state]"])]
        labels={"late_delivery_flag":"配送逾期","log1p_item_amount_per_sd":"商品金额","log1p_item_count_per_sd":"商品数量",
                "log1p_weight_g_per_sd":"商品重量","log1p_freight_amount_per_sd":"运费","log1p_distance_km_per_sd":"配送距离",
                "log1p_promised_delivery_days_per_sd":"承诺周期","multi_seller[multi]":"多商家","first_observed[no]":"曾下单",
                "interstate[cross_state]":"跨州"}
        _,ax=plot("调整后差评关联 OR","M1 · 连续字段 OR 为变换后每个样本标准差；误差线为 95% 区间。","06_多因素Logistic森林图.png")
        ypos=np.arange(len(subset))
        ax.errorbar(subset.odds_ratio,ypos,xerr=[subset.odds_ratio-subset.ci_low,subset.ci_high-subset.odds_ratio],
                    fmt="o",color=style.BLUE,capsize=4)
        ax.set_yticks(ypos,[labels[k] for k in subset.term])
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.axvline(1,linewidth=1,color=style.MUTED,linestyle="--")
        ax.set_xlabel("调整后优势比（对数坐标）")

        probabilities=outputs["调整后差评概率"]
        s=probabilities.loc[probabilities.model.eq("M1")&probabilities.population.eq("common_support")&
                            probabilities.contrast.isin(["on_time","late"])]
        _,ax=plot("准时与逾期的调整后差评概率","M1 · 仅在逾期与准时两组交叠支持域内进行边际标准化；误差线为 95% 区间。","07_调整后差评概率.png")
        pos=np.arange(len(s))
        ax.bar(pos,s.estimate,color=[style.TEAL,style.BLUE],width=.48)
        ax.errorbar(pos,s.estimate,yerr=[s.estimate-s.ci_low,s.ci_high-s.estimate],fmt="none",ecolor=style.NAVY,capsize=5)
        ax.set_xticks(pos,[{"on_time":"准时","late":"逾期"}[x] for x in s.contrast])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.set_ylabel("调整后差评概率")

        s=outputs["配送延迟样条"]
        _,ax=plot("配送提前或超期天数与调整后差评概率","M3 · 展示有局部样本支持的提前与超期天数。0 为承诺日，阴影为客户聚类 95% 区间。","08_配送延迟非线性样条.png")
        ax.axvline(0,color=style.MUTED,linestyle="--",linewidth=1)
        ax.fill_between(s.delay_day,s.ci_low,s.ci_high,color=style.BLUE,alpha=.18)
        ax.plot(s.delay_day,s.estimate,color=style.BLUE,linewidth=2)
        ax.set_xlabel("实际签收日减承诺送达日（天）")
        ax.set_ylabel("标准化差评概率")
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))

        subset=outputs["交互边际概率"]
        subset=subset.loc[subset.contrast.eq("risk_difference_difference")]
        if len(subset):
            _,ax=plot("逾期关联的交互边际差","各调节变量分层标准化后相减；比较的是观察关联，误差线为 95% 区间。","09_交互效应边际概率.png")
            ypos=np.arange(len(subset))
            labels={"cross_state":"跨州","multi_seller":"多商家","first_observed":"首次观测购买",
                    "promised_delivery_days":"较长承诺周期","item_amount":"较高商品金额","top_category":"首要品类"}
            ax.errorbar(subset.estimate,ypos,xerr=[subset.estimate-subset.ci_low,subset.ci_high-subset.estimate],
                        fmt="o",color=style.BLUE,capsize=4)
            ax.set_yticks(ypos,[labels.get(k,k) for k in subset.moderator])
            ax.axvline(0,linewidth=1,color=style.MUTED,linestyle="--")
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
            ax.set_xlabel("两分层的逾期概率差之差")

        subset=outputs["统计敏感性"].dropna(subset=["odds_ratio"])
        _,ax=plot("配送逾期与差评关联的敏感性","采用对应样本与各模型记录的标准误；客户聚类为主要推断。","10_主要参数敏感性.png")
        labels={
            "strict_after_customer_cluster":"严格 · 客户聚类","strict_after_ordinary_se":"严格 · 普通标准误",
            "strict_all_review_timings":"严格 · 包括签收前评价","main_after_customer_cluster":"历史回看 · 签收后",
            "strict_first_after":"严格 · 最早有效评价","strict_last_after":"严格 · 最晚有效评价",
            "strict_after_score_one":"严格 · 仅 1 分","strict_single_customer_cluster":"单商家 · 客户聚类",
            "strict_single_seller_cluster":"单商家 · 商家聚类","strict_complete_case":"严格 · 完整病例",
            "strict_after_selection_ipw":"严格 · 评价可得性加权",
        }
        ypos=np.arange(len(subset))
        ax.errorbar(subset.odds_ratio,ypos,xerr=[subset.odds_ratio-subset.ci_low,subset.ci_high-subset.odds_ratio],
                    fmt="o",color=style.BLUE,capsize=3)
        ax.set_yticks(ypos,[labels[k] for k in subset.specification])
        ax.invert_yaxis()
        ax.set_xlabel("逾期关联调整 OR")
        ax.xaxis.grid(True,alpha=.2)
        s=outputs["调整后差评概率"]
        s=s.loc[s.model.eq("M2")]
        if len(s):
            _,ax=plot("超期等级与调整后差评风险","M2 · 已送达且签收后评价；共支持域边际标准化概率，误差线为 95% 区间。","05_超期等级与差评风险.png")
            labels=dict(zip(MODEL.DELAY_NAMES,["提前","当天","1–3 天","4–7 天","8–14 天","15 天及以上"]))
            ax.bar(range(len(s)),s.estimate,color=style.BLUE,alpha=.78)
            ax.errorbar(range(len(s)),s.estimate,yerr=[s.estimate-s.ci_low,s.ci_high-s.estimate],
                        fmt="none",color=style.NAVY,capsize=4)
            ax.set_xticks(range(len(s)),[labels[k] for k in s.contrast])
            ax.set_ylabel("调整后差评概率")
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        for fig,path in result:
            style._save(fig,path)
    return [path for _,path in result]
