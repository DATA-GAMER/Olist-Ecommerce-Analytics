"""Phase 10 adjusted associations with clustered inference and standardized probabilities."""

from dataclasses import dataclass
import math
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy import linalg, stats
from scipy.special import expit
from scipy.sparse import csr_matrix
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from statsmodels.stats.multitest import multipletests

DELAY_NAMES = ["early","on_due_date","late_1_3","late_4_7","late_8_14","late_15_plus"]
NUMERIC = {
    "item_amount":True, "item_count":True, "weight_g":True, "freight_amount":True,
    "freight_share":False, "distance_km":True, "promised_delivery_days":True,
}
STAGES = ("approval_hours","handling_hours","shipping_hours")


def as_number(frame,key):
    return pd.to_numeric(frame[key],errors="coerce").astype("float64").to_numpy()


def delay_group(days):
    return np.select([days<0,days==0,days<=3,days<=7,days<=14],DELAY_NAMES[:-1],default=DELAY_NAMES[-1])


def _log_value(x):
    return np.log1p(np.where(x>=0,x,np.nan))


class BaseDesign:
    def __init__(self,frame):
        self.numeric={}
        for key,transform in NUMERIC.items():
            raw=as_number(frame,key)
            x=_log_value(raw) if transform else raw
            valid=x[np.isfinite(x)]
            if not len(valid):
                continue
            median=np.median(valid)
            scale=np.std(valid)
            if scale>1e-10:
                self.numeric[key]=(transform,float(median),float(scale),not np.isfinite(x).all())
        self.categories={}
        for key,(minimum,max_levels) in {"purchase_month":(250,24),"primary_category_id":(500,15),
                                          "customer_state":(500,19),"interstate":(1,3),
                                          "multi_seller":(1,2),"first_observed":(1,3)}.items():
            counts=self.category(frame,key).value_counts()
            levels=counts[counts.ge(minimum)].head(max_levels).index.tolist()
            pooled=self.category(frame,key).where(self.category(frame,key).isin(levels),"other")
            ranked=pooled.value_counts().index.tolist()
            self.categories[key]=(levels,ranked)
        matrix,names=self._raw(frame)
        _,r,permutation=linalg.qr(matrix[:min(len(matrix),16000)],mode="economic",pivoting=True)
        rank=int((abs(np.diag(r))>abs(r[0,0])*1e-11).sum())
        if rank<len(names):
            # Check the full matrix when a sparse factor is absent from the first block.
            _,r,permutation=linalg.qr(matrix,mode="economic",pivoting=True)
            rank=int((abs(np.diag(r))>abs(r[0,0])*1e-11).sum())
        self.keep=sorted(permutation[:rank])
        self.dropped=[name for i,name in enumerate(names) if i not in self.keep]
        self.names=[names[i] for i in self.keep]

    @staticmethod
    def category(frame,key):
        if key=="interstate":
            a=as_number(frame,"is_interstate")
            return pd.Series(np.select([a==0,a==1],["same_state","cross_state"],default="unknown"),index=frame.index)
        if key=="multi_seller":
            a=as_number(frame,"seller_count")
            return pd.Series(np.select([a==1,a>1],["single","multi"],default="unknown"),index=frame.index)
        if key=="first_observed":
            a=as_number(frame,"first_observed_purchase")
            return pd.Series(np.select([a==1,a==0],["yes","no"],default="unknown"),index=frame.index)
        return frame[key].astype("string").fillna("unknown")

    def _raw(self,frame):
        columns,names=[np.ones(len(frame))],["Intercept"]
        for key,(transform,median,scale,has_missing) in self.numeric.items():
            raw=as_number(frame,key)
            x=_log_value(raw) if transform else raw
            missing=~np.isfinite(x)
            columns.append(np.where(missing,0,(x-median)/scale))
            names.append(("log1p_" if transform else "")+key+"_per_sd")
            if has_missing:
                columns.append(missing.astype(float))
                names.append(key+"_missing")
        for key,(kept,levels) in self.categories.items():
            values=self.category(frame,key)
            values=values.where(values.isin(kept),"other")
            for value in levels[1:]:
                columns.append(values.eq(value).to_numpy(dtype=float))
                names.append(f"{key}[{value}]")
        return np.column_stack(columns),names

    def transform(self,frame):
        return self._raw(frame)[0][:,self.keep]


@dataclass
class Fit:
    beta:np.ndarray
    covariance:np.ndarray
    model_cov:np.ndarray
    probability:np.ndarray
    names:list
    n:int
    events:int
    clusters:int
    loglik:float
    iterations:int
    converged:bool
    maximum_score:float
    condition:float
    estimator:str
    influence_max:float
    extreme_n:int
    cluster_scores:np.ndarray
    bread:np.ndarray


def fit_logit(x,y,names,customers,weights=None):
    n,k=x.shape
    if n<=k or len(np.unique(y))!=2 or not np.isfinite(x).all():
        raise ValueError("Insufficient sample, outcome support or finite design")
    weights=np.ones(n) if weights is None else np.asarray(weights,dtype=float)
    ids,kinds=pd.factorize(customers,sort=False)
    if (ids<0).any() or len(kinds)<2:
        raise ValueError("Cluster identifiers must be valid")
    membership=csr_matrix((np.ones(n),(ids,np.arange(n))),shape=(len(kinds),n))
    beta=np.zeros(k)
    if names[0]=="Intercept":
        prevalence=np.average(y,weights=weights)
        beta[0]=math.log(prevalence/(1-prevalence))

    def optimize(start,ridge):
        b=start.copy()
        penalty=np.ones(k)
        if names[0]=="Intercept":
            penalty[0]=0
        def objective(c):
            eta=x@c
            return float(weights@(np.logaddexp(0,eta)-y*eta)+.5*ridge*np.sum(penalty*c*c))
        converged=False
        obj=objective(b)
        for it in range(1,51):
            p=expit(x@b)
            w=np.maximum(p*(1-p),1e-12)*weights
            grad=x.T@((y-p)*weights)-ridge*penalty*b
            h=x.T@(x*w[:,None])+np.diag(ridge*penalty)
            try:
                step=linalg.solve(h,grad,assume_a="pos",check_finite=False)
            except linalg.LinAlgError:
                break
            fraction=1.
            while fraction>1e-5:
                proposal=b+fraction*step
                obj_new=objective(proposal)
                if obj_new<=obj+1e-9:
                    break
                fraction/=2
            if fraction<=1e-5 or not np.isfinite(obj_new):
                break
            b=proposal
            if np.max(np.abs(fraction*step))<1e-7:
                converged=True
                break
            obj=obj_new
        return b,converged,it

    with warnings.catch_warnings():
        warnings.simplefilter("ignore",linalg.LinAlgWarning)
        beta,ok,it=optimize(beta,0.)
        ridge=0.
        if not ok or abs(beta).max()>12:
            ridge=1.
            beta,ok,it=optimize(np.zeros(k),ridge)
    if not ok:
        raise ValueError("Logit failed to converge even with documented ridge stabilization")
    p=expit(x@beta)
    var=np.maximum(p*(1-p),1e-12)*weights
    h=x.T@(x*var[:,None])
    penalty=(np.array([0.]+[1.]*(k-1)) if names[0]=="Intercept" else np.ones(k))
    bread=linalg.solve(h+np.diag(ridge*penalty),np.eye(k),assume_a="pos",check_finite=False)
    score=x*((y-p)*weights)[:,None]
    scores=membership@score
    groups=len(kinds)
    correction=(groups/(groups-1))*((n-1)/(n-k))
    model_cov=bread if not ridge else bread@h@bread
    cov=correction*bread@(scores.T@scores)@bread
    influence=(np.square((y-p)*weights)*np.einsum("ij,ij->i",x@bread,x))/k
    grad=score.sum(axis=0)-ridge*penalty*beta
    eta=x@beta
    return Fit(beta,cov,model_cov,p,names,n,int(y.sum()),groups,float(weights@(y*eta-np.logaddexp(0,eta))),
                it,ok,float(abs(grad).max()),float(np.linalg.cond(h+np.diag(ridge*penalty))),
                "ridge_1_sandwich_penalized_target" if ridge else "maximum_likelihood",
                float(influence.max()),int(((p<1e-5)|(p>1-1e-5)).sum()),scores,bread)


def cluster_id(frame,name="customer_unique_id"):
    primary=frame[name].astype("string")
    if primary.isna().any():
        raise ValueError(f"Incomplete clustering field: {name}")
    return primary.to_numpy(dtype=str)


def infer(beta,cov,i):
    sd=math.sqrt(max(0,float(cov[i,i])))
    b=float(beta[i])
    lo,hi=b-1.96*sd,b+1.96*sd
    if max(abs(hi),abs(lo))>700:
        raise ValueError("Invalid odds-ratio scale")
    return {"coefficient":b,"standard_error":sd,"odds_ratio":math.exp(b),"ci_low":math.exp(lo),
            "ci_high":math.exp(hi),"p_value":2*stats.norm.sf(abs(b/sd)) if sd>0 else np.nan}


def coef_table(label,fit):
    return [{"model":label,"term":term,"n":fit.n,"events":fit.events,"clusters":fit.clusters,
             "estimator":fit.estimator,"covariance":"customer_cluster_HC1",
             **infer(fit.beta,fit.covariance,i)} for i,term in enumerate(fit.names)]


def diagnostics(label,fit,y,dropped=()):
    event_per_df=fit.events/max(len(fit.names)-1,1)
    return {"model":label,"n":fit.n,"events":fit.events,"clusters":fit.clusters,"df":len(fit.names),
            "events_per_slope":event_per_df,"limited_event_support":int(event_per_df<10),"converged":fit.converged,
            "estimator":fit.estimator,"iterations":fit.iterations,"max_abs_score":fit.maximum_score,
            "hessian_condition":fit.condition,"max_abs_coeff":float(abs(fit.beta).max()),"log_likelihood":fit.loglik,
            "near_deterministic_probability_n":fit.extreme_n,"max_score_influence":fit.influence_max,
            "design_aliases_removed":"|".join(dropped),"apparent_brier":brier_score_loss(y,fit.probability),
            "apparent_auc":roc_auc_score(y,fit.probability),"apparent_ap":average_precision_score(y,fit.probability),
            "calibration_scope":"apparent fit on same sample; not external calibration"}


def normalize_wald(beta,cov):
    z=np.atleast_1d(beta)
    rank=int(np.linalg.matrix_rank(cov))
    if rank==0:
        return np.nan,rank,np.nan
    w=float(z@np.linalg.pinv(cov)@z)
    return w,rank,float(stats.chi2.sf(max(w,0),rank))


def standardize(base,fit,suffix,mask=None):
    mat=base if mask is None else base[mask]
    added=np.asarray(suffix,dtype=float)
    if added.ndim==1:
        added=np.broadcast_to(added,(len(mat),len(added)))
    elif mask is not None:
        added=added[mask]
    n0=mat.shape[1]
    p=expit(mat@fit.beta[:n0]+added@fit.beta[n0:])
    g=p*(1-p)/len(p)
    return float(p.mean()),np.concatenate((mat.T@g,added.T@g))


def probability_interval(fit,estimate,gradient,is_difference=False):
    sd=math.sqrt(max(0.,float(gradient@fit.covariance@gradient)))
    lo,hi=estimate-1.96*sd,estimate+1.96*sd
    bounds=(-1.,1.) if is_difference else (0.,1.)
    return max(bounds[0],lo),min(bounds[1],hi)


def probability_row(model,contrast,fit,value,gradient,n=None,**details):
    low,high=probability_interval(fit,value,gradient,bool(details.get("measure")=="probability_difference"))
    return {"model":model,"contrast":contrast,"estimate":value,"ci_low":low,"ci_high":high,
            "n":fit.n if n is None else n,"events":fit.events,**details}


def natural_basis(x,knots):
    # Restricted cubic spline using the last two knots to force linear tails.
    nodes=np.asarray(knots,dtype=float)
    v=np.asarray(x,dtype=float)
    scale=nodes[-1]-nodes[0]
    u=(v-nodes[0])/scale
    normalized=(nodes-nodes[0])/scale
    cols=[(v-np.median(nodes))/max(np.std(nodes),1.)]
    for node in normalized[:-2]:
        fifth=np.maximum(u-node,0.)**3
        end=np.maximum(u-normalized[-2],0.)**3
        last=np.maximum(u-normalized[-1],0.)**3
        cols.append((fifth-((1-node)/(1-normalized[-2]))*end+
                     ((normalized[-2]-node)/(1-normalized[-2]))*last)*40)
    return np.column_stack(cols)


def main_models(primary):
    design=BaseDesign(primary)
    base=design.transform(primary)
    y=as_number(primary,"negative_review_flag")
    groups=cluster_id(primary)
    exposure=as_number(primary,"late_delivery_flag")
    signed=as_number(primary,"delivery_delay_days")
    delay=delay_group(signed)
    rows,diag,probs,splines,tests=[],[],[],[],[]
    bank={}
    for label,x,names in [
        ("M0",base,design.names),
        ("M1",np.column_stack((base,exposure)),design.names+["late_delivery_flag"]),
    ]:
        fit=fit_logit(x,y,names,groups)
        bank[label]=fit
        rows.extend(coef_table(label,fit))
        diag.append(diagnostics(label,fit,y,design.dropped))
    m1=bank["M1"]
    # Estimate common-support margins with a separate exposure propensity. Classification
    # label is used only to fit this descriptive overlap model.
    exposure_fit=fit_logit(base,exposure,design.names,groups)
    prop=exposure_fit.probability
    bounds=np.quantile(prop[exposure==0],[.01,.99])
    other=np.quantile(prop[exposure==1],[.01,.99])
    limit=(max(bounds[0],other[0],.01),min(bounds[1],other[1],.99))
    support=(prop>=limit[0])&(prop<=limit[1])
    if not support.any():
        raise ValueError("Empty common-support population")
    overlap=[]
    for group,value in (("on_time",0),("late",1)):
        overlap.append({"exposure":group,"n":int((exposure==value).sum()),
                        "support_n":int((support&(exposure==value)).sum()),"common_lower":limit[0],
                        "common_upper":limit[1],"propensity_p01":np.quantile(prop[exposure==value],.01),
                        "propensity_p50":np.quantile(prop[exposure==value],.50),
                        "propensity_p99":np.quantile(prop[exposure==value],.99)})
    for population,mask in (("common_support",support),("all_eligible",np.ones(len(y),dtype=bool))):
        p0,g0=standardize(base,m1,[0.],mask)
        p1,g1=standardize(base,m1,[1.],mask)
        for label,p,g in [("on_time",p0,g0),("late",p1,g1),("late_minus_on_time",p1-p0,g1-g0)]:
            probs.append(probability_row("M1",label,m1,p,g,int(mask.sum()),population=population,
                measure="probability_difference" if label.endswith("on_time") and label!="on_time" else "probability"))
    active=[name for name in DELAY_NAMES if (delay==name).any()]
    if not active:
        raise ValueError("No delay bands present")
    reference="on_due_date" if "on_due_date" in active else active[0]
    levels=[key for key in active if key!=reference]
    suffix=np.column_stack([(delay==key).astype(float) for key in levels])
    x=np.column_stack((base,suffix))
    m2=fit_logit(x,y,design.names+[f"delay[{key}]" for key in levels],groups)
    bank["M2"]=m2
    rows.extend(coef_table("M2",m2))
    diag.append(diagnostics("M2",m2,y,design.dropped))
    for key in active:
        column=np.array([int(key==level) for level in levels])
        p,g=standardize(base,m2,column,support)
        probs.append(probability_row("M2",key,m2,p,g,int(support.sum()),population="M1_common_support",
                                     measure="probability",observed_level_n=int((delay==key).sum())))
    negative=signed[signed<0]
    positive=signed[signed>0]
    # The positive tail is rare in the post-delivery review cohort. Pooled
    # quantiles can put every knot before the due date and make late days linear.
    if len(negative)>=100 and len(positive)>=100:
        knots=np.unique(np.r_[np.quantile(negative,[.10,.50,.90]),0.,np.quantile(positive,[.60,.95])])
        knot_rule="negative p10/p50/p90, due day 0, positive p60/p95"
    else:
        knots=np.unique(np.quantile(signed,[.05,.25,.5,.75,.95]))
        knot_rule="pooled p05/p25/p50/p75/p95 due to one-sided support"
    if len(knots)<4:
        raise ValueError("Insufficient distinct spline knots")
    mat=natural_basis(signed,knots)
    ml=fit_logit(np.column_stack((base,mat[:,:1])),y,design.names+["linear_signed_delay"],groups)
    m3=fit_logit(np.column_stack((base,mat)),y,design.names+["linear_signed_delay"]+
                 [f"nonlinear_{i}" for i in range(1,mat.shape[1])],groups)
    bank["M3"]=m3
    rows.extend(coef_table("M3",m3))
    diag.append(diagnostics("M3",m3,y,design.dropped))
    for test,nested,start in (("spline_overall",bank["M0"],len(design.names)),
                               ("spline_nonlinear",ml,len(design.names)+1)):
        stat,df,p=normalize_wald(m3.beta[start:],m3.covariance[start:,start:])
        lr=2*(m3.loglik-nested.loglik)
        lr_df=len(m3.names)-len(nested.names)
        ordinary_lr=np.nan if (m3.estimator!=nested.estimator or m3.estimator!="maximum_likelihood") else stats.chi2.sf(max(lr,0),lr_df)
        tests.append({"test":test,"wald_stat":stat,"wald_df":df,"p_value":p,"ordinary_nested_lr":lr,
                      "ordinary_nested_lr_df":lr_df,"ordinary_nested_lr_p":ordinary_lr,
                      "n":m3.n,"same_sample":True,"reference_day":0,"knots_days":",".join(map(str,knots)),
                      "knot_rule":knot_rule})
    low,high=np.quantile(signed,[.025,.975])
    if len(positive)>=100:
        high=max(high,np.quantile(positive,.975))
    grid=np.unique(np.r_[np.arange(math.ceil(low),math.floor(high)+1),0])
    grid=grid[(grid>=low)&(grid<=high)]
    ref,gr=standardize(base,m3,natural_basis([0],knots)[0],support)
    for day in grid:
        local_count=int(np.sum(abs(signed-day)<=2))
        if local_count<50:
            continue
        value,g=standardize(base,m3,natural_basis([day],knots)[0],support)
        lo,hi=probability_interval(m3,value-ref,g-gr,True)
        splines.append(probability_row("M3","signed_delay_day",m3,value,g,int(support.sum()),
          delay_day=int(day),observed_days_within_2=local_count,reference_day=0,
          probability_difference=value-ref,difference_ci_low=lo,difference_ci_high=hi,
          plotting_lower=float(low),plotting_upper=float(high),knots_days=",".join(map(str,knots))))
    return bank,design,base,support,{"多因素Logistic回归":pd.DataFrame(rows),"模型诊断":pd.DataFrame(diag),
         "调整后差评概率":pd.DataFrame(probs),"配送延迟样条":pd.DataFrame(splines),
         "样条与嵌套模型检验":pd.DataFrame(tests),"逾期共同支持诊断":pd.DataFrame(overlap)}
def stage_model(primary):
    mask=primary.order_complete.fillna(False).astype(bool)
    for key in STAGES:
        mask=mask & pd.to_numeric(primary[key],errors="coerce").ge(0)
    frame=primary.loc[mask].copy()
    design=BaseDesign(frame)
    base=design.transform(frame)
    values=np.column_stack([_log_value(as_number(frame,k)) for k in STAGES])
    centers=np.median(values,axis=0)
    scales=np.std(values,axis=0)
    stages=(values-centers)/np.where(scales>0,scales,1)
    y=as_number(frame,"negative_review_flag")
    fit=fit_logit(np.column_stack((base,stages)),y,design.names+[f"log1p_{k}_per_sd" for k in STAGES],
                  cluster_id(frame))
    row=diagnostics("M4",fit,y,design.dropped)
    row["sample_definition"]="strict; review after delivery; complete ordered lifecycle"
    notes=[{"field":k,"log1p_median":v,"log1p_sd":s} for k,v,s in zip(STAGES,centers,scales)]
    return fit,coef_table("M4",fit),row,pd.DataFrame(notes)


def interaction_models(primary,base,support,names):
    y=as_number(primary,"negative_review_flag")
    late=as_number(primary,"late_delivery_flag")
    samples={}
    for key,directory in [("is_interstate","cross_state"),("seller_count","multi_seller"),
                          ("first_observed_purchase","first_observed")]:
        val=as_number(primary,key)
        vals=np.where(np.isfinite(val),val>1 if key=="seller_count" else val==1,np.nan)
        samples[directory]=(vals,"binary archived field")
    for key in ("promised_delivery_days","item_amount"):
        values=as_number(primary,key)
        middle=float(np.nanmedian(values))
        samples[key]=(np.where(np.isfinite(values),values>=middle,np.nan),f"high >= sample median {middle:.4g}")
    category=primary.primary_category_id.astype("string")
    if category.dropna().size:
        winner=category.value_counts().index[0]
        samples["top_category"]=(category.eq(winner).fillna(False).to_numpy(dtype=float),str(winner)+" vs other")
    tests,margins=[],[]
    for moderator,(properties,definition) in samples.items():
        valid=np.isfinite(properties)
        indices=np.where(valid)[0]
        modifier=properties[valid].astype(float)
        label=y[valid]
        exposed=late[valid]
        cells=[int(np.sum((modifier==m)&(exposed==e)&(label==h)))
               for m in (0,1) for e in (0,1) for h in (0,1)]
        if min(cells)<6:
            tests.append({"moderator":moderator,"definition":definition,"n":len(indices),"min_cell_events":min(cells),
                          "test_status":"sparse cells; no inferential fit","p_value":np.nan})
            continue
        selected=base[valid]
        residual=modifier-selected@linalg.lstsq(selected,modifier,lapack_driver="gelsy")[0]
        added_moderator=np.std(residual)>1e-8
        reference=np.column_stack((selected,modifier)) if added_moderator else selected
        x=np.column_stack((reference,exposed,exposed*modifier))
        fitted=fit_logit(x,label,names+(["moderator_main"] if added_moderator else [])+
                         ["late_delivery_flag","late_by_moderator"],cluster_id(primary.iloc[indices]))
        effect=infer(fitted.beta,fitted.covariance,len(fitted.names)-1)
        tests.append({"moderator":moderator,"definition":definition,"n":fitted.n,"events":fitted.events,
                      "min_cell_events":min(cells),"clusters":fitted.clusters,"test_status":"fitted","wald_df":1,
                      "estimator":fitted.estimator,**effect})
        values={}
        for level in (0,1):
            group=(modifier==level)&support[indices]
            if not group.any():
                continue
            on,g0=standardize(reference,fitted,[0.,0.],group)
            late_value,g1=standardize(reference,fitted,[1.,float(level)],group)
            values[level]=(late_value-on,g1-g0)
            for contrast,r,g in [("on_time",on,g0),("late",late_value,g1),("late_minus_on_time",late_value-on,g1-g0)]:
                margins.append(probability_row("Interaction",contrast,fitted,r,g,int(group.sum()),
                    moderator=moderator,level=str(level),measure="probability_difference" if contrast=="late_minus_on_time" else "probability",
                    population="observed_moderator_stratum_common_support"))
        if set(values)=={0,1}:
            estimate=values[1][0]-values[0][0]
            delta=values[1][1]-values[0][1]
            margins.append(probability_row("Interaction","risk_difference_difference",fitted,estimate,delta,None,
                 moderator=moderator,level="1_vs_0",measure="probability_difference",
                 population="observed_moderator_stratum_common_support"))
    results=pd.DataFrame(tests)
    if results.p_value.notna().any():
        keep=results.p_value.notna()
        results.loc[keep,"q_value_bh"]=multipletests(results.loc[keep,"p_value"],method="fdr_bh")[1]
    return results,pd.DataFrame(margins)


def sensitivity_binary(frame, label, weights=None, cluster="customer_unique_id", score_col="review_score", cutoff=2):
    design=BaseDesign(frame)
    base=design.transform(frame)
    labels=(as_number(frame,score_col)<=cutoff).astype(float)
    x=np.column_stack((base,as_number(frame,"late_delivery_flag")))
    fitted=fit_logit(x,labels,design.names+["late_delivery_flag"],cluster_id(frame,cluster),weights)
    i=len(fitted.names)-1
    return {"specification":label,"n":fitted.n,"events":fitted.events,"clusters":fitted.clusters,
            "estimator":fitted.estimator,"covariance":cluster,"converged":fitted.converged,
            **infer(fitted.beta,fitted.covariance,i)},fitted


def ordinal_check(primary,base,names):
    # Covariances across thresholds share customers and observations. Stacked influences
    # test whether a single log odds shift is tenable for the exposure.
    from sklearn.linear_model import LogisticRegression
    score=as_number(primary,"review_score")
    late=as_number(primary,"late_delivery_flag")
    matrix=np.column_stack((base,late))
    terms=names+["late_delivery_flag"]
    groups=cluster_id(primary)
    betas,influences,details=[],[],[]
    for level in (1,2,3,4):
        y=(score<=level).astype(float)
        fit=fit_logit(matrix,y,terms,groups)
        betas.append(fit.beta[-1])
        correction=(fit.clusters/(fit.clusters-1))*((fit.n-1)/(fit.n-len(fit.names)))
        influences.append((fit.cluster_scores@fit.bread[:, -1])*math.sqrt(correction))
        details.append({"method":"threshold_logit","contrast":f"score <= {level}","n":fit.n,"events":fit.events,
                        **infer(fit.beta,fit.covariance,len(fit.names)-1)})
    z=np.array(betas)[1:]-betas[0]
    influence_matrix=np.column_stack(influences)
    differences=influence_matrix[:,1:]-influence_matrix[:,:1]
    stat,df,p=normalize_wald(z,differences.T@differences)
    details.append({"method":"clustered_proportional_odds_check","contrast":"equal late slopes across score thresholds",
                    "n":len(score),"wald_stat":stat,"wald_df":df,"p_value":p})
    if p<.05:
        estimator=LogisticRegression(C=10,max_iter=400,solver="lbfgs").fit(matrix,score.astype(int))
        if int(estimator.n_iter_[0])>=400:
            raise ValueError("Multinomial sensitivity did not converge")
        for exposed,key in ((0,"on_time"),(1,"late")):
            p_class=estimator.predict_proba(np.column_stack((base,np.full(len(base),exposed)))).mean(axis=0)
            for score_value,prob in zip(estimator.classes_,p_class):
                details.append({"method":"ridge_multinomial_descriptive","contrast":key+" score "+str(score_value),
                                "n":len(score),"estimate":prob,"p_value":np.nan})
    else:
        # Proper constrained common-slope ordinal model. The clustered threshold
        # diagnostic remains the inference about the common exposure assumption.
        from statsmodels.miscmodels.ordinal_model import OrderedModel
        ordinal=OrderedModel(score.astype(int),matrix[:,1:],distr="logit")
        answer=ordinal.fit(method="lbfgs",maxiter=350,disp=False)
        details.append({"method":"ordered_logit","contrast":"common late slope for higher ordinal scores",
                        "n":len(score),"coefficient":float(answer.params[len(terms)-2]),
                        "converged":bool(answer.mle_retvals["converged"])})
    return pd.DataFrame(details)


def calibration_rows(model,fit,y):
    p=fit.probability
    groups=pd.qcut(p,10,duplicates="drop")
    table=pd.DataFrame({"predicted":p,"observed":y,"band":groups})
    result=table.groupby("band",observed=True).agg(n=("observed","size"),
                mean_probability=("predicted","mean"),observed_rate=("observed","mean")).reset_index(drop=True)
    result["model"]=model
    result["bin_rank"]=np.arange(1,len(result)+1)
    result["scope"]="apparent calibration on fit sample"
    return result
