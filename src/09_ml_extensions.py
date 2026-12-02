"""Optional T0 severity, duration and matched promise-policy experiments."""

import math
from importlib import import_module

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error, mean_pinball_loss, mean_squared_error, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

EXTENSION_MODELS = "t0_extensions.joblib"
PREPARE = import_module("09_ml_train").prepare_inputs


def model_pipeline(numeric, categorical, estimator):
    categories = make_pipeline(SimpleImputer(strategy="constant",fill_value="__missing__"),
                               OneHotEncoder(handle_unknown="ignore",min_frequency=25,sparse_output=False))
    transform = ColumnTransformer([("number", SimpleImputer(strategy="median",keep_empty_features=True),numeric),
                                   ("category",categories,categorical)])
    return make_pipeline(transform,estimator)


def nearest_rank(values,q):
    ordered = np.sort(values)
    return ordered[math.ceil(len(ordered)*q)-1]


def partition_orders(features, manifest, targets):
    base = manifest.loc[manifest.scenario.eq("T0") & manifest.included,["order_id","split"]]
    result = base.merge(features.loc[features.scenario.eq("T0")],on="order_id",validate="one_to_one").merge(
        targets,on="order_id",validate="one_to_one")
    return result.loc[result.split.eq("train")], result.loc[result.split.eq("test")]


def fit_extension(train, specs, artifacts, logger):
    numeric,categorical = specs["numeric"],specs["categorical"]
    data = PREPARE(train,numeric,categorical)
    common = {"max_iter":100,"learning_rate":0.08,"max_leaf_nodes":19,
              "min_samples_leaf":45,"l2_regularization":2.,"random_state":42,"early_stopping":False}
    estimators = {
        "severity":HistGradientBoostingClassifier(**common),
        "mean":HistGradientBoostingRegressor(loss="squared_error",**common),
        "p50":HistGradientBoostingRegressor(loss="quantile",quantile=.50,**common),
        "p90":HistGradientBoostingRegressor(loss="quantile",quantile=.90,**common),
        "hours_mean":HistGradientBoostingRegressor(loss="squared_error",**common),
    }
    fitted = {}
    for kind,estimator in estimators.items():
        y = (train.severe_delay_flag if kind=="severity" else
             train.fulfillment_hours if kind=="hours_mean" else train.actual_delivery_days)
        prep = model_pipeline(numeric,categorical,estimator)
        prep.fit(data,y)
        fitted[kind] = prep
        logger.info("EXTENSION fitted %s n=%d",kind,len(y))
    state = {
        "models":fitted,"numeric":numeric,"categorical":categorical,
        "train_severe_rate":float(train.severe_delay_flag.mean()),
        "train_mean_days":float(train.actual_delivery_days.mean()),
        "train_p50_days":float(train.actual_delivery_days.median()),
        "train_p90_days":float(train.actual_delivery_days.quantile(.90)),
        "train_mean_hours":float(train.fulfillment_hours.mean()),
    }
    joblib.dump(state,artifacts/EXTENSION_MODELS,compress=3)
    return state


def policy_backtest(test, orders, risk_predictions):
    phase8_routes = orders.loc[
        orders.strict_member.eq(1) & orders.seller_count.eq(1) &
        orders.purchase_time.between(pd.Timestamp("2017-02-01"),pd.Timestamp("2018-04-01"),inclusive="left") &
        orders.delivery_time.lt(pd.Timestamp("2018-05-01")) & orders.actual_delivery_days.notna()
    ].dropna(subset=["seller_state","customer_state"])
    route = (phase8_routes.groupby(["seller_state","customer_state"]).actual_delivery_days
             .agg(dev_n="size",route_p90=lambda a:nearest_rank(a,.9)).reset_index())
    route = route.loc[route.dev_n.ge(100)]
    fields = ["order_id","seller_count","seller_state","customer_state","promised_delivery_days"]
    paired = test.merge(orders[fields],on="order_id",validate="one_to_one",suffixes=("_feature",""))
    paired = paired.loc[paired.seller_count.eq(1) & paired.promised_delivery_days.notna()].merge(
        route,on=["seller_state","customer_state"],validate="many_to_one")
    risk = risk_predictions.loc[risk_predictions.model_variant.eq("T0") & risk_predictions.split.eq("test"),
                                ["order_id","risk_tier"]]
    paired = paired.merge(risk,on="order_id",validate="one_to_one")
    paired["route"] = paired.seller_state + "→" + paired.customer_state
    paired["original"] = paired.promised_delivery_days
    # Reuse phase 08 route rule and apply equivalent limits to the ML alternative.
    cap = np.minimum(35,paired.original+3)
    paired["phase08_route"] = np.minimum(cap,paired.route_p90.clip(1,35))
    paired["ml_order_p90"] = np.minimum(cap,np.ceil(paired.predicted_p90_days).clip(1,35))
    paired["paired_coverage"] = len(paired)/len(test)
    rows = []
    groups = [("overall","all_matched",paired)]
    groups += [("route",k,g) for k,g in paired.groupby("route",sort=True)]
    groups += [("risk_tier",k,g) for k,g in paired.groupby("risk_tier",sort=True)]
    for dimension, key, group in groups:
        for policy in ("original","phase08_route","ml_order_p90"):
            error = group.actual_delivery_days-group[policy]
            rows.append({"dimension":dimension,"group":key,"policy":policy,"orders":len(group),
                         "eligible_for_comparison":int(len(group)>=50),
                         "mean_promise_days":group[policy].mean(),"sim_late_rate":error.gt(0).mean(),
                         "sim_severe_rate":error.ge(8).mean(),"mean_shortening_days":(group.original-group[policy]).mean(),
                         "coverage_of_locked_labelled_T0":len(paired)/len(test)})
    fields = ["order_id","route","risk_tier","actual_delivery_days","original","phase08_route","ml_order_p90","dev_n"]
    return {"配送承诺三策略配对回测":pd.DataFrame(rows),"配送承诺策略逐单配对":paired[fields].sort_values("order_id")}


def evaluate_extension(state, test, orders, risk_predictions):
    fitted = state["models"]
    frame = test[["order_id","actual_delivery_days","fulfillment_hours","severe_delay_flag"]].copy()
    values = PREPARE(test,state["numeric"],state["categorical"])
    frame["severe_probability"] = fitted["severity"].predict_proba(values)[:,1]
    for kind, name in (("mean","predicted_mean_days"),("p50","predicted_p50_days"),("p90","predicted_p90_days"),
                       ("hours_mean","predicted_mean_hours")):
        frame[name] = fitted[kind].predict(values).clip(0,None)
    frame["quantile_crossing_before_projection"] = frame.predicted_p90_days.lt(frame.predicted_p50_days)
    frame["predicted_p90_days"] = np.maximum(frame.predicted_p50_days,frame.predicted_p90_days)
    metrics = []
    targets = [
        ("actual_delivery_days","mean",frame.predicted_mean_days,state["train_mean_days"],None),
        ("actual_delivery_days","p50",frame.predicted_p50_days,state["train_p50_days"],.5),
        ("actual_delivery_days","p90",frame.predicted_p90_days,state["train_p90_days"],.9),
        ("fulfillment_hours","mean",frame.predicted_mean_hours,state["train_mean_hours"],None),
    ]
    for outcome,measure,estimate,prior,quantile in targets:
        actual = frame[outcome]
        for label,pred in (("histogram_gbdt",estimate),("train_constant",np.full(len(actual),prior))):
            metrics.append({"target":outcome,"measure":measure,"estimator":label,"n":len(actual),
                "mae":mean_absolute_error(actual,pred),"rmse":np.sqrt(mean_squared_error(actual,pred)),
                "pinball_loss":mean_pinball_loss(actual,pred,alpha=quantile) if quantile is not None else np.nan,
                "empirical_coverage":(actual<=pred).mean() if quantile is not None else np.nan})
    binary = []
    y = frame.severe_delay_flag.astype(int)
    for label,p in (("histogram_gbdt",frame.severe_probability),("train_constant",np.full(len(y),state["train_severe_rate"]))):
        binary.append({"target":"severe_delay_flag","estimator":label,"n":len(y),"events":int(y.sum()),
                       "roc_auc":roc_auc_score(y,p),"average_precision":average_precision_score(y,p),
                       "brier_score":brier_score_loss(y,p)})
    result = {"配送时长回归及分位数指标":pd.DataFrame(metrics),"严重逾期模型指标":pd.DataFrame(binary),
              "扩展任务锁定测试逐单预测":frame.sort_values("order_id")}
    result.update(policy_backtest(frame,orders,risk_predictions))
    return result


def run_extensions(features,manifest,targets,specs,orders,predictions,artifacts,logger,verify=False):
    train,test = partition_orders(features,manifest,targets)
    state = joblib.load(artifacts/EXTENSION_MODELS) if verify else fit_extension(train,specs["T0"],artifacts,logger)
    return evaluate_extension(state,test,orders,predictions)
