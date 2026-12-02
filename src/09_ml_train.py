"""Fit and freeze CPU-only phase 09 models using temporally separated development partitions."""

from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter
import warnings

from catboost import CatBoostClassifier
import joblib
from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, log_loss, precision_recall_curve, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier


SEED = 42
THREADS = 2
LABEL = "late_delivery_flag"
FAMILIES = ("Dummy", "LogisticRegression", "DecisionTree", "RandomForest", "XGBoost", "LightGBM", "CatBoost")
DEVELOPMENT_SPLITS = ("train", "tune", "calibrate", "validation")
RISK_QUANTILES = (0.80, 0.95, 0.99)
CALIBRATIONS = ("raw", "platt", "isotonic")
EPS = 1e-7
FORBIDDEN = {
    "order_id", "customer_unique_id", "customer_id", "single_seller_id", "seller_id",
    "delivery_time", "order_status", "status_as_of", "promise_as_of", "late_delivery_flag",
    "severe_delay_flag", "actual_delivery_days", "fulfillment_hours", "shipping_hours",
    "delivery_delay_days", "delay_band", "review_score", "review_count", "reviewed_flag",
    "low_review_flag", "review_latest_time", "label_observed_at", "included", "exclusion_reason",
    "strict_eligible", "order_complete", "analysis_scope", "reference_date", "prediction_time",
}


def library_versions():
    packages = ("numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "catboost", "joblib", "threadpoolctl")
    return {name: version(name) for name in packages}


def prepare_inputs(frame, numeric, categorical):
    stats = frame.loc[:, numeric].apply(pd.to_numeric).astype(float)
    if np.isinf(stats.to_numpy()).any():
        raise ValueError("A model input contains an infinite numerical value")
    categories = frame.loc[:, categorical].astype("string").fillna("__missing__").astype(object)
    return pd.concat((stats, categories), axis=1)


def make_preprocessor(numeric, categorical):
    """Fit medians, scales and rare-level buckets solely on the supplied training sample."""
    numeric_pipeline = Pipeline([
        ("median", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    categories = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=25,
                               max_categories=45, sparse_output=True)
    return ColumnTransformer([("num", numeric_pipeline, numeric), ("cat", categories, categorical)],
                             sparse_threshold=.60)


def _feature_lists(spec, use_proxy=False):
    numeric = list(spec["numeric"])
    categorical = list(spec["categorical"])
    if use_proxy:
        numeric.extend(spec["proxy_numeric"])
        categorical.extend(spec["proxy_categorical"])
    fields = numeric + categorical
    if set(fields) & FORBIDDEN or len(fields) != len(set(fields)) or not fields:
        raise ValueError("Model input specification contains a forbidden, repeated or empty feature set")
    return numeric, categorical


def _model_configs(family):
    """Small, declared grids. Weighted pairs share their corresponding base shape."""
    if family == "Dummy":
        return [("prior", "none", {"strategy": "prior"})]
    baseline, compact = {
        "LogisticRegression": ({"C": .60}, {"C": .09}),
        "DecisionTree": ({"max_depth": 6, "min_samples_leaf": 90}, {"max_depth": 3, "min_samples_leaf": 160}),
        "RandomForest": ({"n_estimators": 72, "max_depth": 11, "min_samples_leaf": 30, "max_features": .65}, None),
        "XGBoost": ({"n_estimators": 145, "max_depth": 4}, {"n_estimators": 100, "max_depth": 3}),
        "LightGBM": ({"n_estimators": 155, "num_leaves": 15, "max_depth": 6},
                      {"n_estimators": 110, "num_leaves": 9, "max_depth": 4}),
        "CatBoost": ({"iterations": 145, "depth": 5}, None),
    }[family]
    variants = [("base", "none", baseline), ("base_balanced", "balanced", baseline)]
    if compact is not None:
        variants.append(("compact", "none", compact))
    return variants


def _make_estimator(family, config, positive_ratio, weighted):
    if family == "Dummy":
        return DummyClassifier(**config)
    if family == "LogisticRegression":
        return LogisticRegression(**config, class_weight="balanced" if weighted else None,
                                  solver="liblinear", max_iter=500, random_state=SEED)
    if family == "DecisionTree":
        return DecisionTreeClassifier(**config, class_weight="balanced" if weighted else None, random_state=SEED)
    if family == "RandomForest":
        return RandomForestClassifier(**config, class_weight="balanced_subsample" if weighted else None,
                                      n_jobs=THREADS, random_state=SEED)
    if family == "XGBoost":
        return XGBClassifier(**config, learning_rate=.065, subsample=.85, colsample_bytree=.85,
                             min_child_weight=6, tree_method="hist", device="cpu",
                             n_jobs=THREADS, random_state=SEED, scale_pos_weight=positive_ratio if weighted else 1.0,
                             eval_metric="logloss", verbosity=0)
    if family == "LightGBM":
        return LGBMClassifier(**config, learning_rate=.055, min_child_samples=45,
                              feature_fraction=.90, deterministic=True, force_col_wise=True,
                              n_jobs=THREADS, random_state=SEED, scale_pos_weight=positive_ratio if weighted else 1.0,
                              verbosity=-1)
    if family == "CatBoost":
        return CatBoostClassifier(**config, learning_rate=.075, thread_count=THREADS, random_seed=SEED,
                                  task_type="CPU", allow_writing_files=False, logging_level="Silent",
                                  class_weights=[1.0, positive_ratio] if weighted else None)
    raise ValueError(f"Unknown classifier family: {family}")


def _probability(estimator, matrix):
    if isinstance(estimator, CatBoostClassifier):
        scores = estimator.predict_proba(matrix, thread_count=THREADS)
    elif isinstance(estimator, LGBMClassifier):
        # sklearn emits a spurious feature-name diagnostic for a ColumnTransformer matrix in this version.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names.*LGBMClassifier", category=UserWarning)
            scores = estimator.predict_proba(matrix)
    else:
        scores = estimator.predict_proba(matrix)
    positive = np.flatnonzero(np.asarray(estimator.classes_) == 1)
    if len(positive) != 1:
        raise ValueError("A classifier was not trained on a binary outcome with positive class 1")
    return np.asarray(scores[:, positive[0]], dtype=float)


def raw_probability(model, pandas_feature_matrix):
    return _probability(model.named_steps["estimator"], model.named_steps["preprocess"].transform(pandas_feature_matrix))


def _apply_calibration(raw, method, calibrator):
    if method == "raw":
        return raw
    if method == "platt":
        return calibrator.predict_proba(logit(np.clip(raw, EPS, 1 - EPS)).reshape(-1, 1))[:, 1]
    if method == "isotonic":
        return calibrator.predict(raw)
    raise ValueError(f"Unknown calibration method: {method}")


def predict_probability(run, frame, method=None):
    mode = run["calibration_method"] if method is None else method
    matrix = prepare_inputs(frame, run["numeric"], run["categorical"])
    raw = raw_probability(run["model"], matrix)
    return _apply_calibration(raw, mode, run["calibrators"][mode])


def predict_candidate(run, family, frame):
    matrix = prepare_inputs(frame, run["numeric"], run["categorical"])
    return raw_probability(run["candidates"][family], matrix)


def _score(y, prediction):
    return {
        "average_precision": average_precision_score(y, prediction),
        "roc_auc": roc_auc_score(y, prediction),
        "brier_score": brier_score_loss(y, prediction),
        "log_loss": log_loss(y, prediction, labels=[0, 1]),
    }


def _choice_key(row):
    return (-row["average_precision"], -row["roc_auc"], row["brier_score"], row["family"], row["variant"])


def _binary_threshold(y, probability):
    precision, recall, thresholds = precision_recall_curve(y, probability)
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2*p*r, p+r, out=np.zeros_like(p), where=p+r > 0)
    best = np.flatnonzero(np.isclose(f1, f1.max(), atol=1e-12, rtol=0))[-1]
    return float(thresholds[best]), float(f1[best])


def _calculate_calibration(model, x_cal, y_cal, x_val, y_val, run_name):
    raw_cal = raw_probability(model, x_cal)
    raw_validation = raw_probability(model, x_val)
    calibrators = {
        "raw": None,
        "platt": LogisticRegression(C=100., solver="lbfgs", max_iter=1000, random_state=SEED).fit(
            logit(np.clip(raw_cal, EPS, 1 - EPS)).reshape(-1, 1), y_cal,
        ),
        "isotonic": IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(raw_cal, y_cal),
    }
    results = []
    for method in CALIBRATIONS:
        estimated = _apply_calibration(raw_validation, method, calibrators[method])
        results.append(
            {"scenario": run_name, "calibration_method": method, "calibration_fit_split": "calibrate",
             "selection_split": "validation", "calibration_fit_n": len(y_cal), "calibration_fit_positives": int(y_cal.sum()),
             "selection_n": len(y_val), "selection_positives": int(y_val.sum()), **_score(y_val, estimated)}
        )
    best = min(results, key=lambda r: (r["brier_score"], r["log_loss"], CALIBRATIONS.index(r["calibration_method"])))
    mode = best["calibration_method"]
    for row in results:
        row["selected"] = row["calibration_method"] == mode
    return calibrators, mode, best, results, _apply_calibration(raw_validation, mode, calibrators[mode])


def _partition(frame, split, numeric, categorical, label):
    data = frame.loc[frame.split.eq(split)]
    y = data[label].to_numpy(dtype="int8")
    if len(np.unique(y)) != 2:
        raise ValueError(f"Development split {split} does not have both target classes")
    return prepare_inputs(data, numeric, categorical), y


def _day_span(frame, split):
    dates = pd.to_datetime(frame.loc[frame.split.eq(split), "prediction_time"])
    visible = pd.to_datetime(frame.loc[frame.split.eq(split), "label_observed_at"])
    cutoff = pd.to_datetime(frame.loc[frame.split.eq(split), "label_cutoff"])
    return {"n": len(dates), "clock_first": dates.min().isoformat(), "clock_last": dates.max().isoformat(),
            "label_latest": visible.max().isoformat(), "label_cutoff_exclusive": cutoff.min().isoformat()}


def _development_frame(features, manifest, targets, scenario):
    # Do not join test samples into the fitting environment, even for preprocessing statistics.
    development = manifest.loc[manifest.scenario.eq(scenario) & manifest.included.eq(True)
                               & manifest.split.isin(DEVELOPMENT_SPLITS),
                               ["order_id","scenario","split","prediction_time","label_cutoff"]].copy()
    if development.empty:
        raise ValueError(f"No development rows for {scenario}")
    inventory = features.loc[features.scenario.eq(scenario)].drop(columns=["prediction_time"], errors="ignore")
    development = development.merge(inventory, on=["scenario","order_id"], how="left",
                                    validate="one_to_one", indicator=True)
    if not development["_merge"].eq("both").all():
        raise ValueError(f"Development feature rows are missing in {scenario}")
    development = development.drop(columns="_merge").merge(
        targets[["order_id",LABEL,"label_observed_at"]], on="order_id", how="left", validate="one_to_one"
    )
    if not development[LABEL].isin([0, 1]).all() or development.label_observed_at.isna().any():
        raise ValueError("A development row has an unavailable or invalid target")
    if not (development.prediction_time.lt(development.label_observed_at)
            & development.label_observed_at.lt(development.label_cutoff)).all():
        raise ValueError(f"An invalid label maturity boundary entered {scenario} development")
    for left, right in zip(DEVELOPMENT_SPLITS, DEVELOPMENT_SPLITS[1:]):
        earlier = development.loc[development.split.eq(left), "prediction_time"].max()
        later = development.loc[development.split.eq(right), "prediction_time"].min()
        if pd.isna(earlier) or pd.isna(later) or earlier >= later:
            raise ValueError(f"Development clock partitions overlap or are empty: {scenario} {left}/{right}")
    return development.sort_values(["prediction_time","order_id"], kind="stable").reset_index(drop=True)


def _fit_scenario(frame, scenario, spec, logger, core_run=None):
    use_proxy = core_run is not None
    numeric, categorical = _feature_lists(spec, use_proxy)
    if scenario in ("T0", "T0_proxy") and {"approval_hours","handling_hours"} & set(numeric+categorical):
        raise ValueError("T0 feature list contains a post-purchase elapsed time")
    if scenario == "T1" and "handling_hours" in numeric+categorical:
        raise ValueError("T1 feature list contains a carrier feature")
    x_train, y_train = _partition(frame, "train", numeric, categorical, LABEL)
    x_tune, y_tune = _partition(frame, "tune", numeric, categorical, LABEL)
    x_cal, y_cal = _partition(frame, "calibrate", numeric, categorical, LABEL)
    x_val, y_val = _partition(frame, "validation", numeric, categorical, LABEL)
    preprocessor = make_preprocessor(numeric, categorical)
    train_data = preprocessor.fit_transform(x_train, y_train)
    tune_data = preprocessor.transform(x_tune)
    positive_ratio = (len(y_train)-int(y_train.sum())) / int(y_train.sum())
    if use_proxy:
        candidate = core_run["selected_config"]
        grids = {candidate["family"]: [(candidate["variant"], candidate["class_weight"], candidate["grid_params"])]}
    else:
        grids = {family: _model_configs(family) for family in FAMILIES}
    records, family_records, candidates = [], {}, {}
    for family, variants in grids.items():
        best = None
        for variant, weight, config in variants:
            tick = perf_counter()
            estimator = _make_estimator(family, config, positive_ratio, weight == "balanced")
            fit_params = estimator.get_params(deep=False)
            estimator.fit(train_data, y_train)
            if family == "RandomForest":
                # A fixed accumulation order preserves tied scores and threshold decisions after reload.
                estimator.n_jobs = 1
            probability = _probability(estimator, tune_data)
            summary = {
                "scenario": scenario, "family": family, "variant": variant, "class_weight": weight,
                "fit_split": "train", "tune_split": "tune", "train_n": len(y_train),
                "train_positives": int(y_train.sum()), "tune_n": len(y_tune), "tune_positives": int(y_tune.sum()),
                "input_feature_count": len(numeric) + len(categorical),
                "encoded_feature_count": train_data.shape[1],
                **_score(y_tune, probability), "grid_params": dict(config),
                "estimator_params": fit_params, "fit_and_tune_seconds": perf_counter()-tick,
                "prediction_thread_override": 1 if family == "RandomForest" else None,
            }
            if best is None or _choice_key(summary) < _choice_key(best):
                best = summary
                candidates[family] = Pipeline([("preprocess", preprocessor), ("estimator", estimator)])
            records.append(summary)
            logger.info("ML TRAIN scenario=%s family=%s grid=%s weight=%s train=%d tune=%d AP=%.8f seconds=%.2f",
                        scenario,family,variant,weight,len(y_train),len(y_tune),
                        summary["average_precision"],summary["fit_and_tune_seconds"])
        family_records[family] = best
    winner = min(family_records.values(), key=_choice_key)
    name = winner["family"]
    model = candidates[name]
    calibrators, method, cal_best, calibration_rows, validation_prob = _calculate_calibration(
        model, x_cal, y_cal, x_val, y_val, scenario
    )
    threshold, val_f1 = _binary_threshold(y_val, validation_prob)
    risk_thresholds = tuple(float(p) for p in np.quantile(validation_prob, RISK_QUANTILES))
    for row in records:
        row["selected_in_family"] = row is family_records[row["family"]]
        row["selected_overall"] = row is winner
    logger.info("ML FREEZE scenario=%s family=%s variant=%s cal=%s validation_Brier=%.8f threshold=%.8f risk=%s",
                scenario, name, winner["variant"], method, cal_best["brier_score"], threshold, risk_thresholds)
    run = {
        "scenario": scenario, "base_scenario": scenario.removesuffix("_proxy"), "model_name": name, "model": model,
        "numeric": numeric, "categorical": categorical, "calibrators": calibrators,
        "calibrator": calibrators[method], "calibration_method": method,
        "threshold": threshold, "risk_thresholds": risk_thresholds, "candidates": candidates,
        "candidate_metadata": family_records, "selected_config": winner,
        "evaluation_scope": "snapshot_sensitivity" if use_proxy else "conservative",
        "provisional": use_proxy,
    }
    freeze = {
        "scenario": scenario, "model_name": name, "variant": winner["variant"],
        "class_weight": winner["class_weight"], "calibration_method": method, "model_selection_split": "tune",
        "calibration_fit_split": "calibrate", "calibration_selection_split": "validation",
        "threshold_selection_split": "validation", "threshold_rule": "max_validation_F1; highest_threshold_for_tie",
        "threshold": threshold, "validation_f1": val_f1, "validation_brier": cal_best["brier_score"],
        "validation_alert_share": float((validation_prob>=threshold).mean()),
        "mid_threshold": risk_thresholds[0], "high_threshold": risk_thresholds[1],
        "critical_threshold": risk_thresholds[2], "risk_quantiles": json.dumps(RISK_QUANTILES),
        "risk_rule": "validation probability P80/P95/P99, identical scores share tier",
        "validation_mid_plus_share": float((validation_prob>=risk_thresholds[0]).mean()),
        "validation_high_plus_share": float((validation_prob>=risk_thresholds[1]).mean()),
        "validation_critical_share": float((validation_prob>=risk_thresholds[2]).mean()),
        "evaluation_scope": run["evaluation_scope"],
        "numeric_features": json.dumps(numeric, ensure_ascii=False),
        "categorical_features": json.dumps(categorical, ensure_ascii=False),
        "development_partitions": json.dumps({split:_day_span(frame,split) for split in DEVELOPMENT_SPLITS}),
    }
    run["freeze"] = freeze
    return run, records, calibration_rows, freeze


def _november_shadow(frame, spec, logger):
    """Recreate a fixed LR registered without using the November peak for tuning."""
    purchase_october = pd.Timestamp("2017-10-01")
    november_start = pd.Timestamp("2017-11-01")
    november_end = pd.Timestamp("2017-12-01")
    audit_cutoff = pd.Timestamp("2018-01-01")
    prior = frame.loc[frame.split.eq("train") & frame.prediction_time.lt(purchase_october)
                      & frame.label_observed_at.lt(november_start)]
    november = frame.loc[frame.split.eq("train") & frame.prediction_time.ge(november_start)
                         & frame.prediction_time.lt(november_end) & frame.label_observed_at.lt(audit_cutoff)]
    numeric, categorical = _feature_lists(spec)
    if len(prior[LABEL].unique()) != 2 or november.empty:
        logger.warning("ML NOV fixed historical shadow unavailable: train=%d November=%d",len(prior),len(november))
        return None
    model = Pipeline([("preprocess", make_preprocessor(numeric, categorical)),
                      ("estimator", _make_estimator("LogisticRegression", {"C":.60}, 1., False))])
    model.fit(prepare_inputs(prior,numeric,categorical), prior[LABEL].astype("int8"))
    freeze = {
        "scenario": "T0_nov_shadow", "model_name": "LogisticRegression", "variant": "fixed_c06",
        "calibration_method": "raw", "threshold": .50, "mid_threshold": .05, "high_threshold": .15,
        "critical_threshold": .30, "risk_rule": "fixed shadow policy; not used for main model",
        "train_n": len(prior), "train_positives": int(prior[LABEL].sum()),
        "train_clock_exclusive_end": purchase_october.isoformat(),
        "train_label_exclusive_end": november_start.isoformat(),
        "evaluation_clock_start": november_start.isoformat(), "evaluation_clock_exclusive_end": november_end.isoformat(),
        "evaluation_label_exclusive_end": audit_cutoff.isoformat(),
        "evaluation_n": len(november), "evaluation_positives": int(november[LABEL].sum()),
        "evaluation_scope": "historical_nov_shadow",
    }
    logger.info("ML NOV fixed historical shadow training_n=%d evaluation_n=%d",len(prior),len(november))
    return {"scenario":"T0_nov_shadow", "base_scenario":"T0", "model_name":"LogisticRegression", "model":model,
            "numeric":numeric, "categorical":categorical, "calibration_method":"raw", "calibrator":None,
            "calibrators":{"raw":None}, "threshold":.50, "risk_thresholds":(.05,.15,.30),
            "candidates":{"LogisticRegression":model}, "candidate_metadata":{}, "selected_config":{},
            "evaluation_scope":"historical_nov_shadow", "provisional":True, "freeze":freeze,
            "evaluation_ids":november.order_id.tolist()}


def _serialize_artifacts(runs, path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    registry = []
    for scenario, run in runs.items():
        bundle_name = f"{scenario}_classification.joblib"
        joblib.dump(run, path/bundle_name, compress=3)
        registry.append({"scenario": scenario, "family":run["model_name"], "bundle":bundle_name,
                         "evaluation_scope":run["evaluation_scope"], "provisional":run["provisional"],
                         "calibration_method":run["calibration_method"], "threshold":run["threshold"]})
    config = {
        "seed":SEED, "max_native_threads":THREADS, "risk_quantiles":RISK_QUANTILES, "versions":library_versions(),
        "target":LABEL, "family_selection_order":["highest_tune_average_precision","highest_tune_roc_auc","lowest_tune_brier"],
        "calibration_selection_order":["lowest_validation_brier","lowest_validation_log_loss","raw_then_platt_then_isotonic"],
        "preprocessing":{"numeric":"median + trained missing indicators + standard scaling",
                         "categorical":"rare-aware one-hot with min_frequency=25, max_categories=45"},
        "partition_use":{"train":"fit preprocessing and models","tune":"select candidate",
                         "calibrate":"fit calendar-disjoint calibrators",
                         "validation":"select calibrator and freeze thresholds","test":"final evaluation only"},
        "model_registry":registry,
    }
    (path/"classification_training_config.json").write_text(json.dumps(
        config, ensure_ascii=False, indent=2, allow_nan=False, default=str
    )+"\n", encoding="utf-8")
    return pd.DataFrame(registry)


def fit_models(features, manifest, targets, feature_specs, artifacts_dir, logger):
    """Train three prediction clocks, a T0 proxy sensitivity run and a historical shadow."""
    runs, observations, calibrations, freeze = {}, [], [], []
    logger.info("ML TRAIN configuration seed=%d threads=%d packages=%s",SEED,THREADS,library_versions())
    with threadpool_limits(limits=THREADS):
        for scenario in ("T0","T1","T2"):
            frame = _development_frame(features,manifest,targets,scenario)
            run, trial, cal, info = _fit_scenario(frame,scenario,feature_specs[scenario],logger)
            runs[scenario] = run
            observations.extend(trial)
            calibrations.extend(cal)
            freeze.append(info)
            if scenario != "T0":
                continue
            spec = feature_specs["T0"]
            if spec["proxy_numeric"] or spec["proxy_categorical"]:
                proxy, trial, cal, info = _fit_scenario(frame,"T0_proxy",spec,logger,core_run=run)
                runs["T0_proxy"] = proxy
                observations.extend(trial)
                calibrations.extend(cal)
                freeze.append(info)
            shadow = _november_shadow(frame,spec,logger)
            if shadow is not None:
                runs["T0_nov_shadow"] = shadow
    registry = _serialize_artifacts(runs,artifacts_dir)
    tables = pd.DataFrame(observations)
    for name in ("grid_params","estimator_params"):
        tables[name] = tables[name].map(lambda row: json.dumps(row, ensure_ascii=False, sort_keys=True, default=str))
    return runs, {
        "模型训练试验":tables,
        "模型冻结配置":pd.DataFrame(freeze),
        "校准方法验证比较":pd.DataFrame(calibrations),
        "分类模型清单":registry,
    }
