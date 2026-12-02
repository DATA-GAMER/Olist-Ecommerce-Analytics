"""Chronological customer repurchase benchmark, calibration and lockbox evaluation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, f1_score, log_loss, matthews_corrcoef,
    precision_recall_curve, roc_auc_score, roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
EPS = 1e-9
KEYS = ["customer_unique_id", "scenario"]
PARTITIONS = ("train", "validation", "calibration", "test")
BUDGETS = (.01, .05, .10, .20, .30)
BASELINES = ("B0", "B1", "B2", "B3", "B4")
POLICY = {
    "seed": SEED,
    "model_selection": "validation average precision with lexical tie break",
    "calibration_selection": "time-ordered calibration holdout Brier minimum improvement 1e-7",
    "tie_break": "ascending SHA256 of 42 and customer ID",
    "marketing_budget": .10,
    "high_value_quantile": .80,
    "business_minimum_test_events": 40,
    "business_minimum_positive_ap_difference_lower_ci": 0,
    "business_minimum_calendar_months": 2,
    "business_minimum_monthly_events": 20,
    "business_month_rule": "each qualifying month exceeds prevalence in AP and random in top10 lift",
    "business_minimum_positive_lift_lower_ci": 1,
    "business_max_brier_ratio_to_B0": 1,
    "business_calibration_obs_over_exp": [.75, 1.33],
    "bootstrap_repetitions": 400,
    "bootstrap_unit": "customer, stratified by observed outcome; subgroup prevalence held fixed",
    "probability_tolerance": 1e-8,
}

FAMILIES = (
    "LogisticRegression", "ElasticNetLogistic", "RandomForest", "XGBoost",
    "LightGBM", "CatBoost", "LogisticWeighted", "LogisticStrongPenalty",
    "LogisticRandomOversample",
)


def _key_fields(key):
    scenario, horizon, target = key
    return dict(scenario=scenario, horizon_days=horizon, target=target)


def _join(data, key, partitions):
    scenario, horizon, target = key
    labels = data["labels"]
    mask = (
        labels["scenario"].eq(scenario) & labels["horizon_days"].eq(horizon)
        & labels["target"].eq(target) & labels["split"].isin(partitions)
    )
    labels = labels.loc[mask]
    if labels["label"].isna().any():
        raise ValueError(f"Unresolved label in assigned partitions {key}")
    snap = data["snapshots"]
    frame = labels.merge(
        snap.loc[snap["scenario"].eq(scenario)], on=KEYS, how="left",
        validate="one_to_one", suffixes=("_label", ""),
    )
    if len(frame) != len(labels) or frame["prediction_ts"].isna().any():
        raise ValueError(f"Unmatched snapshot for {key}")
    frame["label"] = frame["label"].astype("int8")
    return frame.sort_values(["prediction_ts", "customer_unique_id"]).reset_index(drop=True)


def _digest(frame):
    names = ["customer_unique_id", "split", "prediction_ts", "confirmation_end_ts", "label"]
    return hashlib.sha256(frame[names].to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def _preprocess(train, columns):
    numeric, categorical = [], []
    for name in dict.fromkeys(columns):
        if name not in train or train[name].nunique(dropna=True) < 2:
            continue
        if pd.api.types.is_numeric_dtype(train[name]):
            numeric.append(name)
        else:
            categorical.append(name)
    if not numeric and not categorical:
        raise ValueError("No variable training features")
    return ColumnTransformer([
        ("number", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), numeric),
        ("category", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            ("encode", OneHotEncoder(
                handle_unknown="infrequent_if_exist", min_frequency=40, max_categories=32,
                sparse_output=False,
            )),
        ]), categorical),
    ], remainder="drop"), numeric, categorical


def _inputs(frame, numeric, categorical):
    result = frame[numeric + categorical].copy()
    for name in numeric:
        result[name] = pd.to_numeric(result[name], errors="coerce").astype("float64")
    for name in categorical:
        result[name] = result[name].astype(object).where(result[name].notna(), np.nan)
        mask = result[name].notna()
        result.loc[mask, name] = result.loc[mask, name].astype(str)
    return result


def _estimator(name):
    if name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=100, max_depth=6, min_samples_leaf=35, max_features=.65,
            n_jobs=1, random_state=SEED,
        )
    if name == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=120, max_depth=3, learning_rate=.04, subsample=.85,
            colsample_bytree=.85, reg_lambda=8, min_child_weight=5, n_jobs=1,
            tree_method="hist", random_state=SEED, eval_metric="logloss",
        )
    if name == "LightGBM":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=100, num_leaves=12, learning_rate=.04, max_depth=4,
            min_child_samples=75, reg_lambda=8, verbosity=-1, random_state=SEED,
            n_jobs=1, deterministic=True, force_col_wise=True,
        )
    if name == "CatBoost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(
            iterations=120, depth=4, learning_rate=.04, l2_leaf_reg=12,
            verbose=False, random_seed=SEED, thread_count=1, allow_writing_files=False,
        )
    if name == "ElasticNetLogistic":
        return LogisticRegression(
            penalty="elasticnet", l1_ratio=.35, solver="saga", C=.06,
            max_iter=1200, tol=.002, random_state=SEED,
        )
    return LogisticRegression(
        C=.012 if name == "LogisticStrongPenalty" else .12,
        class_weight="balanced" if name == "LogisticWeighted" else None,
        max_iter=350, random_state=SEED,
    )


def _training_indices(y, name):
    idx = np.arange(len(y))
    if name != "LogisticRandomOversample":
        return idx
    # Extend positive examples to 8% in the training fit. Validation is untouched.
    positives = idx[y == 1]
    additional = max(0, int(np.ceil((.08 * len(idx) - len(positives)) / .92)))
    extra = np.random.default_rng(SEED).choice(positives, size=additional, replace=True)
    return np.concatenate([idx, extra])


def _estimator_probability(estimator, matrix):
    if estimator.__class__.__name__ == "LGBMClassifier":
        matrix = pd.DataFrame(matrix, columns=estimator.feature_name_)
    return np.clip(estimator.predict_proba(matrix)[:, 1], EPS, 1 - EPS)


def _model1(train, validation, columns, family, preprocess_cache, group):
    if group not in preprocess_cache:
        trans, numeric, categorical = _preprocess(train, columns)
        x = trans.fit_transform(_inputs(train, numeric, categorical))
        vx = trans.transform(_inputs(validation, numeric, categorical))
        preprocess_cache[group] = (trans, numeric, categorical, x, vx)
    trans, numeric, categorical, x, vx = preprocess_cache[group]
    model = _estimator(family)
    y = train["label"].to_numpy()
    fit_idx = _training_indices(y, family)
    model.fit(x[fit_idx], y[fit_idx])
    val_p = _estimator_probability(model, vx)
    spec = {
        "transformer": trans, "numeric": numeric, "categorical": categorical,
        "estimator": model, "family": family, "group": group,
    }
    return spec, val_p, int(len(fit_idx)), int(y[fit_idx].sum())


def _raw_predict(spec, frame):
    if not len(frame):
        return np.array([], dtype=float)
    arr = spec["transformer"].transform(_inputs(frame, spec["numeric"], spec["categorical"]))
    return _estimator_probability(spec["estimator"], arr)


def _percentile(values, reference):
    values = np.nan_to_num(values, nan=-np.inf)
    return np.searchsorted(reference, values, side="right") / max(1, len(reference))


def _baseline_recipe(train):
    gmv = pd.to_numeric(train["first_gmv"], errors="coerce").fillna(-np.inf).to_numpy()
    hist = pd.to_numeric(train["history_category_repeat_rate"], errors="coerce").to_numpy()
    baseline = {
        "train_rate": float(train["label"].mean()),
        "gmv_reference": np.sort(gmv[np.isfinite(gmv)]),
        "history_reference": np.sort(hist[np.isfinite(hist)]),
        "history_neutral": float(np.nanmedian(hist)) if np.isfinite(hist).any() else np.nan,
    }
    scores = _baseline_scores(baseline, train)
    baseline["probability_mappers"] = {}
    for name in ("B2", "B3", "B4"):
        if np.unique(scores[name]).size >= 2:
            baseline["probability_mappers"][name] = IsotonicRegression(
                increasing=True, out_of_bounds="clip", y_min=EPS, y_max=1 - EPS,
            ).fit(scores[name], train["label"])
    return baseline


def _tiebreak(customer):
    return hashlib.sha256(f"{SEED}|{customer}".encode()).hexdigest()


def _baseline_scores(baseline, frame):
    spend = pd.to_numeric(frame["first_gmv"], errors="coerce").fillna(-1).to_numpy()
    history = pd.to_numeric(frame["history_category_repeat_rate"], errors="coerce").to_numpy()
    history = np.nan_to_num(history, nan=baseline["history_neutral"])
    history = np.nan_to_num(history, nan=-1.)
    score = .60 * _percentile(spend, baseline["gmv_reference"])
    score += .35 * _percentile(history, baseline["history_reference"])
    late = pd.to_numeric(frame["late_delivery"], errors="coerce").where(frame["scenario"].ne("U0")).to_numpy()
    review = pd.to_numeric(frame["review_score"], errors="coerce").where(frame["scenario"].eq("U2")).to_numpy()
    # Missing experience is neutral. Scores are only populated at an eligible scenario.
    experience = np.where(np.isnan(late), .5, np.where(late == 1, 0, 1.))
    experience = np.where(np.isnan(review), experience, (experience + (review >= 4)) / 2)
    score += .05 * experience
    return {
        "B0": np.zeros(len(frame)), "B1": np.array([
            int(_tiebreak(customer)[:12], 16) / (16**12)
            for customer in frame["customer_unique_id"]
        ]), "B2": spend, "B3": history, "B4": score,
    }


def _calibrator(name, p, y):
    if name == "Platt":
        return LogisticRegression(C=1, max_iter=200, random_state=SEED).fit(
            logit(np.clip(p, EPS, 1 - EPS)).reshape(-1, 1), y,
        )
    if name == "Isotonic":
        return IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1-EPS).fit(p, y)
    return None


def _calibrate(name, model, p):
    if not len(p):
        return p
    if name == "Platt":
        result = model.predict_proba(logit(np.clip(p, EPS, 1-EPS)).reshape(-1, 1))[:, 1]
    elif name == "Isotonic":
        result = model.predict(p)
    else:
        result = p
    return np.clip(result, EPS, 1-EPS)


def _choose_calibration(calibration, raw):
    mid = len(calibration) // 2
    y = calibration["label"].to_numpy()
    fit_y, score_y = y[:mid], y[mid:]
    rows, candidates = [], {}
    for name, floor in (("Raw", 0), ("Platt", 8), ("Isotonic", 35)):
        enough = name == "Raw" or (
            fit_y.sum() >= floor and score_y.sum() >= 5
            and len(np.unique(y)) == 2 and len(np.unique(raw[:mid])) >= 3
        )
        loss = np.nan
        if len(score_y) and enough:
            model = _calibrator(name, raw[:mid], fit_y)
            loss = float(brier_score_loss(score_y, _calibrate(name, model, raw[mid:])))
            candidates[name] = _calibrator(name, raw, y)
        rows.append(dict(calibration_method=name, fit_n=mid, fit_events=int(fit_y.sum()),
                         score_n=len(score_y), score_events=int(score_y.sum()),
                         selection_brier=loss, method_available=int(enough and len(score_y) > 0)))
    raw_loss = rows[0]["selection_brier"]
    improved = [r for r in rows[1:] if r["selection_brier"] < raw_loss - 1e-7]
    chosen = min(improved, key=lambda r: r["selection_brier"])["calibration_method"] if improved else "Raw"
    for row in rows:
        row["chosen_before_test"] = int(row["calibration_method"] == chosen)
    return chosen, candidates, rows


def _availability(data):
    return [(s, h, t) for s in data["feature_groups"]
            for h, t in ((90, "A"), (30, "A"), (60, "A"), (90, "B"), (90, "B_grace"))]


def _safe_ap(y, score):
    return float(average_precision_score(y, score)) if 0 < np.sum(y) < len(y) else np.nan


def _safe_auc(y, score):
    return float(roc_auc_score(y, score)) if 0 < np.sum(y) < len(y) else np.nan


def fit(data, artifact_dir, logger):
    """Fit using development partitions and persist the complete policy before scoring test."""
    folder = Path(artifact_dir)
    folder.mkdir(parents=True, exist_ok=True)
    state = dict(policy=POLICY, selected={}, fits={}, validation=[], calibration=[],
                 omitted=[])
    for key in _availability(data):
        names = _key_fields(key)
        frame = _join(data, key, PARTITIONS[:-1])
        train, validation, calibration = [frame.loc[frame["split"].eq(p)] for p in PARTITIONS[:-1]]
        event_count = int(train["label"].sum())
        if event_count < 15 or not len(validation):
            state["omitted"].append(dict(**names, reason="insufficient development events",
                                         train_n=len(train), train_events=event_count))
            continue
        issues = []
        groups = data["feature_groups"][key[0]]
        last = max(name for name in groups if name in ("F0","F1","F2","F3","F4"))
        candidates = list(FAMILIES if key[1:] == (90, "A")
                          else ("LogisticRegression", "LogisticStrongPenalty"))
        plan = [(family, last, family, "model_family") for family in candidates]
        if key[1:] == (90, "A"):
            plan.extend((f"Ablation_{group}", group, "LogisticRegression", "ablation") for group in groups
                        if group in ("F0","F1","F2","F3","F4","FS"))
        baseline = _baseline_recipe(train)
        specs, cache = {}, {}
        for name, group, family, experiment in plan:
            started = perf_counter()
            try:
                spec, p, train_n, train_events = _model1(train, validation, groups[group], family, cache, group)
            except (ImportError, ValueError, RuntimeError) as exc:
                if family == "LogisticRegression":
                    raise
                issues.append(dict(**names, model=name, reason=type(exc).__name__))
                logger.warning("Optional model skipped %s %s %s", key, name, type(exc).__name__)
                continue
            specs[name] = spec
            ap = _safe_ap(validation["label"].to_numpy(), p)
            state["validation"].append(dict(
                **names, model=name, family=family, feature_group=group, experiment=experiment,
                n_train=len(train), train_events=event_count, n_fitted=train_n,
                fitted_events=train_events, n_validation=len(validation),
                validation_events=int(validation["label"].sum()), ap=ap,
                roc_auc=_safe_auc(validation["label"].to_numpy(), p),
                brier=brier_score_loss(validation["label"], p),
                encoded_features=int(spec["estimator"].n_features_in_) if hasattr(
                    spec["estimator"], "n_features_in_") else len(spec["transformer"].get_feature_names_out()),
                elapsed_seconds=perf_counter()-started,
                parameters=json.dumps(spec["estimator"].get_params(), sort_keys=True, default=str),
            ))
        state["omitted"].extend(issues)
        selection = [r for r in state["validation"] if tuple(r[k] for k in names) == key
                     and r["experiment"] == "model_family" and np.isfinite(r["ap"])]
        model = min(selection, key=lambda r: (-r["ap"], r["model"]))["model"] if selection else "LogisticRegression"
        cal_raw = _raw_predict(specs[model], calibration)
        cal_name, calibrators, cal_rows = _choose_calibration(calibration, cal_raw)
        state["calibration"].extend(dict(**names, model=model, **row) for row in cal_rows)
        val_raw = _raw_predict(specs[model], validation)
        val_p = _calibrate(cal_name, calibrators.get(cal_name), val_raw)
        val_baseline = _baseline_scores(baseline, validation)
        spend = pd.to_numeric(train["first_gmv"], errors="coerce").dropna()
        state["selected"][key] = dict(
            model=model, calibration=cal_name, value_threshold=float(spend.quantile(.8)),
            probability_threshold=float(np.quantile(val_p, .90)),
            rule_threshold=float(np.quantile(val_baseline["B4"], .90)),
            f1_threshold=float(np.quantile(val_p, .90)), business_budget=.10,
            development_digest=_digest(frame), n_train=len(train), n_validation=len(validation),
            n_calibration=len(calibration), statistical_status="frozen_before_test",
        )
        state["fits"][key] = dict(models=specs, calibrators=calibrators, baseline=baseline)
        logger.info("Frozen %s selection=%s calibration=%s dev n=%d/%d/%d events=%d/%d/%d",
                    key, model, cal_name, len(train), len(validation), len(calibration),
                    event_count, validation["label"].sum(), calibration["label"].sum())
    if not state["selected"]:
        raise ValueError("No prediction task passed development feasibility")
    joblib.dump(state, folder / "frozen_repurchase_models.joblib", compress=3)
    manifest = dict(policy=POLICY, tasks=[
        dict(**_key_fields(key), **summary, models=[
            dict(name=name, family=spec["family"], feature_group=spec["group"],
                 features=spec["numeric"]+spec["categorical"])
            for name, spec in state["fits"][key]["models"].items()
        ]) for key, summary in state["selected"].items()
    ])
    manifest["model_artifact_sha256"] = _file_sha(folder / "frozen_repurchase_models.joblib")
    (folder / "model_freeze.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8",
    )
    return state


def _file_sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load(artifact_dir):
    """Load the saved model and independently check its frozen manifest."""
    folder = Path(artifact_dir)
    manifest = json.loads((folder / "model_freeze.json").read_text(encoding="utf8"))
    path = folder / "frozen_repurchase_models.joblib"
    if _file_sha(path) != manifest["model_artifact_sha256"]:
        raise ValueError("Frozen model digest mismatch")
    return joblib.load(path)


def _risk_order(score, customer_ids):
    tie = np.array([_tiebreak(customer) for customer in customer_ids])
    return np.lexsort((tie, -np.asarray(score, dtype=float)))


def _budget_row(y, score, share, customer_ids):
    n = max(1, int(np.ceil(share * len(y))))
    selected = _risk_order(score, customer_ids)[:n]
    count = int(y[selected].sum())
    prevalence = float(np.mean(y))
    precision = count / n
    return selected, dict(
        budget_share=share, selected_users=n, outcome_events=count, precision_at_k=precision,
        recall_at_k=count / y.sum() if y.sum() else np.nan,
        lift_at_k=precision / prevalence if prevalence else np.nan,
        expected_random_events=n * prevalence, extra_events_vs_random=count - n*prevalence,
    )


def _slope(y, p):
    if len(np.unique(y)) < 2 or np.unique(p).size < 2 or y.sum() < 10:
        return np.nan, np.nan
    predictor = logit(np.clip(p, EPS, 1 - EPS)).reshape(-1, 1)
    fit = LogisticRegression(C=1e6, max_iter=200, random_state=SEED).fit(predictor, y)
    return float(fit.intercept_[0]), float(fit.coef_[0, 0])


def _measures(frame, p, rank, threshold):
    y = frame["label"].to_numpy()
    prevalence = float(y.mean())
    avg_p = float(np.mean(p))
    ap = _safe_ap(y, rank)
    censor, slope = _slope(y, p)
    selected = p >= threshold
    return dict(
        n=len(y), events=int(y.sum()), prevalence=prevalence, average_probability=avg_p,
        ap=ap, ap_over_prevalence=ap/prevalence if prevalence else np.nan,
        roc_auc=_safe_auc(y, rank), brier=float(brier_score_loss(y, p)),
        log_loss=float(log_loss(y, p, labels=[0, 1])),
        f1=float(f1_score(y, selected, zero_division=0)), mcc=float(matthews_corrcoef(y, selected))
        if np.unique(y).size == 2 and np.unique(selected).size == 2 else np.nan,
        cal_intercept=censor, cal_slope=slope, observed_over_expected=prevalence/avg_p,
        threshold=threshold,
    )


def _prediction_arrays(parts, frame, selected_model, calibration):
    baseline = parts["baseline"]
    base_rank = _baseline_scores(baseline, frame)
    for name, rank in base_rank.items():
        mapper = baseline["probability_mappers"].get(name)
        p = mapper.predict(rank) if mapper is not None and len(rank) else np.full(len(rank), baseline["train_rate"])
        yield name, np.clip(p, EPS, 1-EPS), np.clip(p, EPS, 1-EPS), rank
    for name, spec in parts["models"].items():
        if not frame["split"].eq("test").all() and name != selected_model:
            continue
        raw = _raw_predict(spec, frame)
        name_cal = calibration if name == selected_model else "Raw"
        yield name, _calibrate(name_cal, parts["calibrators"].get(name_cal), raw), raw, raw


def _calibration_bins(p, y, reference):
    boundaries = np.unique(np.quantile(reference, np.linspace(0, 1, 6)[1:-1])) if len(reference) else []
    bins = np.searchsorted(boundaries, p, side="right")
    return [dict(
        bin=int(b), n=int((bins == b).sum()), events=int(y[bins == b].sum()),
        average_probability=float(np.mean(p[bins == b])), observed_rate=float(np.mean(y[bins == b])),
        lower_bound=float(boundaries[b-1]) if b else 0.,
        upper_bound=float(boundaries[b]) if b < len(boundaries) else 1.,
    ) for b in np.unique(bins)]


def _bootstrap(test, probability, rank, base_scores, base_p):
    y = test["label"].to_numpy()
    idx = np.arange(len(y))
    pos, neg = idx[y == 1], idx[y == 0]
    if len(pos) < 5 or len(neg) < 5:
        return []
    rng = np.random.default_rng(SEED)
    tie = np.array([_tiebreak(c) for c in test["customer_unique_id"]])
    results = []
    for _ in range(POLICY["bootstrap_repetitions"]):
        sample = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        label = y[sample]
        prob, score = probability[sample], rank[sample]
        ranked = np.lexsort((tie[sample], -score))
        k = max(1, int(np.ceil(.10*len(y))))
        ap = _safe_ap(label, score)
        brier = brier_score_loss(label, prob)
        result = dict(ap=ap, roc_auc=_safe_auc(label, score), brier=brier,
                      brier_skill_versus_B0=1 - brier/brier_score_loss(label, base_p[sample]),
                      top10_lift=float(label[ranked[:k]].mean() / label.mean()))
        for name, baseline in base_scores.items():
            result[f"delta_ap_versus_{name}"] = ap - _safe_ap(label, baseline[sample])
            base_order = np.lexsort((tie[sample], -baseline[sample]))
            result[f"delta_top10_recall_versus_{name}"] = float(
                (label[ranked[:k]].sum() - label[base_order[:k]].sum()) / label.sum())
        results.append(result)
    return [
        dict(metric=name, lower_95=float(df[name].quantile(.025)),
             median_bootstrap=float(df[name].median()), upper_95=float(df[name].quantile(.975)),
             repetitions=len(df))
        for df in (pd.DataFrame(results),) for name in df
    ]


def _business_gate(measures, bootstrap):
    cis = {r["metric"]: r["lower_95"] for r in bootstrap}
    bars = POLICY["business_calibration_obs_over_exp"]
    checks = dict(
        enough_events=measures["events"] >= POLICY["business_minimum_test_events"],
        paired_ap_vs_constant=cis.get("delta_ap_versus_B0", -np.inf) > 0,
        paired_ap_vs_amount=cis.get("delta_ap_versus_B2", -np.inf) > 0,
        paired_ap_vs_category=cis.get("delta_ap_versus_B3", -np.inf) > 0,
        paired_ap_vs_rule=cis.get("delta_ap_versus_B4", -np.inf) > 0,
        top10_lift_ci=cis.get("top10_lift", -np.inf) > 1,
        brier_skill=measures["brier_skill"] > 0,
        calibration_oe=bars[0] <= measures["observed_over_expected"] <= bars[1],
    )
    failures = [k for k, good in checks.items() if not good]
    return dict(
        business_status="shadow_candidate" if not failures else "offline_research_only",
        preferred_operation="model_for_randomized_shadow" if not failures else "B4_manual_review",
        automatic_marketing="disabled",
        failing_gates=";".join(failures), **{k:int(v) for k,v in checks.items()},
    )


def _random_control(y, share, spend):
    rng = np.random.default_rng(SEED)
    n = int(np.ceil(len(y)*share))
    captures = np.array([y[rng.choice(len(y), n, replace=False)].sum() for _ in range(300)])
    k = len(y)
    return dict(
        selected_users=n, outcome_events=float(captures.mean()), precision_at_k=float(captures.mean()/n),
        recall_at_k=float(captures.mean()/y.sum()) if y.sum() else np.nan,
        lift_at_k=float(captures.mean()/n/y.mean()) if y.sum() else np.nan,
        expected_random_events=n*float(y.mean()), extra_events_vs_random=float(captures.mean()-n*y.mean()),
        random_events_lower_95=float(np.quantile(captures,.025)),
        random_events_upper_95=float(np.quantile(captures,.975)),
        random_repetitions=len(captures), first_gmv_brl=float(np.nansum(spend)*n/k),
    )


def _subsets(test):
    groups = pd.DataFrame(index=test.index)
    groups["month"] = pd.to_datetime(test["prediction_ts"]).dt.to_period("M").astype(str)
    groups["state"] = test["customer_state"].fillna("UNKNOWN")
    groups["category"] = test["primary_category"].fillna("UNKNOWN")
    return groups


def _drift(test, probability, rank, threshold, train, inputs):
    group_metrics, feature_rows = [], []
    subsets = _subsets(test)
    cutoff = pd.to_numeric(train["first_gmv"], errors="coerce").quantile([.25, .5, .75]).unique()
    spend = pd.to_numeric(test["first_gmv"], errors="coerce")
    subsets["spend"] = pd.cut(spend, [-np.inf, *cutoff, np.inf], duplicates="drop").astype(str)
    delivery = test["late_delivery"].map({0:"on_time",1:"late"}).fillna("delivery_unknown")
    review = pd.to_numeric(test["review_score"], errors="coerce")
    subsets["experience"] = review.map(lambda x: "low_review" if pd.notna(x) and x<=2 else None).fillna(delivery)
    for col in subsets:
        for value, group in subsets.groupby(col, observed=True, dropna=False):
            pos = group.index
            row = _measures(test.loc[pos], probability[pos], rank[pos], threshold)
            if row["events"] < 10 or row["n"] < 100:
                row.update(ap=np.nan, ap_over_prevalence=np.nan, roc_auc=np.nan, cal_slope=np.nan)
                lift = np.nan
            else:
                vals = _budget_row(test.loc[pos, "label"].to_numpy(), rank[pos], .1,
                                   test.loc[pos, "customer_unique_id"])[1]
                lift = vals["lift_at_k"]
            group_metrics.append(dict(group_type=col, group_value=str(value), top10_lift=lift,
                                      diagnostic_status="exploratory_low_events" if row["events"]<10
                                      or row["n"]<100 else "descriptive", **row))
    for name in inputs:
        x, z = train[name], test[name]
        if pd.api.types.is_numeric_dtype(x):
            x = pd.to_numeric(x, errors="coerce")
            z = pd.to_numeric(z, errors="coerce")
            edges = np.unique(x.dropna().quantile([.2,.4,.6,.8])).tolist()
            if not edges:
                continue
            if len(edges)==1:
                prev = x.lt(edges[0]).astype(int).where(x.notna(), -1).astype(str)
                curr = z.lt(edges[0]).astype(int).where(z.notna(), -1).astype(str)
            else:
                prev = pd.cut(x,[-np.inf,*edges,np.inf]).astype(str)
                curr = pd.cut(z,[-np.inf,*edges,np.inf]).astype(str)
        else:
            top = x.value_counts().head(12).index
            prev = x.where(x.isna()|x.isin(top), "OTHER").fillna("NULL").astype(str)
            curr = z.where(z.isna()|z.isin(top), "OTHER").fillna("NULL").astype(str)
        dist = pd.concat([prev.value_counts(),curr.value_counts()], axis=1).fillna(0).to_numpy(dtype=float)
        total = dist.sum(axis=0)
        dist = (dist+.5)/(total+.5*len(dist))
        psi = float(np.sum((dist[:,1]-dist[:,0])*np.log(dist[:,1]/dist[:,0])))
        feature_rows.append(dict(feature=name, psi=psi, train_missing=float(x.isna().mean()),
                                 test_missing=float(z.isna().mean()), n_train=len(x), n_test=len(z)))
    return group_metrics, feature_rows


def _shap_rows(spec, train, test):
    """Explain raw outputs with training background; event labels are not sampled on."""
    import shap
    rng = np.random.default_rng(SEED)
    trans = spec["transformer"]
    columns = list(trans.get_feature_names_out())
    bg = trans.transform(
        _inputs(train.iloc[np.sort(rng.choice(len(train), min(100,len(train)), replace=False))],
                spec["numeric"],spec["categorical"])
    )
    test_pos = np.sort(rng.choice(len(test),min(160,len(test)),replace=False))
    focal = int(np.argmax(_raw_predict(spec,test)))
    idx = np.unique(np.append(test_pos,focal))
    x = trans.transform(_inputs(test.iloc[idx],spec["numeric"],spec["categorical"]))
    model = spec["estimator"]
    if hasattr(model,"coef_"):
        exp = shap.LinearExplainer(model, bg)(x)
        method = "Linear SHAP; log-odds; independent train background"
    else:
        try:
            exp = shap.TreeExplainer(model, data=bg, feature_perturbation="interventional")(x, check_additivity=False)
            method = "Tree SHAP; raw model output; interventional train background"
        except Exception:
            pred = lambda v: _estimator_probability(model, v)
            explainer = shap.Explainer(pred, bg[:24], algorithm="permutation", seed=SEED)
            exp = explainer(x[:min(60,len(x))], max_evals=2*len(columns)+1)
            focal = idx[0]
            idx = idx[:len(exp.values)]
            x = x[:len(idx)]
            method = "Sampled permutation SHAP; positive probability; train background"
    values = exp.values
    if values.ndim==3:
        values = values[:,:,1]
    importance = np.mean(np.abs(values),axis=0)
    fst = list(np.argsort(-importance,kind="stable"))
    pos = int(np.flatnonzero(idx==focal)[0])
    global_rows = [dict(
        feature=columns[i], encoded_index=i, importance=float(importance[i]),
        n_background=len(bg), n_explained=len(x), method=method,
    ) for i in fst]
    focal_rows = [dict(
        customer_unique_id=test.iloc[focal]["customer_unique_id"],feature=columns[i],
        feature_value=float(x[pos,i]),shap_value=float(values[pos,i]),method=method,
    ) for i in fst[:15]]
    return global_rows,focal_rows,(values,x,columns,fst)


def _paired_landmarks(testset):
    results = []
    combos = [("U0","U1"),("U0","U2"),("U0","U1","U2")]
    for scenarios in combos:
        if not all(s in testset for s in scenarios):
            continue
        initial = testset[scenarios[0]]
        pairs = initial[["customer_unique_id","prediction_ts","event_ts","probability","rank_score"]].rename(
            columns={c:f"{c}_U0" for c in ("prediction_ts","event_ts","probability","rank_score")})
        for s in scenarios[1:]:
            frame = testset[s][["customer_unique_id","prediction_ts","probability","rank_score"]]
            pairs = pairs.merge(frame.rename(columns={c:f"{c}_{s}" for c in frame.columns[1:]}),
                                on="customer_unique_id",validate="one_to_one")
        if not len(pairs):
            continue
        cutoff = pd.to_datetime(pairs["prediction_ts_U0"]) + pd.Timedelta(days=90)
        anchor = pd.to_datetime(pairs[f"prediction_ts_{scenarios[-1]}"])
        event = pd.to_datetime(pairs["event_ts_U0"])
        keep = (anchor<cutoff) & (event.isna()|(event>anchor))
        pairs = pairs.loc[keep].copy()
        y = (event.loc[keep].notna() & (event.loc[keep]<=cutoff.loc[keep])).to_numpy()
        if not len(y):
            continue
        for s in scenarios:
            probability = pairs[f"probability_{s}"].to_numpy()
            rank = pairs[f"rank_score_{s}"].to_numpy()
            budget = _budget_row(y,rank,.1,pairs["customer_unique_id"])[1]
            results.append(dict(
                paired_scenarios="+".join(scenarios),scenario=s,n=len(y),events=int(y.sum()),
                prevalence=float(y.mean()),ap=_safe_ap(y,rank),roc_auc=_safe_auc(y,rank),
                top10_lift=budget["lift_at_k"],top10_recall=budget["recall_at_k"],
                mean_remaining_days=float((cutoff[keep]-anchor[keep]).dt.total_seconds().mean()/86400),
                mean_native_probability=float(probability.mean()),
                aligned_outcome_window=f"({scenarios[-1]}, U0+90d]",
                probability_metrics="not compared; native probabilities target different windows",
            ))
    return results


def _prediction_frame(key, frame, name, p, raw, rank, selected):
    columns = ["customer_unique_id","split","prediction_ts","label"]
    output = frame[columns].copy()
    output = output.assign(**_key_fields(key),model=name,probability=p,raw_probability=raw,
                           rank_score=rank,selected_model=int(name==selected))
    return output


def evaluate(data, state, figure_dir, logger):
    """Open the lockbox only after a complete fit or verified saved artifact."""
    scores, tested, budgets, boot, calibrations, bins = [], [], [], [], [], []
    business, estimates, drift = [], [], []
    shap_values, explanations, shap_status, chart_shap = [], [], [], {}
    predictions, native_tests, plotbanks = [], {}, {}
    for key, summary in state["selected"].items():
        info = _key_fields(key)
        development = _join(data,key,PARTITIONS[:-1])
        if _digest(development) != summary["development_digest"]:
            raise ValueError(f"Frozen development rows do not match {key}")
        frame = _join(data,key,("test",))
        if not len(frame):
            continue
        parts = state["fits"][key]
        model, calibration = summary["model"], summary["calibration"]
        thr = summary["f1_threshold"]
        train = development[development["split"].eq("train")].reset_index(drop=True)
        test_arrays = {}
        y = frame["label"].to_numpy()
        spend = pd.to_numeric(frame["first_gmv"],errors="coerce").to_numpy()
        for p in PARTITIONS:
            batch = frame if p=="test" else development[development["split"].eq(p)].reset_index(drop=True)
            if not len(batch):
                continue
            reference = brier_score_loss(batch["label"], np.full(len(batch), parts["baseline"]["train_rate"]))
            for name, prob, raw, rank in _prediction_arrays(parts,batch,model,calibration):
                metrics = _measures(batch,prob,rank,thr)
                row = dict(**info,split=p,model=name,selected_model=int(name==model),
                           brier_skill=1-metrics["brier"]/reference if reference else np.nan,
                           **metrics)
                scores.append(row)
                if p=="test":
                    tested.append(row)
                    test_arrays[name]=(prob,raw,rank)
                if (p=="test" and key[1:]==(90,"A")) or name in (model,"B4") or (p=="test" and name=="B0"):
                    predictions.append(_prediction_frame(key,batch,name,prob,raw,rank,model))
        model_p, raw, rank = test_arrays[model]
        baseline = test_arrays["B0"][0]
        for name in ("Raw","Platt","Isotonic"):
            available = name=="Raw" or name in parts["calibrators"]
            if not available:
                continue
            prob = _calibrate(name,parts["calibrators"].get(name),raw)
            censor, slope = _slope(y,prob)
            calibrations.append(dict(
                **info,model=model,calibration_method=name,chosen_before_test=int(name==calibration),
                selection_brier=np.nan,test_brier=brier_score_loss(y,prob),cal_intercept=censor,
                cal_slope=slope,test_mean_probability=float(prob.mean()),test_prevalence=float(y.mean()),
            ))
        cal_frame = development[development["split"].eq("calibration")]
        reference_p = _calibrate(calibration,parts["calibrators"].get(calibration),
                                _raw_predict(parts["models"][model],cal_frame))
        bins.extend(dict(**info,model=model,calibration=calibration,**r) for r in _calibration_bins(model_p,y,reference_p))
        if key[1:] != (90,"A"):
            continue
        high = {n:test_arrays[n][2] for n in ("B0","B2","B3","B4")}
        widths = _bootstrap(frame,model_p,rank,high,baseline)
        boot.extend(dict(**info,model=model,**r) for r in widths)
        chosen_row = next(row for row in reversed(tested) if row["model"]==model)
        spec = parts["models"][model]
        by_group, shifts = _drift(frame,model_p,rank,thr,train,spec["numeric"]+spec["categorical"])
        qualified = [r for r in by_group if r["group_type"]=="month" and r["events"]>=POLICY["business_minimum_monthly_events"]]
        gate = _business_gate(chosen_row,widths)
        stable = len(qualified)>=POLICY["business_minimum_calendar_months"] and all(
            r["ap"]>r["prevalence"] and r["top10_lift"]>1 for r in qualified
        )
        gate["calendar_stability"] = int(stable)
        gate["qualified_months"] = len(qualified)
        if not stable:
            gate["failing_gates"] = ";".join(filter(None,[gate["failing_gates"],"calendar_stability"]))
            gate["business_status"] = "offline_research_only"
            gate["preferred_operation"] = "B4_manual_review"
        business.append(dict(**info,model=model,calibration=calibration,**gate))
        estimates.extend(dict(**info,model=model,**r) for r in by_group)
        drift.extend(dict(**info,model=model,**r) for r in shifts)
        for share in BUDGETS:
            spend_budget = _budget_row(y,test_arrays["B2"][2],share,frame["customer_unique_id"])[1]
            for name in [model,"B0","B1","B2","B3","B4"]:
                if name=="B1":
                    metrics = dict(budget_share=share,**_random_control(y,share,spend))
                else:
                    idx, metrics = _budget_row(y,test_arrays[name][2],share,frame["customer_unique_id"])
                    metrics["first_gmv_brl"] = float(np.nansum(spend[idx]))
                metrics["extra_events_vs_amount"] = metrics["outcome_events"]-spend_budget["outcome_events"]
                budgets.append(dict(**info,model=name,eligible_n=len(y),eligible_events=int(y.sum()),**metrics))
        try:
            imp, cases, bank = _shap_rows(spec,train,frame)
            shap_values.extend(dict(**info,model=model,**r) for r in imp)
            explanations.extend(dict(**info,model=model,**r) for r in cases)
            chart_shap[key[0]]=bank
            shap_status.append(dict(**info,model=model,status="completed",detail=imp[0]["method"]))
        except (ImportError,ValueError,RuntimeError,TypeError,AttributeError) as exc:
            shap_status.append(dict(**info,model=model,status="failed",detail=type(exc).__name__))
            logger.warning("SHAP skipped %s %s %s",key,model,type(exc).__name__)
        native_tests[key[0]] = frame.assign(probability=model_p,rank_score=rank)
        plotbanks[key[0]] = (frame,test_arrays,model)
        logger.info("Tested %s n=%d events=%d selected=%s AP=%.6f Brier=%.6f status=%s",
                    key,len(y),int(y.sum()),model,chosen_row["ap"],chosen_row["brier"],gate["business_status"])
    all_scores=pd.DataFrame(scores)
    test=pd.DataFrame(tested)
    validation=pd.DataFrame(state["validation"])
    baseline_columns = all_scores.loc[all_scores["model"].isin(BASELINES)].reset_index(drop=True)
    rule_info = pd.DataFrame([dict(**_key_fields(k),**s) for k,s in state["selected"].items()])
    common = pd.DataFrame(_paired_landmarks(native_tests))
    result = {
        "业务基线模型结果":baseline_columns,
        "分类模型验证结果":validation,
        "锁定测试集模型指标":test,
        "模型分阶段指标":all_scores,
        "模型配置及版本记录":rule_info,
        "模型实验未实施记录":pd.DataFrame(
            state["omitted"],columns=["scenario","horizon_days","target","model","reason","train_n","train_events"],
        ),
        "特征消融实验":test.loc[test["model"].str.startswith("Ablation_")].assign(
            feature_group=lambda f: f["model"].str.split("_").str[-1]
        ),
        "类别不平衡处理比较":validation.loc[
            validation["model"].isin(["LogisticRegression","LogisticWeighted","LogisticStrongPenalty","LogisticRandomOversample"])
        ].merge(test[["scenario","horizon_days","target","model","ap","brier"]],on=["scenario","horizon_days","target","model"],
                suffixes=("_validation","_test"),how="left"),
        "不同复购窗口比较":test.loc[test["selected_model"].eq(1)].copy(),
        "预测时点比较":test.loc[test["selected_model"].eq(1)&test["target"].eq("A")&test["horizon_days"].eq(90)].copy(),
        "共同样本比较":common,
        "概率校准比较":pd.DataFrame(state["calibration"]+calibrations),
        "概率分组观察值":pd.DataFrame(bins),
        "模型指标置信区间":pd.DataFrame(boot),
        "模型漂移分析":pd.DataFrame(estimates),
        "主要特征分布漂移":pd.DataFrame(drift),
        "SHAP特征重要性":pd.DataFrame(shap_values),
        "SHAP个例解释":pd.DataFrame(explanations),
        "SHAP执行状态":pd.DataFrame(shap_status),
        "模型业务验收":pd.DataFrame(business),
        "用户复购倾向预测结果":pd.concat(predictions,ignore_index=True),
        "不同营销预算效果":pd.DataFrame(budgets),
    }
    # Keep empty deliverables readable by downstream CSV validators.
    for name, output in result.items():
        if not len(output.columns):
            result[name] = pd.DataFrame(columns=["scenario","horizon_days","target","status"])
    ids = ["customer_unique_id", "scenario", "horizon_days", "target", "split", "model"]
    if result["用户复购倾向预测结果"].duplicated(ids).any():
        raise ValueError("Duplicate long-format prediction key")
    if figure_dir is not None:
        _charts(result,plotbanks,chart_shap,Path(figure_dir))
    return result


def _charts(result, plotbanks, shapbank, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.sans-serif"]=[f for f in ("Microsoft YaHei","SimHei","Arial Unicode MS","DejaVu Sans") if f in fonts]
    plt.rcParams["axes.unicode_minus"]=False
    path.mkdir(parents=True,exist_ok=True)

    def save(fig,name):
        fig.text(.5,.012,"来源 Olist · 阶段十一 · 时间外锁定测试",ha="center",fontsize=9,color="#40556a")
        fig.tight_layout(rect=(0,.035,1,1))
        fig.savefig(path/f"{name}.png",dpi=145,metadata={"Software":"Olist stage 11"})
        plt.close(fig)

    def panel(title,xlabel,ylabel):
        fig,ax=plt.subplots(figsize=(8.8,5.2))
        ax.set(title=title,xlabel=xlabel,ylabel=ylabel)
        ax.grid(alpha=.20)
        return fig,ax

    if not plotbanks:
        return
    s="U0" if "U0" in plotbanks else next(iter(plotbanks))
    test, arrays, model=plotbanks[s]
    y=test["label"].to_numpy()
    keep=list(dict.fromkeys([model,"B0","B2","B3","B4"]))
    palette=["#1d5778","#6c6c6c","#a65c25","#36715b","#745193"]
    if 0<y.sum()<len(y):
        fig,ax=panel(f"{s} 90天跨日复购 · PR曲线","召回率","精确率")
        for name,color in zip(keep,palette):
            if name == "B0":
                ax.axhline(y.mean(), linestyle="--", label=f"B0 基准率 {y.mean():.3f}", color=color)
                continue
            p,r,_=precision_recall_curve(y,arrays[name][2])
            ax.step(r[:-1],p[:-1],where="pre",label=f"{name} AP {_safe_ap(y,arrays[name][2]):.3f}",color=color)
        ax.set(xlim=(0,1)); ax.legend(fontsize=8); save(fig,"04_模型PR曲线")
        fig,ax=panel(f"{s} 90天跨日复购 · ROC曲线","假正例率","真阳性率")
        for name,color in zip(keep,palette):
            fpr,tpr,_=roc_curve(y,arrays[name][2])
            ax.plot(fpr,tpr,label=f"{name} AUC {_safe_auc(y,arrays[name][2]):.3f}",color=color)
        ax.legend(fontsize=8); save(fig,"05_模型ROC曲线")

    data=result["锁定测试集模型指标"]
    data=data[data["scenario"].eq(s)&data["horizon_days"].eq(90)&data["target"].eq("A")]
    iv=data[~data["model"].str.startswith("Ablation_")].sort_values("ap")
    fig,ax=panel(f"{s} 90天 · 模型及业务基线 AP","Average Precision","")
    ax.barh(iv["model"],iv["ap"],color=["#bd651f" if v==model else "#477e9a" for v in iv["model"]])
    ax.axvline(y.mean(),ls="--",color="grey",label="事件率")
    ax.legend(fontsize=8); save(fig,"06_AP比较")

    common=result["共同样本比较"]
    if len(common):
        fig,ax=panel("共同风险人群 · 统一未来终点 AP","配对场景","Average Precision")
        scenarios=common["paired_scenarios"].unique()
        for j,g in enumerate(("U0","U1","U2")):
            f=common.loc[common["scenario"].eq(g)].set_index("paired_scenarios")
            ax.bar(np.arange(len(scenarios))+(j-1)*.23,f["ap"].reindex(scenarios),width=.23,label=g)
        ax.set_xticks(np.arange(len(scenarios)),scenarios)
        ax.legend(); save(fig,"07_共同样本比较")

    ablation=result["特征消融实验"]
    if len(ablation):
        fig,ax=panel("90天跨日复购 · 同场景特征消融","特征集","Average Precision")
        order = {group: position for position, group in enumerate(("F0", "F1", "F2", "F3", "F4", "FS"))}
        for scenario,f in ablation.groupby("scenario",sort=True):
            regular = f.loc[f.feature_group.ne("FS")].sort_values("feature_group")
            line, = ax.plot(regular.feature_group.map(order), regular.ap, marker="o", label=scenario)
            snapshot = f.loc[f.feature_group.eq("FS")]
            if not snapshot.empty:
                ax.scatter(snapshot.feature_group.map(order), snapshot.ap, marker="x", color=line.get_color())
        ax.set_xticks(list(order.values()), list(order))
        ax.legend(); save(fig,"08_特征消融")

    bins=result["概率分组观察值"]
    bins=bins[bins["horizon_days"].eq(90)&bins["target"].eq("A")]
    if len(bins):
        fig,ax=panel("90天跨日复购 · 预冻结概率分组","分组平均预测概率","组内实际复购率")
        bound=max(bins["average_probability"].max(),bins["observed_rate"].max())*1.08
        ax.plot([0,bound],[0,bound],ls="--",color="#6c6c6c",label="理想校准")
        for scenario,f in bins.groupby("scenario",sort=False):
            ax.plot(f["average_probability"],f["observed_rate"],marker="o",label=scenario)
        ax.legend(); save(fig,"09_概率校准")

    if y.sum():
        for label,name in (("捕获率","10_累计Gains"),("Lift","11_累计Lift")):
            fig,ax=panel(f"{s} 90天 · 累计{label}","触达比例",label)
            shares=np.arange(1,len(y)+1)/len(y)
            for candidate,color in zip(keep,palette):
                idx=_risk_order(arrays[candidate][2],test["customer_unique_id"])
                cum=np.cumsum(y[idx])/y.sum()
                ax.plot(shares,cum if label=="捕获率" else cum/shares,label=candidate,color=color)
            ax.plot([0,1],[0,1] if label=="捕获率" else [1,1],ls="--",color="black",label="随机期望")
            if label=="Lift":
                ax.set(xlim=(.01,1))
            ax.legend(fontsize=8); save(fig,name)

    budget=result["不同营销预算效果"]
    if len(budget):
        fig,ax=panel(f"{s} 90天 · 资源预算覆盖","预算比例","自然复购事件覆盖率")
        for label,f in budget.loc[budget["scenario"].eq(s)].groupby("model",sort=False):
            ax.plot(f["budget_share"],f["recall_at_k"],marker="o",label=label)
        ax.legend(fontsize=8); save(fig,"12_营销预算")

    fig,ax=panel("90天跨日复购 · 冻结模型概率分布","预测概率","用户数")
    for scenario,(frame,p,n) in plotbanks.items():
        ax.hist(p[n][0],bins=30,alpha=.47,label=scenario)
    ax.legend(); save(fig,"14_倾向概率分布")

    if s in shapbank:
        values,x,names,order=shapbank[s]
        fig,ax=panel(f"{s} 90天 · {model} SHAP Beeswarm","SHAP 预测贡献","")
        fixed=np.random.default_rng(SEED)
        for pos,idx in enumerate(reversed(order[:9])):
            f=x[:,idx]
            scale=np.nanpercentile(f,[5,95])
            scaled=np.zeros(len(f))+.5 if scale[0]==scale[1] else np.clip((f-scale[0])/(scale[1]-scale[0]),0,1)
            ax.scatter(values[:,idx],pos+fixed.normal(0,.09,len(f)),c=scaled,cmap="coolwarm",s=13,
                       alpha=.70,vmin=0,vmax=1)
        ax.set_yticks(range(min(9,len(order))),[names[idx] for idx in reversed(order[:9])],fontsize=8)
        ax.axvline(0,color="#5a5a5a",lw=1); save(fig,"15_SHAP_Beeswarm")
        best=order[0]
        fig,ax=panel(f"{s} 90天 · {model} SHAP 依赖",names[best],"SHAP 预测贡献")
        ax.scatter(x[:,best],values[:,best],s=18,color="#356d88",alpha=.52)
        ax.axhline(0,color="#5a5a5a",lw=1); save(fig,"15b_SHAP依赖")

    month=result["模型漂移分析"]
    month=month[month["group_type"].eq("month")]
    if len(month):
        fig,axes=plt.subplots(1,2,figsize=(11,4.7))
        for scenario,f in month.groupby("scenario",sort=False):
            axes[0].plot(f["group_value"],f["prevalence"],"o-",label=f"{scenario} 实测")
            axes[0].plot(f["group_value"],f["average_probability"],"o--",label=f"{scenario} 预测")
            axes[1].plot(f["group_value"],f["ap"],"s-",label=scenario)
        for ax,title,ylabel in zip(axes,("实际与平均预测","分月排序"),("复购概率","AP（低事件分组留空）")):
            ax.set(title=title,xlabel="预测月份",ylabel=ylabel)
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
        save(fig,"18_月度漂移")
