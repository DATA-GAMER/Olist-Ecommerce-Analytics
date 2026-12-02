"""Time-to-repurchase and offline, non-interventional marketing research."""

from hashlib import sha256
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.utils import concordance_index
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import roc_auc_score
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize


SEED = 42
KEYS = ["customer_unique_id", "scenario"]
HORIZONS = (30, 60, 90)
EDGES = np.arange(0, 91, 15)
BUSINESS_BUDGET = 0.10
MIN_EVENTS = 30
POISSON_ALPHA = 0.0001
VALIDATION_STATUS = "offline_manual_review"
FURNITURE_PATHS = (
    ("moveis_decoracao", "cama_mesa_banho"),
    ("cama_mesa_banho", "moveis_decoracao"),
)


def _data_part(data, name):
    return data[name] if isinstance(data, dict) else getattr(data, name)


def _as_float(series):
    return pd.to_numeric(series, errors="coerce").astype(float)


def _divide(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def _study_rows(data):
    labels = _data_part(data, "labels")
    selected = labels.loc[labels.target.eq("A") & labels.horizon_days.eq(90)]
    snapshots = _data_part(data, "snapshots")
    shared = [column for column in selected if column in snapshots and column not in KEYS]
    return snapshots.drop(columns=shared).merge(selected, on=KEYS, validate="one_to_one")


def _days(delta):
    return delta.dt.total_seconds() / 86400


def _km(frame):
    return KaplanMeierFitter(alpha=.05).fit(frame.duration, event_observed=frame.event)


def _survival_base(frame):
    result = frame.loc[frame.eligible.eq(1) & frame.prediction_ts.notna()].copy()
    for column in ("prediction_ts", "freeze_ts", "event_ts", "second_day_ts"):
        if column in result:
            result[column] = pd.to_datetime(result[column])
    end = result.prediction_ts + pd.Timedelta(days=90)
    result["observation_end"] = pd.concat([end, result.freeze_ts], axis=1).min(axis=1)
    result = result.loc[result.observation_end.gt(result.prediction_ts)].copy()
    event_time = result.event_ts.combine_first(result.second_day_ts)
    result["event"] = event_time.gt(result.prediction_ts) & event_time.le(result.observation_end)
    result["duration"] = _days(event_time.where(result.event, result.observation_end) - result.prediction_ts)
    return result


def _numeric_survival_features(frame, scenario, columns=None):
    if columns is None:
        columns = ["first_gmv"]
        alternate = (
            ("first_order_count", "order_count", "first_orders"),
            ("first_item_count", "item_count", "first_items"),
            ("first_freight_share", "freight_share"),
        )
        for spellings in alternate:
            columns += [name for name in spellings if name in frame][:1]
        if scenario in ("U1", "U2"):
            columns += [name for name in ("late_delivery", "first_delivery_hours") if name in frame]
        if scenario == "U2" and "review_score" in frame:
            columns.append("review_score")
    numeric = frame[columns].apply(_as_float).replace([np.inf, -np.inf], np.nan)
    for name in set(columns) & {"first_gmv", "first_order_count", "order_count", "first_orders", "first_item_count",
                                "item_count", "first_items", "first_delivery_hours"}:
        numeric[name] = np.log1p(numeric[name].where(numeric[name].ge(0)))
    return numeric


def _piecewise_panel(duration, event, values):
    blocks, targets, weights = [], [], []
    for idx, (start, end) in enumerate(zip(EDGES[:-1], EDGES[1:])):
        mask = duration > start
        exposure = np.minimum(duration[mask], end) - start
        hit = event[mask] & (duration[mask] <= end)
        interval = np.zeros((mask.sum(), len(EDGES) - 1))
        interval[:, idx] = 1.0
        blocks.append(np.column_stack((values[mask], interval)))
        targets.append(hit / exposure)
        weights.append(exposure)
    return np.concatenate(blocks), np.concatenate(targets), np.concatenate(weights)


def _piecewise_fit(frame, scenario):
    values = _numeric_survival_features(frame, scenario)
    values = values.loc[:, values.notna().any(axis=0)]
    median = values.median()
    filled = values.fillna(median)
    mean = filled.mean()
    sd = filled.std(ddof=0).replace(0, 1)
    matrix = ((filled - mean) / sd).to_numpy()
    x, y, exposure = _piecewise_panel(frame.duration.to_numpy(), frame.event.to_numpy(), matrix)
    model = PoissonRegressor(alpha=POISSON_ALPHA, max_iter=400, tol=1e-9)
    model.fit(x, y, sample_weight=exposure)
    return {"model": model, "columns": list(values), "median": median,
            "mean": mean, "scale": sd, "panel_rows": len(x), "total_exposure_days": float(exposure.sum())}


def _piecewise_probability(fit, frame, scenario, days):
    x = _numeric_survival_features(frame, scenario, columns=fit["columns"])
    x = ((x.fillna(fit["median"]) - fit["mean"]) / fit["scale"]).to_numpy()
    rates = []
    for index in range(len(EDGES) - 1):
        interval = np.zeros((len(x), len(EDGES) - 1))
        interval[:, index] = 1.0
        rates.append(fit["model"].predict(np.column_stack((x, interval))))
    since_start = np.minimum(np.maximum(days[:, None] - EDGES[:-1], 0), np.diff(EDGES))
    return -np.expm1(-(np.column_stack(rates) @ since_start.T))


def _confidence_curve(km_fit, days):
    band = km_fit.confidence_interval_survival_function_
    index = band.index.union(pd.Index(days)).sort_values()
    interpolated = band.reindex(index).ffill().reindex(days)
    return 1 - interpolated.iloc[:, 1].to_numpy(), 1 - interpolated.iloc[:, 0].to_numpy()


def _curve_rows(scenario, name, population, days, probabilities, lower=None, upper=None):
    return pd.DataFrame({"scenario": scenario, "target": "A", "model": name, "population": population,
                         "day": days, "cumulative_probability": probabilities,
                         "ci_low": np.nan if lower is None else lower, "ci_high": np.nan if upper is None else upper})


def _test_survival(frame, scenario, name, probabilities, days):
    duration, event = frame.duration.to_numpy(), frame.event.to_numpy()
    observed = event[:, None] & (duration[:, None] <= days)
    brier = np.mean((observed - probabilities) ** 2, axis=0)
    # All test subjects have complete potential 90-day follow-up; censoring weights are 1 over the estimand.
    c_index = concordance_index(duration, -probabilities[:, -1], event) if event.any() else np.nan
    ibs = np.trapezoid(np.r_[0, brier], x=np.r_[0, days]) / days[-1]
    metrics = []
    for horizon in HORIZONS:
        i = horizon - 1
        actual = observed[:, i]
        prob = probabilities[:, i]
        metrics.append({"scenario": scenario, "target": "A", "model": name, "split": "test",
                        "horizon_days": horizon, "users": len(frame), "positives": int(actual.sum()),
                        "c_index_90": c_index, "dynamic_auc": roc_auc_score(actual, prob) if np.unique(actual).size == 2 else np.nan,
                        "brier": brier[i], "integrated_brier_0_90": ibs, "observed_probability": actual.mean(),
                        "mean_predicted_probability": prob.mean(), "calibration_gap": prob.mean() - actual.mean(),
                        "censoring_method": "mature_test_administrative_day_90"})
    ordered = ["customer_unique_id", "prediction_ts", "duration", "event"]
    return metrics, frame[ordered].assign(scenario=scenario, target="A", model=name, split="test",
                                          p30=probabilities[:, 29], p60=probabilities[:, 59], p90=probabilities[:, 89])


def _fit_survival(rows, logger):
    base = _survival_base(rows.loc[rows.split.eq("train") & rows.label.notna()])
    fit_state = {}
    days = np.arange(1, 91)
    for scenario, train in base.groupby("scenario", sort=True, observed=True):
        info = {"baseline_probability": 1 - _km(train).predict(days).to_numpy(),
                "trained_cutoff_ts": train.confirmation_end_ts.max(),
                "train_users": len(train), "train_events": int(train.event.sum())}
        if train.event.sum() >= MIN_EVENTS:
            start = perf_counter()
            info["piecewise"] = _piecewise_fit(train, scenario)
            logger.info("Survival %s S3 frozen on %d train / %d events, %.3fs", scenario, len(train), train.event.sum(),
                        perf_counter() - start)
        fit_state[scenario] = info
    return fit_state


def survival(rows, frozen):
    base = _survival_base(rows)
    metrics, configs, curves, predictions = [], [], [], []
    days = np.arange(1, 91)
    for scenario, group in base.groupby("scenario", sort=True, observed=True):
        descriptive = _km(group)
        low, high = _confidence_curve(descriptive, days)
        curves.append(_curve_rows(scenario, "S0_Kaplan_Meier", "all_risk_users_descriptive", days,
                                 1 - descriptive.predict(days).to_numpy(), low, high))
        test = group.loc[group.split.eq("test") & group.label.notna()].copy()
        fitted = frozen.get(scenario, {})
        valid = bool(fitted and len(test))
        configs.append({"scenario": scenario, "target": "A", "model": "S0_Kaplan_Meier",
                        "train_users": fitted.get("train_users", 0), "train_events": fitted.get("train_events", 0),
                        "test_users": len(test), "all_eligible_users": len(group),
                        "all_event_count": int(group.event.sum()), "all_early_right_censored": int((~group.event & group.duration.lt(90)).sum()),
                        "descriptive_median_days": descriptive.median_survival_time_ if np.isfinite(descriptive.median_survival_time_) else np.nan,
                        "status": "fitted" if valid else "descriptive_only"})
        if not valid:
            continue
        assert np.isclose(test.duration[~test.event], 90).all(), f"Immature survival test for {scenario}"
        assert np.array_equal(test.event.to_numpy(), test.label.to_numpy().astype(bool)), scenario
        assert fitted["trained_cutoff_ts"] < test.prediction_ts.min(), scenario
        base_prob = fitted["baseline_probability"]
        configs[-1]["trained_cutoff_ts"] = fitted["trained_cutoff_ts"]
        result, individual = _test_survival(test, scenario, "S0_Kaplan_Meier", np.tile(base_prob, (len(test), 1)), days)
        metrics.extend(result)
        predictions.append(individual)
        curves.append(_curve_rows(scenario, "S0_Kaplan_Meier", "mature_test_prediction", days, base_prob))
        if "piecewise" not in fitted:
            configs.append({"scenario": scenario, "target": "A", "model": "S3_Piecewise_Exponential",
                            "train_users": fitted["train_users"], "train_events": fitted["train_events"], "test_users": len(test),
                            "status": "fewer_than_30_development_events"})
            continue
        fit = fitted["piecewise"]
        prob = _piecewise_probability(fit, test, scenario, days)
        result, individual = _test_survival(test, scenario, "S3_Piecewise_Exponential", prob, days)
        metrics.extend(result)
        predictions.append(individual)
        curves.append(_curve_rows(scenario, "S3_Piecewise_Exponential", "mature_test_prediction", days, prob.mean(axis=0)))
        configs.append({"scenario": scenario, "target": "A", "model": "S3_Piecewise_Exponential",
                        "train_users": fitted["train_users"], "train_events": fitted["train_events"], "test_users": len(test),
                        "features": ",".join(fit["columns"]), "trained_cutoff_ts": fitted["trained_cutoff_ts"],
                        "panel_rows": fit["panel_rows"], "exposure_days": fit["total_exposure_days"],
                        "regularization_alpha": POISSON_ALPHA, "interval_width_days": 15, "status": "fitted"})
    return {"生存模型评价结果": pd.DataFrame(metrics), "生存模型累计复购概率": pd.concat(curves, ignore_index=True),
            "生存预测结果": pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame(),
            "生存模型配置": pd.DataFrame(configs)}


def _experience(frame, scenario):
    unknown = pd.Series(np.nan, index=frame.index)
    late = frame.get("late_delivery", unknown) if scenario != "U0" else unknown
    review = frame.get("review_score", unknown) if scenario == "U2" else unknown
    return np.select([review.le(2), late.eq(1), late.eq(0) & review.ge(3), late.eq(0)],
                     ["negative_review", "late_delivery", "on_time_with_nonnegative_review", "on_time_review_unavailable"],
                     default="insufficient_experience_information")


def _budget_segment(rows, frozen, model_outputs):
    predictions = model_outputs["用户复购倾向预测结果"]
    business = model_outputs["模型业务验收"]
    outputs, actions = [], []
    for task, selection in frozen["selected"].items():
        scenario, horizon, target = task
        if horizon != 90 or target != "A":
            continue
        test = predictions.loc[predictions.scenario.eq(scenario) & predictions.horizon_days.eq(horizon) &
                               predictions.target.eq(target) & predictions.split.eq("test")]
        rule = test.loc[test.model.eq("B4"), KEYS + ["rank_score"]].rename(columns={"rank_score": "business_rule_score"})
        candidate = test.loc[test.model.eq(selection["model"]), KEYS + ["probability", "split", "model"]]
        snapshot_columns = KEYS + ["prediction_ts", "first_gmv", "customer_state", "primary_category", "late_delivery", "review_score"]
        features = rows.loc[rows.scenario.eq(scenario), [column for column in snapshot_columns if column in rows]]
        base = features.merge(rule, on=KEYS, validate="one_to_one").merge(candidate, on=KEYS, validate="one_to_one")
        if base.empty:
            continue
        gate = business.loc[business.scenario.eq(scenario) & business.horizon_days.eq(horizon) & business.target.eq(target)]
        assert len(gate) == 1, f"Missing or duplicate model governance result for {task}"
        gate_status = gate.business_status.iat[0]
        rows_by_score = (
            ("business_rule", "B4", "business_rule_score", selection["rule_threshold"], VALIDATION_STATUS),
            ("model_research", selection["model"], "probability", selection["probability_threshold"], "exploratory_offline_only"),
        )
        for score_type, name, column, threshold, status in rows_by_score:
            frame = base.copy()
            frame["model"] = name
            frame["horizon_days"] = horizon
            frame["target"] = target
            frame["score_type"] = score_type
            frame["propensity_score"] = frame[column]
            frame["score_threshold"] = threshold
            frame["value_threshold"] = selection["value_threshold"]
            frame["model_business_status"] = gate_status
            frame["experience_label"] = _experience(frame, scenario)
            frame["validation_status"] = status
            frame["value_segment"] = np.select([frame.first_gmv.isna(), frame.first_gmv.ge(frame.value_threshold)],
                                                ["unknown_value", "high_value"], default="lower_value")
            frame["propensity_segment"] = np.select([frame.propensity_score.isna(), frame.propensity_score.ge(threshold)],
                                                     ["unknown_score", "higher_score"], default="lower_score")
            frame["segment"] = frame.value_segment.str.cat(frame.propensity_segment, sep="__")
            frame["priority_rank"] = pd.Series(pd.NA, index=frame.index, dtype="Int64")
            if score_type == "business_rule":
                # Frozen 10% resourcing constraint; the score threshold remains a segmentation boundary.
                priority = frame.loc[frame.propensity_score.notna()].assign(
                    tie=frame.customer_unique_id.map(lambda customer: sha256(f"{SEED}|{customer}".encode()).hexdigest())
                ).sort_values(
                    ["propensity_score", "tie"], ascending=[False, True], kind="stable"
                ).head(int(np.ceil(len(frame) * selection.get("business_budget", BUSINESS_BUDGET))))
                frame.loc[priority.index, "priority_rank"] = np.arange(1, len(priority) + 1)
                actions.append(frame.loc[priority.index].copy())
            outputs.append(frame)
    if not outputs:
        raise ValueError("No 90-day locked-test propensity rows for offline segmentation")
    out = pd.concat(outputs, ignore_index=True)
    ordering = KEYS + ["horizon_days", "target", "score_type", "model", "split", "prediction_ts", "first_gmv", "customer_state",
                       "primary_category", "propensity_score", "score_threshold", "value_threshold", "value_segment",
                       "propensity_segment", "segment", "experience_label", "model_business_status", "validation_status",
                       "priority_rank"]
    segment = out[ordering].sort_values(["scenario", "customer_unique_id", "score_type"], kind="stable")
    action = pd.concat(actions, ignore_index=True)[ordering].sort_values(["scenario", "priority_rank"], kind="stable")
    assert not segment.duplicated(KEYS + ["score_type"]).any()
    assert action.validation_status.eq(VALIDATION_STATUS).all()
    profile = (segment.groupby(["scenario", "score_type", "model", "segment", "experience_label"], dropna=False, observed=True)
               .agg(users=("customer_unique_id", "size"), known_first_gmv_users=("first_gmv", "count"),
                    first_gmv_brl=("first_gmv", lambda values: values.sum(min_count=1)),
                    mean_first_gmv_brl=("first_gmv", "mean"), mean_propensity_score=("propensity_score", "mean"),
                    priority_users=("priority_rank", "count")).reset_index())
    rules = segment.loc[segment.score_type.eq("business_rule")].copy()
    return {"用户消费价值与复购倾向分层": rules,
        "研究模型消费价值与复购倾向矩阵": segment.loc[segment.score_type.eq("model_research")].copy(),
        "高消费单次购买候选人群": rules.loc[rules.value_segment.eq("high_value")].copy(),
        "经营分层画像": profile, "高优先级营销复核名单": action}


def _categories_by_day(orders, items, users, cutoff):
    base = orders.loc[orders.customer_unique_id.isin(users) & orders.purchase_ts.le(cutoff),
                      ["order_id", "customer_unique_id", "purchase_ts"]].copy()
    base["day"] = base.purchase_ts.dt.normalize()
    categories = items.loc[items.category.notna() & ~items.category.isin(["", "unknown", "__unknown__"]),
                           ["order_id", "category"]].drop_duplicates()
    base = base.merge(categories, on="order_id", how="inner", validate="one_to_many")
    return base[["customer_unique_id", "day", "category"]].drop_duplicates()


def _known_repeat_categories(frame, categoricals):
    positives = frame.loc[frame.label.eq(1), ["customer_unique_id", "repeat_order_ts"]].copy()
    positives["day"] = positives.repeat_order_ts.dt.normalize()
    data = positives.merge(categoricals, on=["customer_unique_id", "day"], how="inner", validate="one_to_many")
    return data.drop(columns=["day", "repeat_order_ts"])


def _gmv_band(values, cutpoints):
    return pd.cut(values, [-np.inf, *cutpoints, np.inf], labels=False, duplicates="drop").fillna(-1).astype(int)


def _transition_rules(training, actual):
    histories = training[["customer_unique_id", "primary_category", "spend_band"]].merge(actual, on="customer_unique_id", validate="one_to_many")
    n = histories.customer_unique_id.nunique()
    priors = histories.groupby("category").customer_unique_id.nunique().div(max(n, 1)).rename("target_prevalence")
    counts = (histories.groupby(["primary_category", "category"]).customer_unique_id.nunique().rename("transition_users").reset_index())
    anchor = histories.groupby("primary_category").customer_unique_id.nunique().rename("anchor_repurchasers")
    counts = counts.join(anchor, on="primary_category").join(priors, on="category")
    counts["support"] = counts.transition_users / max(n, 1)
    counts["confidence"] = counts.transition_users / counts.anchor_repurchasers
    counts["lift"] = counts.confidence / counts.target_prevalence
    counts["smoothed_probability"] = (counts.transition_users + 20 * counts.target_prevalence) / (counts.anchor_repurchasers + 20)
    counts["selected_for_rule"] = counts.transition_users.ge(3)
    counts["training_repurchasers_with_known_next_category"] = n
    counts = counts.sort_values(["primary_category", "smoothed_probability", "category"], ascending=[True, False, True], kind="stable")
    band = (histories.groupby(["spend_band", "category"]).customer_unique_id.nunique().rename("users").reset_index()
            .query("users >= 3").sort_values(["spend_band", "users", "category"], ascending=[True, False, True], kind="stable"))
    return counts, band


def _fit_recommendations(rows, data):
    train = rows.loc[rows.scenario.eq("U0") & rows.label.notna() & rows.split.eq("train")].copy()
    assert len(train), "No development sample for recommendation"
    cutoff = train.confirmation_end_ts.max()
    orders, items = _data_part(data, "orders"), _data_part(data, "items")
    train_days = _categories_by_day(orders, items, train.customer_unique_id, cutoff)
    gmv_bins = sorted(set(train.first_gmv.dropna().quantile([.25, .50, .75])))
    train["spend_band"] = _gmv_band(train.first_gmv, gmv_bins)
    train_actual = _known_repeat_categories(train, train_days)
    transitions, spend = _transition_rules(train, train_actual)
    popular = (train_days.groupby("category").customer_unique_id.nunique().rename("users").reset_index()
               .sort_values(["users", "category"], ascending=[False, True], kind="stable").category.tolist())
    if not popular:
        raise ValueError("Training has no recognized categories for recommendations")
    return {"cutoff": cutoff, "gmv_bins": gmv_bins, "transitions": transitions, "spend": spend, "popular": popular,
            "selected_policy": "smoothed_transition", "known_training_outcomes": train_actual.customer_unique_id.nunique()}


def _recommendations(rows, data, frozen):
    test = rows.loc[rows.scenario.eq("U0") & rows.label.notna() & rows.split.eq("test")].copy()
    assert len(test), "No locked-test sample for recommendation"
    cutoff, gmv_bins = frozen["cutoff"], frozen["gmv_bins"]
    assert cutoff < test.prediction_ts.min(), "Recommendation history cutoff overlaps locked-test predictions"
    test["spend_band"] = _gmv_band(test.first_gmv, gmv_bins)
    transitions, spend, popular = frozen["transitions"], frozen["spend"], frozen["popular"]
    selected = transitions.loc[transitions.selected_for_rule].groupby("primary_category", sort=True).category.agg(list).to_dict()
    spend_candidates = spend.groupby("spend_band", sort=True).category.agg(list).to_dict()
    assert test.freeze_ts.nunique() == 1
    orders, items = _data_part(data, "orders"), _data_part(data, "items")
    test_days = _categories_by_day(orders, items, test.customer_unique_id, test.freeze_ts.min())
    test_actual = _known_repeat_categories(test, test_days)
    next_categories = test_actual.groupby("customer_unique_id").category.agg(set).to_dict()
    policies = {"same_category": lambda cat, _: [cat] if cat in popular else [],
                "smoothed_transition": lambda cat, _: selected.get(cat, []),
                "popular": lambda _cat, _: [],
                "first_gmv_band": lambda _cat, band: spend_candidates.get(band, [])}
    # Ranking policy committed in code before evaluating any locked category outcomes.
    priority_policy = frozen["selected_policy"]
    detail, scores = [], []
    windows = (1, 3, 5)
    available_categories = set(popular)
    discounts = 1 / np.log2(np.arange(2, 7))
    for name, strategy in policies.items():
        scored = {k: [] for k in windows}
        coverage = {k: set() for k in windows}
        user_coverage = {k: 0 for k in windows}
        for row in test.itertuples(index=False):
            choices = list(dict.fromkeys(strategy(row.primary_category, row.spend_band) + popular))[:5]
            uid = row.customer_unique_id
            for k in windows:
                shown = choices[:k]
                coverage[k].update(shown)
                user_coverage[k] += bool(shown)
                if uid in next_categories:
                    actual = next_categories[uid]
                    relevant = np.array([item in actual for item in shown])
                    hit = int(relevant.any())
                    recall = relevant.sum() / len(actual)
                    rr = 1 / (np.argmax(relevant) + 1) if hit else 0
                    ndcg = (relevant @ discounts[:len(relevant)]) / discounts[:min(k, len(actual))].sum()
                    scored[k].append((hit, recall, rr, ndcg))
            if name == priority_policy:
                for rank, category in enumerate(choices, start=1):
                    detail.append({"customer_unique_id": uid, "scenario": "U0", "horizon_days": 90, "target": "A",
                                   "model": "train_only_category_transition", "split": "test", "prediction_ts": row.prediction_ts,
                                   "policy": name, "rank": rank, "source_category": row.primary_category, "recommended_category": category,
                                   "history_cutoff_ts": cutoff, "validation_status": VALIDATION_STATUS})
        for k in windows:
            hit, recall, rr, ndcg = np.mean(scored[k], axis=0) if scored[k] else [np.nan] * 4
            scores.append({"scenario": "U0", "target": "A", "horizon_days": 90, "split": "test", "policy": name,
                           "k": k, "eligible_users": len(test), "repurchasers": int(test.label.sum()),
                           "repurchasers_with_known_next_category": len(next_categories), "hit_rate": hit, "recall": recall,
                           "mrr": rr, "ndcg": ndcg, "category_coverage": _divide(len(coverage[k]), len(available_categories)),
                           "recommended_categories": len(coverage[k]), "eligible_user_coverage": user_coverage[k] / len(test),
                           "training_next_category_users": frozen["known_training_outcomes"], "train_cutoff_ts": cutoff,
                           "gmv_training_quantile_thresholds": "|".join(map(str, gmv_bins))})
    transition_table = transitions.assign(history_cutoff_ts=cutoff)
    furniture = pd.DataFrame(FURNITURE_PATHS, columns=["primary_category", "category"]).merge(transition_table, how="left")
    furniture["transition_users"] = furniture.transition_users.fillna(0).astype(int)
    furniture["anchor_repurchasers"] = furniture.primary_category.map(transitions.groupby("primary_category").anchor_repurchasers.first()).fillna(0).astype(int)
    furniture["history_cutoff_ts"] = cutoff
    return {"商品推荐候选名单": pd.DataFrame(detail), "品类推荐离线评价": pd.DataFrame(scores),
            "品类迁移规则": transition_table, "品类重点路径": furniture}


def _scenario_and_ab(rows, segments, frozen):
    trial_source = rows.loc[rows.scenario.eq("U0") & rows.split.eq("train") & rows.label.notna()]
    threshold = frozen["selected"][("U0", 90, "A")]["value_threshold"]
    sample_size = len(segments.loc[segments.scenario.eq("U0") & segments.score_type.eq("business_rule")])
    simulated = []
    for budget in (.05, .10, .20):
        k = int(np.ceil(sample_size * budget))
        for cost in (.05, .20, 1.00):
            for margin in (.08, .15, .25):
                for value in (90, 150, 220):
                    for delta in (.001, .0025, .005):
                        increment = k * delta
                        simulated.append({"scenario": "U0", "horizon_days": 90, "eligible_users": sample_size,
                                          "budget_share": budget, "contacted_users": k, "assumed_cost_brl": cost,
                                          "assumed_margin": margin, "assumed_gmv_per_incremental_customer_brl": value,
                                          "assumed_incremental_probability": delta, "expected_incremental_customers": increment,
                                          "hypothetical_incremental_gmv_brl": increment * value,
                                          "hypothetical_net_contribution_brl": increment * value * margin - k * cost,
                                          "breakeven_incremental_probability": cost / (value * margin),
                                          "simulation_only": True})
    power = NormalIndPower()
    trials = []
    # Two planned active-control comparisons in a three-arm trial; Bonferroni controls family-wise alpha.
    arm_alpha = .05 / 2
    cohorts = {"eligible_first_day_customers": trial_source, "high_first_day_gmv": trial_source.loc[trial_source.first_gmv.ge(threshold)],
               "other_known_first_day_gmv": trial_source.loc[trial_source.first_gmv.lt(threshold)]}
    for population, cohort in cohorts.items():
        baseline_values = cohort.label.astype(float)
        baseline = float(baseline_values.mean())
        for delta in (.001, .0025, .005):
            n = np.nan
            if len(cohort) and 0 < baseline < 1 - delta:
                per_arm = power.solve_power(effect_size=abs(proportion_effectsize(baseline + delta, baseline)),
                                            nobs1=None, alpha=arm_alpha, power=.80, ratio=1, alternative="two-sided")
                n = int(np.ceil(per_arm))
            trials.append({"scenario": "U0", "population": population, "design": "three_equal_arms_two_vs_control",
                           "arms": "control|popular_recommendation|training_only_category_transition", "primary_outcome": "90_day_cross_day_order_A",
                           "secondary_outcomes": "30_and_60_day_repurchase|confirmed_repeat|incremental_gmv|cost|unsubscribe|complaints",
                           "analysis": "user_randomized_intention_to_treat", "baseline_source": "U0_90_A_train",
                           "first_gmv_threshold_brl": threshold, "baseline_sample_size": len(baseline_values),
                           "baseline_events": int(baseline_values.sum()), "baseline_probability": baseline, "absolute_mde": delta,
                           "familywise_alpha": .05, "per_comparison_alpha": arm_alpha, "power": .80, "users_per_arm": n,
                           "total_randomized": 3 * n, "status": "design_only_no_intervention_data"})
    return {"营销情景模拟": pd.DataFrame(simulated), "AB测试样本量及方案": pd.DataFrame(trials)}


def prepare(data, artifact_dir, logger, verify=False):
    """Fit and save using only the 90-day training rows, before locked-test scoring."""
    path = Path(artifact_dir) / "frozen_repurchase_strategy.joblib"
    if verify:
        return joblib.load(path)
    rows = _study_rows(data)
    frozen = {"survival": _fit_survival(rows, logger), "recommendation": _fit_recommendations(rows, data)}
    joblib.dump(frozen, path, compress=3)
    return frozen


def analyze(data, frozen, model_outputs, artifact_dir, logger, verify=False, prepared=None):
    """Evaluate frozen survival, recommendation and offline operating policies."""
    rows = _study_rows(data)
    prepared = prepared if prepared is not None else prepare(data, artifact_dir, logger, verify)
    outputs = survival(rows, prepared["survival"])
    segmentation = _budget_segment(rows, frozen, model_outputs)
    outputs.update(segmentation)
    outputs.update(_recommendations(rows, data, prepared["recommendation"]))
    outputs.update(_scenario_and_ab(rows, segmentation["用户消费价值与复购倾向分层"], frozen))
    return outputs
