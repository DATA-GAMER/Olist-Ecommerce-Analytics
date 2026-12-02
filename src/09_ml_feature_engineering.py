"""Build point-in-time logistics covariates from order and confirmed event archives."""

import numpy as np
import pandas as pd


SCENARIOS = ("T0", "T1", "T2")
MIN_HISTORY = 20
DAY_NS = 86_400_000_000_000
FEATURE_EPOCH = pd.Timestamp("2016-01-01")
HISTORY_WINDOWS = {"global": (7, 30), "seller": (7, 30), "route": (90,), "category": (90,)}
ARCHIVE_ORDER_FIELDS = ("item_amount", "freight_amount", "freight_share", "item_count", "seller_count")
SNAPSHOT_NUMERIC = ("weight_g", "volume_cm3", "is_interstate", "distance_km", "promised_delivery_days")
SNAPSHOT_CATEGORICAL = ("seller_state", "primary_category_id")
OUTCOME_FIELDS = {"delivery_time", "order_status", "status_as_of", "promise_as_of", "order_complete",
                  "review_score", "low_review_flag", "review_latest_time", "actual_delivery_days",
                  "fulfillment_hours", "shipping_hours", "late_delivery_flag", "severe_delay_flag",
                  "delivery_delay_days"}


def _numbers(values):
    return pd.to_numeric(values, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)


def _clocks(values):
    return values.to_numpy(dtype="datetime64[ns]").view(np.int64)


def _keys(orders):
    keys = orders[["order_id"]].copy()
    keys["global"] = "__all__"
    keys["seller"] = orders.single_seller_id.astype("string").where(orders.seller_count.eq(1))
    seller_state = orders.seller_state.astype("string")
    customer_state = orders.customer_state.astype("string")
    valid_route = (seller_state.str.fullmatch(r"[A-Z]{2}", na=False)
                   & customer_state.str.fullmatch(r"[A-Z]{2}", na=False)
                   & orders.seller_count.eq(1))
    keys["route"] = seller_state.str.cat(customer_state, sep="→").where(valid_route)
    category = orders.primary_category_id.astype("string")
    keys["category"] = category.where(category.ne("__unknown__"))
    return keys


def _check(rows, title, actual, expected, detail):
    status = "PASS" if actual == expected else "FAIL"
    rows.append({"check": title, "actual": actual, "expected": expected, "status": status, "details": detail})
    if status != "PASS":
        raise ValueError(f"PIT feature audit failed for {title}: {actual} versus {expected}")


def _index(frame, key, timestamp):
    ordered = frame.loc[frame[key].notna() & frame[timestamp].notna()].sort_values(timestamp, kind="stable")
    return {name: ordered.iloc[positions] for name, positions in ordered.groupby(key, sort=False).indices.items()}


def _prior_activity(queries, history, key, audits):
    result = {}
    windows = HISTORY_WINDOWS[key]
    prior_name = f"{key}_prior_orders"
    result[prior_name] = np.zeros(len(queries), dtype=np.int32)
    for days in windows:
        result[f"{key}_prior_orders_{days}d"] = np.zeros(len(queries), dtype=np.int32)
    order_groups = _index(history, key, "purchase_time")
    invalid = 0
    for identity, positions in queries.groupby(key, sort=False).indices.items():
        if identity not in order_groups:
            continue
        query = queries.iloc[positions]
        query_times = _clocks(query.prediction_time)
        current_purchase = _clocks(query.purchase_time)
        purchase_times = _clocks(order_groups[identity].purchase_time)
        upper = np.searchsorted(purchase_times, query_times, side="left")
        prior = upper > 0
        invalid += np.count_nonzero(purchase_times[upper[prior] - 1] >= query_times[prior])
        own_purchase_in_past = current_purchase < query_times
        result[prior_name][positions] = upper - own_purchase_in_past
        for days in windows:
            lower = np.searchsorted(purchase_times, query_times - days * DAY_NS, side="left")
            own_purchase_in_window = own_purchase_in_past & (current_purchase >= query_times - days * DAY_NS)
            result[f"{key}_prior_orders_{days}d"][positions] = upper - lower - own_purchase_in_window
    _check(audits, f"{key}_purchase_upper_bound", int(invalid), 0,
           "Prior purchase events are strictly earlier, and the current order is removed at T1/T2.")
    return result


def _prior_outcomes(queries, history, key, audits):
    size = len(queries)
    result = {
        f"{key}_prior_deliveries_90d": np.zeros(size, dtype=np.int32),
        f"{key}_prior_evaluable_90d": np.zeros(size, dtype=np.int32),
        f"{key}_hist_late_rate": np.full(size, np.nan),
        f"{key}_hist_severe_rate": np.full(size, np.nan),
    }
    if key == "seller":
        result["seller_hist_fulfillment_p90"] = np.full(size, np.nan)
        result["seller_prior_delivered_hours_mean_90d"] = np.full(size, np.nan)
    outcome_groups = _index(history, key, "delivery_time")
    invalid = self_rows = 0
    for identity, positions in queries.groupby(key, sort=False).indices.items():
        if identity not in outcome_groups:
            continue
        observed = outcome_groups[identity]
        query = queries.iloc[positions]
        query_times = _clocks(query.prediction_time)
        event_times = _clocks(observed.delivery_time)
        upper = np.searchsorted(event_times, query_times, side="left")
        lower = np.searchsorted(event_times, query_times - 90 * DAY_NS, side="left")
        counts = upper - lower
        has_history = counts > 0
        invalid += np.count_nonzero(event_times[upper[has_history] - 1] >= query_times[has_history])
        # Clock order excludes the current order even when another order in its group has the same event second.
        self_rows += int((query.delivery_time.notna() & query.delivery_time.lt(query.prediction_time)).sum())
        evaluable = observed.late_delivery_flag.isin([0, 1]) & observed.severe_delay_flag.isin([0, 1])
        c_evaluable = np.concatenate(([0], np.cumsum(evaluable.to_numpy())))
        c_late = np.concatenate(([0], np.cumsum(observed.late_delivery_flag.where(evaluable, 0).to_numpy())))
        c_severe = np.concatenate(([0], np.cumsum(observed.severe_delay_flag.where(evaluable, 0).to_numpy())))
        known = c_evaluable[upper] - c_evaluable[lower]
        result[f"{key}_prior_deliveries_90d"][positions] = counts
        result[f"{key}_prior_evaluable_90d"][positions] = known
        sufficient = known >= MIN_HISTORY
        result[f"{key}_hist_late_rate"][positions[sufficient]] = (
            (c_late[upper[sufficient]] - c_late[lower[sufficient]]) / known[sufficient]
        )
        result[f"{key}_hist_severe_rate"][positions[sufficient]] = (
            (c_severe[upper[sufficient]] - c_severe[lower[sufficient]]) / known[sufficient]
        )
        if key == "seller":
            hours = observed.measured_delivery_hours.to_numpy()
            c_hours = np.concatenate(([0.0], np.cumsum(hours)))
            sufficient_delivery = np.flatnonzero(counts >= MIN_HISTORY)
            result["seller_prior_delivered_hours_mean_90d"][positions[sufficient_delivery]] = (
                (c_hours[upper[sufficient_delivery]] - c_hours[lower[sufficient_delivery]])
                / counts[sufficient_delivery]
            )
            # Exact linear quantile for the known-outcome window.
            result["seller_hist_fulfillment_p90"][positions[sufficient_delivery]] = [
                np.quantile(hours[lower[i]:upper[i]], 0.90) for i in sufficient_delivery
            ]
    _check(audits, f"{key}_delivery_upper_bound", int(invalid), 0,
           "Point-in-time history requires each confirmed-delivery event to precede the forecast second.")
    _check(audits, f"{key}_same_order_outcome_not_observable", self_rows, 0,
           "Current-order confirmed events are never strictly earlier than its forecast clock.")
    return result


def _independent_sample_audit(queries, history, features, audits):
    """Recompute a deterministic stratified row sample with boolean filtering."""
    chosen = []
    for scenario in SCENARIOS:
        group = queries.loc[queries.scenario.eq(scenario)]
        if not group.empty:
            chosen.extend(group.sample(min(len(group), 16), random_state=928).index.to_list())
    mismatch = 0
    by_scope = {key: history.groupby(key, sort=False).indices for key in HISTORY_WINDOWS}
    total_tests = 0
    for index in chosen:
        row = queries.loc[index]
        predicted = row.prediction_time
        computed = features.loc[index]
        for key, windows in HISTORY_WINDOWS.items():
            identity = row[key]
            past = history.iloc[by_scope[key].get(identity, [])] if pd.notna(identity) else history.iloc[:0]
            prior = past.loc[past.purchase_time.lt(predicted) & past.order_id.ne(row.order_id)]
            tests = [(f"{key}_prior_orders", len(prior))]
            for days in windows:
                tests.append((f"{key}_prior_orders_{days}d",
                              int(prior.purchase_time.ge(predicted - pd.Timedelta(days=days)).sum())))
            if key != "global":
                observed = past.loc[past.delivery_time.lt(predicted) & past.delivery_time.ge(
                    predicted - pd.Timedelta(days=90))]
                known = observed.loc[observed.late_delivery_flag.isin([0, 1])
                                     & observed.severe_delay_flag.isin([0, 1])]
                tests.extend(((f"{key}_prior_deliveries_90d",len(observed)),
                              (f"{key}_prior_evaluable_90d",len(known)),
                              (f"{key}_hist_late_rate",known.late_delivery_flag.mean()
                               if len(known) >= MIN_HISTORY else np.nan),
                              (f"{key}_hist_severe_rate",known.severe_delay_flag.mean()
                               if len(known) >= MIN_HISTORY else np.nan)))
                if key == "seller":
                    valid = len(observed) >= MIN_HISTORY
                    tests.extend((("seller_hist_fulfillment_p90",
                                   observed.measured_delivery_hours.quantile(.9) if valid else np.nan),
                                  ("seller_prior_delivered_hours_mean_90d",
                                   observed.measured_delivery_hours.mean() if valid else np.nan)))
            for field, expected in tests:
                mismatch += not np.isclose(computed[field], expected, equal_nan=True)
                total_tests += 1
    _check(audits, "independent_stratified_history_recomputation", int(mismatch), 0,
           f"{len(chosen)} order-times, {total_tests} comparisons; direct causal time filters and same-group predicates.")


def _specs():
    core_numeric = ["purchase_hour", "purchase_weekday", "purchase_month_number", "purchase_day_index",
                    *ARCHIVE_ORDER_FIELDS, "global_prior_orders_7d", "global_prior_orders_30d",
                    "seller_prior_orders", "seller_prior_orders_7d", "seller_prior_orders_30d",
                    "seller_prior_deliveries_90d", "seller_hist_fulfillment_p90",
                    "seller_prior_delivered_hours_mean_90d", "seller_is_new",
                    "seller_key_missing", "seller_delivery_sparse"]
    proxy_numeric = [*SNAPSHOT_NUMERIC, "seller_prior_evaluable_90d",
                     "seller_hist_late_rate", "seller_hist_severe_rate"]
    for key in ("route", "category"):
        proxy_numeric += [f"{key}_prior_orders_90d", f"{key}_prior_deliveries_90d",
                          f"{key}_prior_evaluable_90d", f"{key}_hist_late_rate",
                          f"{key}_hist_severe_rate", f"{key}_delivery_sparse"]
    proxy_numeric += ["route_is_new", "route_key_missing"]
    return {
        scenario: {
            "numeric": core_numeric + ([] if scenario == "T0" else ["approval_hours"])
                      + (["handling_hours"] if scenario == "T2" else []),
            "categorical": ["customer_state"],
            "proxy_numeric": list(proxy_numeric),
            "proxy_categorical": list(SNAPSHOT_CATEGORICAL),
        }
        for scenario in SCENARIOS
    }


def _dictionary(features, design):
    rows = []
    stage_class = {"approval_hours": "B", "handling_hours": "C"}
    scenario_rows = {scenario:features.loc[features.scenario.eq(scenario)] for scenario in SCENARIOS}
    source = {
        "item_amount": "fact_order_items.price via fact_order_fulfillment",
        "freight_amount": "fact_order_items.freight_value via fact_order_fulfillment",
        "freight_share": "freight_amount / (item_amount + freight_amount)",
        "item_count": "fact_order_items distinct detail rows at order grain",
        "seller_count": "fact_order_items distinct sellers at order grain",
        "customer_state": "fact_orders.customer_state via order address archive",
        "seller_state": "dim_sellers current snapshot",
        "primary_category_id": "fact_order_items and current category/product dimensions",
        "weight_g": "dim_products current snapshot and order item quantities",
        "volume_cm3": "dim_products current snapshot and order item quantities",
        "is_interstate": "stage 08 single-seller route from states",
        "distance_km": "stage 08 Haversine postal/state centroids",
        "promised_delivery_days": "fact_orders.estimated_delivery_time (unversioned)",
        "approval_hours": "approved_time − purchase_time",
        "handling_hours": "carrier_time − approved_time",
    }
    for field in features.columns.difference(["scenario","order_id","prediction_time"], sort=False):
        modes = {
            scenario: ("core" if field in metadata["numeric"] + metadata["categorical"] else
                       "snapshot_sensitivity" if field in metadata["proxy_numeric"] + metadata["proxy_categorical"] else
                       "metadata_only")
            for scenario, metadata in design.items()
        }
        forecast_group = stage_class.get(field, "E" if any(field.startswith(prefix + "_") for prefix in HISTORY_WINDOWS)
                                         else "A")
        if field in source:
            basis = source[field]
        elif field.startswith("purchase_"):
            basis = "fact_orders.purchase_time (archived order event)"
        else:
            basis = "Prior order events from the stage 08 lifecycle scope"
        if "snapshot_sensitivity" in modes.values():
            evidence = "Snapshot has no per-order version history. Restricted to a retrospective sensitivity model."
        elif forecast_group in ("B", "C"):
            evidence = "Measured only after the source event, with ordering and current-label visibility checked."
        elif forecast_group == "E":
            evidence = ("Strictly earlier events. 90d windows are based on event time, not future final status. "
                        "P90 and means are NULL below 20 confirmed deliveries. Fit any imputation on training only.")
            if field.startswith("seller_"):
                evidence += " Merchant linkage uses archived item seller assignments with no revision history."
        elif field in ARCHIVE_ORDER_FIELDS or field == "customer_state":
            evidence = ("Retained order archive fields treated as checkout snapshot proxy. Transaction and address version "
                        "history is absent. Online ingestion availability needs verification.")
        else:
            evidence = "Derived from purchase time already present at forecast."
        row = {"feature": field, "stage08_class": forecast_group, "source": basis,
               "availability": evidence, "leakage_risk": ("snapshot_sensitive" if "snapshot_sensitivity" in modes.values()
               else "archive_provenance_unverified" if (field in ARCHIVE_ORDER_FIELDS or field == "customer_state"
                                                         or field.startswith("seller_"))
               else "strict_event_time_checked"), "dtype": str(features[field].dtype)}
        for scenario, mode in modes.items():
            sliced = scenario_rows[scenario][field]
            row[scenario] = mode
            row[f"{scenario}_eligible_clocks"] = len(sliced)
            row[f"{scenario}_missing_n"] = int(sliced.isna().sum())
            row[f"{scenario}_missing_rate"] = float(sliced.isna().mean())
        rows.append(row)
    for field in sorted(OUTCOME_FIELDS):
        rows.append({"feature": field, "stage08_class": "D", "source": "stage 08 lifecycle or order outcomes",
                     "availability": "Excluded by feature allowlist. Used only for labels or strictly past history if relevant.",
                     "leakage_risk": "target_or_post_outcome", "dtype": "",
                     **{scenario:"forbidden" for scenario in SCENARIOS}})
    for field in ("order_id", "prediction_time", "scenario"):
        rows.append({"feature": field, "stage08_class": "metadata", "source": "forecast key",
                     "availability": "Used to join tables or choose a model. Excluded from the predictor matrix.",
                     "leakage_risk": "join_metadata", "dtype": str(features[field].dtype),
                     **{scenario:"metadata_only" for scenario in SCENARIOS}})
    for field, timing, basis, explanation in [
        ("purchase_time","A","fact_orders.purchase_time","Used to derive calendar features."),
        ("approved_time","B","fact_orders.approved_time","Used to anchor T1 and compute past approval duration."),
        ("carrier_time","C","fact_orders.carrier_time","Used to anchor T2 and compute past preparation duration."),
        ("customer_unique_id","A","fact_orders.customer_unique_id","Direct buyer identifier omitted."),
        ("single_seller_id","A","fact_order_items.seller_id","Private join key for historical seller aggregates."),
        ("estimated_delivery_time","A","fact_orders.estimated_delivery_time",
         "Archived unversioned quote is used to construct the target and the sensitivity-only promise duration."),
    ]:
        rows.append({"feature":field, "stage08_class":timing, "source":basis,
                     "availability":explanation, "leakage_risk":"excluded_raw_field",
                     "dtype":"", **{scenario:"metadata_only" for scenario in SCENARIOS}})
    return pd.DataFrame(rows)


def build_features(orders, manifest):
    """Return forecast features, their dictionary, audit results and per-scenario allowlists."""
    audits = []
    clock_cols = {"T0":"purchase_time","T1":"approved_time","T2":"carrier_time"}
    columns = ["order_id", *clock_cols.values(), "delivery_time", "late_delivery_flag", "severe_delay_flag",
               *ARCHIVE_ORDER_FIELDS, "single_seller_id", "customer_state", *SNAPSHOT_NUMERIC, *SNAPSHOT_CATEGORICAL]
    source = orders[columns].copy()
    for field in (*clock_cols.values(), "delivery_time"):
        source[field] = pd.to_datetime(source[field])
    for field in ("late_delivery_flag", "severe_delay_flag", *ARCHIVE_ORDER_FIELDS, *SNAPSHOT_NUMERIC):
        source[field] = _numbers(source[field])
    _check(audits, "unique_order_archives", int(source.order_id.duplicated().sum()), 0,
           "One archived lifecycle order per key.")
    source = source.merge(_keys(source), on="order_id", validate="one_to_one")
    source["delivery_time"] = source.delivery_time.where(source.delivery_time.ge(source.purchase_time))
    source["measured_delivery_hours"] = (source.delivery_time - source.purchase_time).dt.total_seconds() / 3600
    selected = manifest.loc[manifest.prediction_time.notna(), ["scenario","order_id","prediction_time"]]
    queries = selected.merge(source, on="order_id", how="left", validate="many_to_one").reset_index(drop=True)
    queries["prediction_time"] = pd.to_datetime(queries.prediction_time)
    _check(audits, "unique_forecast_keys", int(queries.duplicated(["order_id","scenario"]).sum()), 0,
           "At most one forecast timestamp per order and scenario.")
    _check(audits, "unattributed_forecast_scenarios", int((~queries.scenario.isin(SCENARIOS)).sum()), 0,
           "The manifest uses only T0, T1 and T2 scenario codes.")
    for scenario, clock in clock_cols.items():
        sub = queries.loc[queries.scenario.eq(scenario)]
        _check(audits, f"{scenario}_forecast_clock_current_event",
               int((~sub.prediction_time.eq(sub[clock])).sum()), 0, f"Forecast anchored to {clock}.")
    _check(audits, "prediction_before_observable_target",
           int((queries.delivery_time.notna() & queries.prediction_time.ge(queries.delivery_time)).sum()), 0,
           "Any observable actual signature must be strictly after the forecast.")
    approval = queries.scenario.isin(["T1","T2"])
    handling = queries.scenario.eq("T2")
    approved_hours = (queries.approved_time - queries.purchase_time).dt.total_seconds() / 3600
    handling_hours = (queries.carrier_time - queries.approved_time).dt.total_seconds() / 3600
    _check(audits, "negative_missing_observed_stage",
           int((approval & ~approved_hours.ge(0)).sum() + (handling & ~handling_hours.ge(0)).sum()), 0,
           "Completed stage durations require valid chronological endpoint pairs.")
    features = queries[["scenario","order_id","prediction_time",*ARCHIVE_ORDER_FIELDS,
                        "customer_state", *SNAPSHOT_NUMERIC, *SNAPSHOT_CATEGORICAL]].copy()
    for field in ("customer_state", *SNAPSHOT_CATEGORICAL):
        features[field] = features[field].astype(object).where(features[field].notna(), np.nan)
    purchase = queries.purchase_time
    features["purchase_hour"] = purchase.dt.hour.astype("int8")
    features["purchase_weekday"] = purchase.dt.dayofweek.astype("int8")
    features["purchase_month_number"] = purchase.dt.month.astype("int8")
    features["purchase_day_index"] = (purchase.dt.normalize() - FEATURE_EPOCH).dt.days.astype("int16")
    features["approval_hours"] = approved_hours.where(approval)
    features["handling_hours"] = handling_hours.where(handling)
    histories = {}
    for key in HISTORY_WINDOWS:
        histories.update(_prior_activity(queries, source, key, audits))
        if key != "global":
            histories.update(_prior_outcomes(queries, source, key, audits))
    features = features.join(pd.DataFrame(histories))
    for key in ("seller", "route"):
        missing = queries[key].isna()
        features[f"{key}_key_missing"] = missing.astype("int8")
        features[f"{key}_is_new"] = (~missing & features[f"{key}_prior_orders"].eq(0)).astype("int8")
    for key in ("seller", "route", "category"):
        features[f"{key}_delivery_sparse"] = features[f"{key}_prior_deliveries_90d"].lt(MIN_HISTORY).astype("int8")
    design = _specs()
    for scenario, spec in design.items():
        allowed = spec["numeric"] + spec["categorical"] + spec["proxy_numeric"] + spec["proxy_categorical"]
        _check(audits, f"{scenario}_allowlist_feature_contract", len(set(allowed) - set(features)), 0,
               "Every allowlisted model column exists in the generated feature table.")
        _check(audits, f"{scenario}_allowlist_outcome_fields", len(set(allowed) & OUTCOME_FIELDS), 0,
               "No order-level outcome fields in model matrices.")
    _check(audits, "outcome_fields_outside_feature_table", len(OUTCOME_FIELDS & set(features)), 0,
           "Per-order target and post-forecast values are written by the dataset builder separately.")
    _check(audits, "future_stage_features_are_null",
           int(features.loc[features.scenario.eq("T0"),"approval_hours"].notna().sum()
               + features.loc[features.scenario.ne("T2"),"handling_hours"].notna().sum()), 0,
           "T0 contains neither realized stage duration; T1 does not know carrier handling.")
    _independent_sample_audit(queries, source, features, audits)
    return features, _dictionary(features, design), pd.DataFrame(audits), design
