"""Seller activity, growth and concentration for the Olist phase 07 cutoff."""

from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd


CUTOFF = pd.Timestamp("2018-07-31")
CUTOFF_MONTH = CUTOFF.strftime("%Y-%m")
MAIN = "main_20180731"
STRICT = "confirmed_20180731"

STATE_LABELS = {
    "first": "首次观测成交",
    "resumed": "恢复成交",
    "continuous_growth": "持续成交且增长",
    "continuous_decline": "持续成交且下降",
    "continuous_flat": "持续成交且持平",
    "stopped": "当月停止成交",
    "inactive": "持续无成交",
}
MONTHLY_MEASURES = [
    "gmv_cents", "order_count", "buyer_count", "item_count", "unique_products", "unique_categories",
]
DECOMPOSITION = {
    "first": "first_contribution_cents",
    "resumed": "resumed_contribution_cents",
    "continuous_growth": "continuing_growth_cents",
    "continuous_decline": "continuing_decline_cents",
    "stopped": "stopped_contribution_cents",
}


def _coverage_calendar(months):
    calendar = months[["month", "coverage_status"]].rename(columns={"month": "purchase_month"}).copy()
    calendar["purchase_month"] = calendar["purchase_month"].astype(str)
    calendar = (calendar[calendar["purchase_month"].le(CUTOFF_MONTH)]
                .sort_values("purchase_month", ignore_index=True))
    if calendar.empty or calendar["coverage_status"].isna().any():
        raise ValueError("Seller analysis requires a labeled calendar through the cutoff")
    periods = pd.period_range(calendar["purchase_month"].iat[0], CUTOFF_MONTH, freq="M")
    if calendar["purchase_month"].tolist() != periods.astype(str).tolist():
        raise ValueError("Seller analysis requires one calendar row per consecutive month")
    calendar["prior_coverage_status"] = calendar["coverage_status"].shift()
    calendar["previous_purchase_month"] = calendar["purchase_month"].shift()
    calendar["comparison_eligible"] = (
        calendar["coverage_status"].eq("complete") & calendar["prior_coverage_status"].eq("complete")
    )
    return calendar


def _seller_months(items, calendar):
    observed = items.groupby(["seller_id", "purchase_month"], as_index=False, sort=False).agg(
        gmv_cents=("gmv_cents", "sum"),
        order_count=("order_id", "nunique"),
        buyer_count=("customer_unique_id", "nunique"),
        item_count=("product_id", "size"),
        unique_products=("product_id", "nunique"),
        unique_categories=("category_id", "nunique"),
    )
    observed[MONTHLY_MEASURES] = observed[MONTHLY_MEASURES].astype("Int64")
    first = (observed.groupby("seller_id", as_index=False)["purchase_month"].min()
             .rename(columns={"purchase_month": "first_trade_month"}))
    panel = first.merge(calendar, how="cross")
    panel = panel[panel["purchase_month"].ge(panel["first_trade_month"])]
    panel = (panel.merge(observed, on=["seller_id", "purchase_month"], how="left", validate="one_to_one")
             .sort_values(["seller_id", "purchase_month"], ignore_index=True))
    panel[MONTHLY_MEASURES] = panel[MONTHLY_MEASURES].fillna(0).astype("int64")
    panel["active_seller"] = panel["order_count"].gt(0)
    panel["prior_gmv_cents"] = panel["gmv_cents"].astype("Int64").groupby(panel["seller_id"]).shift()
    panel["prior_active"] = panel.groupby("seller_id")["active_seller"].shift(fill_value=False)
    prior_positive = panel["prior_gmv_cents"].gt(0).fillna(False)
    moment_comparable = panel["comparison_eligible"] & prior_positive
    panel["gmv_mom_pct"] = (
        (panel["gmv_cents"] - panel["prior_gmv_cents"])
        .divide(panel["prior_gmv_cents"].where(moment_comparable))
        .mul(100)
    )

    # The platform delta may have a first seller contribution, but that seller's prior row stays undefined.
    panel["_observed_delta"] = panel["gmv_cents"] - panel["prior_gmv_cents"].fillna(0)
    active = panel["active_seller"]
    prior_active = panel["prior_active"]
    delta = panel["_observed_delta"]
    panel["activity_state"] = np.select(
        [
            panel["purchase_month"].eq(panel["first_trade_month"]),
            active & ~prior_active,
            active & prior_active & delta.gt(0),
            active & prior_active & delta.lt(0),
            active & prior_active & delta.eq(0),
            ~active & prior_active,
        ],
        ["first", "resumed", "continuous_growth", "continuous_decline", "continuous_flat", "stopped"],
        default="inactive",
    )
    panel["activity_state_label"] = panel["activity_state"].map(STATE_LABELS)
    panel["activity_state_coverage_ok"] = (
        panel["comparison_eligible"]
        | (panel["activity_state"].eq("first") & panel["coverage_status"].eq("complete"))
    )
    return panel


def _decompose(panel, calendar):
    platform = calendar.copy()
    totals = panel.groupby("purchase_month")["gmv_cents"].sum().astype("Int64")
    platform["observed_gmv_cents"] = platform["purchase_month"].map(totals).fillna(0).astype("int64")
    platform["observed_prior_gmv_cents"] = platform["observed_gmv_cents"].astype("Int64").shift()
    platform["actual_delta_cents"] = (
        (platform["observed_gmv_cents"] - platform["observed_prior_gmv_cents"])
        .where(platform["comparison_eligible"])
    )
    contributions = panel.groupby(["purchase_month", "activity_state"])["_observed_delta"].sum()
    for state, column in DECOMPOSITION.items():
        if state in contributions.index.get_level_values("activity_state"):
            values = platform["purchase_month"].map(contributions.xs(state, level="activity_state").astype("Int64"))
        else:
            values = pd.Series(0, index=platform.index)
        platform[column] = values.fillna(0).astype("Int64").where(platform["comparison_eligible"])
    platform["component_delta_cents"] = (
        platform[list(DECOMPOSITION.values())].sum(axis=1).astype("Int64")
        .where(platform["comparison_eligible"])
    )
    platform["reconciliation_delta_cents"] = platform["component_delta_cents"] - platform["actual_delta_cents"]
    return platform


def _monthly_activity(panel, calendar):
    state_counts = pd.crosstab(panel["purchase_month"], panel["activity_state"])
    state_counts = state_counts.reindex(
        index=calendar["purchase_month"],
        columns=list(STATE_LABELS),
        fill_value=0,
    ).rename(columns=lambda state: f"{state}_sellers")
    activity = calendar.set_index("purchase_month").join(state_counts).reset_index()
    activity["active_sellers"] = activity[[f"{state}_sellers" for state in list(STATE_LABELS)[:5]]].sum(axis=1)
    activity["continuously_active_sellers"] = activity[
        [f"continuous_{change}_sellers" for change in ("growth", "decline", "flat")]
    ].sum(axis=1)
    return activity


def _seller_cohorts(panel, calendar):
    sizes = (panel[panel["activity_state"].eq("first")].groupby("first_trade_month").size()
             .rename("cohort_sellers").rename_axis("cohort_month").reset_index())
    offsets = pd.DataFrame({"month_offset": np.arange(13)})
    grid = sizes.merge(offsets, how="cross")
    grid["observation_month"] = (
        pd.PeriodIndex(grid["cohort_month"], freq="M") + grid["month_offset"].to_numpy()
    ).astype(str)
    calendar_coverage = calendar.set_index("purchase_month")["coverage_status"]
    grid["coverage_status"] = grid["observation_month"].map(calendar_coverage).fillna("after_cutoff")
    grid["complete_calendar_month"] = grid["coverage_status"].eq("complete")
    grid["complete_observation"] = grid["month_offset"].eq(0) | grid["complete_calendar_month"]
    grid["observation_status"] = np.select(
        [grid["month_offset"].eq(0), grid["complete_calendar_month"], grid["coverage_status"].eq("after_cutoff")],
        ["observed_cohort_baseline", "complete_month", "post_cutoff"],
        default="incomplete_source_month",
    )
    active = (panel[panel["active_seller"]].groupby(["first_trade_month", "purchase_month"]).size()
              .rename("observed_sellers"))
    tuples = pd.MultiIndex.from_frame(grid[["cohort_month", "observation_month"]])
    grid["active_sellers"] = (
        pd.Series(active.reindex(tuples, fill_value=0).to_numpy(), index=grid.index)
        .astype("Int64").where(grid["complete_observation"])
    )
    grid["active_rate_pct"] = grid["active_sellers"].divide(grid["cohort_sellers"]).mul(100)
    return grid.sort_values(["cohort_month", "month_offset"], ignore_index=True)


def _weighted_cohort_rates(cohort):
    mature = cohort[cohort["complete_observation"]]
    weighted = mature.groupby("month_offset", as_index=False).agg(
        eligible_cohorts=("cohort_month", "size"),
        eligible_cohort_months=("cohort_month", ", ".join),
        eligible_sellers=("cohort_sellers", "sum"),
        active_sellers=("active_sellers", "sum"),
    )
    weighted = pd.DataFrame({"month_offset": np.arange(13)}).merge(
        weighted, on="month_offset", how="left", validate="one_to_one"
    )
    weighted["weighted_active_rate_pct"] = weighted["active_sellers"].divide(weighted["eligible_sellers"]).mul(100)
    return weighted


def _active_streak(values):
    best = current = 0
    for active in values:
        current = current + 1 if active else 0
        best = max(best, current)
    return best, current


def _growth_profile(items, panel, calendar, sellers, snapshot):
    totals = items.groupby("seller_id", sort=False).agg(
        first_trade_date=("purchase_date", "min"),
        last_trade_date=("purchase_date", "max"),
        total_gmv_cents=("gmv_cents", "sum"),
        total_orders=("order_id", "nunique"),
        total_buyers=("customer_unique_id", "nunique"),
        total_items=("product_id", "size"),
    )
    total_columns = ["total_gmv_cents", "total_orders", "total_buyers", "total_items"]
    totals[total_columns] = totals[total_columns].astype("Int64")
    calendar_complete = calendar.loc[calendar["coverage_status"].eq("complete"), "purchase_month"]
    last_complete = calendar_complete.max()
    eligible = panel["coverage_status"].eq("complete")
    history = panel.assign(
        _eligible=eligible, _active_complete=eligible & panel["active_seller"],
        _active_last_3=panel["active_seller"] & panel["purchase_month"].isin(calendar_complete.tail(3)),
    )
    activity = history.groupby("seller_id", sort=False).agg(
        active_months=("active_seller", "sum"),
        eligible_months=("_eligible", "sum"),
        active_complete_months=("_active_complete", "sum"),
        last_3_complete_months_active=("_active_last_3", "sum"),
    )
    streak_values = [(seller, *_active_streak(group["active_seller"]))
                     for seller, group in panel.groupby("seller_id", sort=False)]
    streak = pd.DataFrame(streak_values, columns=["seller_id", "longest_active_streak", "current_active_streak"])
    state = panel.loc[panel["purchase_month"].eq(last_complete), ["seller_id", "activity_state"]].rename(
        columns={"activity_state": "last_completed_month_state"}
    )
    growth = (sellers[["seller_id"]].merge(totals, on="seller_id", how="left", validate="one_to_one")
              .merge(activity, on="seller_id", how="left", validate="one_to_one")
              .merge(streak, on="seller_id", how="left", validate="one_to_one")
              .merge(state, on="seller_id", how="left", validate="one_to_one"))
    growth.insert(0, "snapshot_id", snapshot)
    growth["observation_days"] = (CUTOFF - growth["first_trade_date"]).dt.days.astype("Int64")
    growth["days_since_last_trade"] = (CUTOFF - growth["last_trade_date"]).dt.days.astype("Int64")
    growth["trade_span_days"] = (growth["last_trade_date"] - growth["first_trade_date"]).dt.days.astype("Int64")
    growth["monthly_continuity_pct"] = (
        growth["active_complete_months"].divide(growth["eligible_months"].where(growth["eligible_months"].gt(0)))
        .mul(100)
    )
    present = growth["first_trade_date"].notna()
    growth["has_observed_trade"] = present
    recent_start = CUTOFF - pd.Timedelta(days=89)
    prior_end = recent_start - pd.Timedelta(days=1)
    prior_start = prior_end - pd.Timedelta(days=89)
    slices = [(f"last_{days}d", CUTOFF-pd.Timedelta(days=days-1), CUTOFF) for days in (30, 60, 90)]
    slices.append(("prior_90d", prior_start, prior_end))
    for label, start, end in slices:
        selected = items[items["purchase_date"].between(start, end)]
        amounts = selected.groupby("seller_id").agg(
            **{f"{label}_gmv_cents": ("gmv_cents", "sum"), f"{label}_orders": ("order_id", "nunique")}
        ).astype("Int64")
        growth = growth.merge(amounts, on="seller_id", how="left", validate="one_to_one")

    window_status = calendar.set_index("purchase_month")["coverage_status"]
    window_months = pd.period_range(prior_start, CUTOFF, freq="M").astype(str)
    observed_through_prior = growth["first_trade_date"].le(prior_start)
    growth["both_90d_windows_complete"] = window_status.reindex(window_months).eq("complete").all()
    growth["seller_observed_before_prior_start"] = observed_through_prior
    growth["comparison_90d_eligible"] = (
        observed_through_prior & growth["both_90d_windows_complete"]
        & growth["prior_90d_gmv_cents"].gt(0).fillna(False)
    )
    growth["growth_90d_pct"] = (
        (growth["last_90d_gmv_cents"].fillna(0) - growth["prior_90d_gmv_cents"])
        .divide(growth["prior_90d_gmv_cents"].where(growth["comparison_90d_eligible"])).mul(100)
    )
    eligible_orders = (
        observed_through_prior & growth["both_90d_windows_complete"] & growth["prior_90d_orders"].gt(0).fillna(False)
    )
    growth["orders_growth_90d_pct"] = (
        (growth["last_90d_orders"].fillna(0) - growth["prior_90d_orders"])
        .divide(growth["prior_90d_orders"].where(eligible_orders)).mul(100)
    )
    growth["observed_growth_90d_pct"] = (
        (growth["last_90d_gmv_cents"].fillna(0) - growth["prior_90d_gmv_cents"])
        .divide(growth["prior_90d_gmv_cents"].where(growth["prior_90d_gmv_cents"].gt(0))).mul(100)
    )
    growth["last_90d_start"] = recent_start
    growth["last_90d_end"] = CUTOFF
    growth["prior_90d_start"] = prior_start
    growth["prior_90d_end"] = prior_end
    integer_totals = [
        *total_columns, "active_months", "eligible_months",
        "active_complete_months", "last_3_complete_months_active", "longest_active_streak", "current_active_streak",
        *[f"{label}_{metric}" for label, _, _ in slices for metric in ("gmv_cents", "orders")],
    ]
    growth[integer_totals] = growth[integer_totals].fillna(0).astype("int64")
    return growth.sort_values("seller_id", ignore_index=True)


def _concentration_values(seller_gmv):
    amounts = np.sort(np.asarray(seller_gmv, dtype="int64"))
    count = len(amounts)
    total = int(amounts.sum())
    values = {
        "seller_count": count, "gmv_cents": total, "hhi": None, "effective_sellers": None,
        "gini": None, "pareto_80_seller_count": None, "pareto_80_seller_share_pct": None,
        **{f"cr{rank}_pct": None for rank in (5, 10, 20, 50)},
        **{f"top_{pct}pct_share_pct": None for pct in (1, 5, 10, 20)},
    }
    if total <= 0:
        return values
    shares = amounts.astype("float64") / total
    hhi = float(np.dot(shares, shares))
    weighted = sum(rank * int(amount) for rank, amount in enumerate(amounts, start=1))
    descending = amounts[::-1]
    n_80 = int(np.searchsorted(descending.cumsum(), (4 * total + 4) // 5)) + 1
    values.update(
        hhi=hhi,
        effective_sellers=1 / hhi,
        gini=(2 * weighted - (count + 1) * total) / (count * total),
        pareto_80_seller_count=n_80,
        pareto_80_seller_share_pct=100 * n_80 / count,
    )
    for rank in (5, 10, 20, 50):
        values[f"cr{rank}_pct"] = 100 * int(descending[:rank].sum()) / total
    for percent in (1, 5, 10, 20):
        count_at_percent = (count * percent + 99) // 100
        values[f"top_{percent}pct_share_pct"] = 100 * int(descending[:count_at_percent].sum()) / total
    return values


def _overall_concentration(growth):
    sold = growth[growth["total_orders"].gt(0)].sort_values(
        ["total_gmv_cents", "seller_id"], ascending=[False, True], ignore_index=True
    )
    ranking = sold[["seller_id", "total_gmv_cents", "total_orders", "total_buyers"]].head(50).copy()
    ranking.rename(columns={"total_gmv_cents": "gmv_cents"}, inplace=True)
    ranking.insert(0, "seller_rank", np.arange(1, len(ranking) + 1))
    total = int(sold["total_gmv_cents"].sum())
    ranking["gmv_share_pct"] = ranking["gmv_cents"].divide(total).mul(100) if total else np.nan
    ranking["cumulative_gmv_pct"] = ranking["gmv_share_pct"].cumsum()
    scopes = {"active": sold["total_gmv_cents"], "all_dimension": growth["total_gmv_cents"]}
    summaries = []
    curves = []
    for name, amounts in scopes.items():
        summaries.append({"seller_scope": name, **_concentration_values(amounts)})
        ordered = np.sort(amounts.to_numpy(dtype="int64"))
        count = len(ordered)
        total = int(ordered.sum())
        if not total:
            continue
        ranks = np.arange(count + 1)
        for curve_name, values in (("lorenz", ordered), ("pareto", ordered[::-1])):
            cumulative = np.concatenate(([0], values.cumsum()))
            curves.append(pd.DataFrame({
                "seller_scope": name,
                "curve_type": curve_name,
                "seller_count": ranks,
                "seller_share_pct": 100 * ranks / count,
                "cumulative_gmv_cents": cumulative,
                "cumulative_gmv_pct": 100 * cumulative / total,
            }))
    fields = ["seller_scope", "curve_type", "seller_count", "seller_share_pct", "cumulative_gmv_cents", "cumulative_gmv_pct"]
    curve_data = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame(columns=fields)
    return pd.DataFrame(summaries), ranking, curve_data


def _monthly_concentration(panel, calendar, dimension_count):
    sale_by_month = {
        month: group["gmv_cents"].to_numpy()
        for month, group in panel.loc[panel["active_seller"]].groupby("purchase_month")
    }
    rows = []
    for row in calendar.itertuples(index=False):
        observed = sale_by_month.get(row.purchase_month, np.empty(0, dtype="int64"))
        all_dimension = np.pad(observed, (0, dimension_count - len(observed)))
        all_metrics = _concentration_values(all_dimension)
        rows.append({
            "purchase_month": row.purchase_month,
            "coverage_status": row.coverage_status,
            "active_sellers": len(observed),
            "all_dimension_sellers": dimension_count,
            "all_dimension_gini": all_metrics["gini"],
            **_concentration_values(observed),
        })
    return pd.DataFrame(rows).drop(columns="seller_count")


def _growth_quality(items, panel, cohort, growth, strict_growth, decomposition, concentration):
    checks = []

    def add(name, actual, expected=0):
        actual = int(actual)
        expected = int(expected)
        checks.append({
            "check_name": name,
            "actual_value": actual,
            "expected_value": expected,
            "check_status": "PASS" if actual == expected else "FAIL",
        })

    add("seller_month_unique_keys", panel.duplicated(["seller_id", "purchase_month"]).sum())
    add("seller_month_before_first_observed", panel["purchase_month"].lt(panel["first_trade_month"]).sum())
    add("seller_month_no_future", panel["purchase_month"].gt(CUTOFF_MONTH).sum())
    add("seller_month_undefined_first_period_base",
        panel.loc[panel["activity_state"].eq("first"),"prior_gmv_cents"].notna().sum())
    observed_span = ((pd.Period(CUTOFF_MONTH, freq="M").ordinal
                      - pd.PeriodIndex(panel["first_trade_month"].drop_duplicates(), freq="M").asi8) + 1)
    seller_first_counts = panel.loc[panel["activity_state"].eq("first"), "first_trade_month"].value_counts().sort_index()
    spans = pd.Series(observed_span, index=panel["first_trade_month"].drop_duplicates())
    expected_rows = int(seller_first_counts.multiply(spans).sum())
    add("seller_month_complete_post_first_panel", len(panel), expected_rows)
    add("seller_month_gmv_cents_balanced", panel["gmv_cents"].sum(), items["gmv_cents"].sum())
    add("seller_growth_total_gmv_cents", growth["total_gmv_cents"].sum(), items["gmv_cents"].sum())
    strict_items = items[items["strict_eligible"]]
    add("seller_confirmed_growth_total_gmv_cents", strict_growth["total_gmv_cents"].sum(), strict_items["gmv_cents"].sum())
    add("seller_decomposition_comparable_gmv_unbalanced",
        decomposition["reconciliation_delta_cents"].fillna(0).ne(0).sum())
    add("seller_decomposition_noncomparable_value_present",
        decomposition.loc[~decomposition["comparison_eligible"],
                          ["actual_delta_cents", *DECOMPOSITION.values()]].notna().sum().sum())
    add("seller_cohort_unique_keys", cohort.duplicated(["cohort_month", "month_offset"]).sum())
    add("seller_cohort_immature_values_present",
        cohort.loc[~cohort["complete_observation"], ["active_sellers", "active_rate_pct"]].notna().sum().sum())
    add("seller_cohort_active_exceeds_population", cohort["active_sellers"].gt(cohort["cohort_sellers"]).sum())
    add("seller_cohort_m0_non100", cohort.loc[cohort["month_offset"].eq(0), "active_rate_pct"].ne(100).sum())
    add("seller_concentration_gini_or_hhi_outside_0_1",
        sum(int((values.dropna().lt(0) | values.dropna().gt(1)).sum()) for values in
            (concentration["hhi"], concentration["gini"])))
    recent_interval = (growth["last_90d_end"] - growth["last_90d_start"]).dt.days
    prior_interval = (growth["prior_90d_end"] - growth["prior_90d_start"]).dt.days
    gap = (growth["last_90d_start"] - growth["prior_90d_end"]).dt.days
    add("seller_growth_90d_windows_invalid", (recent_interval.ne(89) | prior_interval.ne(89) | gap.ne(1)).sum())
    for frame, name in ((growth, "main"), (strict_growth, "confirmed")):
        add(f"seller_{name}_growth_pct_on_ineligible_base",
            (frame["growth_90d_pct"].notna() & ~frame["comparison_90d_eligible"]).sum())
        rates = frame["growth_90d_pct"].to_numpy(dtype="float64", na_value=np.nan)
        add(f"seller_{name}_growth_pct_infinite", np.isinf(rates).sum())
    return pd.DataFrame(checks)


def _write_frame(frame, destination):
    monetary = {
        name.removesuffix("_cents") + "_brl":
            frame[name].map(lambda cents: Decimal(int(cents)).scaleb(-2) if pd.notna(cents) else None)
        for name in frame.columns if name.endswith("_cents")
    }
    frame.assign(**monetary).to_csv(destination, index=False, encoding="utf-8-sig", float_format="%.8f")


def analyze_growth(items, months, sellers, output_dir):
    """Return seller topic DataFrames after validating and exporting the phase 07 calculations.

    The caller provides only main-cutoff eventual-delivered items. Strict flags select orders
    confirmed delivered by that same cutoff. All monetary calculations take integer BRL cents.
    """
    calendar = _coverage_calendar(months)
    source = items.copy()
    source["purchase_date"] = pd.to_datetime(source["purchase_date"])
    source["purchase_month"] = source["purchase_month"].astype(str)
    if not source["strict_eligible"].isin((False, True)).all():
        raise ValueError("Seller growth requires an explicit Boolean eligibility flag for every order item")
    source["strict_eligible"] = source["strict_eligible"].astype(bool)
    if source["purchase_date"].isna().any() or source["purchase_date"].gt(CUTOFF).any():
        raise ValueError("Seller growth item date is outside the main eligible analysis window")
    if source["purchase_date"].dt.strftime("%Y-%m").ne(source["purchase_month"]).any():
        raise ValueError("Seller growth purchase month does not match its order date")
    if source["gmv_cents"].isna().any() or source["gmv_cents"].lt(0).any():
        raise ValueError("Seller growth requires known nonnegative item GMV from the accepted upstream table")
    if not pd.api.types.is_integer_dtype(source["gmv_cents"]):
        raise ValueError("Seller growth expects exact integer GMV cents")
    if sellers["seller_id"].isna().any() or sellers["seller_id"].duplicated().any():
        raise ValueError("Seller growth requires an unduplicated seller dimension")
    if not source["seller_id"].isin(sellers["seller_id"]).all():
        raise ValueError("Seller growth input contains an item with an unrecognized seller")

    monthly = _seller_months(source, calendar)
    strict = source[source["strict_eligible"]]
    strict_monthly = _seller_months(strict, calendar)
    growth = _growth_profile(source, monthly, calendar, sellers, MAIN)
    strict_growth = _growth_profile(strict, strict_monthly, calendar, sellers, STRICT)
    concentration, ranking, curves = _overall_concentration(growth)
    monthly_concentration = _monthly_concentration(monthly, calendar, len(sellers))
    decomposition = _decompose(monthly, calendar)
    activity = _monthly_activity(monthly, calendar)
    cohort = _seller_cohorts(monthly, calendar)
    strict_cohort = _seller_cohorts(strict_monthly, calendar)
    weighted = _weighted_cohort_rates(cohort)
    activity_distribution = (
        growth[growth["has_observed_trade"]].groupby("active_months", as_index=False)
        .agg(seller_count=("seller_id", "size"), gmv_cents=("total_gmv_cents", "sum"))
    )
    activity_distribution["seller_share_pct"] = (
        activity_distribution["seller_count"].divide(int(growth["has_observed_trade"].sum())).mul(100)
    )
    quality = _growth_quality(source, monthly, cohort, growth, strict_growth, decomposition, concentration)
    issues = quality.loc[quality["check_status"] != "PASS", "check_name"].tolist()
    if issues:
        raise ValueError("Seller growth reconciliation failed: " + ", ".join(issues))
    monthly = monthly.drop(columns="_observed_delta")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, frame in {
        "商家月度经营面板.csv": monthly,
        "商家GMV排名.csv": ranking,
        "商家集中度汇总.csv": concentration,
        "月度集中度.csv": monthly_concentration,
        "商家集中度曲线.csv": curves,
        "商家成长性.csv": pd.concat([growth, strict_growth], ignore_index=True),
        "GMV增长贡献拆解.csv": decomposition,
        "商家月度活跃状态.csv": activity,
        "商家同期群活跃率.csv": cohort,
        "商家同期群加权活跃率.csv": weighted,
        "商家活跃月份分布.csv": activity_distribution,
    }.items():
        _write_frame(frame, output_dir / filename)
    return {
        "monthly": monthly, "strict_monthly": strict_monthly.drop(columns="_observed_delta"),
        "cohort": cohort, "strict_cohort": strict_cohort, "weighted_cohort": weighted, "growth": growth,
        "strict_growth": strict_growth, "concentration": concentration, "ranking": ranking,
        "monthly_concentration": monthly_concentration, "decomposition": decomposition,
        "activity": activity, "quality": quality,
    }
