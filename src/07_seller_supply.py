"""Seller products, customer markets, and competition at integer-cent precision."""

from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint


CUTOFF = pd.Timestamp("2018-07-31")
UNKNOWN = "__unknown__"
UNKNOWN_REGION = "未知"
RECENT_START = CUTOFF - pd.Timedelta(days=89)
PRIOR_START = RECENT_START - pd.Timedelta(days=90)


def export_frame(folder, filename, frame):
    """Export a copy without representing money as binary floats in CSV."""
    result = frame.copy()
    for name in tuple(result):
        if name == "gmv_cents" or name.endswith("_cents"):
            brl = name.removesuffix("_cents") + "_brl"
            if brl not in result:
                result[brl] = result[name].map(
                    lambda value: f"{int(value) // 100}.{int(value) % 100:02d}" if pd.notna(value) and value >= 0
                    else (f"-{abs(int(value)) // 100}.{abs(int(value)) % 100:02d}" if pd.notna(value) else None)
                )
    bool_columns = result.select_dtypes(include="bool").columns
    result[bool_columns] = result[bool_columns].astype("int8")
    result.to_csv(Path(folder) / filename, encoding="utf-8-sig", index=False,
                  float_format="%.10g", lineterminator="\n")


def seller_category_structure(lines, category_labels):
    recent = lines.purchase_date.ge(RECENT_START)
    prior = lines.purchase_date.ge(PRIOR_START) & lines.purchase_date.lt(RECENT_START)
    contributions = lines.assign(recent_90_gmv_cents=lines.gmv_cents.where(recent, 0),
                                 prior_90_gmv_cents=lines.gmv_cents.where(prior, 0))
    structure = contributions.groupby(["seller_id", "category_id"], sort=True).agg(
        gmv_cents=("gmv_cents", "sum"), orders=("order_id", "nunique"), products=("product_id", "nunique"),
        units=("order_item_id", "size"), recent_90_gmv_cents=("recent_90_gmv_cents", "sum"),
        prior_90_gmv_cents=("prior_90_gmv_cents", "sum"),
    ).reset_index()
    for total_name, share_name in (
        ("gmv_cents", "within_seller_share"), ("recent_90_gmv_cents", "recent_category_share"),
        ("prior_90_gmv_cents", "prior_category_share"),
    ):
        denominator = structure.groupby("seller_id")[total_name].transform("sum")
        structure[share_name] = structure[total_name] / denominator.where(denominator.gt(0))
    structure["share_change_90"] = structure.recent_category_share - structure.prior_category_share
    return structure.merge(category_labels[["category_id", "category_label"]], on="category_id",
                           how="left", validate="many_to_one")


def concentration(amounts):
    x = np.sort(np.asarray(amounts, dtype=float))
    if x.size == 0 or x.sum() <= 0:
        return np.nan, np.nan, np.nan, np.nan
    weights = x / x.sum()
    hhi = np.square(weights).sum()
    gini = float(np.clip(((2 * np.arange(1, x.size + 1) - x.size - 1) * weights).sum() / x.size, 0, 1))
    return float(weights[-5:].sum()), float(hhi), gini, float(1 / hhi)


def assign_quadrants(frame, min_orders, min_sellers, quantile):
    eligible = (frame.orders.ge(min_orders) & frame.sellers.ge(min_sellers) &
                frame.gmv_cents.gt(0) & frame.category_id.ne(UNKNOWN))
    gmv_threshold = frame.loc[eligible, "gmv_cents"].quantile(quantile)
    hhi_threshold = frame.loc[eligible, "hhi"].quantile(quantile)
    high_scale = frame.gmv_cents.ge(gmv_threshold)
    high_hhi = frame.hhi.ge(hhi_threshold)
    return pd.DataFrame({
        "eligible": eligible,
        "quadrant": np.select(
            [frame.category_id.eq(UNKNOWN), ~eligible, high_scale & high_hhi, high_scale, high_hhi],
            ["unknown_category", "insufficient_sample", "high_scale_high_hhi", "high_scale_low_hhi",
             "low_scale_high_hhi"], default="low_scale_low_hhi",
        ),
        "threshold_gmv_brl": gmv_threshold / 100,
        "threshold_hhi": hhi_threshold,
    })


def category_competition(lines, structure, categories):
    metrics = lines.groupby("category_id").agg(
        gmv_cents=("gmv_cents", "sum"), orders=("order_id", "nunique"), sellers=("seller_id", "nunique"),
        products=("product_id", "nunique"), units=("order_item_id", "size"),
    ).reset_index()
    result = categories.merge(metrics, on="category_id", how="left", validate="one_to_one")
    counts = ["gmv_cents", "orders", "sellers", "products", "units"]
    result[counts] = result[counts].fillna(0).astype("int64")
    stats = pd.DataFrame([
        (category_id, *concentration(part.gmv_cents))
        for category_id, part in structure.groupby("category_id", sort=True)
    ], columns=["category_id", "top5_share", "hhi", "gini", "effective_sellers"])
    result = result.merge(stats, on="category_id", how="left", validate="one_to_one")
    main_labels = assign_quadrants(result, 100, 5, 0.5)
    alternative = assign_quadrants(result, 200, 10, 0.6)
    result = pd.concat([result, main_labels], axis=1)
    sensitivity = result[["category_id", "category_label", "orders", "sellers", "gmv_cents",
                          "hhi", "eligible", "quadrant"]].copy()
    sensitivity = pd.concat([sensitivity, alternative.add_prefix("alternative_")], axis=1)
    sensitivity["quadrant_changed"] = sensitivity.quadrant.ne(sensitivity.alternative_quadrant)
    return result, sensitivity


def market_metrics(lines, sellers):
    locations = lines.merge(sellers, on="seller_id", validate="many_to_one")
    locations["seller_state"] = locations.seller_state.fillna(UNKNOWN_REGION)
    locations["customer_state"] = locations.customer_state.fillna(UNKNOWN_REGION)
    locations["seller_city"] = locations.seller_city.fillna(UNKNOWN_REGION)
    flow = locations.groupby(["seller_state", "customer_state"], sort=True).agg(
        gmv_cents=("gmv_cents", "sum"), orders=("order_id", "nunique"), customers=("customer_unique_id", "nunique"),
        units=("order_item_id", "size"), sellers=("seller_id", "nunique"),
    ).reset_index()
    flow["market_type"] = np.select(
        [flow.seller_state.eq(UNKNOWN_REGION) | flow.customer_state.eq(UNKNOWN_REGION),
         flow.seller_state.eq(flow.customer_state)],
        ["unknown", "in_state"], default="cross_state",
    )
    geo = locations.groupby(["seller_state", "seller_city"], sort=True).agg(
        active_sellers=("seller_id", "nunique"), gmv_cents=("gmv_cents", "sum"),
        orders=("order_id", "nunique"), customers=("customer_unique_id", "nunique"),
        units=("order_item_id", "size"),
    ).reset_index()
    state = locations.groupby("seller_state", sort=True).agg(
        active_sellers=("seller_id", "nunique"), gmv_cents=("gmv_cents", "sum"), orders=("order_id", "nunique"),
        customers=("customer_unique_id", "nunique"), units=("order_item_id", "size"),
    ).reset_index().assign(seller_city=None)
    listed = sellers.fillna({"seller_state": UNKNOWN_REGION, "seller_city": UNKNOWN_REGION})
    city_list = listed.groupby(["seller_state", "seller_city"]).seller_id.size().reset_index(name="listed_sellers")
    state_list = listed.groupby("seller_state").seller_id.size().reset_index(name="listed_sellers")
    city = city_list.merge(geo, on=["seller_state", "seller_city"], how="left", validate="one_to_one")
    state = state_list.merge(state, on="seller_state", how="left", validate="one_to_one")
    geo = pd.concat([state.assign(level="state"), city.assign(level="city")], ignore_index=True)
    counts = ["active_sellers", "gmv_cents", "orders", "customers", "units"]
    geo[counts] = geo[counts].fillna(0).astype("int64")

    seller_markets = locations.groupby(["seller_id", "customer_state"], sort=True).agg(
        gmv_cents=("gmv_cents", "sum"), orders=("order_id", "nunique"), customers=("customer_unique_id", "nunique"),
    ).reset_index()
    denominator = seller_markets.groupby("seller_id").gmv_cents.transform("sum")
    seller_markets["market_share"] = seller_markets.gmv_cents / denominator.where(denominator.gt(0))
    return locations, flow, geo, seller_markets


def build_operations(lines, orders, sellers, structure, seller_markets):
    known_city = lines.customer_state.notna() & lines.customer_city.notna()
    lines = lines.assign(customer_location=(lines.customer_state + "|" + lines.customer_city).where(known_city))
    observed = lines.groupby("seller_id", sort=True).agg(
        gmv_cents=("gmv_cents", "sum"), orders=("order_id", "nunique"), customers=("customer_unique_id", "nunique"),
        units=("order_item_id", "size"), products=("product_id", "nunique"), categories=("category_id", "nunique"),
        first_date=("purchase_date", "min"), last_date=("purchase_date", "max"),
        active_months=("purchase_month", "nunique"), customer_states=("customer_state", "nunique"),
        customer_cities=("customer_location", "nunique"),
    )
    result = sellers.set_index("seller_id").join(observed, validate="one_to_one")
    ints = ["gmv_cents", "orders", "customers", "units", "products", "categories", "active_months",
            "customer_states", "customer_cities"]
    result[ints] = result[ints].fillna(0).astype("int64")
    result["recency_days"] = (CUTOFF - result.last_date).dt.days.astype("Int64")
    result["observed_trade_span_days"] = (result.last_date - result.first_date).dt.days.astype("Int64")
    result["avg_order_gmv_brl"] = result.gmv_cents / 100 / result.orders.where(result.orders.gt(0))
    result["avg_unit_gmv_brl"] = result.gmv_cents / 100 / result.units.where(result.units.gt(0))
    result["avg_product_gmv_brl"] = result.gmv_cents / 100 / result.products.where(result.products.gt(0))
    result["known_categories"] = (structure.loc[structure.category_id.ne(UNKNOWN)].groupby("seller_id").size()
                                  .reindex(result.index, fill_value=0))
    for horizon in (30, 60, 90):
        selected = lines.loc[lines.purchase_date.ge(CUTOFF - pd.Timedelta(days=horizon - 1))]
        totals = selected.groupby("seller_id").agg(gmv=("gmv_cents", "sum"), orders=("order_id", "nunique"))
        result[f"recent_{horizon}_gmv_cents"] = totals.gmv.reindex(result.index, fill_value=0)
        result[f"recent_{horizon}_orders"] = totals.orders.reindex(result.index, fill_value=0)

    order_pairs = lines[["seller_id", "order_id"]].drop_duplicates()
    order_pairs["multi"] = order_pairs.order_id.map(orders.set_index("order_id").seller_count).gt(1)
    result["multi_orders"] = order_pairs.groupby("seller_id").multi.sum().reindex(result.index, fill_value=0)
    result["single_orders"] = result.orders - result.multi_orders
    result["share_multi_orders"] = result.multi_orders / result.orders.where(result.orders.gt(0))

    leading = structure.sort_values(["gmv_cents", "category_id"], ascending=[False, True]).drop_duplicates(
        "seller_id").set_index("seller_id")
    result["main_category_id"] = leading.category_id
    result["main_category_share"] = leading.within_seller_share
    share = structure.within_seller_share
    hhi = share.pow(2).groupby(structure.seller_id).sum(min_count=1)
    valid = share.gt(0)
    entropy = (-share.loc[valid] * np.log(share.loc[valid])).groupby(structure.loc[valid, "seller_id"]).sum()
    result["category_hhi"] = hhi
    result["category_entropy"] = entropy
    markets = seller_markets.sort_values(["gmv_cents", "customer_state"], ascending=[False, True]).drop_duplicates(
        "seller_id").set_index("seller_id")
    result["main_customer_state"] = markets.customer_state
    result["main_customer_state_share"] = markets.market_share
    result["market_hhi"] = seller_markets.market_share.pow(2).groupby(seller_markets.seller_id).sum(min_count=1)
    return result.reset_index()


def distribution(operations):
    fields = [
        "gmv_cents", "orders", "customers", "units", "products", "categories", "avg_order_gmv_brl",
        "avg_unit_gmv_brl", "avg_product_gmv_brl", "recency_days", "active_months", "observed_trade_span_days",
        "recent_30_gmv_cents", "recent_60_gmv_cents", "recent_90_gmv_cents", "recent_30_orders",
        "recent_60_orders", "recent_90_orders", "customer_states", "customer_cities", "share_multi_orders",
        "main_category_share", "category_hhi", "category_entropy", "market_hhi",
    ]
    rows = []
    for scope, scope_rows in operations.groupby("scope", sort=True):
        for universe, dataset in (("active", scope_rows.loc[scope_rows.orders.gt(0)]), ("dimension", scope_rows)):
            for field in fields:
                values = dataset.set_index("seller_id")[field].dropna().astype(float).sort_index()
                is_money = field.endswith("_cents")
                if is_money:
                    values /= 100
                stats = {"scope": scope, "universe": universe, "metric": (
                    field.removesuffix("_cents") + "_brl" if is_money else field),
                    "n_measured": values.size, "n_missing": len(dataset) - values.size,
                    "mean": values.mean(), "std": values.std(ddof=1)}
                stats.update({f"p{int(q*100):02d}": values.quantile(q) for q in (.01,.05,.25,.50,.75,.95,.99)})
                stats.update(minimum=values.min(), maximum=values.max(),
                             min_seller_id=values.idxmin() if not values.empty else None,
                             max_seller_id=values.idxmax() if not values.empty else None)
                rows.append(stats)
    return pd.DataFrame(rows)


def customer_composition(lines, platform_first):
    buyers = lines.groupby(["seller_id", "customer_unique_id"], sort=True).purchase_date.min().reset_index(
        name="first_seller_date")
    buyers["platform_first_date"] = buyers.customer_unique_id.map(platform_first)
    buyers["new_to_observed_platform"] = buyers.first_seller_date.eq(buyers.platform_first_date)
    summary = buyers.groupby("seller_id", sort=True).agg(
        buyer_count=("customer_unique_id", "size"), newly_observed_buyers=("new_to_observed_platform", "sum"),
    ).reset_index()
    summary["historical_buyers"] = summary.buyer_count - summary.newly_observed_buyers
    summary["new_buyer_share"] = summary.newly_observed_buyers / summary.buyer_count.where(summary.buyer_count.gt(0))
    return buyers, summary


def seller_repeat_profile(lines, days, buyers, sellers):
    """90-day follow-up after first observed purchase with the given seller."""
    platform_days = days.groupby("customer_unique_id").purchase_date.agg(tuple)
    repeated_ids = platform_days.loc[platform_days.map(len).gt(1)].index
    buyers = buyers.loc[buyers.first_seller_date.le(CUTOFF - pd.Timedelta(days=90))].copy()
    first_known_categories = lines.loc[lines.category_id.ne(UNKNOWN),
                                      ["seller_id", "customer_unique_id", "purchase_date"]].drop_duplicates()
    eligible_category = buyers.merge(first_known_categories, how="left",
        left_on=["seller_id","customer_unique_id","first_seller_date"],
        right_on=["seller_id","customer_unique_id","purchase_date"], validate="one_to_one")
    buyers["category_eligible"] = eligible_category.purchase_date.notna().to_numpy()
    repeated_lines = lines.loc[lines.customer_unique_id.isin(repeated_ids)]
    day_sets = {
        (user, day): (set(part.seller_id), set(part.category_id).difference({UNKNOWN}))
        for (user, day), part in repeated_lines.groupby(["customer_unique_id","purchase_date"], sort=False)
    }
    first_categories = repeated_lines.loc[repeated_lines.category_id.ne(UNKNOWN)].groupby(
        ["seller_id","customer_unique_id","purchase_date"], sort=False).category_id.agg(set).to_dict()

    flags = []
    for row in buyers.loc[buyers.customer_unique_id.isin(repeated_ids)].itertuples(index=False):
        user, seller, first = row.customer_unique_id, row.seller_id, row.first_seller_date
        next_days = [day for day in platform_days[user] if first < day <= first + pd.Timedelta(days=90)]
        future = [day_sets[(user, day)] for day in next_days]
        initial_categories = first_categories.get((seller, user, first), set())
        flags.append((seller,user,bool(next_days),any(seller in value[0] for value in future),
                      any(value[0].difference({seller}) for value in future),
                      any(initial_categories.intersection(value[1]) for value in future)))
    events = pd.DataFrame(flags, columns=["seller_id","customer_unique_id","platform","same_seller",
                                         "cross_seller","same_category"])
    totals = buyers.groupby("seller_id", sort=True).agg(
        eligible_buyers=("customer_unique_id", "size"), category_eligible_buyers=("category_eligible","sum"))
    outcomes = events.groupby("seller_id", sort=True)[["platform","same_seller","cross_seller","same_category"]].sum()
    combined = sellers[["seller_id"]].set_index("seller_id").join(totals).join(outcomes).fillna(0).astype("int64")
    for definition in ("platform","same_seller","cross_seller","same_category"):
        n = combined.category_eligible_buyers if definition == "same_category" else combined.eligible_buyers
        combined[f"{definition}_rate_pct"] = 100 * combined[definition] / n.where(n.gt(0))
        selected = n.gt(0)
        low, high = proportion_confint(combined.loc[selected,definition], n.loc[selected], method="wilson")
        combined.loc[selected,f"{definition}_lower_95_pct"] = 100 * low
        combined.loc[selected,f"{definition}_upper_95_pct"] = 100 * high
    combined["meets_display_n"] = combined.eligible_buyers.ge(100)
    return combined.reset_index()


def analyze_supply(items, orders, sellers, categories, days, output_dir):
    ops, structures, competitions, sensitivity, markets, flows, geos, compositions, platform = ([] for _ in range(9))
    buyers_main = None
    for scope, part in (("main", items), ("strict", items.loc[items.strict_eligible])):
        structure = seller_category_structure(part, categories)
        competition, alternative = category_competition(part, structure, categories)
        _, flow, geo, seller_markets = market_metrics(part, sellers)
        operation = build_operations(part, orders, sellers, structure, seller_markets)
        first_dates = (days.groupby("customer_unique_id").first_purchase_date.min() if scope == "main"
                       else part.groupby("customer_unique_id").purchase_date.min())
        buyers, composition = customer_composition(part, first_dates)
        if scope == "main":
            buyers_main = buyers
        strict_source = orders.loc[orders.strict_eligible] if scope == "strict" else orders
        local = int(flow.loc[flow.market_type.eq("in_state"), "gmv_cents"].sum())
        cross_state = int(flow.loc[flow.market_type.eq("cross_state"), "gmv_cents"].sum())
        platform.append({
            "scope": scope, "dimension_sellers": len(sellers), "active_sellers": int(operation.orders.gt(0).sum()),
            "no_valid_trade_sellers": int(operation.orders.eq(0).sum()), "gmv_cents": int(part.gmv_cents.sum()),
            "orders": part.order_id.nunique(), "buyers": part.customer_unique_id.nunique(),
            "units": len(part), "products": part.product_id.nunique(), "categories": part.category_id.nunique(),
            "multi_seller_platform_orders": int(strict_source.seller_count.gt(1).sum()),
            "seller_order_exposures": int(operation.orders.sum()), "seller_customer_exposures": int(operation.customers.sum()),
            "in_state_gmv_cents": local, "cross_state_gmv_cents": cross_state,
            "unknown_geographic_gmv_cents": int(part.gmv_cents.sum())-local-cross_state,
            "in_state_gmv_share": local / (local + cross_state) if local + cross_state else None,
            "cross_state_gmv_share": cross_state / (local + cross_state) if local + cross_state else None,
        })
        for coll, frame in ((ops,operation),(structures,structure),(competitions,competition),(sensitivity,alternative),
                            (markets,seller_markets),(flows,flow),(geos,geo),(compositions,composition)):
            coll.append(frame.assign(scope=scope))
    result = {key: pd.concat(value, ignore_index=True) for key,value in (
        ("operations",ops),("seller_category",structures),("competition",competitions),("category_sensitivity",sensitivity),
        ("markets",markets),("flows",flows),("geography",geos),("buyer_composition",compositions))}
    result["platform"] = pd.DataFrame(platform)
    result["repeat"] = seller_repeat_profile(items, days, buyers_main, sellers)
    result["distribution"] = distribution(result["operations"])
    filenames = {
        "operations":"商家经营总体画像.csv","seller_category":"商家品类结构.csv","competition":"品类竞争指标.csv",
        "category_sensitivity":"品类竞争阈值敏感性.csv","markets":"商家地理市场覆盖.csv","flows":"商家州际交易流向.csv",
        "geography":"商家州与城市经营分布.csv","buyer_composition":"商家新老买家结构.csv","platform":"平台商家经营概览.csv",
        "repeat":"商家客户复购画像.csv","distribution":"商家经营指标分布.csv",
    }
    for key, filename in filenames.items():
        export_frame(output_dir, filename, result[key])
    return result
