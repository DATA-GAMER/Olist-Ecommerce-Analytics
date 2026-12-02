"""Geographic routing, order attributes and operational review queues for phase 08."""

from importlib import import_module

import numpy as np
import pandas as pd


BRAZIL_STATES = frozenset(
    "AC AL AP AM BA CE DF ES GO MA MT MS MG PA PB PR PE PI RJ RN RS RO RR SC SP SE TO".split()
)
EARTH_RADIUS_KM = 6371.0088
MIN_RISK_ORDERS = 50
MIN_CATEGORY_ACTION_ORDERS = 100
RISK_GAP_PP = 2.0
SCALE_QUANTILE = 0.75
DISTANCE_BANDS = ((0, 100, 300, 600, 1000, np.inf), ("0–<100", "100–<300", "300–<600", "600–<1000", "1000+"))
ATTRIBUTE_BANDS = {
    "商品重量与配送效率": ("weight_band", "weight_g", (0, 500, 1000, 3000, 10000, np.inf),
                   ("0–<500", "500–<1000", "1000–<3000", "3000–<10000", "10000+"), "g"),
    "商品体积与配送效率": ("volume_band", "volume_cm3", (0, 1000, 5000, 20000, 60000, np.inf),
                   ("0–<1000", "1000–<5000", "5000–<20000", "20000–<60000", "60000+"), "cm³"),
    "商品最大边长与配送效率": ("max_edge_band", "max_item_edge_cm", (0, 20, 40, 60, 100, np.inf),
                      ("0–<20", "20–<40", "40–<60", "60–<100", "100+"), "cm"),
    "商品金额与配送效率": ("item_amount_band", "item_amount", (0, 50, 100, 200, 500, np.inf),
                   ("0–<50", "50–<100", "100–<200", "200–<500", "500+"), "BRL"),
    "订单商品数量与配送效率": ("item_count_band", "item_count", (1, 2, 3, 5, np.inf),
                     ("1", "2", "3–4", "5+"), "件"),
    "运费结构及分布": ("freight_share_band", "freight_share", (0, .1, .2, .35, .5, np.inf),
                 ("0–<10%", "10–<20%", "20–<35%", "35–<50%", "50%–100%"), "订单运费 / 商品金额及运费"),
}


def _postal(values):
    cleaned = values.astype("string").str.strip()
    return cleaned.where(cleaned.str.fullmatch(r"[0-9]{1,5}").fillna(False)).str.zfill(5)


def _state(values):
    cleaned = values.astype("string").str.strip().str.upper()
    return cleaned.where(cleaned.isin(BRAZIL_STATES))


def _number(values):
    numeric = pd.to_numeric(values, errors="coerce").astype(float)
    return numeric.where(np.isfinite(numeric))


def _haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = [np.radians(_number(values)) for values in (lat1, lon1, lat2, lon2)]
    trig = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(trig.clip(0, 1)))


def attach_geography(facts, geolocation):
    """Use median distinct points for each postal prefix and state. Keep order-grain coverage."""
    coords = geolocation.loc[:, ["postal_prefix", "state", "city", "latitude", "longitude"]].copy()
    coords["postal_prefix"] = _postal(coords.postal_prefix)
    coords["state"] = _state(coords.state)
    coords["city"] = (coords.city.astype("string").str.strip().str.lower().str.normalize("NFKD")
                      .str.replace(r"[\u0300-\u036f]", "", regex=True).replace("", pd.NA))
    coords["latitude"] = _number(coords.latitude)
    coords["longitude"] = _number(coords.longitude)
    valid_global = coords.latitude.between(-90, 90) & coords.longitude.between(-180, 180)
    in_brazil = coords.latitude.between(-34.5, 5.5) & coords.longitude.between(-74.5, -28)
    valid_key = coords.postal_prefix.notna() & coords.state.notna()
    valid = coords.loc[valid_key & in_brazil]
    keys = ["postal_prefix", "state"]
    points = valid.drop_duplicates(keys + ["latitude", "longitude"])
    profiles = points.groupby(keys, sort=True).agg(
        median_latitude=("latitude", "median"),
        median_longitude=("longitude", "median"),
        distinct_coordinate_count=("latitude", "size"),
    ).join(valid.groupby(keys).agg(raw_valid_rows=("latitude", "size"), city_count=("city", "nunique")))
    profiles["matched_postal_state_count"] = profiles.reset_index().groupby("postal_prefix").state.transform(
        "size"
    ).to_numpy()
    spread = points.merge(
        profiles[["median_latitude", "median_longitude"]], left_on=keys, right_index=True, validate="many_to_one"
    )
    spread["radius_from_median_km"] = _haversine(
        spread.latitude, spread.longitude, spread.median_latitude, spread.median_longitude,
    )
    profiles["radius_from_median_km"] = spread.groupby(keys).radius_from_median_km.max()
    profiles = profiles.reset_index()
    profiles["city_ambiguous"] = profiles.city_count.gt(1)
    profiles["postal_state_collision"] = profiles.matched_postal_state_count.gt(1)
    profiles["coordinate_uncertain"] = (
        profiles.city_ambiguous | profiles.postal_state_collision | profiles.radius_from_median_km.gt(20)
    )
    checks = pd.DataFrame([
        ("原始地理记录", len(coords)),
        ("邮编缺失或格式异常", int(coords.postal_prefix.isna().sum())),
        ("州代码缺失或无效", int(coords.state.isna().sum())),
        ("全球坐标范围外或不可解析", int((~valid_global).sum())),
        ("有效全球坐标但出巴西近似范围", int((valid_global & ~in_brazil).sum())),
        ("有效邮编州和坐标记录", len(valid)),
        ("邮编州组内重复坐标记录", len(valid) - len(points)),
        ("不同邮编州坐标记录", len(points)),
        ("唯一邮编州匹配键", len(profiles)),
        ("有效坐标的邮编跨州", int(profiles.loc[profiles.postal_state_collision, "postal_prefix"].nunique())),
        ("有效坐标的邮编州有多城市", int(profiles.city_ambiguous.sum())),
        ("坐标到中位数最大半径大于20km的邮编州", int(profiles.radius_from_median_km.gt(20).sum())),
    ], columns=["metric", "records"])

    enriched = facts.copy()
    enriched["customer_postal_prefix"] = _postal(enriched.customer_zip_code_prefix)
    enriched["seller_postal_prefix"] = _postal(enriched.seller_zip_code_prefix).where(
        _number(enriched.seller_count).eq(1)
    )
    enriched["customer_state"] = _state(enriched.customer_state)
    enriched["seller_state"] = _state(enriched.seller_state).where(_number(enriched.seller_count).eq(1))
    mapping_fields = keys + ["median_latitude", "median_longitude", "coordinate_uncertain", "radius_from_median_km"]
    for side in ("customer", "seller"):
        matched = profiles[mapping_fields].rename(columns={
            "postal_prefix": f"{side}_postal_prefix", "state": f"{side}_state",
            "median_latitude": f"{side}_latitude", "median_longitude": f"{side}_longitude",
            "coordinate_uncertain": f"{side}_coordinate_uncertain",
            "radius_from_median_km": f"{side}_coordinate_radius_km",
        })
        enriched = enriched.merge(matched, on=[f"{side}_postal_prefix", f"{side}_state"],
                                  how="left", sort=False, validate="many_to_one")
    if len(enriched) != len(facts):
        raise ValueError("Postal joins changed the order-grain row count")
    enriched["customer_geo_complete"] = enriched.customer_latitude.notna() & enriched.customer_longitude.notna()
    enriched["seller_geo_complete"] = enriched.seller_latitude.notna() & enriched.seller_longitude.notna()
    enriched["geo_complete"] = enriched.customer_geo_complete & enriched.seller_geo_complete
    known_route = enriched.customer_state.notna() & enriched.seller_state.notna()
    enriched["is_interstate"] = (enriched.seller_state.ne(enriched.customer_state)
                                .where(known_route).astype("boolean"))
    enriched["route_label"] = enriched.seller_state.str.cat(enriched.customer_state, sep=" → ").where(known_route)
    enriched["distance_km"] = _haversine(
        enriched.seller_latitude, enriched.seller_longitude, enriched.customer_latitude, enriched.customer_longitude
    ).where(enriched.geo_complete)
    enriched["distance_coordinate_uncertain"] = (
        enriched.customer_coordinate_uncertain.eq(True) | enriched.seller_coordinate_uncertain.eq(True)
    ).where(enriched.geo_complete).astype("boolean")
    enriched["geo_eligible_single_seller"] = _number(enriched.seller_count).eq(1)
    scope = enriched.groupby("analysis_scope", sort=True)
    coverage = scope.agg(
        orders=("order_id", "size"),
        single_seller_orders=("geo_eligible_single_seller", "sum"),
        matched_customer_orders=("customer_geo_complete", "sum"),
        matched_single_seller_orders=("seller_geo_complete", "sum"),
        complete_single_seller_distances=("geo_complete", "sum"),
        uncertain_complete_distances=("distance_coordinate_uncertain", "sum"),
    ).reset_index()
    coverage["customer_match_pct"] = _percent(coverage.matched_customer_orders, coverage.orders)
    coverage["single_seller_match_pct"] = _percent(coverage.matched_single_seller_orders, coverage.single_seller_orders)
    coverage["distance_match_pct"] = _percent(coverage.complete_single_seller_distances, coverage.single_seller_orders)
    coverage["uncertain_distance_pct"] = _percent(
        coverage.uncertain_complete_distances, coverage.complete_single_seller_distances
    )
    return enriched, {"邮编坐标映射": profiles, "地理坐标数据质量": checks, "地理关联覆盖": coverage}


def _percent(numerator, denominator):
    return 100 * numerator / denominator.where(denominator.gt(0))


def _bins(values, edges, labels):
    return pd.cut(values, edges, right=False, labels=labels).astype("string").fillna("unknown")


def _prepare_market(facts):
    base = facts.loc[facts.analysis_scope.isin(["main", "strict"])].copy()
    if base.duplicated(["analysis_scope", "order_id"]).any():
        raise ValueError("Market input does not have one row per scope and order")
    fields = [
        "seller_count", "item_amount", "freight_amount", "weight_g", "volume_cm3", "item_count",
        "distance_km", "actual_delivery_days", "promised_delivery_days", "delivery_delay_days",
        "freight_share", "late_delivery_flag", "severe_delay_flag", "dimensions_complete",
    ]
    for field in fields:
        base[field] = _number(base[field])
    if "max_item_edge_cm" in base:
        base["max_item_edge_cm"] = _number(base.max_item_edge_cm)
    base["primary_category_id"] = base.primary_category_id.astype("string").fillna("__unknown__")
    base["primary_category_label"] = base.primary_category_label.astype("string").fillna("未知品类")
    base["late_evaluable"] = base.late_delivery_flag.isin([0, 1])
    base["late_order"] = base.late_delivery_flag.eq(1)
    base["severe_evaluable"] = base.severe_delay_flag.isin([0, 1])
    base["severe_order"] = base.severe_delay_flag.eq(1)
    base["overdue_days"] = base.delivery_delay_days.where(base.late_order & base.delivery_delay_days.gt(0))
    base["late_gmv"] = base.item_amount.where(base.late_order)
    base["freight_share"] = base.freight_share.where(base.freight_share.between(0, 1))
    base["freight_per_item_brl"] = base.freight_amount / base.item_count.where(base.item_count.gt(0))
    base["freight_per_kg_brl"] = 1000 * base.freight_amount / base.weight_g.where(base.weight_g.gt(0))
    base["freight_per_straight_km_brl"] = base.freight_amount / base.distance_km.where(base.distance_km.gt(0))
    base["distance_band"] = _bins(base.distance_km, *DISTANCE_BANDS)
    base["distance_match_group"] = np.select(
        [base.distance_km.isna(), base.distance_coordinate_uncertain.fillna(False).to_numpy(dtype=bool)],
        ["unmatched", "matched_uncertain"], default="matched_consistent"
    )
    base["route_type"] = base.is_interstate.map({True: "interstate", False: "same_state"}).fillna("unknown")
    base["seller_count_group"] = np.select(
        [base.seller_count.eq(1), base.seller_count.gt(1)], ["single_seller", "multi_seller"], default="unknown"
    )
    base["dimensions_group"] = np.select(
        [base.dimensions_complete.eq(1), base.dimensions_complete.eq(0)], ["complete", "incomplete"], default="unknown"
    )
    return base


def _metrics(rows, *dimensions):
    dimensions = ["analysis_scope", *dimensions]
    groups = rows.groupby(dimensions, sort=True, dropna=False, observed=True)
    result = groups.agg(
        orders=("order_id", "size"), evaluable_orders=("late_evaluable", "sum"), late_orders=("late_order", "sum"),
        evaluable_severe_orders=("severe_evaluable", "sum"), severe_orders=("severe_order", "sum"),
        known_gmv_orders=("item_amount", "count"), known_freight_orders=("freight_amount", "count"),
        known_freight_share_orders=("freight_share", "count"), delivery_orders=("actual_delivery_days", "count"),
        promised_orders=("promised_delivery_days", "count"), distance_orders=("distance_km", "count"),
        known_weight_orders=("weight_g", "count"), known_volume_orders=("volume_cm3", "count"),
        average_freight_brl=("freight_amount", "mean"), median_freight_brl=("freight_amount", "median"),
        average_freight_share=("freight_share", "mean"), median_freight_share=("freight_share", "median"),
        mean_delivery_days=("actual_delivery_days", "mean"), median_delivery_days=("actual_delivery_days", "median"),
        median_promised_days=("promised_delivery_days", "median"), average_overdue_days=("overdue_days", "mean"),
        median_weight_g=("weight_g", "median"), median_volume_cm3=("volume_cm3", "median"),
        median_distance_km=("distance_km", "median"), avg_freight_per_item_brl=("freight_per_item_brl", "mean"),
        avg_freight_per_kg_brl=("freight_per_kg_brl", "mean"),
        avg_freight_per_straight_km_brl=("freight_per_straight_km_brl", "mean"),
    )
    result["p90_delivery_days"] = groups.actual_delivery_days.quantile(.9)
    result["p90_freight_brl"] = groups.freight_amount.quantile(.9)
    result["gmv_brl"] = groups.item_amount.sum(min_count=1).round(2)
    result["freight_brl"] = groups.freight_amount.sum(min_count=1).round(2)
    result["late_gmv_brl"] = groups.late_gmv.sum(min_count=1).round(2).where(
        result.late_orders.gt(0) | result.evaluable_orders.eq(0), 0
    )
    result["late_rate_pct"] = _percent(result.late_orders, result.evaluable_orders)
    result["severe_rate_pct"] = _percent(result.severe_orders, result.evaluable_severe_orders)
    result["average_freight_share_pct"] = 100 * result.pop("average_freight_share")
    result["median_freight_share_pct"] = 100 * result.pop("median_freight_share")
    _, low, high = import_module("07_seller_quality").wilson(result.late_orders, result.evaluable_orders)
    result["late_ci_low_pct"] = 100 * low
    result["late_ci_high_pct"] = 100 * high
    result["sample_at_least_50"] = result.evaluable_orders.ge(MIN_RISK_ORDERS)
    return result.reset_index()


def _add_risk_labels(rows, minimum, gap):
    rows = rows.copy()
    rows["min_sample"] = minimum
    rows["eligible"] = rows.evaluable_orders.ge(minimum)
    rows["risk_gap_pp"] = gap
    rows["rate_threshold_pct"] = rows.platform_late_rate_pct + gap
    rows["scale_threshold"] = (rows.orders.where(rows.eligible).groupby([rows.analysis_scope, rows.entity_type])
                               .transform(lambda values: values.quantile(SCALE_QUANTILE)))
    higher_scale = rows.orders.ge(rows.scale_threshold)
    credible_late_risk = (rows.late_rate_pct.ge(rows.rate_threshold_pct)
                          & rows.late_ci_low_pct.gt(rows.platform_late_rate_pct))
    rows["risk_class"] = np.select(
        [~rows.eligible, higher_scale & credible_late_risk, higher_scale, credible_late_risk],
        ["insufficient_sample", "high_scale_high_risk", "high_scale_low_risk", "low_scale_high_risk"],
        default="low_scale_low_risk",
    )
    return rows


def _risk_inputs(orders, routes, categories, sellers):
    route_rows = routes.assign(
        entity_type="route",
        entity_key=routes.seller_state.str.cat(routes.customer_state, sep=":"),
        entity_label=routes.seller_state.str.cat(routes.customer_state, sep=" → "),
    )
    category_rows = categories.assign(
        entity_type="category", entity_key=categories.primary_category_id, entity_label=categories.primary_category_label,
    )
    seller_rows = sellers.assign(entity_type="seller", entity_key=sellers.single_seller_id, entity_label=sellers.single_seller_id)
    inputs = pd.concat([route_rows, category_rows, seller_rows], ignore_index=True)
    whole = _metrics(orders).set_index("analysis_scope").late_rate_pct
    single = _metrics(orders.loc[orders.seller_count.eq(1)]).set_index("analysis_scope").late_rate_pct
    inputs["platform_late_rate_pct"] = inputs.analysis_scope.map(single).where(
        inputs.entity_type.ne("category"), inputs.analysis_scope.map(whole)
    )
    return inputs


def _mark_high_freight(routes):
    rows = routes.copy()
    eligible = rows.known_freight_orders.ge(MIN_RISK_ORDERS)
    rows["route_freight_threshold_brl"] = (rows.average_freight_brl.where(eligible).groupby(rows.analysis_scope)
                                          .transform(lambda values: values.quantile(SCALE_QUANTILE)))
    rows["high_average_route_freight"] = (rows.average_freight_brl.ge(rows.route_freight_threshold_brl)
                                          .where(eligible).astype("boolean"))
    return rows


def _sensitivity(inputs, base):
    base_high = base.loc[base.risk_class.eq("high_scale_high_risk")]
    expected = {key: set(frame.entity_key) for key, frame in base_high.groupby(["analysis_scope", "entity_type"])}
    summaries = []
    for minimum in (25, 50, 100):
        for gap in (0., 2., 4.):
            scenario = _add_risk_labels(inputs, minimum, gap)
            for key, group in scenario.groupby(["analysis_scope", "entity_type"], sort=True):
                actions = set(group.loc[group.risk_class.eq("high_scale_high_risk"), "entity_key"])
                former = expected.get(key, set())
                overlap = len(actions & former)
                union = len(actions | former)
                summaries.append({
                    "analysis_scope": key[0], "entity_type": key[1], "min_sample": minimum, "risk_gap_pp": gap,
                    "eligible_groups": int(group.eligible.sum()), "high_scale_high_risk_groups": len(actions),
                    "same_high_priority_as_base": overlap, "jaccard_vs_base": overlap / union if union else np.nan,
                })
    return pd.DataFrame(summaries)


def _main_group(rows, keys, label, output_field):
    counted = (rows.dropna(subset=[*keys, label]).groupby([*keys, label], sort=True, observed=True)
               .size().rename("sample").reset_index().sort_values(
                   ["sample", label], ascending=[False, True], kind="stable"
               ))
    return counted.drop_duplicates(keys).loc[:, [*keys, label, "sample"]].rename(
        columns={label: output_field, "sample": f"{output_field}_orders"}
    )


def _action_queues(orders, matrix, seller_quality, diagnosed):
    strict = orders.loc[orders.analysis_scope.eq("strict")].copy()
    result = matrix.loc[matrix.analysis_scope.eq("strict")].copy()
    high_risk = result.risk_class.isin(["high_scale_high_risk", "low_scale_high_risk"])
    strict_diagnosis = diagnosed.loc[diagnosed.analysis_scope.eq("strict"), ["order_id", "diagnosis"]]
    late = strict.loc[strict.late_order].merge(strict_diagnosis, on="order_id", how="left", validate="one_to_one")
    abnormal = late.loc[~late.diagnosis.isin(["无明显阶段异常", "数据不足无法诊断"])]
    route_stages = _main_group(abnormal, ["seller_state", "customer_state"], "diagnosis", "modal_late_diagnosis")
    category_stages = _main_group(abnormal, ["primary_category_id"], "diagnosis", "modal_late_diagnosis")
    seller_stages = _main_group(abnormal, ["single_seller_id"], "diagnosis", "modal_late_diagnosis")
    category_routes = _main_group(strict, ["primary_category_id"], "route_label", "main_single_seller_route")

    routes = result.loc[result.entity_type.eq("route") & result.risk_class.eq("high_scale_high_risk")].merge(
        route_stages, on=["seller_state", "customer_state"], how="left", validate="one_to_one",
    )
    categories = result.loc[
        result.entity_type.eq("category") & high_risk
        & result.evaluable_orders.ge(MIN_CATEGORY_ACTION_ORDERS) & result.primary_category_id.ne("__unknown__")
    ].merge(category_stages, on="primary_category_id", how="left", validate="one_to_one").merge(
        category_routes, on="primary_category_id", how="left", validate="one_to_one",
    )
    seller_columns = ["seller_id", "segment_code", "segment_label", "quality_code", "quality_label", "quality_eligible", "gmv_brl"]
    sellers = result.loc[result.entity_type.eq("seller") & high_risk].merge(
        seller_quality[seller_columns].rename(columns={"gmv_brl": "stage07_seller_gmv_brl"}),
        left_on="single_seller_id", right_on="seller_id", how="left", validate="one_to_one",
    ).merge(seller_stages, on="single_seller_id", how="left", validate="one_to_one")
    sellers = sellers.loc[
        sellers.risk_class.eq("high_scale_high_risk") &
        (sellers.segment_code.isin(["core_star", "mature_scale", "growth_potential"]) |
         sellers.quality_code.isin(["late_risk", "multiple_risks"]))
    ].copy()
    settings = [
        (routes, "同一线路先联查承运商交接和运输扫描，按周审阅逾期率、P90和单位订单运费",
         "高规模高风险，单商家可评价订单至少50笔", "线路逾期率、运输P90、每单运费",
         "选择相似线路或历史同周作为观察对照，分阶段试点后复核",
         "单商家且始末州可识别；路线为经销地与收货州，缺少真实承运商和路径"),
        (categories, "优先抽查主市场包装规格、交运时限及超期样本，再用小批次验证时效与运费",
         "逾期风险高且可评价订单至少100笔；规模标签保留", "品类逾期率、运费、超期订单数",
         "用同线路同时间窗的相近品类作对照，抽查订单后小批试点",
         "全订单归入主要成交品类，多品类订单的时效无法归因至某件商品"),
        (sellers, "复核订单级交承运商和运输事件，核对商家实际发货及承运商交接，不据此自动处罚",
         "高规模高风险，且为第七阶段重点经营层级或逾期/多重服务风险商家", "单商家逾期率及区间、交接事件完整率",
         "交叉核对运单、交接和库内记录，排除承运差异后做人工复核",
         "严格单商家订单诊断，复用第七阶段严格商家分层和质量标签；订单阶段不直接表示商家责任"),
    ]
    for frame, action, selection_rule, monitoring, verification, limitation in settings:
        frame["reference_date"] = strict.reference_date.max()
        frame["priority"] = "high"
        frame["recommended_action"] = action
        frame["selection_rule"] = selection_rule
        frame["monitoring_metrics"] = monitoring
        frame["verification_method"] = verification
        frame["limitation"] = limitation
        frame.sort_values(["late_gmv_brl", "late_rate_pct", "entity_key"], ascending=[False, False, True], inplace=True)
    return routes, categories, sellers


def _market_rules():
    rules = [
        ("线路和距离", "单商家订单；Haversine取地球平均半径6371.0088km；地址匹配键为规范化邮编+州"),
        ("坐标不确定", "邮编跨州、邮编州对应多城市或最大坐标半径超过20km"),
        ("距离区间（km）", "左闭右开：0、100、300、600、1000及以上；缺失单列"),
        ("主要品类", "每单唯一主要成交品类，整单指标随订单分组；不将时效拆至单件"),
        ("运费描述", "收费口径；运费占比为运费除以商品金额及运费之和；重量和距离须大于0才计算单位运费"),
        ("逾期风险", "基本规则 n≥50；点估计高于可比平台基准2个百分点且Wilson 95%下界高于基准"),
        ("经营规模", "同口径同实体维度达到最低样本的订单数P75，高规模为达到或超过P75"),
        ("线路高运费", "同口径已知运费不少于50笔的线路平均订单运费P75，高运费为达到或超过P75"),
        ("品类行动名单", "高逾期风险且不少于100笔可评价订单；用独立最低样本保留小规模但风险明确的品类"),
        ("影响金额", "被标记逾期订单的已知商品GMV，经济影响待业务核实"),
        ("规则敏感性", "最低样本25/50/100与平台基准差值0/2/4个百分点组合，Wilson条件固定"),
    ]
    for name, (_, _, edges, _, unit) in ATTRIBUTE_BANDS.items():
        rules.append((name, f"左闭右开，分界 {', '.join(str(edge) for edge in edges[:-1])}，末档至上限；单位 {unit}"))
    return pd.DataFrame(rules, columns=["metric", "definition"])


def build_market(facts, seller_quality, diagnosed):
    """Summarize comparable scopes and strict action candidates without changing order attribution."""
    orders = _prepare_market(facts)
    single = orders.loc[orders.seller_count.eq(1)]
    route_orders = single.loc[single.seller_state.notna() & single.customer_state.notna()]
    routes = _mark_high_freight(_metrics(route_orders, "seller_state", "customer_state"))
    categories = _metrics(orders, "primary_category_id", "primary_category_label")
    seller_metrics = _metrics(single.dropna(subset=["single_seller_id"]), "single_seller_id")
    risk_inputs = _risk_inputs(orders, routes, categories, seller_metrics)
    risk = _add_risk_labels(risk_inputs, MIN_RISK_ORDERS, RISK_GAP_PP)
    route_actions, category_actions, seller_actions = _action_queues(orders, risk, seller_quality, diagnosed)
    result = {
        "客户州配送效率": _metrics(orders, "customer_state"),
        "商家州配送效率": _metrics(single, "seller_state"),
        "州际运输线路": routes,
        "同州与跨州物流差异": _metrics(single, "route_type", "is_interstate"),
        "地理距离与配送效率": _metrics(single, "distance_band"),
        "地理距离匹配敏感性": _metrics(single, "distance_match_group"),
        "商品品类物流表现": categories,
        "商家数量与配送效率": _metrics(orders, "seller_count_group"),
        "商品尺寸完整性与配送效率": _metrics(orders, "dimensions_group"),
        "物流风险矩阵": risk,
        "物流风险阈值敏感性": _sensitivity(risk_inputs, risk),
        "高优先级运输线路名单": route_actions,
        "高优先级商品品类名单": category_actions,
        "高优先级商家履约复核名单": seller_actions,
        "物流地理属性与风险规则": _market_rules(),
    }
    for exported, (band, field, edges, labels, _) in ATTRIBUTE_BANDS.items():
        if field not in orders:
            continue
        orders[band] = _bins(orders[field], edges, labels)
        result[exported] = _metrics(orders, band)
    return result
