-- Olist 第七阶段 | MySQL 8.0.36
-- 入口 src/07_export_seller_analysis.py 在同一连接执行来源查询和候选 DDL。
-- 金额从 DECIMAL 读取为整数分，所有分析验收通过后按六张表原子换名发布。
-- 原始表和前六阶段分析表均只读。随机数由 Python 统一设置为 42。
USE ecommerce_analysis;
SET @seller_cutoff = DATE('2018-07-31');
SET @seller_reference = DATE_ADD(@seller_cutoff, INTERVAL 1 DAY);

-- @source items
SELECT i.order_id, i.order_item_id, i.seller_id, i.product_id, i.category_id,
       e.customer_unique_id, e.customer_state, o.customer_city, e.purchase_date, e.purchase_month,
       CAST(i.price * 100 AS SIGNED) AS gmv_cents,
       CAST(i.freight_value * 100 AS SIGNED) AS freight_cents,
       (e.delivery_time IS NOT NULL AND e.delivery_time >= e.purchase_time
        AND e.delivery_time < @seller_reference) AS strict_eligible
FROM fact_customer_purchase_events AS e
JOIN fact_order_items AS i ON i.order_id = e.order_id
JOIN fact_orders AS o ON o.order_id = e.order_id
WHERE e.purchase_date <= @seller_cutoff AND i.order_status = 'delivered';

-- 审核和承运按订单事实表读时间。评价只纳入实际答复早于参考日的有效评分。
-- @source orders
WITH review_text AS (
    SELECT CONVERT(TRIM(order_id) USING utf8mb4) COLLATE utf8mb4_bin AS order_id,
           TRIM(review_answer_timestamp) AS answer_text, TRIM(review_score) AS score_text
    FROM order_reviews
    WHERE CHAR_LENGTH(TRIM(review_score)) = 1 AND REGEXP_LIKE(TRIM(review_score), '^[1-5]$', 'c')
), parsed AS (
    SELECT order_id, CAST(score_text AS UNSIGNED) AS score,
           CASE WHEN CHAR_LENGTH(answer_text) = 19 AND REGEXP_LIKE(
                answer_text,
                '^[1-9][0-9]{3}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01]) ([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]$', 'c'
           ) THEN CASE
               WHEN CAST(SUBSTRING(answer_text,9,2) AS UNSIGNED) <= DAY(LAST_DAY(CONCAT(LEFT(answer_text,7), '-01')))
               THEN STR_TO_DATE(answer_text,'%Y-%m-%d %H:%i:%s') END
           END AS answer_time
    FROM review_text
), available AS (
    SELECT p.order_id, AVG(p.score) AS asof_review_score, MAX(p.answer_time) AS asof_review_latest,
           COUNT(*) AS asof_review_count
    FROM parsed AS p JOIN fact_customer_purchase_events AS e ON e.order_id = p.order_id
    WHERE p.answer_time >= e.purchase_time AND p.answer_time < @seller_reference
    GROUP BY p.order_id
)
SELECT e.order_id, e.purchase_time, e.purchase_date, e.customer_unique_id,
       o.approved_time, o.carrier_time, e.delivery_time, o.estimated_delivery_time,
       e.delivery_days, e.is_late_delivery, e.avg_review_score,
       r.asof_review_score, r.asof_review_latest, COALESCE(r.asof_review_count, 0) AS asof_review_count,
       CAST(e.order_gmv * 100 AS SIGNED) AS gmv_cents, e.order_item_count,
       o.seller_count, (e.delivery_time IS NOT NULL AND e.delivery_time >= e.purchase_time
        AND e.delivery_time < @seller_reference) AS strict_eligible
FROM fact_customer_purchase_events AS e
JOIN fact_orders AS o ON o.order_id = e.order_id
LEFT JOIN available AS r ON r.order_id = e.order_id
WHERE e.purchase_date <= @seller_cutoff;

-- @source sellers
SELECT seller_id, seller_state, seller_city FROM dim_sellers ORDER BY seller_id;

-- @source products
SELECT product_id, category_id FROM dim_products ORDER BY product_id;

-- @source categories
SELECT category_id, category_name_pt, category_name_en,
       CASE WHEN is_unknown = 1 THEN '未知品类'
            ELSE COALESCE(category_name_en, category_name_pt, category_id) END AS category_label
FROM dim_categories ORDER BY category_id;

-- @source days
SELECT customer_unique_id, purchase_date, first_purchase_date, day_sequence
FROM fact_customer_purchase_days WHERE purchase_date <= @seller_cutoff
ORDER BY customer_unique_id, purchase_date;

-- @source months
WITH RECURSIVE bounds AS (
    SELECT MIN(purchase_date) AS first_date FROM fact_orders
), calendar AS (
    SELECT DATE_SUB(first_date, INTERVAL (DAYOFMONTH(first_date)-1) DAY) AS month_start FROM bounds
    UNION ALL SELECT DATE_ADD(month_start, INTERVAL 1 MONTH) FROM calendar
    WHERE DATE_ADD(month_start, INTERVAL 1 MONTH) <= @seller_cutoff
), counts AS (
    SELECT order_year_month, COUNT(*) AS source_orders, COUNT(DISTINCT purchase_date) AS source_days,
           COUNT(DISTINCT CASE WHEN is_delivered = 1 THEN purchase_date END) AS delivered_days
    FROM fact_orders WHERE purchase_date <= @seller_cutoff GROUP BY order_year_month
)
SELECT DATE_FORMAT(c.month_start, '%Y-%m') AS month, c.month_start, LAST_DAY(c.month_start) AS month_end,
       DAY(LAST_DAY(c.month_start)) AS calendar_days, COALESCE(source_days,0) AS source_order_days,
       COALESCE(delivered_days,0) AS delivered_order_days,
       CASE WHEN LAST_DAY(c.month_start) > @seller_cutoff THEN 'cutoff_partial_month'
            WHEN source_orders IS NULL THEN 'no_source_orders'
            WHEN source_days < DAY(LAST_DAY(c.month_start)) THEN 'incomplete_order_days'
            WHEN delivered_days < DAY(LAST_DAY(c.month_start)) THEN 'incomplete_delivered_days'
            ELSE 'complete' END AS coverage_status
FROM calendar AS c LEFT JOIN counts AS n ON n.order_year_month = DATE_FORMAT(c.month_start, '%Y-%m')
ORDER BY c.month_start;

-- @candidate
CREATE TABLE _s7_build_seller_operation (
    scope VARCHAR(12) NOT NULL,
    seller_id VARCHAR(64) NOT NULL,
    seller_state VARCHAR(16),
    seller_city VARCHAR(255),
    gmv_brl DECIMAL(28,2) NOT NULL,
    orders BIGINT UNSIGNED NOT NULL,
    customers BIGINT UNSIGNED NOT NULL,
    units BIGINT UNSIGNED NOT NULL,
    products BIGINT UNSIGNED NOT NULL,
    categories BIGINT UNSIGNED NOT NULL,
    first_date DATE,
    last_date DATE,
    recency_days SMALLINT UNSIGNED,
    active_months SMALLINT UNSIGNED NOT NULL,
    recent_30_gmv_brl DECIMAL(28,2),
    recent_60_gmv_brl DECIMAL(28,2),
    recent_90_gmv_brl DECIMAL(28,2),
    recent_30_orders BIGINT UNSIGNED,
    recent_60_orders BIGINT UNSIGNED,
    recent_90_orders BIGINT UNSIGNED,
    customer_states SMALLINT UNSIGNED NOT NULL,
    customer_cities BIGINT UNSIGNED NOT NULL,
    avg_order_gmv_brl DECIMAL(28,2),
    avg_unit_gmv_brl DECIMAL(28,2),
    main_category_id VARCHAR(100),
    main_category_share DECIMAL(16,10),
    category_hhi DECIMAL(16,10),
    category_entropy DECIMAL(16,10),
    main_customer_state VARCHAR(16),
    market_hhi DECIMAL(16,10),
    share_multi_orders DECIMAL(16,10),
    PRIMARY KEY (scope, seller_id),
    KEY idx_s7_op_state (scope, seller_state),
    KEY idx_s7_op_gmv (scope, gmv_brl)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

-- @candidate
CREATE TABLE _s7_build_seller_monthly (
    scope VARCHAR(12) NOT NULL,
    seller_id VARCHAR(64) NOT NULL,
    purchase_month CHAR(7) NOT NULL,
    coverage_status VARCHAR(32) NOT NULL,
    prior_coverage_status VARCHAR(32),
    gmv_brl DECIMAL(28,2) NOT NULL,
    prior_gmv_brl DECIMAL(28,2),
    order_count BIGINT UNSIGNED NOT NULL,
    buyer_count BIGINT UNSIGNED NOT NULL,
    item_count BIGINT UNSIGNED NOT NULL,
    unique_products BIGINT UNSIGNED NOT NULL,
    unique_categories BIGINT UNSIGNED NOT NULL,
    active_seller BOOLEAN NOT NULL,
    activity_state VARCHAR(32) NOT NULL,
    comparison_eligible BOOLEAN NOT NULL,
    gmv_mom_pct DECIMAL(28,8),
    PRIMARY KEY (scope,seller_id,purchase_month),
    KEY idx_s7_month (scope,purchase_month,activity_state)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

-- @candidate
CREATE TABLE _s7_build_seller_category (
    scope VARCHAR(12) NOT NULL,
    seller_id VARCHAR(64) NOT NULL,
    category_id VARCHAR(100) NOT NULL,
    gmv_brl DECIMAL(28,2) NOT NULL,
    orders BIGINT UNSIGNED NOT NULL,
    products BIGINT UNSIGNED NOT NULL,
    units BIGINT UNSIGNED NOT NULL,
    within_seller_share DECIMAL(16,10),
    recent_90_gmv_brl DECIMAL(28,2) NOT NULL,
    prior_90_gmv_brl DECIMAL(28,2) NOT NULL,
    recent_category_share DECIMAL(16,10),
    prior_category_share DECIMAL(16,10),
    PRIMARY KEY (scope,seller_id,category_id),
    KEY idx_s7_category_seller (scope,category_id,seller_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

-- @candidate
CREATE TABLE _s7_build_seller_cohort (
    scope VARCHAR(12) NOT NULL,
    cohort_month CHAR(7) NOT NULL,
    month_offset SMALLINT UNSIGNED NOT NULL,
    observation_month CHAR(7) NOT NULL,
    coverage_status VARCHAR(32) NOT NULL,
    cohort_sellers BIGINT UNSIGNED NOT NULL,
    active_sellers BIGINT UNSIGNED,
    active_rate_pct DECIMAL(16,8),
    complete_observation BOOLEAN NOT NULL,
    PRIMARY KEY (scope,cohort_month,month_offset),
    KEY idx_s7_cohort_offset (scope,month_offset)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

-- @candidate
CREATE TABLE _s7_build_seller_segmentation (
    scope VARCHAR(12) NOT NULL,
    seller_id VARCHAR(64) NOT NULL,
    segment_code VARCHAR(40) NOT NULL,
    segment_label VARCHAR(40) NOT NULL,
    priority SMALLINT UNSIGNED NOT NULL,
    quality_code VARCHAR(40) NOT NULL,
    quality_label VARCHAR(40) NOT NULL,
    quality_source_scope VARCHAR(12) NOT NULL,
    quality_eligible BOOLEAN NOT NULL,
    gmv_brl DECIMAL(28,2) NOT NULL,
    orders BIGINT UNSIGNED NOT NULL,
    observation_days SMALLINT UNSIGNED,
    recency_days SMALLINT UNSIGNED,
    growth_90_pct DECIMAL(28,8),
    action VARCHAR(400),
    PRIMARY KEY (scope,seller_id),
    KEY idx_s7_seg_business (scope,segment_code),
    KEY idx_s7_seg_quality (scope,quality_code)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

-- @candidate
CREATE TABLE _s7_build_category_competition (
    scope VARCHAR(12) NOT NULL,
    category_id VARCHAR(100) NOT NULL,
    category_label VARCHAR(100) NOT NULL,
    gmv_brl DECIMAL(28,2) NOT NULL,
    orders BIGINT UNSIGNED NOT NULL,
    sellers BIGINT UNSIGNED NOT NULL,
    products BIGINT UNSIGNED NOT NULL,
    units BIGINT UNSIGNED NOT NULL,
    top5_share DECIMAL(16,10),
    hhi DECIMAL(16,10),
    gini DECIMAL(16,10),
    effective_sellers DECIMAL(24,10),
    eligible BOOLEAN NOT NULL,
    quadrant VARCHAR(40) NOT NULL,
    PRIMARY KEY (scope,category_id),
    KEY idx_s7_competition (scope,quadrant,gmv_brl)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
