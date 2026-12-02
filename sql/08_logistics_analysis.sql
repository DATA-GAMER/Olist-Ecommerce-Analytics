-- Olist 第八阶段 | MySQL 8.0.36 严格模式
-- 统一入口 src/08_export_logistics_analysis.py
-- 上游只读。先聚合商品与可见评价，再关联订单。候选表通过检查后原子发布。
USE ecommerce_analysis;
SET @logistics_cutoff = DATE('2018-07-31');
SET @logistics_next = DATE_ADD(@logistics_cutoff, INTERVAL 1 DAY);

CREATE TEMPORARY TABLE _s8_zip (
    customer_id VARCHAR(64) PRIMARY KEY,
    customer_zip_code_prefix VARCHAR(16)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
INSERT INTO _s8_zip SELECT TRIM(customer_id), NULLIF(TRIM(customer_zip_code_prefix), '') FROM customers;

CREATE TEMPORARY TABLE _s8_item_order (
    order_id VARCHAR(64) PRIMARY KEY,
    item_count BIGINT UNSIGNED NOT NULL,
    product_count BIGINT UNSIGNED NOT NULL,
    seller_count BIGINT UNSIGNED NOT NULL,
    category_count BIGINT UNSIGNED NOT NULL,
    single_seller_id VARCHAR(64),
    item_amount DECIMAL(16,2),
    freight_amount DECIMAL(16,2),
    weight_g DECIMAL(20,0),
    volume_cm3 DECIMAL(30,0),
    length_sum_cm DECIMAL(20,0),
    width_sum_cm DECIMAL(20,0),
    height_sum_cm DECIMAL(20,0),
    max_item_edge_cm INT UNSIGNED,
    invalid_weight_items INT UNSIGNED NOT NULL,
    invalid_dimensions_items INT UNSIGNED NOT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
INSERT INTO _s8_item_order
WITH item_dimensions AS (
    SELECT i.order_id,i.product_id,i.seller_id,i.category_id,i.price,i.freight_value,
           p.product_weight_g AS w,p.product_length_cm AS l,p.product_height_cm AS h,p.product_width_cm AS d,
           (COALESCE(p.product_weight_g,0) > 0) AS weight_valid,
           (COALESCE(p.product_length_cm,0) > 0 AND COALESCE(p.product_height_cm,0) > 0
            AND COALESCE(p.product_width_cm,0) > 0) AS size_valid
    FROM fact_order_items AS i LEFT JOIN dim_products AS p ON p.product_id=i.product_id
)
SELECT order_id,COUNT(*),COUNT(DISTINCT product_id),COUNT(DISTINCT seller_id),COUNT(DISTINCT category_id),
       IF(COUNT(DISTINCT seller_id)=1,MIN(seller_id),NULL),
       IF(COUNT(price)=COUNT(*),SUM(price),NULL),IF(COUNT(freight_value)=COUNT(*),SUM(freight_value),NULL),
       IF(MIN(weight_valid)=1,SUM(w),NULL),
       IF(MIN(size_valid)=1,SUM(CAST(l AS DECIMAL(10,0))*h*d),NULL),
       IF(MIN(size_valid)=1,SUM(l),NULL), IF(MIN(size_valid)=1,SUM(d),NULL), IF(MIN(size_valid)=1,SUM(h),NULL),
       IF(MIN(size_valid)=1,MAX(GREATEST(l,h,d)),NULL),
       SUM(weight_valid=0),SUM(size_valid=0)
FROM item_dimensions GROUP BY order_id;

CREATE TEMPORARY TABLE _s8_primary_category (
    order_id VARCHAR(64) PRIMARY KEY,
    category_id VARCHAR(100) NOT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
INSERT INTO _s8_primary_category
WITH totals AS (
    SELECT order_id,category_id,SUM(price) AS gmv,COUNT(*) AS units
    FROM fact_order_items GROUP BY order_id,category_id
), ranked AS (
    SELECT order_id,category_id,ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY gmv DESC,units DESC,category_id) AS priority
    FROM totals
)
SELECT order_id,category_id FROM ranked WHERE priority=1;

-- 使用第七阶段已验证的评分及时间格式规则。来源事件可见时点为答复时间。
CREATE TEMPORARY TABLE _s8_review (
    order_id VARCHAR(64) PRIMARY KEY,
    asof_review_score DECIMAL(10,6) NOT NULL,
    asof_review_latest DATETIME NOT NULL,
    asof_review_count INT UNSIGNED NOT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
INSERT INTO _s8_review
WITH review_text AS (
    SELECT CONVERT(TRIM(order_id) USING utf8mb4) COLLATE utf8mb4_bin AS order_id,
           TRIM(review_answer_timestamp) AS answer_text, TRIM(review_score) AS score_text
    FROM order_reviews WHERE CHAR_LENGTH(TRIM(review_score))=1 AND REGEXP_LIKE(TRIM(review_score),'^[1-5]$','c')
), parsed AS (
    SELECT order_id,CAST(score_text AS UNSIGNED) AS score,
           CASE WHEN CHAR_LENGTH(answer_text)=19 AND REGEXP_LIKE(answer_text,
                '^[1-9][0-9]{3}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01]) ([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]$','c')
                THEN CASE WHEN CAST(SUBSTRING(answer_text,9,2) AS UNSIGNED)<=DAY(LAST_DAY(CONCAT(LEFT(answer_text,7),'-01')))
                     THEN STR_TO_DATE(answer_text,'%Y-%m-%d %H:%i:%s') END END AS answer_time
    FROM review_text
)
SELECT p.order_id,ROUND(AVG(p.score + 0.000000),6),MAX(p.answer_time),COUNT(*)
FROM parsed AS p JOIN fact_orders AS o ON o.order_id=p.order_id
WHERE p.answer_time>=o.purchase_time AND p.answer_time<@logistics_next
GROUP BY p.order_id;

-- @source orders
SELECT o.order_id,o.customer_id,o.customer_unique_id,o.order_status,o.purchase_date,
       o.order_year_month AS purchase_month,o.purchase_time,o.approved_time,o.carrier_time,o.delivery_time,
       o.estimated_delivery_time,o.purchase_time_quality,o.approved_time_quality,o.carrier_time_quality,
       o.delivery_time_quality,o.estimated_delivery_time_quality,o.is_delivered,o.is_late_delivery AS upstream_late,
       o.item_amount AS upstream_item_amount,o.freight_amount AS upstream_freight_amount,
       o.item_count AS upstream_item_count,o.seller_count AS upstream_seller_count,
       o.customer_state,o.customer_city,z.customer_zip_code_prefix,i.single_seller_id,
       s.seller_zip_code_prefix,s.seller_state,i.item_amount,i.freight_amount,
       COALESCE(i.item_count,0) AS item_count,COALESCE(i.product_count,0) AS product_count,
       COALESCE(i.seller_count,0) AS seller_count,COALESCE(i.category_count,0) AS category_count,
       COALESCE(p.category_id,'__unknown__') AS primary_category_id,
       COALESCE(c.category_name_en,c.category_name_pt,'未知品类') AS primary_category_label,
       i.weight_g,i.volume_cm3,i.length_sum_cm,i.width_sum_cm,i.height_sum_cm,i.max_item_edge_cm,
       COALESCE(i.invalid_weight_items,0) AS invalid_weight_items,
       COALESCE(i.invalid_dimensions_items,0) AS invalid_dimensions_items,
       o.avg_review_score AS final_review_score,o.valid_review_count AS final_review_count,
       r.asof_review_score,r.asof_review_latest,COALESCE(r.asof_review_count,0) AS asof_review_count
FROM fact_orders AS o
LEFT JOIN _s8_zip AS z ON z.customer_id=o.customer_id
LEFT JOIN _s8_item_order AS i ON i.order_id=o.order_id
LEFT JOIN _s8_primary_category AS p ON p.order_id=o.order_id
LEFT JOIN dim_categories AS c ON c.category_id=p.category_id
LEFT JOIN dim_sellers AS s ON s.seller_id=i.single_seller_id
LEFT JOIN _s8_review AS r ON r.order_id=o.order_id
ORDER BY o.order_id;

-- @source coverage
SELECT order_year_month AS purchase_month,COUNT(DISTINCT purchase_date) AS purchase_dates,
       COUNT(*) AS all_orders,SUM(is_delivered=1) AS final_delivered_orders,
       COUNT(DISTINCT CASE WHEN is_delivered=1 THEN purchase_date END) AS delivered_purchase_dates
FROM fact_orders WHERE purchase_date IS NOT NULL GROUP BY order_year_month ORDER BY order_year_month;

-- @source geo
SELECT geolocation_zip_code_prefix AS postal_prefix,geolocation_lat AS latitude,geolocation_lng AS longitude,
       geolocation_city AS city,geolocation_state AS state FROM geolocation;

-- @source sellers
SELECT s.seller_id,s.segment_code,s.segment_label,s.priority,s.quality_code,s.quality_label,
       s.quality_source_scope,s.quality_eligible,o.gmv_brl,o.orders,o.seller_state,o.seller_city
FROM fact_seller_segmentation AS s JOIN fact_seller_operation AS o
  ON o.scope=s.scope AND o.seller_id=s.seller_id
WHERE s.scope='strict' ORDER BY s.seller_id;

-- @source independent
SELECT 'main' AS analysis_scope,COUNT(*) AS orders,COUNT(DISTINCT customer_unique_id) AS buyers,
       SUM(item_amount) AS item_amount,SUM(freight_amount) AS freight_amount
FROM fact_orders WHERE purchase_date<=@logistics_cutoff AND is_delivered=1
UNION ALL
SELECT 'strict',COUNT(*),COUNT(DISTINCT customer_unique_id),SUM(item_amount),SUM(freight_amount)
FROM fact_orders WHERE purchase_date<=@logistics_cutoff AND is_delivered=1
  AND delivery_time>=purchase_time AND delivery_time<@logistics_next
UNION ALL
SELECT 'lifecycle',COUNT(*),COUNT(DISTINCT customer_unique_id),SUM(item_amount),SUM(freight_amount)
FROM fact_orders WHERE purchase_date<=@logistics_cutoff;

-- @source previous
SELECT COUNT(is_late_delivery) AS delivery_n,SUM(is_late_delivery) AS late_n
FROM fact_orders WHERE purchase_date<=@logistics_cutoff AND is_delivered=1
  AND delivery_time>=purchase_time AND delivery_time<@logistics_next AND seller_count=1;

-- @candidate
CREATE TABLE _s8_build_order_fulfillment (
    analysis_scope VARCHAR(12) NOT NULL,
    order_id VARCHAR(64) NOT NULL,
    customer_id VARCHAR(64) NOT NULL,
    customer_unique_id VARCHAR(64),
    order_status VARCHAR(32),
    status_as_of VARCHAR(40) NOT NULL,
    promise_as_of VARCHAR(40) NOT NULL,
    reference_date DATE NOT NULL,
    purchase_date DATE NOT NULL,
    purchase_month CHAR(7) NOT NULL,
    purchase_time DATETIME NOT NULL,
    approved_time DATETIME,
    carrier_time DATETIME,
    delivery_time DATETIME,
    estimated_delivery_time DATETIME,
    approval_hours DECIMAL(16,6),
    handling_hours DECIMAL(16,6),
    shipping_hours DECIMAL(16,6),
    fulfillment_hours DECIMAL(16,6),
    promised_delivery_days INT UNSIGNED,
    actual_delivery_days INT UNSIGNED,
    delivery_delay_days INT,
    late_delivery_flag TINYINT UNSIGNED,
    severe_delay_flag TINYINT UNSIGNED,
    delay_band VARCHAR(30),
    order_complete TINYINT UNSIGNED NOT NULL,
    item_amount DECIMAL(16,2),
    freight_amount DECIMAL(16,2),
    freight_share DECIMAL(12,8),
    item_count INT UNSIGNED NOT NULL,
    product_count INT UNSIGNED NOT NULL,
    seller_count INT UNSIGNED NOT NULL,
    category_count INT UNSIGNED NOT NULL,
    is_single_seller TINYINT UNSIGNED NOT NULL,
    is_multi_seller TINYINT UNSIGNED NOT NULL,
    single_seller_id VARCHAR(64),
    primary_category_id VARCHAR(100) NOT NULL,
    primary_category_label VARCHAR(100) NOT NULL,
    weight_g DECIMAL(20,0),
    volume_cm3 DECIMAL(30,0),
    max_item_edge_cm INT UNSIGNED,
    dimensions_complete TINYINT UNSIGNED NOT NULL,
    customer_state VARCHAR(16),
    customer_city VARCHAR(255),
    seller_state VARCHAR(16),
    customer_zip_code_prefix VARCHAR(16),
    seller_zip_code_prefix VARCHAR(16),
    is_interstate TINYINT UNSIGNED,
    distance_km DECIMAL(14,5),
    geo_complete TINYINT UNSIGNED NOT NULL,
    review_score DECIMAL(10,6),
    review_count INT UNSIGNED NOT NULL,
    review_latest_time DATETIME,
    reviewed_flag TINYINT UNSIGNED NOT NULL,
    low_review_flag TINYINT UNSIGNED,
    PRIMARY KEY (analysis_scope,order_id),
    KEY idx_s8_order (order_id),
    KEY idx_s8_purchase (analysis_scope,purchase_date),
    KEY idx_s8_delivery (analysis_scope,delivery_time),
    KEY idx_s8_seller (analysis_scope,single_seller_id),
    KEY idx_s8_route (analysis_scope,seller_state,customer_state),
    KEY idx_s8_category (analysis_scope,primary_category_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
-- @candidate
CREATE TABLE _s8_build_logistics_monthly (
    analysis_scope VARCHAR(12) NOT NULL,
    month_basis VARCHAR(16) NOT NULL,
    month_key CHAR(7) NOT NULL,
    orders INT UNSIGNED NOT NULL,
    delivered_orders INT UNSIGNED NOT NULL,
    evaluable_orders INT UNSIGNED NOT NULL,
    late_orders INT UNSIGNED NOT NULL,
    severe_orders INT UNSIGNED NOT NULL,
    late_rate DECIMAL(12,8),
    severe_rate DECIMAL(12,8),
    median_fulfillment_hours DECIMAL(16,6),
    p90_fulfillment_hours DECIMAL(16,6),
    mean_approval_hours DECIMAL(16,6),
    mean_handling_hours DECIMAL(16,6),
    mean_shipping_hours DECIMAL(16,6),
    item_amount_brl DECIMAL(16,2),
    freight_amount_brl DECIMAL(16,2),
    average_freight_brl DECIMAL(16,6),
    freight_share DECIMAL(12,8),
    observation_status VARCHAR(80),
    PRIMARY KEY (analysis_scope,month_basis,month_key),
    KEY idx_s8_month (month_key)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

-- @candidate
CREATE TABLE _s8_build_logistics_route (
    analysis_scope VARCHAR(12) NOT NULL,
    seller_state VARCHAR(16) NOT NULL,
    customer_state VARCHAR(16) NOT NULL,
    orders INT UNSIGNED NOT NULL,
    evaluable_orders INT UNSIGNED NOT NULL,
    late_orders INT UNSIGNED NOT NULL,
    gmv_brl DECIMAL(16,2),
    late_rate_pct DECIMAL(12,6),
    severe_orders INT UNSIGNED NOT NULL,
    severe_rate_pct DECIMAL(12,6),
    average_freight_brl DECIMAL(16,6),
    median_delivery_days DECIMAL(16,6),
    p90_delivery_days DECIMAL(16,6),
    late_ci_low_pct DECIMAL(12,6),
    late_ci_high_pct DECIMAL(12,6),
    PRIMARY KEY (analysis_scope,seller_state,customer_state),
    KEY idx_s8_route_destination (analysis_scope,customer_state)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

-- @candidate
CREATE TABLE _s8_build_logistics_category (
    analysis_scope VARCHAR(12) NOT NULL,
    primary_category_id VARCHAR(100) NOT NULL,
    primary_category_label VARCHAR(100) NOT NULL,
    orders INT UNSIGNED NOT NULL,
    evaluable_orders INT UNSIGNED NOT NULL,
    late_orders INT UNSIGNED NOT NULL,
    gmv_brl DECIMAL(16,2),
    late_rate_pct DECIMAL(12,6),
    severe_orders INT UNSIGNED NOT NULL,
    severe_rate_pct DECIMAL(12,6),
    average_freight_brl DECIMAL(16,6),
    median_delivery_days DECIMAL(16,6),
    p90_delivery_days DECIMAL(16,6),
    late_ci_low_pct DECIMAL(12,6),
    late_ci_high_pct DECIMAL(12,6),
    PRIMARY KEY (analysis_scope,primary_category_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

-- @candidate
CREATE TABLE _s8_build_logistics_bottleneck (
    analysis_scope VARCHAR(12) NOT NULL,
    order_id VARCHAR(64) NOT NULL,
    diagnosis VARCHAR(36) NOT NULL,
    approval_reference_p90 DECIMAL(16,6),
    handling_reference_p90 DECIMAL(16,6),
    shipping_reference_p90 DECIMAL(16,6),
    PRIMARY KEY (analysis_scope,order_id),
    KEY idx_s8_diagnosis (analysis_scope,diagnosis)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

-- @candidate
CREATE TABLE _s8_build_logistics_action (
    analysis_scope VARCHAR(12) NOT NULL,
    action_type VARCHAR(16) NOT NULL,
    action_key VARCHAR(128) NOT NULL,
    reference_date DATE NOT NULL,
    action_payload JSON NOT NULL,
    PRIMARY KEY (analysis_scope,action_type,action_key)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
