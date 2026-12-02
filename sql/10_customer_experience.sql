-- Olist phase 10, MySQL 8.0.36. Use src/10_export_customer_experience.py.
-- All upstream queries are read-only and all durable writes use phase 10 candidates.
USE ecommerce_analysis;

-- @source orders
SELECT f.analysis_scope,f.order_id,f.customer_unique_id,f.reference_date,f.purchase_time,f.purchase_month,
       f.customer_state,f.seller_state,f.single_seller_id,f.is_interstate,f.distance_km,
       f.seller_count,f.is_multi_seller,f.primary_category_id,f.primary_category_label,
       f.item_count,f.item_amount,f.freight_amount,f.freight_share,f.weight_g,f.volume_cm3,
       f.delivery_time,f.delivery_delay_days,f.delay_band,f.promised_delivery_days,f.actual_delivery_days,
       f.late_delivery_flag,f.severe_delay_flag,f.approval_hours,f.handling_hours,f.shipping_hours,
       f.fulfillment_hours,f.order_complete,b.diagnosis,f.review_score AS legacy_review_score,
       f.review_count AS legacy_review_count
FROM fact_order_fulfillment AS f
LEFT JOIN fact_logistics_bottleneck AS b ON b.analysis_scope=f.analysis_scope AND b.order_id=f.order_id
WHERE f.analysis_scope IN ('main','strict') ORDER BY f.analysis_scope,f.order_id;

-- @source clocks
SELECT order_id,customer_unique_id,purchase_time,delivery_time FROM fact_orders ORDER BY order_id;

-- @source reviews
SELECT review_id,order_id,review_score,review_comment_title,review_comment_message,
       review_creation_date,review_answer_timestamp
FROM order_reviews ORDER BY order_id,review_id;

-- @source payments
WITH parsed AS (
    SELECT CONVERT(TRIM(order_id) USING utf8mb4) COLLATE utf8mb4_bin AS order_id,
           NULLIF(TRIM(payment_type),'') AS method,
           CASE WHEN REGEXP_LIKE(TRIM(payment_installments),'^[0-9]{1,5}([.]0+)?$','c')
                THEN CAST(SUBSTRING_INDEX(TRIM(payment_installments),'.',1) AS UNSIGNED) END AS installments
    FROM order_payments
)
SELECT order_id,COUNT(*) AS payment_rows,COUNT(DISTINCT method) AS payment_method_n,
       CASE WHEN COUNT(DISTINCT method)>1 THEN 'multiple' ELSE MIN(method) END AS payment_method,
       CASE WHEN COUNT(installments)=COUNT(*) THEN MAX(installments) END AS installments,
       SUM(installments IS NULL) AS invalid_installment_rows
FROM parsed GROUP BY order_id ORDER BY order_id;

-- @source sellers
SELECT o.seller_id,o.gmv_brl AS seller_gmv_brl,o.orders AS seller_orders,t.segment_label,t.quality_label
FROM fact_seller_operation AS o
JOIN fact_seller_segmentation AS t ON t.scope=o.scope AND t.seller_id=o.seller_id
WHERE o.scope='strict' ORDER BY o.seller_id;

-- @source logistics_actions
SELECT action_type,action_key FROM fact_logistics_action WHERE analysis_scope='strict' ORDER BY action_type,action_key;

-- @source ml_predictions
SELECT p.scenario,p.order_id,p.prediction_time,p.risk_tier,p.probability,s.included AS model_test_eligible
FROM fact_ml_order_predictions AS p
JOIN fact_ml_dataset_split AS s ON s.run_id=p.run_id AND s.scenario=p.scenario AND s.order_id=p.order_id
WHERE p.scenario IN ('T0','T1','T2') AND p.model_variant=p.scenario AND p.split='test'
ORDER BY p.scenario,p.order_id;

-- @candidate
CREATE TABLE _s10_build_customer_review_analysis (
    run_id VARCHAR(24) NOT NULL,
    analysis_scope VARCHAR(12) NOT NULL,
    order_id VARCHAR(64) NOT NULL,
    customer_unique_id VARCHAR(64),
    reference_date DATE NOT NULL,
    purchase_month CHAR(7) NOT NULL,
    purchase_time DATETIME NOT NULL,
    customer_state VARCHAR(16),
    seller_state VARCHAR(16),
    seller_count SMALLINT UNSIGNED NOT NULL,
    single_seller_id VARCHAR(64),
    is_interstate TINYINT UNSIGNED,
    distance_km DECIMAL(14,5),
    primary_category_id VARCHAR(100) NOT NULL,
    review_id VARCHAR(64),
    text_id VARCHAR(48),
    review_score TINYINT UNSIGNED,
    legacy_review_score DECIMAL(10,6),
    last_review_score TINYINT UNSIGNED,
    review_creation_date DATETIME,
    review_answer_timestamp DATETIME,
    reviewed_flag TINYINT UNSIGNED NOT NULL,
    valid_review_flag TINYINT UNSIGNED NOT NULL,
    review_available_flag TINYINT UNSIGNED NOT NULL,
    multiple_review_flag TINYINT UNSIGNED NOT NULL,
    raw_review_count INT UNSIGNED NOT NULL,
    eligible_review_count INT UNSIGNED NOT NULL,
    review_time_order VARCHAR(20) NOT NULL,
    review_after_delivery_flag TINYINT UNSIGNED,
    negative_review_flag TINYINT UNSIGNED,
    neutral_review_flag TINYINT UNSIGNED,
    positive_review_flag TINYINT UNSIGNED,
    severe_review_flag TINYINT UNSIGNED,
    review_text_available TINYINT UNSIGNED NOT NULL,
    review_text_length INT UNSIGNED,
    delivery_time DATETIME,
    approval_hours DECIMAL(16,6),
    handling_hours DECIMAL(16,6),
    shipping_hours DECIMAL(16,6),
    fulfillment_hours DECIMAL(16,6),
    promised_delivery_days INT UNSIGNED,
    actual_delivery_days INT UNSIGNED,
    delivery_delay_days INT,
    late_delivery_flag TINYINT UNSIGNED,
    severe_delay_flag TINYINT UNSIGNED,
    delay_band VARCHAR(40),
    diagnosis VARCHAR(36),
    order_complete TINYINT UNSIGNED NOT NULL,
    item_amount DECIMAL(16,2),
    freight_amount DECIMAL(16,2),
    freight_share DECIMAL(12,8),
    item_count INT UNSIGNED NOT NULL,
    weight_g DECIMAL(20,0),
    volume_cm3 DECIMAL(30,0),
    payment_method VARCHAR(32),
    installments INT UNSIGNED,
    prior_purchase_count INT UNSIGNED NOT NULL,
    prior_confirmed_purchases INT UNSIGNED NOT NULL,
    first_observed_purchase TINYINT UNSIGNED,
    PRIMARY KEY (analysis_scope,order_id),
    KEY idx_s10_review_order (order_id),
    KEY idx_s10_review_month (analysis_scope,purchase_month,review_time_order),
    KEY idx_s10_category (analysis_scope,primary_category_id),
    KEY idx_s10_seller (analysis_scope,single_seller_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

-- @candidate
CREATE TABLE _s10_build_customer_review_monthly (
    run_id VARCHAR(24) NOT NULL,
    analysis_scope VARCHAR(12) NOT NULL,
    purchase_month CHAR(7) NOT NULL,
    orders INT UNSIGNED NOT NULL,
    reviewed_orders INT UNSIGNED NOT NULL,
    negative_orders INT UNSIGNED NOT NULL,
    positive_orders INT UNSIGNED NOT NULL,
    mean_score DECIMAL(12,8),
    review_rate DECIMAL(12,8),
    negative_rate DECIMAL(12,8),
    details JSON NOT NULL,
    PRIMARY KEY (analysis_scope,purchase_month)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

-- @candidate
CREATE TABLE _s10_build_customer_review_dimension (
    run_id VARCHAR(24) NOT NULL,
    analysis_scope VARCHAR(12) NOT NULL,
    dimension VARCHAR(40) NOT NULL,
    group_key VARCHAR(160) NOT NULL,
    orders INT UNSIGNED NOT NULL,
    reviewed_orders INT UNSIGNED NOT NULL,
    negative_orders INT UNSIGNED NOT NULL,
    negative_rate DECIMAL(12,8),
    details JSON NOT NULL,
    PRIMARY KEY (analysis_scope,dimension,group_key),
    KEY idx_s10_dim_risk(analysis_scope,dimension,negative_rate)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

-- @candidate
CREATE TABLE _s10_build_review_text_analysis (
    run_id VARCHAR(24) NOT NULL,
    text_id VARCHAR(48) NOT NULL,
    analysis_scope VARCHAR(12) NOT NULL,
    order_id VARCHAR(64) NOT NULL,
    review_id VARCHAR(64),
    clean_text_length INT UNSIGNED NOT NULL,
    usable_text TINYINT UNSIGNED NOT NULL,
    complaint_count INT UNSIGNED NOT NULL,
    text_fingerprint CHAR(64) NOT NULL,
    validation_status VARCHAR(35) NOT NULL,
    PRIMARY KEY (text_id),
    KEY idx_s10_text_order (analysis_scope,order_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

-- @candidate
CREATE TABLE _s10_build_review_topic (
    run_id VARCHAR(24) NOT NULL,
    source_method VARCHAR(24) NOT NULL,
    topic_id VARCHAR(24) NOT NULL,
    analysis_scope VARCHAR(12) NOT NULL,
    topic_label VARCHAR(200) NOT NULL,
    validation_status VARCHAR(35) NOT NULL,
    topic_payload JSON NOT NULL,
    PRIMARY KEY (source_method,topic_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

-- @candidate
CREATE TABLE _s10_build_review_complaint_bridge (
    run_id VARCHAR(24) NOT NULL,
    text_id VARCHAR(48) NOT NULL,
    complaint_label VARCHAR(50) NOT NULL,
    label_source VARCHAR(24) NOT NULL,
    validation_status VARCHAR(35) NOT NULL,
    evidence CHAR(64),
    PRIMARY KEY (text_id,complaint_label,label_source),
    KEY idx_s10_complaint_label (complaint_label)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

-- @candidate
CREATE TABLE _s10_build_customer_experience_action (
    run_id VARCHAR(24) NOT NULL,
    action_type VARCHAR(20) NOT NULL,
    entity_key VARCHAR(160) NOT NULL,
    analysis_scope VARCHAR(12) NOT NULL,
    reference_date DATE NOT NULL,
    reviewed_orders INT UNSIGNED NOT NULL,
    negative_orders INT UNSIGNED NOT NULL,
    negative_rate DECIMAL(12,8),
    action_payload JSON NOT NULL,
    PRIMARY KEY (action_type,entity_key),
    KEY idx_s10_action_rate (action_type,negative_rate)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
