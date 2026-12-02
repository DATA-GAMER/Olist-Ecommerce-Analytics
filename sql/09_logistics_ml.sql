-- Olist phase 09, MySQL 8.0.36. Run through src/09_export_logistics_ml.py.
-- The SELECTs are read-only. All writes go to phase 09 candidate tables.
USE ecommerce_analysis;

-- @source orders
SELECT l.order_id,l.purchase_time,l.approved_time,l.carrier_time,l.delivery_time,l.purchase_month,
       l.late_delivery_flag,l.severe_delay_flag,l.actual_delivery_days,l.fulfillment_hours,
       l.item_amount,l.freight_amount,l.freight_share,l.item_count,l.seller_count,l.single_seller_id,
       l.customer_state,l.seller_state,l.is_interstate,l.distance_km,l.primary_category_id,l.weight_g,l.volume_cm3,
       l.promised_delivery_days,l.order_complete,l.status_as_of,l.promise_as_of,
       o.order_status AS retrospective_status,o.delivery_time_quality,
       (o.delivery_time >= '2018-08-01') AS signed_after_reference,
       (s.order_id IS NOT NULL) AS strict_member,(m.order_id IS NOT NULL) AS main_member
FROM fact_order_fulfillment AS l
JOIN fact_orders AS o ON o.order_id=l.order_id
LEFT JOIN fact_order_fulfillment AS s ON s.analysis_scope='strict' AND s.order_id=l.order_id
LEFT JOIN fact_order_fulfillment AS m ON m.analysis_scope='main' AND m.order_id=l.order_id
WHERE l.analysis_scope='lifecycle' ORDER BY l.order_id;

-- @source scopes
SELECT analysis_scope, COUNT(*) AS orders, SUM(late_delivery_flag) AS late_orders,
       SUM(severe_delay_flag) AS severe_orders, SUM(seller_count=1) AS single_seller_orders
FROM fact_order_fulfillment GROUP BY analysis_scope;

-- @candidate
CREATE TABLE _s9_build_order_features (
    run_id VARCHAR(24) NOT NULL,
    model_version VARCHAR(32) NOT NULL,
    scenario CHAR(2) NOT NULL,
    order_id VARCHAR(64) NOT NULL,
    prediction_time DATETIME NOT NULL,
    feature_values JSON NOT NULL,
    PRIMARY KEY (run_id,scenario,order_id),
    KEY idx_s9_prediction (scenario,prediction_time),
    KEY idx_s9_feature_order (order_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

-- @candidate
CREATE TABLE _s9_build_dataset_split (
    run_id VARCHAR(24) NOT NULL,
    model_version VARCHAR(32) NOT NULL,
    scenario CHAR(2) NOT NULL,
    order_id VARCHAR(64) NOT NULL,
    prediction_time DATETIME,
    split VARCHAR(16) NOT NULL,
    label_cutoff DATETIME,
    included TINYINT UNSIGNED NOT NULL,
    exclusion_reason VARCHAR(65) NOT NULL,
    clock_available TINYINT UNSIGNED NOT NULL,
    PRIMARY KEY (run_id,scenario,order_id),
    KEY idx_s9_split (scenario,split,included),
    KEY idx_s9_split_order (order_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

-- @candidate
CREATE TABLE _s9_build_order_targets (
    run_id VARCHAR(24) NOT NULL,
    model_version VARCHAR(32) NOT NULL,
    order_id VARCHAR(64) NOT NULL,
    strict_member TINYINT UNSIGNED NOT NULL,
    main_member TINYINT UNSIGNED NOT NULL,
    label_state VARCHAR(65) NOT NULL,
    label_observed_at DATETIME,
    late_delivery_flag TINYINT UNSIGNED,
    severe_delay_flag TINYINT UNSIGNED,
    actual_delivery_days SMALLINT UNSIGNED,
    fulfillment_hours DECIMAL(16,6),
    PRIMARY KEY (run_id,order_id),
    KEY idx_s9_observed (label_observed_at,label_state)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

-- @candidate
CREATE TABLE _s9_build_model_metrics (
    run_id VARCHAR(24) NOT NULL,
    model_version VARCHAR(32) NOT NULL,
    scenario CHAR(2) NOT NULL,
    model_variant VARCHAR(24) NOT NULL,
    model_name VARCHAR(64) NOT NULL,
    split VARCHAR(24) NOT NULL,
    variant VARCHAR(48) NOT NULL,
    metric_values JSON NOT NULL,
    PRIMARY KEY (run_id,scenario,model_variant,model_name,split,variant),
    KEY idx_s9_metric_model (model_version,scenario)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

-- @candidate
CREATE TABLE _s9_build_order_predictions (
    run_id VARCHAR(24) NOT NULL,
    model_version VARCHAR(32) NOT NULL,
    scenario CHAR(2) NOT NULL,
    model_variant VARCHAR(24) NOT NULL,
    order_id VARCHAR(64) NOT NULL,
    split VARCHAR(24) NOT NULL,
    prediction_time DATETIME NOT NULL,
    model_name VARCHAR(64) NOT NULL,
    calibration_method VARCHAR(16) NOT NULL,
    threshold DECIMAL(18,12) NOT NULL,
    raw_probability DECIMAL(18,12) NOT NULL,
    probability DECIMAL(18,12) NOT NULL,
    risk_tier VARCHAR(18) NOT NULL,
    criterion_flag TINYINT UNSIGNED NOT NULL,
    PRIMARY KEY (run_id,scenario,model_variant,order_id),
    KEY idx_s9_prediction_risk (scenario,split,probability),
    KEY idx_s9_pred_order (order_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

-- @candidate
CREATE TABLE _s9_build_feature_importance (
    run_id VARCHAR(24) NOT NULL,
    model_version VARCHAR(32) NOT NULL,
    scenario CHAR(2) NOT NULL,
    model_variant VARCHAR(24) NOT NULL,
    model_name VARCHAR(64) NOT NULL,
    split VARCHAR(16) NOT NULL,
    method VARCHAR(32) NOT NULL,
    feature_name VARCHAR(128) NOT NULL,
    importance DECIMAL(21,12),
    importance_payload JSON NOT NULL,
    PRIMARY KEY (run_id,scenario,model_variant,model_name,split,method,feature_name)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

-- @candidate
CREATE TABLE _s9_build_risk_action (
    run_id VARCHAR(24) NOT NULL,
    model_version VARCHAR(32) NOT NULL,
    scenario CHAR(2) NOT NULL,
    order_id VARCHAR(64) NOT NULL,
    split VARCHAR(16) NOT NULL,
    prediction_time DATETIME NOT NULL,
    model_name VARCHAR(64) NOT NULL,
    probability DECIMAL(18,12) NOT NULL,
    risk_tier VARCHAR(18) NOT NULL,
    action_payload JSON NOT NULL,
    PRIMARY KEY (run_id,scenario,order_id),
    KEY idx_s9_action_priority (scenario,split,probability)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
