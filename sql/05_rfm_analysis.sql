-- Olist 用户消费行为与 RFM | MySQL 8.0.36
-- 在同一连接运行全文件，遇错即停止。CSV 和图表由 src/05_export_user_analysis.py 生成。
-- 主要观察窗纳入 2018-07-31 及以前下单且最终送达的订单，2026 年执行时间不参与 RFM。
USE ecommerce_analysis;

DROP PROCEDURE IF EXISTS _olist_build_customer_behavior;
DELIMITER $$
CREATE PROCEDURE _olist_build_customer_behavior()
SQL SECURITY INVOKER
BEGIN
    DECLARE v_order_lock, v_product_lock, v_user_lock INT DEFAULT 0;
    DECLARE v_prepared BOOLEAN DEFAULT FALSE;
    DECLARE v_saved_timeout BIGINT UNSIGNED DEFAULT NULL;
    DECLARE v_order_rows, v_item_rows, v_bad_windows, v_bad_customer_rows BIGINT DEFAULT 0;
    DECLARE v_order_gmv, v_item_gmv DECIMAL(38,2);
    DECLARE v_full_cutoff DATE;
    DECLARE v_previous VARCHAR(64) DEFAULT NULL;

    DECLARE EXIT HANDLER FOR SQLEXCEPTION
    BEGIN
        IF v_prepared THEN
            DEALLOCATE PREPARE user_publish;
        END IF;
        SET @user_publish_sql = NULL;
        IF v_saved_timeout IS NOT NULL THEN
            SET SESSION lock_wait_timeout = CAST(v_saved_timeout AS UNSIGNED);
        END IF;
        IF v_user_lock = 1 THEN
            DO RELEASE_LOCK('ecommerce_analysis.customer_behavior.build');
        END IF;
        IF v_product_lock = 1 THEN
            DO RELEASE_LOCK('ecommerce_analysis.product_analysis.build');
        END IF;
        IF v_order_lock = 1 THEN
            DO RELEASE_LOCK('ecommerce_analysis.fact_orders.build');
        END IF;
        RESIGNAL;
    END;

    SELECT GET_LOCK('ecommerce_analysis.fact_orders.build', 0) INTO v_order_lock;
    IF COALESCE(v_order_lock, 0) <> 1 THEN
        SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'Order analysis is being rebuilt';
    END IF;
    SELECT GET_LOCK('ecommerce_analysis.product_analysis.build', 0) INTO v_product_lock;
    IF COALESCE(v_product_lock, 0) <> 1 THEN
        SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'Product analysis is being rebuilt';
    END IF;
    SELECT GET_LOCK('ecommerce_analysis.customer_behavior.build', 0) INTO v_user_lock;
    IF COALESCE(v_user_lock, 0) <> 1 THEN
        SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'Customer behavior analysis is being rebuilt';
    END IF;
    IF FIND_IN_SET('STRICT_TRANS_TABLES', @@SESSION.sql_mode) = 0
       AND FIND_IN_SET('STRICT_ALL_TABLES', @@SESSION.sql_mode) = 0 THEN
        SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'MySQL strict SQL mode is required';
    END IF;

    -- 核验阶段四的来源快照及 GMV 口径后才创建分析对象。
    SELECT COUNT(*), SUM(CASE WHEN is_delivered = 1 THEN item_amount END), MAX(purchase_date),
           COUNT(CASE WHEN is_delivered = 1 AND
                           (customer_unique_id IS NULL OR purchase_date IS NULL OR purchase_time IS NULL) THEN 1 END)
    INTO v_order_rows, v_order_gmv, v_full_cutoff, v_bad_customer_rows
    FROM fact_orders;
    SELECT COUNT(*), SUM(CASE WHEN order_status = 'delivered' THEN price END)
    INTO v_item_rows, v_item_gmv
    FROM fact_order_items;
    IF v_order_rows <> 99441 OR v_item_rows <> 112650
       OR NOT (v_order_gmv <=> 13221498.11) OR NOT (v_item_gmv <=> v_order_gmv)
       OR v_bad_customer_rows <> 0 OR v_full_cutoff IS NULL OR v_full_cutoff < '2018-07-31' THEN
        SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'The accepted order or product snapshot failed preflight';
    END IF;
    SELECT 'upstream' AS stage, v_order_rows AS orders, v_item_rows AS item_lines, v_order_gmv AS delivered_gmv,
           v_full_cutoff AS last_observed_order_date;

    IF EXISTS (
        SELECT 1 FROM information_schema.TABLES
        WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'fact_customer_behavior'
          AND (TABLE_TYPE <> 'BASE TABLE' OR ENGINE <> 'InnoDB')
    ) THEN
        SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'Existing fact_customer_behavior must be an InnoDB base table';
    END IF;

    DROP TEMPORARY TABLE IF EXISTS _rfm_windows, _rfm_order_scope, _rfm_order_totals,
        _rfm_item_totals, _rfm_behavior, _rfm_audit;
    CREATE TEMPORARY TABLE _rfm_windows (
        snapshot_id VARCHAR(24) PRIMARY KEY,
        cutoff_date DATE NOT NULL,
        reference_date DATE NOT NULL,
        confirmed_delivery_only BOOLEAN NOT NULL
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
    INSERT INTO _rfm_windows VALUES
        ('main_20180731', '2018-07-31', '2018-08-01', 0),
        ('june_20180630', '2018-06-30', '2018-07-01', 0),
        ('full_snapshot', v_full_cutoff, DATE_ADD(v_full_cutoff, INTERVAL 1 DAY), 0),
        ('confirmed_20180731', '2018-07-31', '2018-08-01', 1);

    -- 订单和商品数据分别聚合。时间相同的订单以 order_id 确定稳定先后。
    CREATE TEMPORARY TABLE _rfm_order_scope (
        snapshot_id VARCHAR(24) NOT NULL,
        order_id VARCHAR(64) NOT NULL,
        customer_unique_id VARCHAR(64) NOT NULL,
        purchase_time DATETIME NOT NULL,
        purchase_date DATE NOT NULL,
        customer_state VARCHAR(16),
        item_amount DECIMAL(28,2),
        payment_amount DECIMAL(28,2),
        freight_amount DECIMAL(28,2),
        item_count BIGINT UNSIGNED NOT NULL,
        avg_review_score DECIMAL(5,4),
        delivery_days DECIMAL(12,2),
        is_late_delivery BOOLEAN,
        PRIMARY KEY (snapshot_id, order_id),
        KEY idx_user_purchases (snapshot_id, customer_unique_id, purchase_time, order_id)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

    INSERT INTO _rfm_order_scope
    SELECT w.snapshot_id, o.order_id, o.customer_unique_id, o.purchase_time, o.purchase_date,
           o.customer_state, o.item_amount, o.payment_amount, o.freight_amount, o.item_count,
           o.avg_review_score, o.delivery_days, o.is_late_delivery
    FROM _rfm_windows AS w
    JOIN fact_orders AS o ON o.purchase_date <= w.cutoff_date
    WHERE o.is_delivered = 1 AND
          (w.confirmed_delivery_only = 0 OR
           (o.delivery_time >= o.purchase_time AND o.delivery_time < w.reference_date));
    SELECT 'order_scope' AS stage, snapshot_id, COUNT(*) AS order_rows
    FROM _rfm_order_scope GROUP BY snapshot_id ORDER BY snapshot_id;

    CREATE TEMPORARY TABLE _rfm_order_totals (
        snapshot_id VARCHAR(24) NOT NULL,
        customer_unique_id VARCHAR(64) NOT NULL,
        first_purchase_date DATE NOT NULL,
        second_purchase_date DATE,
        last_purchase_date DATE NOT NULL,
        customer_state VARCHAR(16),
        order_count BIGINT UNSIGNED NOT NULL,
        order_items BIGINT UNSIGNED NOT NULL,
        known_gmv_orders BIGINT UNSIGNED NOT NULL,
        known_payment_orders BIGINT UNSIGNED NOT NULL,
        known_freight_orders BIGINT UNSIGNED NOT NULL,
        known_gmv_amount DECIMAL(38,2),
        known_payment_amount DECIMAL(38,2),
        known_freight_amount DECIMAL(38,2),
        reviewed_orders BIGINT UNSIGNED NOT NULL,
        review_score_sum DECIMAL(32,4),
        low_score_orders BIGINT UNSIGNED NOT NULL,
        delivery_observed_orders BIGINT UNSIGNED NOT NULL,
        delivery_days_sum DECIMAL(32,2),
        classifiable_delivery_orders BIGINT UNSIGNED NOT NULL,
        late_delivery_orders BIGINT UNSIGNED NOT NULL,
        PRIMARY KEY (snapshot_id, customer_unique_id)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

    INSERT INTO _rfm_order_totals
    WITH ranked_orders AS (
        SELECT s.*,
               ROW_NUMBER() OVER customer_orders AS purchase_number,
               COUNT(*) OVER (PARTITION BY snapshot_id, customer_unique_id) AS user_order_count
        FROM _rfm_order_scope AS s
        WINDOW customer_orders AS (
            PARTITION BY snapshot_id, customer_unique_id ORDER BY purchase_time, order_id
        )
    )
    SELECT snapshot_id, customer_unique_id, MIN(purchase_date),
           MAX(CASE WHEN purchase_number = 2 THEN purchase_date END), MAX(purchase_date),
           MAX(CASE WHEN purchase_number = user_order_count THEN customer_state END),
           COUNT(*), SUM(item_count), COUNT(item_amount), COUNT(payment_amount), COUNT(freight_amount),
           SUM(item_amount), SUM(payment_amount), SUM(freight_amount),
           COUNT(avg_review_score), SUM(avg_review_score),
           COUNT(CASE WHEN avg_review_score <= 2 THEN 1 END),
           COUNT(delivery_days), SUM(delivery_days), COUNT(is_late_delivery),
           COUNT(CASE WHEN is_late_delivery = 1 THEN 1 END)
    FROM ranked_orders
    GROUP BY snapshot_id, customer_unique_id;

    CREATE TEMPORARY TABLE _rfm_item_totals (
        snapshot_id VARCHAR(24) NOT NULL,
        customer_unique_id VARCHAR(64) NOT NULL,
        total_items BIGINT UNSIGNED NOT NULL,
        unique_products BIGINT UNSIGNED NOT NULL,
        unique_categories BIGINT UNSIGNED NOT NULL,
        unknown_category_items BIGINT UNSIGNED NOT NULL,
        PRIMARY KEY (snapshot_id, customer_unique_id)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

    EXPLAIN FORMAT=TREE
    SELECT s.snapshot_id, s.customer_unique_id, COUNT(*), COUNT(DISTINCT i.product_id)
    FROM _rfm_order_scope AS s JOIN fact_order_items AS i ON i.order_id = s.order_id
    GROUP BY s.snapshot_id, s.customer_unique_id;

    INSERT INTO _rfm_item_totals
    SELECT s.snapshot_id, s.customer_unique_id, COUNT(*), COUNT(DISTINCT i.product_id),
           COUNT(DISTINCT CASE WHEN i.category_id <> '__unknown__' THEN i.category_id END),
           COUNT(CASE WHEN i.category_id = '__unknown__' THEN 1 END)
    FROM _rfm_order_scope AS s JOIN fact_order_items AS i ON i.order_id = s.order_id
    GROUP BY s.snapshot_id, s.customer_unique_id;

    -- 同一类型定义用于候选事实表和分析快照，公开事实表只保留主窗口。
    IF @@SESSION.lock_wait_timeout > 10 THEN
        SET v_saved_timeout = @@SESSION.lock_wait_timeout;
        SET SESSION lock_wait_timeout = 10;
    END IF;
    DROP TABLE IF EXISTS _rfm_fact_customer_behavior_build;
    CREATE TABLE _rfm_fact_customer_behavior_build (
        customer_unique_id VARCHAR(64) PRIMARY KEY,
        first_purchase_date DATE NOT NULL,
        last_purchase_date DATE NOT NULL,
        observation_days INT UNSIGNED NOT NULL,
        customer_lifetime_days INT UNSIGNED NOT NULL,
        order_count BIGINT UNSIGNED NOT NULL,
        total_gmv DECIMAL(38,2),
        total_payment DECIMAL(38,2),
        total_freight DECIMAL(38,2),
        avg_order_value DECIMAL(38,2),
        total_items BIGINT UNSIGNED NOT NULL,
        unique_products BIGINT UNSIGNED NOT NULL,
        unique_categories BIGINT UNSIGNED NOT NULL,
        avg_review_score DECIMAL(10,6),
        reviewed_orders BIGINT UNSIGNED NOT NULL,
        avg_delivery_days DECIMAL(14,4),
        late_delivery_rate DECIMAL(12,8),
        recency_days INT UNSIGNED NOT NULL,
        avg_purchase_interval DECIMAL(14,4),
        is_repeat_customer BOOLEAN NOT NULL,
        customer_state VARCHAR(16),
        second_purchase_date DATE,
        first_to_second_days INT UNSIGNED,
        cutoff_date DATE NOT NULL,
        reference_date DATE NOT NULL,
        known_gmv_orders BIGINT UNSIGNED NOT NULL,
        known_payment_orders BIGINT UNSIGNED NOT NULL,
        known_freight_orders BIGINT UNSIGNED NOT NULL,
        known_gmv_amount DECIMAL(38,2),
        known_payment_amount DECIMAL(38,2),
        known_freight_amount DECIMAL(38,2),
        delivery_observed_orders BIGINT UNSIGNED NOT NULL,
        delivery_days_sum DECIMAL(32,2),
        classifiable_delivery_orders BIGINT UNSIGNED NOT NULL,
        late_delivery_orders BIGINT UNSIGNED NOT NULL,
        review_score_sum DECIMAL(32,4),
        low_score_orders BIGINT UNSIGNED NOT NULL,
        unknown_category_items BIGINT UNSIGNED NOT NULL,
        KEY idx_first_purchase (first_purchase_date),
        KEY idx_customer_state (customer_state)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

    CREATE TEMPORARY TABLE _rfm_behavior LIKE _rfm_fact_customer_behavior_build;
    ALTER TABLE _rfm_behavior DROP PRIMARY KEY,
        ADD COLUMN snapshot_id VARCHAR(24) NOT NULL FIRST,
        ADD PRIMARY KEY (snapshot_id, customer_unique_id);

    INSERT INTO _rfm_behavior (
        snapshot_id, customer_unique_id, first_purchase_date, last_purchase_date, observation_days,
        customer_lifetime_days, order_count, total_gmv, total_payment, total_freight, avg_order_value,
        total_items, unique_products, unique_categories, avg_review_score, reviewed_orders,
        avg_delivery_days, late_delivery_rate, recency_days, avg_purchase_interval, is_repeat_customer,
        customer_state, second_purchase_date, first_to_second_days, cutoff_date, reference_date,
        known_gmv_orders, known_payment_orders, known_freight_orders, known_gmv_amount,
        known_payment_amount, known_freight_amount, delivery_observed_orders, delivery_days_sum,
        classifiable_delivery_orders, late_delivery_orders, review_score_sum, low_score_orders,
        unknown_category_items
    )
    SELECT r.snapshot_id, r.customer_unique_id, r.first_purchase_date, r.last_purchase_date,
           DATEDIFF(w.cutoff_date, r.first_purchase_date), DATEDIFF(r.last_purchase_date, r.first_purchase_date),
           r.order_count,
           CASE WHEN r.known_gmv_orders = r.order_count THEN r.known_gmv_amount END,
           CASE WHEN r.known_payment_orders = r.order_count THEN r.known_payment_amount END,
           CASE WHEN r.known_freight_orders = r.order_count THEN r.known_freight_amount END,
           CASE WHEN r.known_gmv_orders = r.order_count
                THEN ROUND(r.known_gmv_amount / r.order_count, 2) END,
           COALESCE(i.total_items, 0), COALESCE(i.unique_products, 0), COALESCE(i.unique_categories, 0),
           r.review_score_sum / NULLIF(r.reviewed_orders, 0), r.reviewed_orders,
           r.delivery_days_sum / NULLIF(r.delivery_observed_orders, 0),
           CAST(r.late_delivery_orders AS DECIMAL(28,8)) / NULLIF(r.classifiable_delivery_orders, 0),
           DATEDIFF(w.reference_date, r.last_purchase_date),
           DATEDIFF(r.last_purchase_date, r.first_purchase_date) / NULLIF(r.order_count - 1, 0),
           r.order_count > 1, r.customer_state, r.second_purchase_date,
           DATEDIFF(r.second_purchase_date, r.first_purchase_date), w.cutoff_date, w.reference_date,
           r.known_gmv_orders, r.known_payment_orders, r.known_freight_orders, r.known_gmv_amount,
           r.known_payment_amount, r.known_freight_amount, r.delivery_observed_orders, r.delivery_days_sum,
           r.classifiable_delivery_orders, r.late_delivery_orders, r.review_score_sum, r.low_score_orders,
           COALESCE(i.unknown_category_items, 0)
    FROM _rfm_order_totals AS r
    JOIN _rfm_windows AS w ON w.snapshot_id = r.snapshot_id
    LEFT JOIN _rfm_item_totals AS i
      ON i.snapshot_id = r.snapshot_id AND i.customer_unique_id = r.customer_unique_id;

    -- 独立从 fact_orders 汇总复算，不读已选订单的中间表。
    CREATE TEMPORARY TABLE _rfm_audit (
        snapshot_id VARCHAR(24) PRIMARY KEY,
        expected_users BIGINT UNSIGNED NOT NULL,
        expected_orders BIGINT UNSIGNED NOT NULL,
        expected_repeat_users BIGINT UNSIGNED NOT NULL,
        expected_items BIGINT UNSIGNED NOT NULL,
        expected_gmv DECIMAL(38,2),
        expected_known_payment DECIMAL(38,2),
        expected_known_freight DECIMAL(38,2)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;
    INSERT INTO _rfm_audit
    WITH source_customer AS (
        SELECT w.snapshot_id, o.customer_unique_id, COUNT(*) AS orders, SUM(o.item_count) AS items,
               SUM(o.item_amount) AS gmv, SUM(o.payment_amount) AS payment, SUM(o.freight_amount) AS freight
        FROM _rfm_windows AS w JOIN fact_orders AS o ON o.purchase_date <= w.cutoff_date
        WHERE o.is_delivered = 1 AND
              (w.confirmed_delivery_only = 0 OR
               (o.delivery_time >= o.purchase_time AND o.delivery_time < w.reference_date))
        GROUP BY w.snapshot_id, o.customer_unique_id
    )
    SELECT snapshot_id, COUNT(*), SUM(orders), COUNT(CASE WHEN orders > 1 THEN 1 END),
           SUM(items), SUM(gmv), SUM(payment), SUM(freight)
    FROM source_customer GROUP BY snapshot_id;

    SELECT COUNT(*) INTO v_bad_windows
    FROM _rfm_audit AS a
    LEFT JOIN (
        SELECT snapshot_id, COUNT(*) AS users, SUM(order_count) AS orders, SUM(is_repeat_customer) AS repeats,
               SUM(total_items) AS items, SUM(total_gmv) AS gmv,
               SUM(known_payment_amount) AS payment, SUM(known_freight_amount) AS freight
        FROM _rfm_behavior GROUP BY snapshot_id
    ) AS b ON b.snapshot_id = a.snapshot_id
    WHERE NOT (b.users <=> a.expected_users) OR NOT (b.orders <=> a.expected_orders)
       OR NOT (b.repeats <=> a.expected_repeat_users) OR NOT (b.items <=> a.expected_items)
       OR NOT (b.gmv <=> a.expected_gmv) OR NOT (b.payment <=> a.expected_known_payment)
       OR NOT (b.freight <=> a.expected_known_freight);

    IF v_bad_windows <> 0 OR (SELECT COUNT(*) FROM _rfm_audit) <> (SELECT COUNT(*) FROM _rfm_windows) THEN
        SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'Customer behavior failed per-window upstream reconciliation';
    END IF;

    SELECT COUNT(*) INTO v_bad_customer_rows
    FROM _rfm_behavior AS b
    JOIN _rfm_order_totals AS r USING (snapshot_id, customer_unique_id)
    WHERE b.total_items <> r.order_items OR b.last_purchase_date > b.cutoff_date
       OR b.first_purchase_date > b.last_purchase_date OR b.recency_days < 1
       OR b.is_repeat_customer <> (b.order_count > 1)
       OR (b.order_count = 1 AND (b.second_purchase_date IS NOT NULL OR b.avg_purchase_interval IS NOT NULL))
       OR (b.order_count > 1 AND (b.second_purchase_date IS NULL OR b.avg_purchase_interval IS NULL
                                OR b.second_purchase_date NOT BETWEEN b.first_purchase_date AND b.last_purchase_date));
    IF v_bad_customer_rows <> 0 THEN
        SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'Customer behavior failed item or purchase date validation';
    END IF;
    SELECT 'candidate_validation' AS stage, 'PASS' AS verdict, a.*
    FROM _rfm_audit AS a ORDER BY snapshot_id;

    INSERT INTO _rfm_fact_customer_behavior_build
    SELECT customer_unique_id, first_purchase_date, last_purchase_date, observation_days,
           customer_lifetime_days, order_count, total_gmv, total_payment, total_freight, avg_order_value,
           total_items, unique_products, unique_categories, avg_review_score, reviewed_orders,
           avg_delivery_days, late_delivery_rate, recency_days, avg_purchase_interval, is_repeat_customer,
           customer_state, second_purchase_date, first_to_second_days, cutoff_date, reference_date,
           known_gmv_orders, known_payment_orders, known_freight_orders, known_gmv_amount,
           known_payment_amount, known_freight_amount, delivery_observed_orders, delivery_days_sum,
           classifiable_delivery_orders, late_delivery_orders, review_score_sum, low_score_orders,
           unknown_category_items
    FROM _rfm_behavior WHERE snapshot_id = 'main_20180731';

    IF EXISTS (
        SELECT 1 FROM information_schema.TABLES
        WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'fact_customer_behavior'
    ) THEN
        SET v_previous = CONCAT('fact_customer_prev_', DATE_FORMAT(SYSDATE(6), '%Y%m%d_%H%i%s_%f'),
                                '_', CONNECTION_ID());
        SET @user_publish_sql = CONCAT('RENAME TABLE fact_customer_behavior TO ', v_previous,
                                       ', _rfm_fact_customer_behavior_build TO fact_customer_behavior');
        PREPARE user_publish FROM @user_publish_sql;
        SET v_prepared = TRUE;
        EXECUTE user_publish;
        DEALLOCATE PREPARE user_publish;
        SET v_prepared = FALSE;
        SET @user_publish_sql = NULL;
    ELSE
        RENAME TABLE _rfm_fact_customer_behavior_build TO fact_customer_behavior;
    END IF;

    DROP TEMPORARY TABLE _rfm_order_scope, _rfm_order_totals, _rfm_item_totals;
    IF v_saved_timeout IS NOT NULL THEN
        SET SESSION lock_wait_timeout = CAST(v_saved_timeout AS UNSIGNED);
        SET v_saved_timeout = NULL;
    END IF;
    DO RELEASE_LOCK('ecommerce_analysis.customer_behavior.build');
    SET v_user_lock = 0;
    DO RELEASE_LOCK('ecommerce_analysis.product_analysis.build');
    SET v_product_lock = 0;
    DO RELEASE_LOCK('ecommerce_analysis.fact_orders.build');
    SET v_order_lock = 0;
    SELECT 'published' AS stage, 'PASS' AS verdict, v_previous AS retained_previous;
END$$
DELIMITER ;

CALL _olist_build_customer_behavior();
DROP PROCEDURE _olist_build_customer_behavior;

-- @export 用户消费行为宽表.csv
SELECT * FROM fact_customer_behavior ORDER BY customer_unique_id;

-- 全数据购买月份覆盖，同时观察按下单日统计的最终已送达订单。
-- @export 用户分析月份覆盖.csv
WITH RECURSIVE date_bounds AS (
    SELECT MIN(purchase_date) AS first_source_date, MAX(purchase_date) AS last_source_date
    FROM fact_orders
), calendar AS (
    SELECT DATE_SUB(first_source_date, INTERVAL (DAYOFMONTH(first_source_date) - 1) DAY) AS month_start,
           first_source_date, last_source_date
    FROM date_bounds
    UNION ALL
    SELECT DATE_ADD(month_start, INTERVAL 1 MONTH), first_source_date, last_source_date
    FROM calendar WHERE DATE_ADD(month_start, INTERVAL 1 MONTH) <= last_source_date
), order_days AS (
    SELECT order_year_month, COUNT(*) AS order_count, COUNT(DISTINCT purchase_date) AS source_days,
           COUNT(CASE WHEN is_delivered = 1 THEN 1 END) AS delivered_orders,
           COUNT(DISTINCT CASE WHEN is_delivered = 1 THEN purchase_date END) AS delivered_purchase_days,
           MIN(purchase_date) AS first_purchase_date, MAX(purchase_date) AS last_purchase_date
    FROM fact_orders WHERE purchase_date IS NOT NULL GROUP BY order_year_month
)
SELECT DATE_FORMAT(c.month_start, '%Y-%m') AS order_year_month, DAY(LAST_DAY(c.month_start)) AS calendar_days,
       o.first_purchase_date, o.last_purchase_date,
       COALESCE(o.order_count, 0) AS order_count, COALESCE(o.source_days, 0) AS source_order_days,
       COALESCE(o.delivered_orders, 0) AS delivered_orders,
       COALESCE(o.delivered_purchase_days, 0) AS delivered_order_days,
       CASE WHEN o.order_year_month IS NULL THEN 'no_source_orders'
            WHEN o.source_days < DAY(LAST_DAY(c.month_start)) THEN 'incomplete_order_days'
            WHEN o.delivered_purchase_days < DAY(LAST_DAY(c.month_start)) THEN 'incomplete_delivered_days'
            ELSE 'complete' END AS coverage_status
FROM calendar AS c LEFT JOIN order_days AS o ON o.order_year_month = DATE_FORMAT(c.month_start, '%Y-%m')
ORDER BY c.month_start;


-- 用户消费行为。主分析为 2018-07-31 截止，有效购买以已送达订单识别。
-- 指标定义中「首购」是数据集中首次观测到的有效购买。
-- @export 用户消费行为核心指标.csv
WITH ranked AS (
    SELECT b.*,
           ROW_NUMBER() OVER (
               PARTITION BY snapshot_id
               ORDER BY avg_purchase_interval IS NULL, avg_purchase_interval, customer_unique_id
           ) AS interval_rank,
           COUNT(avg_purchase_interval) OVER (PARTITION BY snapshot_id) AS interval_users,
           ROW_NUMBER() OVER (
               PARTITION BY snapshot_id ORDER BY total_gmv IS NULL, total_gmv, customer_unique_id
           ) AS gmv_rank,
           COUNT(total_gmv) OVER (PARTITION BY snapshot_id) AS complete_gmv_users
    FROM _rfm_behavior AS b
)
SELECT snapshot_id, cutoff_date, reference_date,
       MIN(first_purchase_date) AS first_observed_date, MAX(last_purchase_date) AS last_observed_date,
       COUNT(*) AS valid_users, COUNT(first_purchase_date) AS first_observed_purchase_users,
       SUM(EXTRACT(YEAR_MONTH FROM first_purchase_date) = EXTRACT(YEAR_MONTH FROM cutoff_date))
           AS cutoff_month_first_observed_users,
       SUM(order_count) AS valid_orders,
       SUM(order_count = 1) AS single_purchase_users, SUM(is_repeat_customer) AS repeat_users,
       ROUND(100.0 * SUM(order_count = 1) / NULLIF(COUNT(*), 0), 4) AS single_purchase_rate_pct,
       ROUND(100.0 * SUM(is_repeat_customer) / NULLIF(COUNT(*), 0), 4) AS repeat_rate_pct,
       SUM(total_items) AS total_items,
       CASE WHEN COUNT(total_gmv) = COUNT(*) THEN SUM(total_gmv) END AS total_gmv_brl,
       SUM(known_gmv_amount) AS known_gmv_brl,
       CASE WHEN COUNT(total_payment) = COUNT(*) THEN SUM(total_payment) END AS total_payment_brl,
       SUM(known_payment_amount) AS known_payment_brl,
       CASE WHEN COUNT(total_freight) = COUNT(*) THEN SUM(total_freight) END AS total_freight_brl,
       SUM(known_freight_amount) AS known_freight_brl,
       SUM(known_gmv_orders) AS known_gmv_orders,
       SUM(known_payment_orders) AS known_payment_orders,
       SUM(known_freight_orders) AS known_freight_orders,
       COUNT(total_gmv) AS complete_gmv_users,
       ROUND(AVG(total_gmv), 2) AS avg_gmv_per_user_brl,
       ROUND(AVG(CASE WHEN gmv_rank IN (FLOOR((complete_gmv_users + 1) / 2),
                                       CEILING((complete_gmv_users + 1) / 2))
                      THEN total_gmv END), 2) AS median_gmv_per_user_brl,
       ROUND(SUM(known_gmv_amount) / NULLIF(SUM(known_gmv_orders), 0), 2) AS avg_order_gmv_brl,
       ROUND(AVG(order_count), 4) AS avg_orders_per_user,
       ROUND(AVG(unique_categories), 4) AS avg_unique_categories,
       COUNT(avg_purchase_interval) AS interval_users,
       ROUND(AVG(avg_purchase_interval), 2) AS avg_purchase_interval_days,
       ROUND(AVG(CASE WHEN interval_rank IN (FLOOR((interval_users + 1) / 2),
                                            CEILING((interval_users + 1) / 2))
                      THEN avg_purchase_interval END), 2) AS median_purchase_interval_days,
       ROUND(SUM(CASE WHEN is_repeat_customer = 1 THEN customer_lifetime_days END)
             / NULLIF(SUM(order_count - 1), 0), 2) AS all_purchase_gaps_weighted_mean_days,
       SUM(reviewed_orders) AS reviewed_orders,
       ROUND(SUM(review_score_sum) / NULLIF(SUM(reviewed_orders), 0), 4) AS avg_review_score,
       SUM(delivery_observed_orders) AS delivery_observed_orders,
       ROUND(SUM(delivery_days_sum) / NULLIF(SUM(delivery_observed_orders), 0), 2) AS avg_delivery_days,
       SUM(classifiable_delivery_orders) AS classifiable_delivery_orders,
       SUM(late_delivery_orders) AS late_delivery_orders,
       ROUND(100.0 * SUM(late_delivery_orders) / NULLIF(SUM(classifiable_delivery_orders), 0), 4)
           AS late_delivery_rate_pct
FROM ranked
GROUP BY snapshot_id, cutoff_date, reference_date
ORDER BY FIELD(snapshot_id, 'main_20180731', 'full_snapshot', 'june_20180630', 'confirmed_20180731');

-- @export 用户购买频次分布.csv
WITH frequencies AS (
    SELECT order_count, COUNT(*) AS user_count, SUM(order_count) AS order_total,
           COUNT(total_gmv) AS complete_gmv_users,
           CASE WHEN COUNT(total_gmv) = COUNT(*) THEN SUM(total_gmv) END AS gmv_brl
    FROM fact_customer_behavior
    GROUP BY order_count
)
SELECT order_count, user_count,
       ROUND(100.0 * user_count / NULLIF(SUM(user_count) OVER (), 0), 4) AS user_share_pct,
       order_total, gmv_brl, complete_gmv_users
FROM frequencies
ORDER BY order_count;

-- 累计商品金额区间左闭右开。缺少完整累计金额的用户单列。
-- @export 用户消费金额分布.csv
WITH amount_bands AS (
    SELECT 1 AS band_order, '0–<50' AS amount_band, 0 AS lower_brl, 50 AS upper_brl
    UNION ALL SELECT 2, '50–<100', 50, 100
    UNION ALL SELECT 3, '100–<200', 100, 200
    UNION ALL SELECT 4, '200–<500', 200, 500
    UNION ALL SELECT 5, '500–<1,000', 500, 1000
    UNION ALL SELECT 6, '1,000–<2,000', 1000, 2000
    UNION ALL SELECT 7, '≥2,000', 2000, NULL
    UNION ALL SELECT 8, '金额未知', NULL, NULL
), customer_bands AS (
    SELECT CASE WHEN total_gmv IS NULL THEN 8
                WHEN total_gmv < 50 THEN 1
                WHEN total_gmv < 100 THEN 2
                WHEN total_gmv < 200 THEN 3
                WHEN total_gmv < 500 THEN 4
                WHEN total_gmv < 1000 THEN 5
                WHEN total_gmv < 2000 THEN 6
                ELSE 7 END AS band_order,
           total_gmv
    FROM fact_customer_behavior
), counts AS (
    SELECT band_order, COUNT(*) AS user_count, SUM(total_gmv) AS gmv_brl
    FROM customer_bands GROUP BY band_order
)
SELECT b.amount_band, b.band_order, b.lower_brl, b.upper_brl, COALESCE(c.user_count, 0) AS user_count,
       ROUND(100.0 * COALESCE(c.user_count, 0) / NULLIF(SUM(c.user_count) OVER (), 0), 4) AS user_share_pct,
       CASE WHEN b.band_order <> 8 THEN COALESCE(c.gmv_brl, 0) END AS gmv_brl
FROM amount_bands AS b LEFT JOIN counts AS c ON c.band_order = b.band_order
ORDER BY b.band_order;

-- 每位复购用户等权。以用户内相邻购买平均天数分桶，仅购买一次的用户不纳入分母。
-- @export 用户购买间隔分布.csv
WITH interval_bands AS (
    SELECT 1 AS band_order, '0' AS interval_band, 0 AS lower_days, 0 AS upper_days
    UNION ALL SELECT 2, '>0–7', 0, 7
    UNION ALL SELECT 3, '>7–30', 7, 30
    UNION ALL SELECT 4, '>30–60', 30, 60
    UNION ALL SELECT 5, '>60–90', 60, 90
    UNION ALL SELECT 6, '>90–180', 90, 180
    UNION ALL SELECT 7, '>180', 180, NULL
), customer_bands AS (
    SELECT CASE WHEN avg_purchase_interval = 0 THEN 1
                WHEN avg_purchase_interval <= 7 THEN 2
                WHEN avg_purchase_interval <= 30 THEN 3
                WHEN avg_purchase_interval <= 60 THEN 4
                WHEN avg_purchase_interval <= 90 THEN 5
                WHEN avg_purchase_interval <= 180 THEN 6 ELSE 7 END AS band_order,
           avg_purchase_interval
    FROM fact_customer_behavior
    WHERE avg_purchase_interval IS NOT NULL
), counts AS (
    SELECT band_order, COUNT(*) AS user_count, AVG(avg_purchase_interval) AS avg_interval_days
    FROM customer_bands GROUP BY band_order
)
SELECT b.interval_band, b.band_order, b.lower_days, b.upper_days,
       COALESCE(c.user_count, 0) AS user_count,
       ROUND(100.0 * COALESCE(c.user_count, 0) / NULLIF(SUM(c.user_count) OVER (), 0), 4)
           AS repeat_user_share_pct,
       ROUND(c.avg_interval_days, 2) AS avg_interval_days
FROM interval_bands AS b LEFT JOIN counts AS c ON c.band_order = b.band_order
ORDER BY b.band_order;

-- 首笔至第二笔有效订单的日历天数。不同订单同日购买计为 0 天。
-- @export 用户首次复购时间分布.csv
WITH interval_bands AS (
    SELECT 1 AS band_order, '0' AS interval_band, 0 AS lower_days, 0 AS upper_days
    UNION ALL SELECT 2, '1–7', 1, 7
    UNION ALL SELECT 3, '8–30', 8, 30
    UNION ALL SELECT 4, '31–60', 31, 60
    UNION ALL SELECT 5, '61–90', 61, 90
    UNION ALL SELECT 6, '91–180', 91, 180
    UNION ALL SELECT 7, '≥181', 181, NULL
    UNION ALL SELECT 8, '未复购', NULL, NULL
), customer_bands AS (
    SELECT CASE WHEN first_to_second_days IS NULL THEN 8
                WHEN first_to_second_days = 0 THEN 1
                WHEN first_to_second_days <= 7 THEN 2
                WHEN first_to_second_days <= 30 THEN 3
                WHEN first_to_second_days <= 60 THEN 4
                WHEN first_to_second_days <= 90 THEN 5
                WHEN first_to_second_days <= 180 THEN 6 ELSE 7 END AS band_order
    FROM fact_customer_behavior
), counts AS (
    SELECT band_order, COUNT(*) AS user_count,
           SUM(COUNT(*)) OVER () AS total_users,
           SUM(SUM(band_order <> 8)) OVER () AS repeat_users
    FROM customer_bands GROUP BY band_order
), denominator AS (
    SELECT interval_bands.*, counts.user_count,
           MAX(counts.total_users) OVER () AS total_users,
           MAX(counts.repeat_users) OVER () AS repeat_users
    FROM interval_bands LEFT JOIN counts USING (band_order)
)
SELECT interval_band, band_order, lower_days, upper_days,
       COALESCE(user_count, 0) AS user_count, repeat_users, total_users,
       ROUND(100.0 * COALESCE(user_count, 0) / NULLIF(repeat_users, 0), 4) AS repeat_user_share_pct,
       ROUND(100.0 * COALESCE(user_count, 0) / NULLIF(total_users, 0), 4) AS total_user_share_pct
FROM denominator
WHERE band_order <> 8
ORDER BY band_order;

-- 同一首购用户在每个窗口独立判断成熟度。包含首购当天的不同订单，窗口右端含当日。
-- 汇总行 cohort_month 为空且 is_overall=1。成熟用户为比率分母。
-- @export 固定观察窗口复购率.csv
WITH horizons AS (
    SELECT 30 AS horizon_days UNION ALL SELECT 60 UNION ALL SELECT 90
), observations AS (
    SELECT DATE_FORMAT(b.first_purchase_date, '%Y-%m') AS cohort_month,
           b.observation_days, b.first_to_second_days, h.horizon_days
    FROM fact_customer_behavior AS b CROSS JOIN horizons AS h
)
SELECT cohort_month, horizon_days, COUNT(*) AS cohort_users,
       SUM(observation_days >= horizon_days) AS eligible_users,
       SUM(CASE WHEN observation_days >= horizon_days AND first_to_second_days <= horizon_days
                THEN 1 ELSE 0 END) AS repeat_users,
       ROUND(100.0 * SUM(CASE WHEN observation_days >= horizon_days AND first_to_second_days <= horizon_days
                              THEN 1 ELSE 0 END)
             / NULLIF(SUM(observation_days >= horizon_days), 0), 4) AS repeat_rate_pct,
       GROUPING(cohort_month) AS is_overall
FROM observations
GROUP BY horizon_days, cohort_month WITH ROLLUP
HAVING GROUPING(horizon_days) = 0
ORDER BY is_overall DESC, cohort_month, horizon_days;

-- Top p% 均使用 CEIL(全部用户数*p/100)。金额并列按用户 ID 排序，等额用户互换不改变累计 GMV。
-- 存在累计 GMV 不完整用户时，完整金额贡献率留空。
-- @export 用户价值集中度.csv
WITH RECURSIVE percentiles AS (
    SELECT 0 AS top_user_pct
    UNION ALL SELECT top_user_pct + 1 FROM percentiles WHERE top_user_pct < 100
), ranked AS (
    SELECT ROW_NUMBER() OVER (ORDER BY total_gmv DESC, customer_unique_id) AS user_rank,
           COUNT(*) OVER () AS total_users, COUNT(total_gmv) OVER () AS complete_gmv_users,
           SUM(total_gmv) OVER () AS total_gmv_brl,
           SUM(total_gmv) OVER (ORDER BY total_gmv DESC, customer_unique_id ROWS UNBOUNDED PRECEDING)
               AS cumulative_gmv_brl
    FROM fact_customer_behavior
)
SELECT p.top_user_pct, CEILING(r.total_users * p.top_user_pct / 100.0) AS selected_users,
       r.total_users, r.complete_gmv_users,
       CASE WHEN r.complete_gmv_users = r.total_users
            THEN CASE WHEN p.top_user_pct = 0 THEN 0 ELSE r.cumulative_gmv_brl END END AS gmv_brl,
       CASE WHEN r.complete_gmv_users = r.total_users THEN r.total_gmv_brl END AS total_gmv_brl,
       CASE WHEN r.complete_gmv_users = r.total_users
            THEN ROUND(100.0 * CASE WHEN p.top_user_pct = 0 THEN 0 ELSE r.cumulative_gmv_brl END
                       / NULLIF(r.total_gmv_brl, 0), 6) END AS gmv_share_pct
FROM percentiles AS p
JOIN ranked AS r ON r.user_rank = GREATEST(1, CEILING(r.total_users * p.top_user_pct / 100.0))
ORDER BY p.top_user_pct;

-- @export 用户购买品类数量分布.csv
WITH category_counts AS (
    SELECT unique_categories, COUNT(*) AS user_count,
           CASE WHEN COUNT(total_gmv) = COUNT(*) THEN SUM(total_gmv) END AS gmv_brl
    FROM fact_customer_behavior
    GROUP BY unique_categories
)
SELECT unique_categories, user_count,
       ROUND(100.0 * user_count / NULLIF(SUM(user_count) OVER (), 0), 4) AS user_share_pct,
       gmv_brl
FROM category_counts
ORDER BY unique_categories;

-- @export 单次与复购用户对比.csv
WITH ranked AS (
    SELECT b.*,
           ROW_NUMBER() OVER (
               PARTITION BY is_repeat_customer ORDER BY total_gmv IS NULL, total_gmv, customer_unique_id
           ) AS gmv_rank,
           COUNT(total_gmv) OVER (PARTITION BY is_repeat_customer) AS complete_gmv_users
    FROM fact_customer_behavior AS b
), comparison AS (
    SELECT is_repeat_customer, COUNT(*) AS user_count, SUM(order_count) AS valid_orders,
           CASE WHEN COUNT(total_gmv) = COUNT(*) THEN SUM(total_gmv) END AS gmv_brl,
           COUNT(total_gmv) AS complete_gmv_users,
           ROUND(AVG(total_gmv), 2) AS avg_user_gmv_brl,
           ROUND(AVG(CASE WHEN gmv_rank IN (FLOOR((complete_gmv_users + 1) / 2),
                                           CEILING((complete_gmv_users + 1) / 2))
                          THEN total_gmv END), 2) AS median_user_gmv_brl,
           ROUND(AVG(order_count), 4) AS avg_orders,
           SUM(known_gmv_orders) AS known_gmv_orders,
           ROUND(SUM(known_gmv_amount) / NULLIF(SUM(known_gmv_orders), 0), 2) AS avg_order_gmv_brl,
           ROUND(AVG(total_items), 4) AS avg_items,
           ROUND(AVG(unique_products), 4) AS avg_unique_products,
           ROUND(AVG(unique_categories), 4) AS avg_unique_categories,
           ROUND(AVG(recency_days), 2) AS avg_recency_days,
           COUNT(avg_purchase_interval) AS interval_users,
           ROUND(AVG(avg_purchase_interval), 2) AS avg_purchase_interval_days,
           SUM(delivery_observed_orders) AS delivery_observed_orders,
           ROUND(SUM(delivery_days_sum) / NULLIF(SUM(delivery_observed_orders), 0), 2)
               AS avg_delivery_days,
           SUM(classifiable_delivery_orders) AS classifiable_delivery_orders,
           SUM(late_delivery_orders) AS late_delivery_orders,
           ROUND(100.0 * SUM(late_delivery_orders) / NULLIF(SUM(classifiable_delivery_orders), 0), 4)
               AS late_delivery_rate_pct,
           SUM(reviewed_orders) AS reviewed_orders, SUM(low_score_orders) AS low_score_orders,
           ROUND(SUM(review_score_sum) / NULLIF(SUM(reviewed_orders), 0), 4) AS avg_review_score,
           ROUND(100.0 * SUM(low_score_orders) / NULLIF(SUM(reviewed_orders), 0), 4)
               AS low_score_order_share_pct
    FROM ranked
    GROUP BY is_repeat_customer
)
SELECT CASE WHEN is_repeat_customer = 1 THEN 'repeat' ELSE 'single_purchase' END AS customer_group,
       comparison.*,
       ROUND(100.0 * user_count / NULLIF(SUM(user_count) OVER (), 0), 4) AS user_share_pct,
       CASE WHEN COUNT(gmv_brl) OVER () = COUNT(*) OVER ()
            THEN ROUND(100.0 * gmv_brl / NULLIF(SUM(gmv_brl) OVER (), 0), 4) END AS gmv_share_pct
FROM comparison
ORDER BY is_repeat_customer;


-- ============================================================
-- RFM 诊断、评分、分层和敏感性分析
-- ============================================================
DROP TEMPORARY TABLE IF EXISTS _rfm_feature_stats, _rfm_thresholds, _rfm_segment_rules, _rfm_scores,
                                _rfm_segment_metrics, _rfm_main_segments;

-- 经验分位数使用最近秩 CEILING(n*p)。先聚合重复值，避免因并列而改变阈值。
CREATE TEMPORARY TABLE _rfm_feature_stats ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin
AS
WITH dims AS (
    SELECT 'R' AS dimension
    UNION ALL SELECT 'F'
    UNION ALL SELECT 'M'
), unpacked AS (
    SELECT d.dimension,
           CAST(CASE d.dimension
               WHEN 'R' THEN b.recency_days
               WHEN 'F' THEN b.order_count
               ELSE b.total_gmv
           END AS DECIMAL(38,2)) AS feature_value
    FROM _rfm_behavior AS b
    CROSS JOIN dims AS d
    WHERE b.snapshot_id = 'main_20180731'
), value_counts AS (
    SELECT dimension, feature_value, COUNT(*) AS n
    FROM unpacked
    GROUP BY dimension, feature_value
), ranked_values AS (
    SELECT dimension, feature_value, n,
           SUM(CASE WHEN feature_value IS NOT NULL THEN n ELSE 0 END)
               OVER (PARTITION BY dimension) AS valid_users,
           SUM(CASE WHEN feature_value IS NOT NULL THEN n ELSE 0 END)
               OVER (PARTITION BY dimension ORDER BY feature_value ROWS UNBOUNDED PRECEDING) AS cumulative_users
    FROM value_counts
)
SELECT dimension, SUM(n) AS user_count, MAX(valid_users) AS valid_user_count,
       SUM(CASE WHEN feature_value IS NULL THEN n ELSE 0 END) AS missing_user_count,
       COUNT(feature_value) AS distinct_value_count,
       MAX(valid_users) - COUNT(feature_value) AS duplicates_beyond_first,
       SUM(CASE WHEN feature_value IS NOT NULL AND n > 1 THEN n ELSE 0 END) AS users_with_tied_value,
       SUM(CASE WHEN feature_value = 0 THEN n ELSE 0 END) AS zero_value_user_count,
       SUM(CASE WHEN feature_value < 0 THEN n ELSE 0 END) AS negative_value_user_count,
       CASE WHEN dimension = 'F' THEN SUM(CASE WHEN feature_value = 1 THEN n ELSE 0 END) END AS f1_user_count,
       MIN(feature_value) AS min_value,
       MIN(CASE WHEN cumulative_users >= CEILING(valid_users * 0.01) THEN feature_value END) AS p01,
       MIN(CASE WHEN cumulative_users >= CEILING(valid_users * 0.05) THEN feature_value END) AS p05,
       MIN(CASE WHEN cumulative_users >= CEILING(valid_users * 0.20) THEN feature_value END) AS p20,
       MIN(CASE WHEN cumulative_users >= CEILING(valid_users * 0.25) THEN feature_value END) AS p25,
       MIN(CASE WHEN cumulative_users >= CEILING(valid_users * 0.40) THEN feature_value END) AS p40,
       MIN(CASE WHEN cumulative_users >= CEILING(valid_users * 0.50) THEN feature_value END) AS p50,
       MIN(CASE WHEN cumulative_users >= CEILING(valid_users * 0.60) THEN feature_value END) AS p60,
       MIN(CASE WHEN cumulative_users >= CEILING(valid_users * 0.75) THEN feature_value END) AS p75,
       MIN(CASE WHEN cumulative_users >= CEILING(valid_users * 0.80) THEN feature_value END) AS p80,
       MIN(CASE WHEN cumulative_users >= CEILING(valid_users * 0.95) THEN feature_value END) AS p95,
       MIN(CASE WHEN cumulative_users >= CEILING(valid_users * 0.99) THEN feature_value END) AS p99,
       MAX(feature_value) AS max_value
FROM ranked_values
GROUP BY dimension;

-- @export RFM特征分布诊断.csv
SELECT dimension, user_count, valid_user_count, missing_user_count, distinct_value_count,
       duplicates_beyond_first,
       ROUND(100.0 * duplicates_beyond_first / NULLIF(valid_user_count, 0), 6) AS duplicate_beyond_first_pct,
       users_with_tied_value,
       ROUND(100.0 * users_with_tied_value / NULLIF(valid_user_count, 0), 6) AS users_with_tied_value_pct,
       zero_value_user_count, negative_value_user_count, f1_user_count,
       ROUND(100.0 * f1_user_count / NULLIF(valid_user_count, 0), 6) AS f1_user_pct,
       min_value, p01, p05, p20, p25, p40, p50, p60, p75, p80, p95, p99, max_value
FROM _rfm_feature_stats
ORDER BY FIELD(dimension, 'R', 'F', 'M');

CREATE TEMPORARY TABLE _rfm_thresholds (
    dimension CHAR(1) NOT NULL,
    score TINYINT UNSIGNED NOT NULL,
    lower_bound_exclusive DECIMAL(38,2),
    upper_bound_inclusive DECIMAL(38,2),
    feature_unit VARCHAR(10) NOT NULL,
    scoring_method VARCHAR(40) NOT NULL,
    PRIMARY KEY (dimension, score)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

INSERT INTO _rfm_thresholds VALUES
    ('R', 1, 180, NULL, 'days', 'fixed_calendar_intervals'),
    ('R', 2, 90, 180, 'days', 'fixed_calendar_intervals'),
    ('R', 3, 60, 90, 'days', 'fixed_calendar_intervals'),
    ('R', 4, 30, 60, 'days', 'fixed_calendar_intervals'),
    ('R', 5, 0, 30, 'days', 'fixed_calendar_intervals'),
    ('F', 1, 0, 1, 'orders', 'exact_order_counts'),
    ('F', 2, 1, 2, 'orders', 'exact_order_counts'),
    ('F', 3, 2, 3, 'orders', 'exact_order_counts'),
    ('F', 4, 3, 4, 'orders', 'exact_order_counts'),
    ('F', 5, 4, NULL, 'orders', 'exact_order_counts');

INSERT INTO _rfm_thresholds
WITH levels AS (
    SELECT 1 AS score
    UNION ALL SELECT 2
    UNION ALL SELECT 3
    UNION ALL SELECT 4
    UNION ALL SELECT 5
)
SELECT 'M', l.score,
       CASE l.score WHEN 2 THEN s.p20 WHEN 3 THEN s.p40 WHEN 4 THEN s.p60 WHEN 5 THEN s.p80 END,
       CASE l.score WHEN 1 THEN s.p20 WHEN 2 THEN s.p40 WHEN 3 THEN s.p60 WHEN 4 THEN s.p80 END,
       'BRL', 'main_empirical_nearest_rank'
FROM _rfm_feature_stats AS s
CROSS JOIN levels AS l
WHERE s.dimension = 'M';

CREATE TEMPORARY TABLE _rfm_segment_rules (
    segment_priority TINYINT UNSIGNED NOT NULL PRIMARY KEY,
    segment_code VARCHAR(28) NOT NULL UNIQUE,
    segment_label VARCHAR(20) NOT NULL,
    rule_sql VARCHAR(120) NOT NULL,
    operational_action VARCHAR(300) NOT NULL,
    experiment_design VARCHAR(500) NOT NULL,
    guardrails VARCHAR(300) NOT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

INSERT INTO _rfm_segment_rules VALUES
    (1, 'high_value_repeat', '高价值复购用户', 'f_score >= 2 AND r_score >= 3 AND m_score >= 4',
     '优先维护已建立复购且消费高的用户。结合历史品类提供有货提醒、上新优先和售后响应。',
     '以用户为单位随机分配权益提醒和常规沟通，比较未来60天有效订单数、GMV及服务满意度。',
     '限制触达频次，跟踪退订、客诉及促销费用。'),
    (2, 'high_potential_repeat', '高潜力复购用户', 'f_score >= 2 AND r_score >= 2',
     '按已购买品类推荐补货、配件或相关产品，观察下一次购买是否持续。',
     '随机比较个性化推荐、通用推荐和留出组，比较60天购买用户比例与人均GMV。',
     '设退订、客诉和商品退货阈值，检查各组价位和品类结构。'),
    (3, 'at_risk_repeat', '潜在流失复购用户', 'f_score >= 2 AND r_score = 1',
     '按历史金额、品类和履约体验选择提醒内容，优先尝试一次低打扰召回。',
     '在符合触达条件的用户中随机测试内容和发信时机，保留不触达组，比较60天有效再购比例。',
     '遵循授权和接触频控，单独审查近期有售后问题的用户。'),
    (4, 'high_spend_single', '高消费单次购买用户', 'f_score = 1 AND m_score = 5',
     '按最近购买时间和首单品类识别可二次转化的高消费用户，组合售后服务与相关商品推荐。',
     '对近期子组随机比较品类搭配建议和常规消息，以30天、60天二购率及人均GMV评估。',
     '先分开近期与长期子组，监控退订、退款和低评分。'),
    (5, 'recent_single', '近期单次购买用户', 'f_score = 1 AND r_score >= 4',
     '在签收后发送使用提示或精选推荐，按首购品类及签收体验调整触达。',
     '随机测试签收后7天和21天的触达及留出组，使用同一30天或60天随访口径。',
     '及时处理物流或售后异常，限制推送频率并监测退订。'),
    (6, 'long_inactive_single', '长期未购买用户', 'f_score = 1 AND r_score = 1',
     '以低频内容触达可联系用户，按上次消费间隔分批验证是否值得持续投入。',
     '从符合授权的用户中随机保留无触达对照，比较90天有效购买比例与GMV。',
     '遵守触达同意和冷却期，监测投诉率并设暂停条件。'),
    (7, 'active_regular', '一般活跃用户', 'f_score = 1 AND r_score >= 2 AND m_score >= 3',
     '选择与最近首购互补的商品，并结合品类均价给出常规推荐。',
     '随机比较常规运营与轻量个性化推荐，比较60天二购率。',
     '同时监测商品退货和消息退订。'),
    (8, 'ordinary_low_value', '普通低价值用户', 'ELSE',
     '采用低成本的站内推荐或自动化内容，按价格带与类别提升查询效率。',
     '先小流量随机评估站内推荐对30天二购率和售后指标的影响。',
     '控制固定投入，缺少金额时先核查数据再决定付费触达。');

-- 所有日期版本都复用主窗口的 M 阈值。相同金额总走同一个 CASE 分支。
-- 上界闭合，分位点重合时可能自然出现空组。
CREATE TEMPORARY TABLE _rfm_scores ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin
AS
WITH scored AS (
    SELECT b.*,
           CASE
               WHEN b.recency_days <= 30 THEN 5
               WHEN b.recency_days <= 60 THEN 4
               WHEN b.recency_days <= 90 THEN 3
               WHEN b.recency_days <= 180 THEN 2
               ELSE 1
           END AS r_score,
           LEAST(b.order_count, 5) AS f_score,
           CASE
               WHEN b.total_gmv IS NULL OR s.p20 IS NULL THEN NULL
               WHEN b.total_gmv <= s.p20 THEN 1
               WHEN b.total_gmv <= s.p40 THEN 2
               WHEN b.total_gmv <= s.p60 THEN 3
               WHEN b.total_gmv <= s.p80 THEN 4
               ELSE 5
           END AS m_score
    FROM _rfm_behavior AS b
    CROSS JOIN _rfm_feature_stats AS s
    WHERE s.dimension = 'M'
), routed AS (
    SELECT scored.*,
           CASE
               WHEN f_score >= 2 AND r_score >= 3 AND m_score >= 4 THEN 1
               WHEN f_score >= 2 AND r_score >= 2 THEN 2
               WHEN f_score >= 2 AND r_score = 1 THEN 3
               WHEN f_score = 1 AND m_score = 5 THEN 4
               WHEN f_score = 1 AND r_score >= 4 THEN 5
               WHEN f_score = 1 AND r_score = 1 THEN 6
               WHEN f_score = 1 AND r_score >= 2 AND m_score >= 3 THEN 7
               ELSE 8
           END AS segment_priority
    FROM scored
)
SELECT routed.*, rules.segment_code, rules.segment_label
FROM routed
JOIN _rfm_segment_rules AS rules USING (segment_priority);

ALTER TABLE _rfm_scores ADD PRIMARY KEY (snapshot_id, customer_unique_id);

-- @export RFM评分阈值.csv
WITH dimensions AS (
    SELECT 'R' AS dimension
    UNION ALL SELECT 'F'
    UNION ALL SELECT 'M'
), score_counts AS (
    SELECT d.dimension, CASE d.dimension WHEN 'R' THEN s.r_score WHEN 'F' THEN s.f_score ELSE s.m_score END AS score,
           COUNT(*) AS user_count
    FROM _rfm_scores AS s CROSS JOIN dimensions AS d
    WHERE s.snapshot_id = 'main_20180731'
    GROUP BY d.dimension, score
)
SELECT t.dimension, t.score, t.lower_bound_exclusive, t.upper_bound_inclusive, t.feature_unit, t.scoring_method,
       'main_20180731' AS fitted_on_snapshot,
       COALESCE(c.user_count, 0) AS user_count, f.user_count AS eligible_user_count,
       f.missing_user_count AS unscored_user_count,
       ROUND(100.0 * COALESCE(c.user_count, 0) / NULLIF(f.user_count, 0), 6) AS user_share_pct
FROM _rfm_thresholds AS t
JOIN _rfm_feature_stats AS f ON f.dimension = t.dimension
LEFT JOIN score_counts AS c ON c.dimension = t.dimension AND c.score = t.score
ORDER BY FIELD(t.dimension, 'R', 'F', 'M'), t.score;

-- @export RFM用户评分明细.csv
SELECT snapshot_id, customer_unique_id, cutoff_date, reference_date, recency_days, order_count, total_gmv,
       r_score, f_score, m_score, segment_code, segment_label, segment_priority
FROM _rfm_scores
WHERE snapshot_id = 'main_20180731'
ORDER BY customer_unique_id;

-- @export RFM用户分层规则.csv
SELECT segment_priority, segment_code, segment_label, rule_sql,
       'first_matching_rule' AS assignment_mode
FROM _rfm_segment_rules
ORDER BY segment_priority;

-- 平均评价和时长使用订单级总和及有效分母，避免平均用户均值。
CREATE TEMPORARY TABLE _rfm_segment_metrics ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin
AS
SELECT segment_priority, COUNT(*) AS user_count, COUNT(total_gmv) AS known_gmv_users,
       SUM(total_gmv) AS gmv, SUM(order_count) AS orders,
       ROUND(AVG(total_gmv), 2) AS avg_gmv_per_customer,
       ROUND(AVG(order_count), 6) AS avg_order_count,
       ROUND(AVG(recency_days), 4) AS avg_recency_days,
       SUM(is_repeat_customer) AS repeat_customer_count,
       SUM(delivery_observed_orders) AS delivery_observed_orders,
       ROUND(SUM(delivery_days_sum) / NULLIF(SUM(delivery_observed_orders), 0), 4) AS avg_delivery_days,
       SUM(classifiable_delivery_orders) AS classifiable_delivery_orders,
       SUM(late_delivery_orders) AS late_delivery_orders,
       SUM(reviewed_orders) AS reviewed_orders,
       ROUND(SUM(review_score_sum) / NULLIF(SUM(reviewed_orders), 0), 4) AS avg_review_score,
       SUM(low_score_orders) AS low_score_orders
FROM _rfm_scores
WHERE snapshot_id = 'main_20180731'
GROUP BY segment_priority;

-- @export RFM用户分层汇总.csv
SELECT r.segment_code, r.segment_label, r.segment_priority,
       COALESCE(s.user_count, 0) AS user_count,
       ROUND(100.0 * COALESCE(s.user_count, 0) / NULLIF(SUM(s.user_count) OVER (), 0), 6) AS user_share_pct,
       COALESCE(s.known_gmv_users, 0) AS known_gmv_users, s.gmv,
       ROUND(100.0 * s.gmv / NULLIF(SUM(s.gmv) OVER (), 0), 6) AS gmv_share_pct,
       s.avg_gmv_per_customer, COALESCE(s.orders, 0) AS orders, s.avg_order_count, s.avg_recency_days,
       COALESCE(s.repeat_customer_count, 0) AS repeat_customer_count,
       ROUND(100.0 * s.repeat_customer_count / NULLIF(s.user_count, 0), 6) AS repeat_customer_rate_pct,
       COALESCE(s.delivery_observed_orders, 0) AS delivery_observed_orders, s.avg_delivery_days,
       COALESCE(s.classifiable_delivery_orders, 0) AS classifiable_delivery_orders,
       COALESCE(s.late_delivery_orders, 0) AS late_delivery_orders,
       ROUND(100.0 * s.late_delivery_orders / NULLIF(s.classifiable_delivery_orders, 0), 6) AS late_delivery_rate_pct,
       COALESCE(s.reviewed_orders, 0) AS reviewed_orders, s.avg_review_score,
       COALESCE(s.low_score_orders, 0) AS low_score_orders,
       ROUND(100.0 * s.low_score_orders / NULLIF(s.reviewed_orders, 0), 6) AS low_score_order_rate_pct
FROM _rfm_segment_rules AS r
LEFT JOIN _rfm_segment_metrics AS s USING (segment_priority)
ORDER BY r.segment_priority;

-- 敏感性对比按共同 ID 计算迁层比例。compare_only 和 main_only 说明两期纳入人群的差异。
CREATE TEMPORARY TABLE _rfm_main_segments (
    customer_unique_id VARCHAR(64) NOT NULL PRIMARY KEY,
    segment_priority TINYINT UNSIGNED NOT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

INSERT INTO _rfm_main_segments
SELECT customer_unique_id, segment_priority
FROM _rfm_scores
WHERE snapshot_id = 'main_20180731';

-- @export 用户分层敏感性分析.csv
WITH comparison AS (
    SELECT s.snapshot_id, s.segment_priority, GROUPING(s.segment_priority) AS is_total,
           MAX(s.cutoff_date) AS cutoff_date, MAX(s.reference_date) AS reference_date,
           COUNT(*) AS user_count, SUM(s.order_count) AS orders, COUNT(s.total_gmv) AS known_gmv_users,
           SUM(s.total_gmv) AS gmv, SUM(s.is_repeat_customer) AS repeat_customer_count,
           COUNT(m.customer_unique_id) AS shared_with_main_users,
           SUM(CASE WHEN m.segment_priority = s.segment_priority THEN 1 ELSE 0 END) AS same_segment_users
    FROM _rfm_scores AS s
    LEFT JOIN _rfm_main_segments AS m ON m.customer_unique_id = s.customer_unique_id
    GROUP BY s.snapshot_id, s.segment_priority WITH ROLLUP
    HAVING GROUPING(s.snapshot_id) = 0
), base_totals AS (
    SELECT comparison.*,
           MAX(CASE WHEN is_total = 1 THEN user_count END) OVER (PARTITION BY snapshot_id) AS snapshot_users,
           MAX(CASE WHEN is_total = 1 THEN gmv END) OVER (PARTITION BY snapshot_id) AS snapshot_gmv
    FROM comparison
)
SELECT c.snapshot_id, c.cutoff_date, c.reference_date,
       CASE WHEN c.is_total = 1 THEN 'snapshot_total' ELSE 'segment' END AS row_type,
       CASE WHEN c.is_total = 1 THEN 'all_users' ELSE r.segment_code END AS segment_code,
       CASE WHEN c.is_total = 1 THEN '全部用户' ELSE r.segment_label END AS segment_label,
       c.user_count, ROUND(100.0 * c.user_count / NULLIF(c.snapshot_users, 0), 6) AS user_share_pct,
       c.orders, c.known_gmv_users, c.gmv,
       ROUND(100.0 * c.gmv / NULLIF(c.snapshot_gmv, 0), 6) AS gmv_share_pct, c.repeat_customer_count,
       ROUND(100.0 * c.repeat_customer_count / NULLIF(c.user_count, 0), 6) AS repeat_customer_rate_pct,
       c.shared_with_main_users, c.same_segment_users,
       c.shared_with_main_users - c.same_segment_users AS changed_segment_users,
       ROUND(100.0 * c.same_segment_users / NULLIF(c.shared_with_main_users, 0), 6) AS shared_same_segment_pct,
       c.user_count - c.shared_with_main_users AS compare_only_users,
       CASE WHEN c.is_total = 1 THEN f.user_count - c.shared_with_main_users END AS main_only_users
FROM base_totals AS c
LEFT JOIN _rfm_segment_rules AS r USING (segment_priority)
CROSS JOIN _rfm_feature_stats AS f
WHERE f.dimension = 'M'
ORDER BY FIELD(c.snapshot_id, 'main_20180731', 'june_20180630', 'confirmed_20180731', 'full_snapshot'),
         c.is_total DESC, c.segment_priority;

-- @export 用户运营策略.csv
SELECT r.segment_priority, r.segment_code, r.segment_label, COALESCE(s.user_count, 0) AS user_count,
       s.gmv, ROUND(100.0 * s.gmv / NULLIF(SUM(s.gmv) OVER (), 0), 6) AS gmv_share_pct,
       s.avg_gmv_per_customer, s.avg_order_count, s.avg_recency_days,
       r.operational_action, r.experiment_design, r.guardrails
FROM _rfm_segment_rules AS r
LEFT JOIN _rfm_segment_metrics AS s USING (segment_priority)
ORDER BY r.segment_priority;

-- 相同原始值不能收到不同分数。冻结主窗阈值后，同时检查四个窗口的合并取值。
DROP TEMPORARY TABLE IF EXISTS _rfm_score_ties;
CREATE TEMPORARY TABLE _rfm_score_ties ENGINE=InnoDB AS
WITH dimensions AS (
    SELECT 'R' AS feature UNION ALL SELECT 'F' UNION ALL SELECT 'M'
), features AS (
    SELECT d.feature,
           CASE d.feature WHEN 'R' THEN s.recency_days WHEN 'F' THEN s.order_count ELSE s.total_gmv END AS raw_value,
           CASE d.feature WHEN 'R' THEN s.r_score WHEN 'F' THEN s.f_score ELSE s.m_score END AS assigned_score
    FROM _rfm_scores AS s CROSS JOIN dimensions AS d
), conflicting AS (
    SELECT feature, raw_value
    FROM features GROUP BY feature, raw_value
    HAVING COUNT(DISTINCT COALESCE(assigned_score, -1)) > 1
)
SELECT d.feature, COUNT(c.feature) AS conflicting_values
FROM dimensions AS d LEFT JOIN conflicting AS c ON c.feature = d.feature
GROUP BY d.feature;

-- @export 数据质量验证.csv
WITH observed AS (
    SELECT snapshot_id, COUNT(*) AS users, COUNT(*) - COUNT(DISTINCT customer_unique_id) AS duplicates,
           SUM(order_count) AS orders, SUM(is_repeat_customer) AS repeat_users, SUM(total_items) AS items,
           SUM(total_gmv) AS gmv, SUM(known_payment_amount) AS known_payment, SUM(known_freight_amount) AS known_freight,
           SUM(last_purchase_date > cutoff_date OR first_purchase_date > last_purchase_date
               OR (second_purchase_date IS NOT NULL AND second_purchase_date > last_purchase_date)) AS bad_dates,
           SUM((order_count = 1 AND avg_purchase_interval IS NOT NULL)
               OR (order_count > 1 AND avg_purchase_interval IS NULL)) AS bad_intervals
    FROM _rfm_behavior GROUP BY snapshot_id
), score_groups AS (
    SELECT snapshot_id, segment_code, COUNT(*) AS users, SUM(total_gmv) AS gmv,
           SUM(segment_code IS NULL OR segment_code = '') AS unclassified,
           SUM(r_score IS NULL OR r_score NOT BETWEEN 1 AND 5 OR f_score IS NULL OR f_score NOT BETWEEN 1 AND 5
               OR (total_gmv IS NOT NULL AND (m_score IS NULL OR m_score NOT BETWEEN 1 AND 5))
               OR (total_gmv IS NULL AND m_score IS NOT NULL)) AS bad_scores
    FROM _rfm_scores GROUP BY snapshot_id, segment_code
), score_summary AS (
    SELECT snapshot_id, SUM(users) AS users, SUM(gmv) AS gmv, SUM(unclassified) AS unclassified,
           SUM(bad_scores) AS bad_scores
    FROM score_groups GROUP BY snapshot_id
), metric_names AS (
    SELECT 1 AS metric, 'unique_customer_count_vs_orders' AS check_name
    UNION ALL SELECT 2, 'order_count_vs_orders'
    UNION ALL SELECT 3, 'repeat_users_vs_independent_order_group'
    UNION ALL SELECT 4, 'gmv_vs_orders_brl'
    UNION ALL SELECT 5, 'item_lines_vs_orders'
    UNION ALL SELECT 6, 'known_payment_vs_orders_brl'
    UNION ALL SELECT 7, 'known_freight_vs_orders_brl'
    UNION ALL SELECT 8, 'duplicate_customer_ids'
    UNION ALL SELECT 9, 'out_of_window_purchase_dates'
    UNION ALL SELECT 10, 'single_or_repeat_interval_null_policy'
    UNION ALL SELECT 11, 'segment_population_total'
    UNION ALL SELECT 12, 'segment_gmv_total_brl'
    UNION ALL SELECT 13, 'unclassified_users'
    UNION ALL SELECT 14, 'scores_outside_rules'
    UNION ALL SELECT 15, 'published_user_count'
    UNION ALL SELECT 16, 'published_duplicate_ids'
    UNION ALL SELECT 17, 'published_out_of_window'
    UNION ALL SELECT 18, 'published_order_count'
    UNION ALL SELECT 19, 'published_gmv_brl'
), published AS (
    SELECT COUNT(*) AS row_count, COUNT(*) - COUNT(DISTINCT customer_unique_id) AS duplicate_ids,
           SUM(last_purchase_date > cutoff_date) AS future_rows, SUM(total_gmv) AS gmv,
           SUM(order_count) AS orders
    FROM fact_customer_behavior
), all_checks AS (
    SELECT a.snapshot_id, m.check_name,
           CASE m.metric WHEN 1 THEN o.users WHEN 2 THEN o.orders WHEN 3 THEN o.repeat_users
                WHEN 4 THEN o.gmv WHEN 5 THEN o.items WHEN 6 THEN o.known_payment
                WHEN 7 THEN o.known_freight WHEN 8 THEN o.duplicates WHEN 9 THEN o.bad_dates
                WHEN 10 THEN o.bad_intervals WHEN 11 THEN s.users WHEN 12 THEN s.gmv
                WHEN 13 THEN s.unclassified WHEN 14 THEN s.bad_scores
                WHEN 15 THEN p.row_count WHEN 16 THEN p.duplicate_ids WHEN 17 THEN p.future_rows
                WHEN 18 THEN p.orders WHEN 19 THEN p.gmv END AS actual,
           CASE m.metric WHEN 1 THEN a.expected_users WHEN 2 THEN a.expected_orders
                WHEN 3 THEN a.expected_repeat_users WHEN 4 THEN a.expected_gmv WHEN 5 THEN a.expected_items
                WHEN 6 THEN a.expected_known_payment WHEN 7 THEN a.expected_known_freight
                WHEN 11 THEN o.users WHEN 12 THEN o.gmv WHEN 15 THEN o.users
                WHEN 18 THEN o.orders WHEN 19 THEN o.gmv ELSE 0 END AS expected
    FROM _rfm_audit AS a JOIN observed AS o USING (snapshot_id)
    JOIN score_summary AS s USING (snapshot_id)
    CROSS JOIN published AS p CROSS JOIN metric_names AS m
    WHERE m.metric <= 14 OR a.snapshot_id = 'main_20180731'
    UNION ALL
    SELECT 'all_snapshots', CONCAT('different_scores_for_same_', feature), conflicting_values, 0
    FROM _rfm_score_ties
)
SELECT snapshot_id, check_name, actual, expected,
       IF(actual IS NOT NULL AND actual = expected, 'PASS', 'FAIL') AS status
FROM all_checks
ORDER BY snapshot_id, check_name;
