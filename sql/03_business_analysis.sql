-- Olist 订单事实表与经营分析 | MySQL 8.0.36
-- 在同一连接执行整个文件，使用支持 DELIMITER 的 MySQL CLI 或 Workbench。
-- 构建期间使用会话临时表。运行账号需要临时表、例程及派生表的 DDL 权限。
-- 执行遇错即停止，确认结果 07_publish 为 PASS 后使用正式表。
-- 01–07 处理阶段封装在一个调用中。Workbench 如设有 30 秒读取超时，
-- 可在 SQL Editor 首选项将 DBMS connection read timeout 调整为 120 秒后重连。
USE ecommerce_analysis;

DROP PROCEDURE IF EXISTS _olist_build_fact_orders;
DELIMITER $$
CREATE PROCEDURE _olist_build_fact_orders()
SQL SECURITY INVOKER
BEGIN
    DECLARE v_lock INT DEFAULT 0;
    DECLARE v_live INT DEFAULT 0;
    DECLARE v_lock_timeout BIGINT UNSIGNED DEFAULT NULL;
    DECLARE v_publish_prepared BOOLEAN DEFAULT FALSE;
    DECLARE v_previous VARCHAR(64) DEFAULT NULL;
    DECLARE v_started DATETIME(6);
    DECLARE v_source_orders, v_customer_rows, v_date_rows BIGINT DEFAULT 0;
    DECLARE v_bad_dates, v_bad_date_conversions BIGINT DEFAULT 0;
    DECLARE v_rows, v_unique, v_customers, v_delivered, v_canceled BIGINT DEFAULT 0;
    DECLARE v_missing_customer, v_missing_items, v_missing_payment, v_missing_review BIGINT DEFAULT 0;
    DECLARE v_matched, v_inconsistent, v_orphan_items, v_orphan_payments, v_orphan_reviews BIGINT DEFAULT 0;
    DECLARE v_ready BOOLEAN DEFAULT FALSE;

    DECLARE EXIT HANDLER FOR SQLEXCEPTION
    BEGIN
        IF v_publish_prepared THEN
            DEALLOCATE PREPARE olist_publish;
        END IF;
        SET @olist_publish_sql = NULL;
        IF v_lock_timeout IS NOT NULL THEN
            SET SESSION lock_wait_timeout = CAST(v_lock_timeout AS UNSIGNED);
        END IF;
        IF v_lock = 1 THEN
            DO RELEASE_LOCK('ecommerce_analysis.fact_orders.build');
        END IF;
        RESIGNAL;
    END;

    SELECT GET_LOCK('ecommerce_analysis.fact_orders.build', 0) INTO v_lock;
    IF COALESCE(v_lock, 0) <> 1 THEN
        SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'Another fact_orders build holds the lock';
    END IF;
    IF FIND_IN_SET('STRICT_TRANS_TABLES', @@SESSION.sql_mode) = 0
       AND FIND_IN_SET('STRICT_ALL_TABLES', @@SESSION.sql_mode) = 0 THEN
        SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'MySQL strict SQL mode is required';
    END IF;

    DROP TEMPORARY TABLE IF EXISTS _olist_orders, _olist_order_dates, _olist_customers,
        _olist_items_typed, _olist_payments_typed, _olist_reviews_typed,
        _olist_items_agg, _olist_payments_agg, _olist_reviews_agg;

    -- 01. 订单和客户键类型一致。主键在写入时验证订单粒度及客户映射唯一性。
    SET v_started = SYSDATE(6);
    CREATE TEMPORARY TABLE _olist_orders (
        order_id VARCHAR(64) NOT NULL PRIMARY KEY,
        customer_id VARCHAR(64),
        order_status VARCHAR(30),
        KEY idx_customer_id (customer_id)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

    INSERT INTO _olist_orders (order_id, customer_id, order_status)
    SELECT NULLIF(TRIM(order_id), ''), NULLIF(TRIM(customer_id), ''),
           NULLIF(TRIM(order_status), '')
    FROM orders;
    SET v_source_orders = ROW_COUNT();

    CREATE TEMPORARY TABLE _olist_customers (
        customer_id VARCHAR(64) NOT NULL PRIMARY KEY,
        customer_unique_id VARCHAR(64),
        customer_city VARCHAR(255),
        customer_state VARCHAR(16)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

    INSERT INTO _olist_customers (customer_id, customer_unique_id, customer_city, customer_state)
    SELECT NULLIF(TRIM(customer_id), ''), NULLIF(TRIM(customer_unique_id), ''),
           NULLIF(TRIM(customer_city), ''), NULLIF(TRIM(customer_state), '')
    FROM customers;
    SET v_customer_rows = ROW_COUNT();

    SELECT '01_keys' AS step, v_source_orders AS order_rows, v_customer_rows AS customer_rows,
           ROUND(TIMESTAMPDIFF(MICROSECOND, v_started, SYSDATE(6)) / 1000, 1) AS elapsed_ms;

    -- 02. 各日期共用同一验证规则：0 原始缺失，1 有效，2 非空异常。
    -- 先验证完整格式、时分秒，再核对所在月的实际天数，最后转换成 DATETIME。
    SET v_started = SYSDATE(6);
    CREATE TEMPORARY TABLE _olist_order_dates (
        order_id VARCHAR(64) NOT NULL PRIMARY KEY,
        purchase_time DATETIME,
        approved_time DATETIME,
        carrier_time DATETIME,
        delivery_time DATETIME,
        estimated_delivery_time DATETIME,
        purchase_time_quality TINYINT UNSIGNED NOT NULL,
        approved_time_quality TINYINT UNSIGNED NOT NULL,
        carrier_time_quality TINYINT UNSIGNED NOT NULL,
        delivery_time_quality TINYINT UNSIGNED NOT NULL,
        estimated_delivery_time_quality TINYINT UNSIGNED NOT NULL
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

    INSERT INTO _olist_order_dates (
        order_id, purchase_time, approved_time, carrier_time, delivery_time, estimated_delivery_time,
        purchase_time_quality, approved_time_quality, carrier_time_quality, delivery_time_quality,
        estimated_delivery_time_quality
    )
    WITH date_fields AS (
        SELECT 1 AS field_no UNION ALL SELECT 2 UNION ALL SELECT 3
        UNION ALL SELECT 4 UNION ALL SELECT 5
    ), date_texts AS (
        SELECT CAST(TRIM(o.order_id) AS CHAR(64) CHARACTER SET utf8mb4) COLLATE utf8mb4_bin AS order_id,
               d.field_no,
               TRIM(CASE d.field_no
                   WHEN 1 THEN o.order_purchase_timestamp
                   WHEN 2 THEN o.order_approved_at
                   WHEN 3 THEN o.order_delivered_carrier_date
                   WHEN 4 THEN o.order_delivered_customer_date
                   WHEN 5 THEN o.order_estimated_delivery_date
               END) AS date_text
        FROM orders AS o CROSS JOIN date_fields AS d
    ), checked_dates AS (
        SELECT order_id, field_no, date_text,
               CASE
                   WHEN date_text IS NULL OR date_text = '' THEN 0
                   WHEN CHAR_LENGTH(date_text) = 19 AND REGEXP_LIKE(
                        date_text,
                        '^[1-9][0-9]{3}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01]) ([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]$',
                        'c'
                   ) THEN CASE
                       WHEN CAST(SUBSTRING(date_text, 9, 2) AS UNSIGNED)
                            <= DAY(LAST_DAY(CONCAT(LEFT(date_text, 7), '-01'))) THEN 1
                       ELSE 2
                   END
                   ELSE 2
               END AS date_quality
        FROM date_texts
    ), parsed_dates AS (
        SELECT order_id, field_no, date_quality,
               CASE WHEN date_quality = 1
                    THEN STR_TO_DATE(date_text, '%Y-%m-%d %H:%i:%s') END AS parsed_time
        FROM checked_dates
    )
    SELECT order_id,
           MAX(CASE WHEN field_no = 1 THEN parsed_time END),
           MAX(CASE WHEN field_no = 2 THEN parsed_time END),
           MAX(CASE WHEN field_no = 3 THEN parsed_time END),
           MAX(CASE WHEN field_no = 4 THEN parsed_time END),
           MAX(CASE WHEN field_no = 5 THEN parsed_time END),
           MAX(CASE WHEN field_no = 1 THEN date_quality END),
           MAX(CASE WHEN field_no = 2 THEN date_quality END),
           MAX(CASE WHEN field_no = 3 THEN date_quality END),
           MAX(CASE WHEN field_no = 4 THEN date_quality END),
           MAX(CASE WHEN field_no = 5 THEN date_quality END)
    FROM parsed_dates
    GROUP BY order_id;
    SET v_date_rows = ROW_COUNT();

    SELECT '02_date_quality' AS step, v_date_rows AS order_rows,
           SUM(purchase_time_quality = 0) AS purchase_missing,
           SUM(purchase_time_quality = 2) AS purchase_invalid,
           SUM(approved_time_quality = 0) AS approved_missing,
           SUM(approved_time_quality = 2) AS approved_invalid,
           SUM(carrier_time_quality = 0) AS carrier_missing,
           SUM(carrier_time_quality = 2) AS carrier_invalid,
           SUM(delivery_time_quality = 0) AS delivery_missing,
           SUM(delivery_time_quality = 2) AS delivery_invalid,
           SUM(estimated_delivery_time_quality = 0) AS estimated_missing,
           SUM(estimated_delivery_time_quality = 2) AS estimated_invalid,
           ROUND(TIMESTAMPDIFF(MICROSECOND, v_started, SYSDATE(6)) / 1000, 1) AS elapsed_ms
    FROM _olist_order_dates;

    SELECT COUNT(CASE WHEN 2 IN (purchase_time_quality, approved_time_quality, carrier_time_quality,
                                delivery_time_quality, estimated_delivery_time_quality) THEN 1 END),
           COUNT(CASE WHEN (purchase_time_quality = 1) <> (purchase_time IS NOT NULL)
                        OR (approved_time_quality = 1) <> (approved_time IS NOT NULL)
                        OR (carrier_time_quality = 1) <> (carrier_time IS NOT NULL)
                        OR (delivery_time_quality = 1) <> (delivery_time IS NOT NULL)
                        OR (estimated_delivery_time_quality = 1) <> (estimated_delivery_time IS NOT NULL)
                      THEN 1 END)
    INTO v_bad_dates, v_bad_date_conversions
    FROM _olist_order_dates;
    IF v_bad_dates > 0 THEN
        SELECT '02_invalid_date_samples' AS step, d.order_id,
               IF(d.purchase_time_quality = 2, o.order_purchase_timestamp, NULL) AS purchase_raw,
               IF(d.approved_time_quality = 2, o.order_approved_at, NULL) AS approved_raw,
               IF(d.carrier_time_quality = 2, o.order_delivered_carrier_date, NULL) AS carrier_raw,
               IF(d.delivery_time_quality = 2, o.order_delivered_customer_date, NULL) AS delivery_raw,
               IF(d.estimated_delivery_time_quality = 2, o.order_estimated_delivery_date, NULL) AS estimated_raw
        FROM orders AS o
        JOIN _olist_order_dates AS d
          ON d.order_id = CONVERT(TRIM(o.order_id) USING utf8mb4) COLLATE utf8mb4_bin
        WHERE 2 IN (d.purchase_time_quality, d.approved_time_quality, d.carrier_time_quality,
                    d.delivery_time_quality, d.estimated_delivery_time_quality)
        ORDER BY d.order_id
        LIMIT 20;
    END IF;

    -- 03. 先清洗明细。金额仅接受两位以内小数、非负且在 DECIMAL(18,2) 范围内。
    -- 缺失标志独立于金额：有原值但转换结果为空表示异常。
    SET v_started = SYSDATE(6);
    CREATE TEMPORARY TABLE _olist_items_typed (
        order_id VARCHAR(64) NOT NULL,
        order_item_id VARCHAR(16) NOT NULL,
        product_id VARCHAR(64),
        seller_id VARCHAR(64),
        price DECIMAL(18,2),
        freight DECIMAL(18,2),
        price_missing BOOLEAN NOT NULL,
        freight_missing BOOLEAN NOT NULL,
        PRIMARY KEY (order_id, order_item_id)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

    INSERT INTO _olist_items_typed (
        order_id, order_item_id, product_id, seller_id, price, freight, price_missing, freight_missing
    )
    SELECT order_id, order_item_id, product_id, seller_id,
           CASE WHEN REGEXP_LIKE(price_text, '^[0-9]{1,16}([.][0-9]{1,2})?$', 'c')
                     AND ASCII(RIGHT(price_text, 1)) BETWEEN 48 AND 57
                THEN CAST(price_text AS DECIMAL(18,2)) END,
           CASE WHEN REGEXP_LIKE(freight_text, '^[0-9]{1,16}([.][0-9]{1,2})?$', 'c')
                     AND ASCII(RIGHT(freight_text, 1)) BETWEEN 48 AND 57
                THEN CAST(freight_text AS DECIMAL(18,2)) END,
           price_text IS NULL, freight_text IS NULL
    FROM (
        SELECT NULLIF(TRIM(order_id), '') AS order_id, NULLIF(TRIM(order_item_id), '') AS order_item_id,
               NULLIF(TRIM(product_id), '') AS product_id, NULLIF(TRIM(seller_id), '') AS seller_id,
               NULLIF(TRIM(price), '') AS price_text, NULLIF(TRIM(freight_value), '') AS freight_text
        FROM order_items
    ) AS item_texts;

    SELECT '03_items_typed' AS step, COUNT(*) AS detail_rows,
           SUM(price_missing) AS price_missing,
           SUM(price IS NULL AND price_missing = 0) AS price_invalid,
           SUM(freight_missing) AS freight_missing,
           SUM(freight IS NULL AND freight_missing = 0) AS freight_invalid,
           ROUND(TIMESTAMPDIFF(MICROSECOND, v_started, SYSDATE(6)) / 1000, 1) AS elapsed_ms
    FROM _olist_items_typed;

    SET v_started = SYSDATE(6);
    CREATE TEMPORARY TABLE _olist_payments_typed (
        order_id VARCHAR(64) NOT NULL,
        payment_sequential VARCHAR(16) NOT NULL,
        payment_value DECIMAL(18,2),
        payment_missing BOOLEAN NOT NULL,
        PRIMARY KEY (order_id, payment_sequential)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

    INSERT INTO _olist_payments_typed (order_id, payment_sequential, payment_value, payment_missing)
    SELECT order_id, payment_sequential,
           CASE WHEN REGEXP_LIKE(payment_text, '^[0-9]{1,16}([.][0-9]{1,2})?$', 'c')
                     AND ASCII(RIGHT(payment_text, 1)) BETWEEN 48 AND 57
                THEN CAST(payment_text AS DECIMAL(18,2)) END,
           payment_text IS NULL
    FROM (
        SELECT NULLIF(TRIM(order_id), '') AS order_id,
               NULLIF(TRIM(payment_sequential), '') AS payment_sequential,
               NULLIF(TRIM(payment_value), '') AS payment_text
        FROM order_payments
    ) AS payment_texts;

    SELECT '03_payments_typed' AS step, COUNT(*) AS detail_rows,
           SUM(payment_missing) AS payment_missing,
           SUM(payment_value IS NULL AND payment_missing = 0) AS payment_invalid,
           ROUND(TIMESTAMPDIFF(MICROSECOND, v_started, SYSDATE(6)) / 1000, 1) AS elapsed_ms
    FROM _olist_payments_typed;

    SET v_started = SYSDATE(6);
    CREATE TEMPORARY TABLE _olist_reviews_typed (
        row_id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
        order_id VARCHAR(64) NOT NULL,
        review_score TINYINT UNSIGNED,
        score_missing BOOLEAN NOT NULL,
        PRIMARY KEY (order_id, row_id),
        KEY idx_review_row (row_id)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

    INSERT INTO _olist_reviews_typed (order_id, review_score, score_missing)
    SELECT order_id,
           CASE WHEN CHAR_LENGTH(score_text) = 1 AND REGEXP_LIKE(score_text, '^[1-5]$', 'c')
                THEN CAST(score_text AS UNSIGNED) END,
           score_text IS NULL
    FROM (
        SELECT NULLIF(TRIM(order_id), '') AS order_id, NULLIF(TRIM(review_score), '') AS score_text
        FROM order_reviews
    ) AS review_texts;

    SELECT '03_reviews_typed' AS step, COUNT(*) AS detail_rows,
           SUM(score_missing) AS score_missing,
           SUM(review_score IS NULL AND score_missing = 0) AS score_invalid,
           ROUND(TIMESTAMPDIFF(MICROSECOND, v_started, SYSDATE(6)) / 1000, 1) AS elapsed_ms
    FROM _olist_reviews_typed;

    -- 04. 三张明细各自聚合到订单粒度。任一分量不完整时，对应订单金额保留 NULL。
    SET v_started = SYSDATE(6);
    CREATE TEMPORARY TABLE _olist_items_agg (
        order_id VARCHAR(64) NOT NULL PRIMARY KEY,
        item_count BIGINT UNSIGNED NOT NULL,
        product_count BIGINT UNSIGNED NOT NULL,
        seller_count BIGINT UNSIGNED NOT NULL,
        item_amount DECIMAL(28,2),
        freight_amount DECIMAL(28,2),
        price_missing_rows BIGINT UNSIGNED NOT NULL,
        price_invalid_rows BIGINT UNSIGNED NOT NULL,
        freight_missing_rows BIGINT UNSIGNED NOT NULL,
        freight_invalid_rows BIGINT UNSIGNED NOT NULL
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

    EXPLAIN FORMAT=TREE
    SELECT order_id, COUNT(*), COUNT(DISTINCT product_id), COUNT(DISTINCT seller_id),
           SUM(price), SUM(freight)
    FROM _olist_items_typed
    GROUP BY order_id;

    INSERT INTO _olist_items_agg
    SELECT order_id, COUNT(*), COUNT(DISTINCT product_id), COUNT(DISTINCT seller_id),
           CASE WHEN COUNT(price) = COUNT(*) THEN SUM(price) END,
           CASE WHEN COUNT(freight) = COUNT(*) THEN SUM(freight) END,
           SUM(price_missing), SUM(price IS NULL AND price_missing = 0),
           SUM(freight_missing), SUM(freight IS NULL AND freight_missing = 0)
    FROM _olist_items_typed
    GROUP BY order_id;

    CREATE TEMPORARY TABLE _olist_payments_agg (
        order_id VARCHAR(64) NOT NULL PRIMARY KEY,
        payment_count BIGINT UNSIGNED NOT NULL,
        payment_amount DECIMAL(28,2),
        payment_missing_rows BIGINT UNSIGNED NOT NULL,
        payment_invalid_rows BIGINT UNSIGNED NOT NULL
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

    EXPLAIN FORMAT=TREE
    SELECT order_id, COUNT(*), SUM(payment_value)
    FROM _olist_payments_typed
    GROUP BY order_id;

    INSERT INTO _olist_payments_agg
    SELECT order_id, COUNT(*),
           CASE WHEN COUNT(payment_value) = COUNT(*) THEN SUM(payment_value) END,
           SUM(payment_missing), SUM(payment_value IS NULL AND payment_missing = 0)
    FROM _olist_payments_typed
    GROUP BY order_id;

    CREATE TEMPORARY TABLE _olist_reviews_agg (
        order_id VARCHAR(64) NOT NULL PRIMARY KEY,
        review_count BIGINT UNSIGNED NOT NULL,
        valid_review_count BIGINT UNSIGNED NOT NULL,
        avg_review_score DECIMAL(5,4)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

    EXPLAIN FORMAT=TREE
    SELECT order_id, COUNT(*), COUNT(review_score), AVG(review_score)
    FROM _olist_reviews_typed
    GROUP BY order_id;

    INSERT INTO _olist_reviews_agg
    SELECT order_id, COUNT(*), COUNT(review_score), AVG(review_score)
    FROM _olist_reviews_typed
    GROUP BY order_id;

    SELECT COUNT(*) INTO v_orphan_items
    FROM _olist_items_agg AS i LEFT JOIN _olist_orders AS o ON o.order_id = i.order_id
    WHERE o.order_id IS NULL;
    SELECT COUNT(*) INTO v_orphan_payments
    FROM _olist_payments_agg AS p LEFT JOIN _olist_orders AS o ON o.order_id = p.order_id
    WHERE o.order_id IS NULL;
    SELECT COUNT(*) INTO v_orphan_reviews
    FROM _olist_reviews_agg AS r LEFT JOIN _olist_orders AS o ON o.order_id = r.order_id
    WHERE o.order_id IS NULL;

    SELECT '04_detail_aggregation' AS step,
           (SELECT COUNT(*) FROM _olist_items_agg) AS item_orders,
           (SELECT COUNT(*) FROM _olist_payments_agg) AS payment_orders,
           (SELECT COUNT(*) FROM _olist_reviews_agg) AS review_orders,
           v_orphan_items AS orphan_item_orders, v_orphan_payments AS orphan_payment_orders,
           v_orphan_reviews AS orphan_review_orders,
           ROUND(TIMESTAMPDIFF(MICROSECOND, v_started, SYSDATE(6)) / 1000, 1) AS elapsed_ms;

    -- 05. 一订单一行。先查看与建表相同的连接路径和实测基数。
    EXPLAIN ANALYZE FORMAT=TREE
    SELECT o.order_id, d.purchase_time, c.customer_unique_id, i.item_amount,
           p.payment_amount, r.avg_review_score
    FROM _olist_orders AS o
    JOIN _olist_order_dates AS d ON d.order_id = o.order_id
    LEFT JOIN _olist_customers AS c ON c.customer_id = o.customer_id
    LEFT JOIN _olist_items_agg AS i ON i.order_id = o.order_id
    LEFT JOIN _olist_payments_agg AS p ON p.order_id = o.order_id
    LEFT JOIN _olist_reviews_agg AS r ON r.order_id = o.order_id;

    SET v_started = SYSDATE(6);
    IF @@SESSION.lock_wait_timeout > 10 THEN
        SET v_lock_timeout = @@SESSION.lock_wait_timeout;
        SET SESSION lock_wait_timeout = 10;
    END IF;
    DROP TABLE IF EXISTS _olist_fact_orders_build;
    CREATE TABLE _olist_fact_orders_build (
        order_id VARCHAR(64) NOT NULL PRIMARY KEY,
        customer_id VARCHAR(64),
        customer_unique_id VARCHAR(64),
        order_status VARCHAR(30),
        customer_city VARCHAR(255),
        customer_state VARCHAR(16),
        purchase_time DATETIME,
        approved_time DATETIME,
        carrier_time DATETIME,
        delivery_time DATETIME,
        estimated_delivery_time DATETIME,
        purchase_time_quality TINYINT UNSIGNED NOT NULL,
        approved_time_quality TINYINT UNSIGNED NOT NULL,
        carrier_time_quality TINYINT UNSIGNED NOT NULL,
        delivery_time_quality TINYINT UNSIGNED NOT NULL,
        estimated_delivery_time_quality TINYINT UNSIGNED NOT NULL,
        item_count BIGINT UNSIGNED NOT NULL,
        product_count BIGINT UNSIGNED NOT NULL,
        seller_count BIGINT UNSIGNED NOT NULL,
        item_amount DECIMAL(28,2),
        freight_amount DECIMAL(28,2),
        order_amount DECIMAL(29,2),
        payment_count BIGINT UNSIGNED NOT NULL,
        payment_amount DECIMAL(28,2),
        review_count BIGINT UNSIGNED NOT NULL,
        valid_review_count BIGINT UNSIGNED NOT NULL,
        avg_review_score DECIMAL(5,4),
        has_items BOOLEAN NOT NULL,
        has_payment BOOLEAN NOT NULL,
        has_review BOOLEAN NOT NULL,
        is_delivered BOOLEAN NOT NULL,
        is_canceled BOOLEAN NOT NULL,
        purchase_date DATE,
        purchase_year SMALLINT UNSIGNED,
        purchase_month TINYINT UNSIGNED,
        order_year_month CHAR(7),
        delivery_days DECIMAL(12,2),
        is_late_delivery BOOLEAN,
        amount_difference DECIMAL(30,2),
        amount_check_status VARCHAR(20) NOT NULL,
        price_missing_rows BIGINT UNSIGNED NOT NULL,
        price_invalid_rows BIGINT UNSIGNED NOT NULL,
        freight_missing_rows BIGINT UNSIGNED NOT NULL,
        freight_invalid_rows BIGINT UNSIGNED NOT NULL,
        payment_missing_rows BIGINT UNSIGNED NOT NULL,
        payment_invalid_rows BIGINT UNSIGNED NOT NULL,
        KEY idx_customer_unique_id (customer_unique_id),
        KEY idx_purchase_date (purchase_date),
        KEY idx_order_year_month (order_year_month),
        KEY idx_customer_state (customer_state),
        KEY idx_order_status (order_status)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;

    INSERT INTO _olist_fact_orders_build (
        order_id, customer_id, customer_unique_id, order_status, customer_city, customer_state,
        purchase_time, approved_time, carrier_time, delivery_time, estimated_delivery_time,
        purchase_time_quality, approved_time_quality, carrier_time_quality, delivery_time_quality,
        estimated_delivery_time_quality, item_count, product_count, seller_count, item_amount,
        freight_amount, order_amount, payment_count, payment_amount, review_count,
        valid_review_count, avg_review_score, has_items, has_payment, has_review, is_delivered,
        is_canceled, purchase_date, purchase_year, purchase_month, order_year_month,
        delivery_days, is_late_delivery, amount_difference, amount_check_status, price_missing_rows,
        price_invalid_rows, freight_missing_rows, freight_invalid_rows, payment_missing_rows,
        payment_invalid_rows
    )
    SELECT o.order_id, o.customer_id, c.customer_unique_id, o.order_status,
           c.customer_city, c.customer_state, d.purchase_time, d.approved_time, d.carrier_time,
           d.delivery_time, d.estimated_delivery_time, d.purchase_time_quality,
           d.approved_time_quality, d.carrier_time_quality, d.delivery_time_quality,
           d.estimated_delivery_time_quality,
           COALESCE(i.item_count, 0), COALESCE(i.product_count, 0), COALESCE(i.seller_count, 0),
           i.item_amount, i.freight_amount, i.item_amount + i.freight_amount,
           COALESCE(p.payment_count, 0), p.payment_amount, COALESCE(r.review_count, 0),
           COALESCE(r.valid_review_count, 0), r.avg_review_score,
           i.order_id IS NOT NULL, p.order_id IS NOT NULL, r.order_id IS NOT NULL,
           o.order_status <=> 'delivered', o.order_status <=> 'canceled',
           DATE(d.purchase_time), YEAR(d.purchase_time), MONTH(d.purchase_time),
           DATE_FORMAT(d.purchase_time, '%Y-%m'),
           CASE WHEN o.order_status = 'delivered' AND d.delivery_time >= d.purchase_time
                THEN TIMESTAMPDIFF(SECOND, d.purchase_time, d.delivery_time) / 86400.0 END,
           CASE WHEN o.order_status = 'delivered' AND d.delivery_time >= d.purchase_time
                     AND DATE(d.estimated_delivery_time) >= DATE(d.purchase_time)
                THEN DATE(d.delivery_time) > DATE(d.estimated_delivery_time) END,
           p.payment_amount - (i.item_amount + i.freight_amount),
           CASE
               WHEN i.price_invalid_rows > 0 OR i.freight_invalid_rows > 0 OR p.payment_invalid_rows > 0
                   THEN 'invalid_amount'
               WHEN i.item_amount IS NULL OR i.freight_amount IS NULL OR p.payment_amount IS NULL
                   THEN 'missing_amount'
               WHEN ABS(p.payment_amount - (i.item_amount + i.freight_amount)) > 0.01
                   THEN 'inconsistent'
               ELSE 'consistent'
           END,
           COALESCE(i.price_missing_rows, 0), COALESCE(i.price_invalid_rows, 0),
           COALESCE(i.freight_missing_rows, 0), COALESCE(i.freight_invalid_rows, 0),
           COALESCE(p.payment_missing_rows, 0), COALESCE(p.payment_invalid_rows, 0)
    FROM _olist_orders AS o
    JOIN _olist_order_dates AS d ON d.order_id = o.order_id
    LEFT JOIN _olist_customers AS c ON c.customer_id = o.customer_id
    LEFT JOIN _olist_items_agg AS i ON i.order_id = o.order_id
    LEFT JOIN _olist_payments_agg AS p ON p.order_id = o.order_id
    LEFT JOIN _olist_reviews_agg AS r ON r.order_id = o.order_id;

    SELECT '05_candidate' AS step, ROW_COUNT() AS inserted_rows,
           ROUND(TIMESTAMPDIFF(MICROSECOND, v_started, SYSDATE(6)) / 1000, 1) AS elapsed_ms;

    -- 06. 使用项目已有快照的验收基准。任何差异都输出实际值并保留候选供核查。
    SET v_started = SYSDATE(6);
    SELECT COUNT(*), COUNT(DISTINCT order_id), COUNT(DISTINCT customer_unique_id),
           COALESCE(SUM(is_delivered), 0), COALESCE(SUM(is_canceled), 0),
           COALESCE(SUM(customer_unique_id IS NULL), 0), COALESCE(SUM(has_items = 0), 0),
           COALESCE(SUM(has_payment = 0), 0), COALESCE(SUM(has_review = 0), 0),
           COALESCE(SUM(has_items = 1 AND has_payment = 1), 0),
           COALESCE(SUM(amount_check_status = 'inconsistent'), 0)
    INTO v_rows, v_unique, v_customers, v_delivered, v_canceled, v_missing_customer,
         v_missing_items, v_missing_payment, v_missing_review, v_matched, v_inconsistent
    FROM _olist_fact_orders_build;

    SET v_ready = v_rows = 99441 AND v_rows = v_source_orders AND v_rows = v_date_rows
        AND v_unique = v_rows AND v_customers = 96096 AND v_delivered = 96478 AND v_canceled = 625
        AND v_missing_customer = 0 AND v_missing_items = 775 AND v_missing_payment = 1
        AND v_missing_review = 768 AND v_matched = 98665 AND v_inconsistent = 303
        AND v_orphan_items = 0 AND v_orphan_payments = 0 AND v_orphan_reviews = 0
        AND v_bad_date_conversions = 0;

    SELECT '06_acceptance' AS step, IF(v_ready, 'PASS', 'FAIL') AS validation_status,
           v_source_orders AS source_orders, v_rows AS total_orders, v_unique AS unique_orders,
           v_rows - v_unique AS duplicate_orders, v_customers AS actual_customers,
           v_delivered AS delivered_orders, v_canceled AS canceled_orders,
           v_missing_customer AS missing_customers, v_missing_items AS missing_items,
           v_missing_payment AS missing_payments, v_missing_review AS missing_reviews,
           v_matched AS item_and_payment_orders, v_inconsistent AS inconsistent_orders,
           v_bad_date_conversions AS date_conversion_errors,
           ROUND(TIMESTAMPDIFF(MICROSECOND, v_started, SYSDATE(6)) / 1000, 1) AS elapsed_ms;

    IF NOT v_ready THEN
        SIGNAL SQLSTATE '45000'
            SET MESSAGE_TEXT = 'Olist acceptance failed: inspect 01–06 results and _olist_fact_orders_build';
    END IF;

    -- 07. 发布前记录是否存在正式表，原子切换，并为历次快照保留独立名字。
    SET v_started = SYSDATE(6);
    SELECT COUNT(*) INTO v_live
    FROM information_schema.TABLES
    WHERE TABLE_SCHEMA = 'ecommerce_analysis' AND TABLE_NAME = 'fact_orders';

    IF v_live = 1 THEN
        SET v_previous = CONCAT('fact_orders_previous_', DATE_FORMAT(SYSDATE(6), '%Y%m%d_%H%i%s_%f'),
                                '_', CONNECTION_ID());
        SET @olist_publish_sql = CONCAT(
            'RENAME TABLE fact_orders TO ', v_previous, ', _olist_fact_orders_build TO fact_orders'
        );
        PREPARE olist_publish FROM @olist_publish_sql;
        SET v_publish_prepared = TRUE;
        EXECUTE olist_publish;
        DEALLOCATE PREPARE olist_publish;
        SET v_publish_prepared = FALSE;
        SET @olist_publish_sql = NULL;
    ELSE
        RENAME TABLE _olist_fact_orders_build TO fact_orders;
    END IF;
    IF v_lock_timeout IS NOT NULL THEN
        SET SESSION lock_wait_timeout = CAST(v_lock_timeout AS UNSIGNED);
        SET v_lock_timeout = NULL;
    END IF;

    DROP TEMPORARY TABLE _olist_orders, _olist_order_dates, _olist_customers,
        _olist_items_typed, _olist_payments_typed, _olist_reviews_typed,
        _olist_items_agg, _olist_payments_agg, _olist_reviews_agg;
    DO RELEASE_LOCK('ecommerce_analysis.fact_orders.build');
    SELECT '07_publish' AS step, 'PASS' AS publish_status, v_previous AS previous_table,
           ROUND(TIMESTAMPDIFF(MICROSECOND, v_started, SYSDATE(6)) / 1000, 1) AS elapsed_ms;
END$$
DELIMITER ;

CALL _olist_build_fact_orders();
DROP PROCEDURE _olist_build_fact_orders;

-- 08. 发布后核对。金额一致性采用既有口径，绝对差异超过 0.01 BRL 才标记不一致。
SELECT '08_published_fact' AS step, COUNT(*) AS total_orders,
       COUNT(DISTINCT order_id) AS unique_orders,
       COUNT(*) - COUNT(DISTINCT order_id) AS duplicate_orders,
       COUNT(DISTINCT customer_unique_id) AS actual_customers,
       SUM(is_delivered) AS delivered_orders, SUM(is_canceled) AS canceled_orders,
       SUM(customer_unique_id IS NULL) AS missing_customers,
       SUM(has_items = 0) AS missing_items, SUM(has_payment = 0) AS missing_payments,
       SUM(has_review = 0) AS missing_reviews,
       SUM(has_items = 1 AND has_payment = 1) AS item_and_payment_orders
FROM fact_orders;

SELECT '08_amount_quality' AS step, amount_check_status, COUNT(*) AS order_count,
       COUNT(amount_difference) AS comparable_orders,
       SUM(amount_difference <> 0) AS exact_nonzero_differences,
       SUM(ABS(amount_difference) = 0.01) AS one_cent_differences,
       ROUND(AVG(ABS(amount_difference)), 2) AS avg_absolute_difference,
       SUM(price_missing_rows) AS price_missing_rows, SUM(price_invalid_rows) AS price_invalid_rows,
       SUM(freight_missing_rows) AS freight_missing_rows, SUM(freight_invalid_rows) AS freight_invalid_rows,
       SUM(payment_missing_rows) AS payment_missing_rows, SUM(payment_invalid_rows) AS payment_invalid_rows
FROM fact_orders
GROUP BY amount_check_status
ORDER BY amount_check_status;

SELECT '08_largest_amount_differences' AS step, order_id, order_status, item_amount, freight_amount,
       order_amount, payment_amount, amount_difference
FROM fact_orders
WHERE amount_check_status = 'inconsistent'
ORDER BY ABS(amount_difference) DESC, order_id
LIMIT 30;

SELECT '08_date_chronology' AS step,
       COUNT(CASE WHEN approved_time < purchase_time THEN 1 END) AS approved_before_purchase,
       COUNT(CASE WHEN carrier_time < purchase_time THEN 1 END) AS carrier_before_purchase,
       COUNT(CASE WHEN carrier_time < approved_time THEN 1 END) AS carrier_before_approval,
       COUNT(CASE WHEN delivery_time < carrier_time THEN 1 END) AS delivery_before_carrier,
       COUNT(CASE WHEN delivery_time < approved_time THEN 1 END) AS delivery_before_approval,
       COUNT(CASE WHEN delivery_time < purchase_time THEN 1 END) AS delivery_before_purchase,
       COUNT(CASE WHEN DATE(estimated_delivery_time) < DATE(purchase_time) THEN 1 END) AS estimated_before_purchase,
       SUM(is_delivered = 1 AND approved_time_quality = 0) AS delivered_missing_approved_time,
       SUM(is_delivered = 1 AND carrier_time_quality = 0) AS delivered_missing_carrier_time,
       SUM(is_delivered = 1 AND delivery_time_quality = 0) AS delivered_missing_delivery_time,
       SUM(purchase_time IS NULL) AS orders_excluded_from_monthly
FROM fact_orders;

-- 09. 金额单位 BRL。总体付款和运费也单列，便于与已送达口径区分。
-- 平均订单金额、客单价的分母分别是已送达且有商品金额的订单、实际客户。
WITH kpi AS (
    SELECT COUNT(*) AS total_orders, SUM(is_delivered) AS delivered_orders,
           SUM(is_canceled) AS canceled_orders, COUNT(DISTINCT customer_unique_id) AS actual_customers,
           COUNT(DISTINCT CASE WHEN is_delivered = 1 THEN customer_unique_id END) AS delivered_customers,
           COUNT(CASE WHEN is_delivered = 1 THEN item_amount END) AS gmv_orders,
           COUNT(DISTINCT CASE WHEN is_delivered = 1 AND item_amount IS NOT NULL
                               THEN customer_unique_id END) AS gmv_customers,
           SUM(CASE WHEN is_delivered = 1 THEN item_amount END) AS gmv,
           SUM(CASE WHEN is_delivered = 1 THEN freight_amount END) AS delivered_freight,
           SUM(CASE WHEN is_delivered = 1 THEN payment_amount END) AS delivered_payment,
           SUM(freight_amount) AS all_order_freight, SUM(payment_amount) AS all_order_payment,
           SUM(is_delivered = 1 AND item_amount IS NULL) AS delivered_unknown_item_amount,
           SUM(is_delivered = 1 AND freight_amount IS NULL) AS delivered_unknown_freight,
           SUM(is_delivered = 1 AND payment_amount IS NULL) AS delivered_unknown_payment,
           SUM(is_delivered = 1 AND amount_check_status = 'inconsistent') AS delivered_inconsistent_orders,
           COUNT(freight_amount) AS known_freight_orders, COUNT(payment_amount) AS known_payment_orders
    FROM fact_orders
)
SELECT '09_core_kpis' AS step, kpi.*,
       ROUND(gmv / NULLIF(gmv_orders, 0), 2) AS avg_order_value,
       ROUND(gmv / NULLIF(gmv_customers, 0), 2) AS avg_customer_value,
       ROUND(delivered_orders * 100.0 / NULLIF(total_orders, 0), 2) AS completion_rate_pct,
       ROUND(canceled_orders * 100.0 / NULLIF(total_orders, 0), 2) AS cancellation_rate_pct
FROM kpi;

-- 10. 月份按下单日期。只有紧邻上月且上月 GMV 已知并非零时才计算环比。
WITH monthly AS (
    SELECT order_year_month, MIN(purchase_year * 12 + purchase_month) AS month_number,
           COUNT(*) AS total_orders, SUM(is_delivered) AS delivered_orders,
           SUM(is_canceled) AS canceled_orders, COUNT(DISTINCT customer_unique_id) AS actual_customers,
           COUNT(DISTINCT CASE WHEN is_delivered = 1 THEN customer_unique_id END) AS delivered_customers,
           COUNT(CASE WHEN is_delivered = 1 THEN item_amount END) AS gmv_orders,
           COUNT(DISTINCT CASE WHEN is_delivered = 1 AND item_amount IS NOT NULL
                               THEN customer_unique_id END) AS gmv_customers,
           SUM(CASE WHEN is_delivered = 1 THEN item_amount END) AS gmv,
           SUM(CASE WHEN is_delivered = 1 THEN payment_amount END) AS delivered_payment,
           SUM(CASE WHEN is_delivered = 1 THEN freight_amount END) AS delivered_freight,
           COUNT(CASE WHEN is_delivered = 1 THEN payment_amount END) AS delivered_known_payment_orders,
           COUNT(CASE WHEN is_delivered = 1 THEN freight_amount END) AS delivered_known_freight_orders
    FROM fact_orders
    WHERE order_year_month IS NOT NULL
    GROUP BY order_year_month
), previous_month AS (
    SELECT monthly.*,
           LAG(month_number) OVER (ORDER BY month_number) AS prior_month_number,
           LAG(gmv) OVER (ORDER BY month_number) AS prior_gmv
    FROM monthly
)
SELECT '10_monthly_trend' AS step, order_year_month, total_orders, delivered_orders, canceled_orders,
       actual_customers, delivered_customers, gmv_orders, gmv_customers, gmv,
       delivered_payment, delivered_freight, delivered_known_payment_orders, delivered_known_freight_orders,
       ROUND(gmv / NULLIF(gmv_orders, 0), 2) AS avg_order_value,
       ROUND(gmv / NULLIF(gmv_customers, 0), 2) AS avg_customer_value,
       ROUND(delivered_orders * 100.0 / NULLIF(total_orders, 0), 2) AS completion_rate_pct,
       ROUND(canceled_orders * 100.0 / NULLIF(total_orders, 0), 2) AS cancellation_rate_pct,
       CASE WHEN month_number - prior_month_number = 1 THEN prior_gmv END AS prior_month_gmv,
       CASE WHEN month_number - prior_month_number = 1
            THEN ROUND((gmv - prior_gmv) * 100.0 / NULLIF(prior_gmv, 0), 2) END AS gmv_mom_growth_pct
FROM previous_month
ORDER BY order_year_month;

-- 11. 按订单收货州比较。地区客户数单独去重，客户可能在不同州下单。
SELECT '11_by_state' AS step, customer_state, COUNT(*) AS total_orders,
       COUNT(DISTINCT customer_unique_id) AS actual_customers,
       COUNT(DISTINCT CASE WHEN is_delivered = 1 THEN customer_unique_id END) AS delivered_customers,
       SUM(is_delivered) AS delivered_orders, SUM(is_canceled) AS canceled_orders,
       SUM(CASE WHEN is_delivered = 1 THEN item_amount END) AS gmv,
       SUM(CASE WHEN is_delivered = 1 THEN payment_amount END) AS delivered_payment,
       SUM(CASE WHEN is_delivered = 1 THEN freight_amount END) AS delivered_freight,
       ROUND(AVG(CASE WHEN is_delivered = 1 THEN item_amount END), 2) AS avg_order_value,
       ROUND(SUM(CASE WHEN is_delivered = 1 THEN item_amount END) /
             NULLIF(COUNT(DISTINCT CASE WHEN is_delivered = 1 AND item_amount IS NOT NULL
                                        THEN customer_unique_id END), 0), 2) AS avg_customer_value,
       ROUND(SUM(is_delivered) * 100.0 / NULLIF(COUNT(*), 0), 2) AS completion_rate_pct,
       ROUND(SUM(is_canceled) * 100.0 / NULLIF(COUNT(*), 0), 2) AS cancellation_rate_pct,
       COUNT(delivery_days) AS measured_delivery_orders, ROUND(AVG(delivery_days), 2) AS avg_delivery_days,
       COUNT(is_late_delivery) AS classifiable_delivery_orders,
       ROUND(100.0 * AVG(is_late_delivery), 2) AS late_delivery_rate_pct
FROM fact_orders
GROUP BY customer_state
ORDER BY gmv DESC, customer_state;

-- 12. 预计送达按自然日判断。评分先对同订单的有效评价平均，再对订单等权平均。
WITH delivery AS (
    SELECT CASE is_late_delivery
                WHEN 0 THEN 'on_time'
                WHEN 1 THEN 'late'
                ELSE 'unknown'
           END AS delivery_type, delivery_days, has_review, valid_review_count, avg_review_score
    FROM fact_orders
    WHERE is_delivered = 1
)
SELECT '12_delivery_and_reviews' AS step, delivery_type, COUNT(*) AS order_count,
       COUNT(delivery_days) AS measured_delivery_orders, ROUND(AVG(delivery_days), 2) AS avg_delivery_days,
       SUM(has_review) AS orders_with_reviews, COUNT(avg_review_score) AS orders_with_valid_score,
       SUM(valid_review_count) AS valid_review_rows, ROUND(AVG(avg_review_score), 2) AS avg_review_score,
       ROUND(SUM(has_review) * 100.0 / NULLIF(COUNT(*), 0), 2) AS review_coverage_pct
FROM delivery
GROUP BY delivery_type
ORDER BY FIELD(delivery_type, 'on_time', 'late', 'unknown');
