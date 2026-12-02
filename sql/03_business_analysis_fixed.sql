-- ============================================================
-- 03_business_analysis.sql | MySQL 8.0.36
-- Olist 订单事实表：分阶段建表与经营分析（优化版）
-- 运行前：Workbench > Edit > Preferences > SQL Editor
-- DBMS connection read timeout interval (in seconds) = 300 或 600
-- 重新连接；如任何步骤报错，请停止执行，不要跳过。
-- 本脚本不修改原始9张表，不关闭严格模式。
-- _ba_* 为会话临时表；重新连接后自动清除。
-- fact_orders_build 为待发布事实表；完成后再原子替换 fact_orders。
-- 如前一次超时，先确认 SHOW FULL PROCESSLIST 中旧建表查询已结束。
-- ============================================================
USE ecommerce_analysis;

-- 01A. 清理本脚本的中间表（不会删除原始数据或当前 fact_orders）
DROP TEMPORARY TABLE IF EXISTS _ba_orders, _ba_customers,
    _ba_items, _ba_payments, _ba_reviews;
DROP TABLE IF EXISTS fact_orders_build;

-- 01B. 客户映射表：每个 customer_id 一行，提前创建主键
CREATE TEMPORARY TABLE _ba_customers (
    customer_id VARCHAR(64) NOT NULL PRIMARY KEY,
    customer_unique_id VARCHAR(64) NOT NULL,
    customer_city TEXT,
    customer_state VARCHAR(16)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

INSERT INTO _ba_customers (customer_id, customer_unique_id, customer_city, customer_state)
SELECT NULLIF(TRIM(customer_id), ''), NULLIF(TRIM(customer_unique_id), ''),
       customer_city, customer_state
FROM customers;
SELECT '01B_customers' AS step, COUNT(*) AS row_count FROM _ba_customers;

-- 01C. 订单数据类型转换；日期异常保留 NULL，不修改原始记录
CREATE TEMPORARY TABLE _ba_orders (
    order_id VARCHAR(64) NOT NULL PRIMARY KEY,
    customer_id VARCHAR(64) NOT NULL,
    order_status VARCHAR(30),
    purchase_time DATETIME,
    approved_time DATETIME,
    carrier_time DATETIME,
    delivery_time DATETIME,
    estimated_delivery_time DATETIME,
    KEY idx_customer_id (customer_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

INSERT INTO _ba_orders (
    order_id, customer_id, order_status, purchase_time, approved_time,
    carrier_time, delivery_time, estimated_delivery_time
)
SELECT
    NULLIF(TRIM(o.order_id), ''), NULLIF(TRIM(o.customer_id), ''), TRIM(o.order_status),
    CASE
        WHEN TRIM(o.order_purchase_timestamp) REGEXP
             '^[1-9][0-9]{3}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01]) ([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]$'
        THEN CASE
            WHEN CAST(SUBSTRING(TRIM(o.order_purchase_timestamp), 9, 2) AS UNSIGNED)
                 <= DAY(LAST_DAY(CONCAT(LEFT(TRIM(o.order_purchase_timestamp), 7), '-01')))
            THEN STR_TO_DATE(TRIM(o.order_purchase_timestamp), '%Y-%m-%d %H:%i:%s')
            ELSE NULL
        END
        ELSE NULL
    END AS purchase_time,
    CASE
        WHEN TRIM(o.order_approved_at) REGEXP
             '^[1-9][0-9]{3}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01]) ([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]$'
        THEN CASE
            WHEN CAST(SUBSTRING(TRIM(o.order_approved_at), 9, 2) AS UNSIGNED)
                 <= DAY(LAST_DAY(CONCAT(LEFT(TRIM(o.order_approved_at), 7), '-01')))
            THEN STR_TO_DATE(TRIM(o.order_approved_at), '%Y-%m-%d %H:%i:%s')
            ELSE NULL
        END
        ELSE NULL
    END AS approved_time,
    CASE
        WHEN TRIM(o.order_delivered_carrier_date) REGEXP
             '^[1-9][0-9]{3}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01]) ([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]$'
        THEN CASE
            WHEN CAST(SUBSTRING(TRIM(o.order_delivered_carrier_date), 9, 2) AS UNSIGNED)
                 <= DAY(LAST_DAY(CONCAT(LEFT(TRIM(o.order_delivered_carrier_date), 7), '-01')))
            THEN STR_TO_DATE(TRIM(o.order_delivered_carrier_date), '%Y-%m-%d %H:%i:%s')
            ELSE NULL
        END
        ELSE NULL
    END AS carrier_time,
    CASE
        WHEN TRIM(o.order_delivered_customer_date) REGEXP
             '^[1-9][0-9]{3}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01]) ([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]$'
        THEN CASE
            WHEN CAST(SUBSTRING(TRIM(o.order_delivered_customer_date), 9, 2) AS UNSIGNED)
                 <= DAY(LAST_DAY(CONCAT(LEFT(TRIM(o.order_delivered_customer_date), 7), '-01')))
            THEN STR_TO_DATE(TRIM(o.order_delivered_customer_date), '%Y-%m-%d %H:%i:%s')
            ELSE NULL
        END
        ELSE NULL
    END AS delivery_time,
    CASE
        WHEN TRIM(o.order_estimated_delivery_date) REGEXP
             '^[1-9][0-9]{3}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01]) ([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]$'
        THEN CASE
            WHEN CAST(SUBSTRING(TRIM(o.order_estimated_delivery_date), 9, 2) AS UNSIGNED)
                 <= DAY(LAST_DAY(CONCAT(LEFT(TRIM(o.order_estimated_delivery_date), 7), '-01')))
            THEN STR_TO_DATE(TRIM(o.order_estimated_delivery_date), '%Y-%m-%d %H:%i:%s')
            ELSE NULL
        END
        ELSE NULL
    END AS estimated_delivery_time
FROM orders o;
SELECT '01C_orders' AS step, COUNT(*) AS row_count,
       SUM(purchase_time IS NULL) AS missing_purchase_time
FROM _ba_orders;

-- 原始非空日期被转换为 NULL 的数量：应逐项核查，不将异常当作正常缺失。
SELECT '01C_date_audit' AS step,
    SUM(NULLIF(TRIM(o.order_purchase_timestamp), '') IS NOT NULL AND t.purchase_time IS NULL) AS invalid_purchase_time,
    SUM(NULLIF(TRIM(o.order_approved_at), '') IS NOT NULL AND t.approved_time IS NULL) AS invalid_approved_time,
    SUM(NULLIF(TRIM(o.order_delivered_carrier_date), '') IS NOT NULL AND t.carrier_time IS NULL) AS invalid_carrier_time,
    SUM(NULLIF(TRIM(o.order_delivered_customer_date), '') IS NOT NULL AND t.delivery_time IS NULL) AS invalid_delivery_time,
    SUM(NULLIF(TRIM(o.order_estimated_delivery_date), '') IS NOT NULL AND t.estimated_delivery_time IS NULL) AS invalid_estimated_delivery_time
FROM orders o JOIN _ba_orders t
  ON CAST(TRIM(o.order_id) AS CHAR(64) CHARACTER SET utf8mb4) COLLATE utf8mb4_unicode_ci = t.order_id;

-- 01D. 商品明细按订单汇总：不完整的金额保留 NULL
CREATE TEMPORARY TABLE _ba_items (
    order_id VARCHAR(64) NOT NULL PRIMARY KEY,
    item_count BIGINT UNSIGNED NOT NULL,
    product_count BIGINT UNSIGNED NOT NULL,
    seller_count BIGINT UNSIGNED NOT NULL,
    item_amount DECIMAL(28,2),
    freight_amount DECIMAL(28,2)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

INSERT INTO _ba_items (order_id, item_count, product_count, seller_count, item_amount, freight_amount)
SELECT order_id, COUNT(*), COUNT(DISTINCT product_id), COUNT(DISTINCT seller_id),
       CASE WHEN COUNT(price_num)=COUNT(*) THEN SUM(price_num) END,
       CASE WHEN COUNT(freight_num)=COUNT(*) THEN SUM(freight_num) END
FROM (
    SELECT CAST(NULLIF(TRIM(order_id), '') AS CHAR(64) CHARACTER SET utf8mb4) COLLATE utf8mb4_unicode_ci AS order_id,
           CAST(NULLIF(TRIM(product_id), '') AS CHAR(64)) AS product_id,
           CAST(NULLIF(TRIM(seller_id), '') AS CHAR(64)) AS seller_id,
           CASE WHEN TRIM(price) REGEXP '^[0-9]{1,13}([.][0-9]{1,2})?$'
                THEN CAST(TRIM(price) AS DECIMAL(15,2)) END AS price_num,
           CASE WHEN TRIM(freight_value) REGEXP '^[0-9]{1,13}([.][0-9]{1,2})?$'
                THEN CAST(TRIM(freight_value) AS DECIMAL(15,2)) END AS freight_num
    FROM order_items
) s GROUP BY order_id;
SELECT '01D_items' AS step, COUNT(*) AS related_orders,
       SUM(item_count) AS source_item_rows FROM _ba_items;

-- 01E. 支付明细按订单汇总
CREATE TEMPORARY TABLE _ba_payments (
    order_id VARCHAR(64) NOT NULL PRIMARY KEY,
    payment_count BIGINT UNSIGNED NOT NULL,
    payment_amount DECIMAL(28,2)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

INSERT INTO _ba_payments (order_id, payment_count, payment_amount)
SELECT order_id, COUNT(*), CASE WHEN COUNT(payment_num)=COUNT(*) THEN SUM(payment_num) END
FROM (
    SELECT CAST(NULLIF(TRIM(order_id), '') AS CHAR(64) CHARACTER SET utf8mb4) COLLATE utf8mb4_unicode_ci AS order_id,
           CASE WHEN TRIM(payment_value) REGEXP '^[0-9]{1,13}([.][0-9]{1,2})?$'
                THEN CAST(TRIM(payment_value) AS DECIMAL(15,2)) END AS payment_num
    FROM order_payments
) s GROUP BY order_id;
SELECT '01E_payments' AS step, COUNT(*) AS related_orders,
       SUM(payment_count) AS source_payment_rows FROM _ba_payments;

-- 01F. 评价按订单汇总；评分有效范围 1–5
CREATE TEMPORARY TABLE _ba_reviews (
    order_id VARCHAR(64) NOT NULL PRIMARY KEY,
    review_count BIGINT UNSIGNED NOT NULL,
    avg_review_score DECIMAL(5,2)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

INSERT INTO _ba_reviews (order_id, review_count, avg_review_score)
SELECT CAST(NULLIF(TRIM(order_id), '') AS CHAR(64) CHARACTER SET utf8mb4) COLLATE utf8mb4_unicode_ci,
       COUNT(*), ROUND(AVG(CASE WHEN TRIM(review_score) REGEXP '^[1-5]$'
                                THEN CAST(TRIM(review_score) AS UNSIGNED) END),2)
FROM order_reviews
GROUP BY CAST(NULLIF(TRIM(order_id), '') AS CHAR(64) CHARACTER SET utf8mb4) COLLATE utf8mb4_unicode_ci;
SELECT '01F_reviews' AS step, COUNT(*) AS related_orders,
       SUM(review_count) AS source_review_rows FROM _ba_reviews;

-- 01G. 显式定义事实表类型；索引在插入之前创建
CREATE TABLE fact_orders_build (
    order_id VARCHAR(64) NOT NULL PRIMARY KEY,
    customer_id VARCHAR(64) NOT NULL,
    customer_unique_id VARCHAR(64),
    order_status VARCHAR(30),
    customer_city TEXT,
    customer_state VARCHAR(16),
    purchase_time DATETIME,
    approved_time DATETIME,
    carrier_time DATETIME,
    delivery_time DATETIME,
    estimated_delivery_time DATETIME,
    item_count BIGINT UNSIGNED NOT NULL,
    product_count BIGINT UNSIGNED NOT NULL,
    seller_count BIGINT UNSIGNED NOT NULL,
    item_amount DECIMAL(28,2),
    freight_amount DECIMAL(28,2),
    order_amount DECIMAL(29,2),
    payment_count BIGINT UNSIGNED NOT NULL,
    payment_amount DECIMAL(28,2),
    review_count BIGINT UNSIGNED NOT NULL,
    avg_review_score DECIMAL(5,2),
    has_items TINYINT UNSIGNED NOT NULL,
    has_payment TINYINT UNSIGNED NOT NULL,
    has_review TINYINT UNSIGNED NOT NULL,
    is_delivered TINYINT UNSIGNED NOT NULL,
    is_canceled TINYINT UNSIGNED NOT NULL,
    purchase_date DATE,
    purchase_year SMALLINT UNSIGNED,
    purchase_month TINYINT UNSIGNED,
    order_year_month CHAR(7),
    delivery_days DECIMAL(12,2),
    is_late_delivery TINYINT UNSIGNED,
    amount_difference DECIMAL(30,2),
    amount_check_status VARCHAR(20) NOT NULL,
    KEY idx_customer_unique_id (customer_unique_id),
    KEY idx_purchase_date (purchase_date),
    KEY idx_order_status (order_status),
    KEY idx_order_year_month (order_year_month)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 01H. 将已聚合且带索引的中间表一次关联；不再关联原始 TEXT 表
INSERT INTO fact_orders_build (
    order_id, customer_id, customer_unique_id, order_status, customer_city, customer_state,
    purchase_time, approved_time, carrier_time, delivery_time, estimated_delivery_time,
    item_count, product_count, seller_count, item_amount, freight_amount, order_amount,
    payment_count, payment_amount, review_count, avg_review_score,
    has_items, has_payment, has_review, is_delivered, is_canceled,
    purchase_date, purchase_year, purchase_month, order_year_month,
    delivery_days, is_late_delivery, amount_difference, amount_check_status
)
SELECT
    o.order_id, o.customer_id, c.customer_unique_id, o.order_status, c.customer_city, c.customer_state,
    o.purchase_time, o.approved_time, o.carrier_time, o.delivery_time, o.estimated_delivery_time,
    COALESCE(i.item_count,0), COALESCE(i.product_count,0), COALESCE(i.seller_count,0),
    i.item_amount, i.freight_amount, i.item_amount+i.freight_amount,
    COALESCE(p.payment_count,0), p.payment_amount, COALESCE(r.review_count,0), r.avg_review_score,
    (i.order_id IS NOT NULL), (p.order_id IS NOT NULL), (r.order_id IS NOT NULL),
    CASE WHEN o.order_status='delivered' THEN 1 ELSE 0 END,
    CASE WHEN o.order_status='canceled' THEN 1 ELSE 0 END,
    DATE(o.purchase_time), CAST(EXTRACT(YEAR FROM o.purchase_time) AS UNSIGNED),
    CAST(EXTRACT(MONTH FROM o.purchase_time) AS UNSIGNED), DATE_FORMAT(o.purchase_time,'%Y-%m'),
    CASE WHEN o.delivery_time >= o.purchase_time
         THEN ROUND(TIMESTAMPDIFF(SECOND,o.purchase_time,o.delivery_time)/86400.0,2) END,
    CASE WHEN o.order_status IS NULL OR o.order_status <> 'delivered'
              OR o.purchase_time IS NULL OR o.delivery_time IS NULL
              OR o.estimated_delivery_time IS NULL OR o.delivery_time < o.purchase_time THEN NULL
         WHEN DATE(o.delivery_time)>DATE(o.estimated_delivery_time) THEN 1 ELSE 0 END,
    p.payment_amount-(i.item_amount+i.freight_amount),
    CASE WHEN p.payment_amount IS NULL OR i.item_amount IS NULL OR i.freight_amount IS NULL THEN 'missing_amount'
         WHEN ABS(p.payment_amount-(i.item_amount+i.freight_amount))>0.01 THEN 'inconsistent'
         ELSE 'consistent' END
FROM _ba_orders o
LEFT JOIN _ba_customers c ON o.customer_id=c.customer_id
LEFT JOIN _ba_items i ON o.order_id=i.order_id
LEFT JOIN _ba_payments p ON o.order_id=p.order_id
LEFT JOIN _ba_reviews r ON o.order_id=r.order_id;

-- 02. 验证并发布事实表。只在行数、客户关联、购买日期检查通过时替换旧表。
-- 若返回 FAIL，保留旧事实表，不发布新表；请停止并核查。
SELECT COUNT(*) INTO @ba_source_rows FROM orders;
SELECT COUNT(*), COALESCE(SUM(customer_unique_id IS NULL),0),
       COALESCE(SUM(purchase_time IS NULL),0)
INTO @ba_built_rows, @ba_missing_customer, @ba_missing_purchase
FROM fact_orders_build;
SET @ba_ready = (@ba_source_rows > 0 AND @ba_built_rows = @ba_source_rows
                 AND @ba_missing_customer = 0 AND @ba_missing_purchase = 0);
SELECT '02_build_check' AS step, @ba_source_rows AS source_rows,
       @ba_built_rows AS built_rows, @ba_missing_customer AS missing_customers,
       @ba_missing_purchase AS missing_purchase_time,
       IF(@ba_ready, 'PASS', 'FAIL') AS validation_status;

-- 使用条件动态 SQL，避免检查失败时替换已有 fact_orders。
-- 正常发布采用原子 RENAME TABLE；旧表保留至新表成功发布。
SET @ba_sql = IF(@ba_ready,
    'CREATE TABLE IF NOT EXISTS fact_orders LIKE fact_orders_build',
    'SELECT ''FAIL: fact_orders not published'' AS status');
PREPARE ba_stmt FROM @ba_sql; EXECUTE ba_stmt; DEALLOCATE PREPARE ba_stmt;
SET @ba_sql = IF(@ba_ready,
    'DROP TABLE IF EXISTS fact_orders_previous',
    'SELECT ''FAIL: previous table untouched'' AS status');
PREPARE ba_stmt FROM @ba_sql; EXECUTE ba_stmt; DEALLOCATE PREPARE ba_stmt;
SET @ba_sql = IF(@ba_ready,
    'RENAME TABLE fact_orders TO fact_orders_previous, fact_orders_build TO fact_orders',
    'SELECT ''FAIL: build retained for inspection'' AS status');
PREPARE ba_stmt FROM @ba_sql; EXECUTE ba_stmt; DEALLOCATE PREPARE ba_stmt;
-- 不自动删除 fact_orders_previous，便于必要时回查上一版。
DROP TEMPORARY TABLE IF EXISTS _ba_orders, _ba_customers, _ba_items, _ba_payments, _ba_reviews;
SELECT IF(@ba_ready, 'PASS: fact_orders published', 'FAIL: stop before section 03') AS publish_status;

-- 以下 03–13 为原有经营分析。仅在上一步 PASS 后执行。

-- ============================================================
-- 03. 事实表完整性检查
-- ============================================================

SELECT

    COUNT(*) AS total_orders,

    COUNT(DISTINCT order_id)
        AS unique_orders,

    COUNT(*) - COUNT(DISTINCT order_id)
        AS duplicate_orders,

    COUNT(DISTINCT customer_unique_id)
        AS unique_customers,

    SUM(is_delivered)
        AS delivered_orders,

    SUM(is_canceled)
        AS canceled_orders,

    SUM(has_items = 0)
        AS missing_items,

    SUM(has_payment = 0)
        AS missing_payments,

    SUM(has_review = 0)
        AS missing_reviews,

    SUM(purchase_time IS NULL) AS missing_purchase_time

FROM fact_orders;


-- ============================================================
-- 04. 查看事实表结构及样例
-- ============================================================

DESCRIBE fact_orders;

SELECT *
FROM fact_orders
LIMIT 10;


-- ============================================================
-- 05. 金额一致性检查
-- ============================================================

SELECT

    amount_check_status,

    COUNT(*) AS order_count,

    ROUND(
        AVG(ABS(amount_difference)),
        2
    ) AS avg_absolute_difference,

    MAX(ABS(amount_difference))
        AS max_absolute_difference

FROM fact_orders

GROUP BY amount_check_status

ORDER BY order_count DESC;


-- ============================================================
-- 06. 金额不一致订单明细
-- 保留原始记录，不进行强制修正
-- ============================================================

SELECT

    order_id,
    order_status,
    item_amount,
    freight_amount,
    order_amount,
    payment_amount,
    amount_difference

FROM fact_orders

WHERE amount_check_status = 'inconsistent'

ORDER BY ABS(amount_difference) DESC

LIMIT 30;


-- ============================================================
-- 07. 已送达订单金额完整性检查
-- ============================================================

SELECT

    COUNT(*) AS delivered_orders,

    SUM(item_amount IS NULL)
        AS missing_item_amount,

    SUM(freight_amount IS NULL)
        AS missing_freight_amount,

    SUM(payment_amount IS NULL)
        AS missing_payment_amount,

    SUM(amount_check_status = 'inconsistent')
        AS inconsistent_orders

FROM fact_orders

WHERE is_delivered = 1;


-- ============================================================
-- 08. 核心经营指标分析
-- GMV：已送达订单商品交易额，不含运费
-- 金额单位：巴西雷亚尔（BRL）
-- ============================================================

WITH kpi AS (

    SELECT

        COUNT(*) AS total_orders,

        SUM(is_delivered)
            AS delivered_orders,

        SUM(is_canceled)
            AS canceled_orders,

        COUNT(DISTINCT customer_unique_id)
            AS total_customers,

        COUNT(DISTINCT
            CASE
                WHEN is_delivered = 1
                THEN customer_unique_id
            END
        ) AS active_customers,

        COUNT(
            CASE
                WHEN is_delivered = 1
                AND item_amount IS NOT NULL
                THEN 1
            END
        ) AS gmv_orders,

        COUNT(DISTINCT
            CASE
                WHEN is_delivered = 1
                AND item_amount IS NOT NULL
                THEN customer_unique_id
            END
        ) AS gmv_customers,

        SUM(
            CASE
                WHEN is_delivered = 1
                THEN item_amount
            END
        ) AS total_gmv,

        SUM(
            CASE
                WHEN is_delivered = 1
                THEN freight_amount
            END
        ) AS total_freight,

        SUM(
            CASE
                WHEN is_delivered = 1
                THEN payment_amount
            END
        ) AS total_payment

    FROM fact_orders

)

SELECT

    *,

    ROUND(
        total_gmv / NULLIF(gmv_orders, 0),
        2
    ) AS avg_order_value,

    ROUND(
        total_gmv / NULLIF(gmv_customers, 0),
        2
    ) AS avg_customer_value,

    ROUND(
        delivered_orders * 100.0
        / NULLIF(total_orders, 0),
        2
    ) AS completion_rate_pct,

    ROUND(
        canceled_orders * 100.0
        / NULLIF(total_orders, 0),
        2
    ) AS cancellation_rate_pct

FROM kpi;


-- ============================================================
-- 09. 月度经营趋势分析
-- ============================================================

SELECT

    order_year_month,

    COUNT(*) AS total_orders,

    SUM(is_delivered)
        AS delivered_orders,

    SUM(is_canceled)
        AS canceled_orders,

    COUNT(DISTINCT
        CASE
            WHEN is_delivered = 1
            THEN customer_unique_id
        END
    ) AS active_customers,

    COUNT(CASE WHEN is_delivered = 1 AND item_amount IS NOT NULL THEN 1 END) AS gmv_orders,

    ROUND(
        SUM(
            CASE
                WHEN is_delivered = 1
                THEN item_amount
            END
        ),
        2
    ) AS gmv,

    ROUND(
        SUM(
            CASE
                WHEN is_delivered = 1
                THEN payment_amount
            END
        ),
        2
    ) AS payment_amount,

    ROUND(
        AVG(
            CASE
                WHEN is_delivered = 1
                THEN item_amount
            END
        ),
        2
    ) AS avg_order_value,

    ROUND(
        SUM(is_canceled) * 100.0
        / NULLIF(COUNT(*), 0),
        2
    ) AS cancellation_rate_pct

FROM fact_orders

WHERE purchase_time IS NOT NULL

GROUP BY order_year_month

ORDER BY order_year_month;


-- ============================================================
-- 10. 月度GMV环比增长率
-- 使用CTE和窗口函数LAG
-- ============================================================

WITH monthly_gmv AS (

    SELECT

        order_year_month,

        SUM(item_amount) AS gmv

    FROM fact_orders

    WHERE is_delivered = 1
      AND purchase_time IS NOT NULL

    GROUP BY order_year_month

),

monthly_growth AS (

    SELECT

        order_year_month,

        gmv,

        LAG(order_year_month) OVER (
            ORDER BY order_year_month
        ) AS previous_month,

        LAG(gmv) OVER (
            ORDER BY order_year_month
        ) AS previous_gmv

    FROM monthly_gmv

)

SELECT

    order_year_month,

    ROUND(gmv, 2) AS gmv,

    previous_month,

    ROUND(previous_gmv, 2) AS previous_gmv,

    CASE
        WHEN PERIOD_DIFF(
            CAST(REPLACE(order_year_month, '-', '') AS UNSIGNED),
            CAST(REPLACE(previous_month, '-', '') AS UNSIGNED)
        ) = 1
        THEN ROUND(
            (gmv - previous_gmv) * 100.0
            / NULLIF(previous_gmv, 0),
            2
        )
    END AS mom_growth_rate_pct

FROM monthly_growth

ORDER BY order_year_month;


-- ============================================================
-- 11. 区域经营表现分析
-- ============================================================

SELECT

    customer_state,

    COUNT(*) AS delivered_orders,

    COUNT(DISTINCT customer_unique_id)
        AS customer_count,

    ROUND(SUM(item_amount), 2)
        AS gmv,

    ROUND(AVG(item_amount), 2)
        AS avg_order_value,

    ROUND(AVG(delivery_days), 2)
        AS avg_delivery_days,

    ROUND(AVG(is_late_delivery) * 100, 2)
        AS late_delivery_rate_pct

FROM fact_orders

WHERE is_delivered = 1

GROUP BY customer_state

ORDER BY gmv DESC;


-- ============================================================
-- 12. 物流表现与客户评价分析
-- ============================================================

SELECT

    CASE
        WHEN is_late_delivery = 0
        THEN 'on_time'

        WHEN is_late_delivery = 1
        THEN 'late'

        ELSE 'unknown'
    END AS delivery_type,

    COUNT(*) AS order_count,

    ROUND(AVG(delivery_days), 2)
        AS avg_delivery_days,

    COUNT(avg_review_score)
        AS reviewed_orders,

    ROUND(AVG(avg_review_score), 2)
        AS avg_review_score

FROM fact_orders

WHERE is_delivered = 1

GROUP BY delivery_type

ORDER BY order_count DESC;


-- ============================================================
-- 13. 第一版数据分析宽表构建完成
-- ============================================================

SELECT

    'fact_orders' AS table_name,

    COUNT(*) AS total_rows,

    MIN(purchase_date) AS earliest_date,

    MAX(purchase_date) AS latest_date

FROM fact_orders;
